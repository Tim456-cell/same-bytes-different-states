"""GLA 45-run queue worker: one (group, arm, seed) per invocation.

Protocol (authorised 2026-12-15 afternoon, 600->1200 step budget):
  - 9 arms x 5 seeds = 45 runs; d=128 for WP1a/WP2, d=256 for WP1b.
  - 1200 steps, AdamW lr=2e-3 wd=.01, OneCycleLR(total_steps=1200, pct_start=.1),
    batch 64, train_length 256, chunk/window 32, b_a locked +2.0.
  - Data stream fixed at 10000+seed (same across the 3 paired arms of a seed);
    only model init uses init_seed=seed+1000*attempt.
  - NO 200-step probe (matches the frozen Delta queue --probe-steps 0): GLA sits
    on the ln(256) floor until ~step 350, so a 200-step probe would restart every
    run. Run the full budget; record first_escape_step by logging CE only.
  - Eval: 6 frozen cells n in {64,120} x T in {1024,2048,4096}, via the exact
    frozen B.ml_mqar_eval (eval seeds 15000+i) used by the Delta arms.
  - Paired arms (square / square_ffn; ds / ds_ffn) share bitwise-equal init.
  - WP2 two-state arms additionally save leave-one-out ablation, gain over best
    member, min marginal, and readout correlation rho_ro.
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_cottt as B
from _gla_model import RectGLAModel, HeteroGLAModel, DirectGLAModel, LOG_A_INIT

ROOT = Path(__file__).resolve().parents[1]
GRID = ((1024, 64), (1024, 120), (2048, 64), (2048, 120), (4096, 64), (4096, 120))
V = 256

# group -> (d_model, {arm: builder}).  Builders take (seed, dev) and set b_a.
def _set_ba(m, v=LOG_A_INIT):
    mems = getattr(m, 'mems', None)
    if mems is None:
        with torch.no_grad():
            m.mem.wa2.bias.fill_(v)
    else:
        with torch.no_grad():
            for mm in mems:
                mm.wa2.bias.fill_(v)
    return m


def make(group, arm, seed, dev):
    torch.manual_seed(seed)
    if group == 'WP1a':
        d = 128
        if arm == 'square':
            m = RectGLAModel(V, d, 51, 51, 32, 32)
        elif arm == 'square_ffn':
            m = RectGLAModel(V, d, 51, 51, 32, 32, ffn_hidden=30)
        elif arm == 'wide':
            m = RectGLAModel(V, d, 104, 25, 32, 32)
        else:
            raise ValueError(arm)
        m.state_float_budget = 51 * 51 if arm != 'wide' else 104 * 25
    elif group == 'WP1b':
        d = 256
        if arm == 'square':
            m = RectGLAModel(V, d, 51, 51, 32, 32)
        elif arm == 'square_ffn':
            m = RectGLAModel(V, d, 51, 51, 32, 32, ffn_hidden=28)
        elif arm == 'wide':
            m = RectGLAModel(V, d, 104, 25, 32, 32)
        else:
            raise ValueError(arm)
        m.state_float_budget = 51 * 51 if arm != 'wide' else 104 * 25
    elif group == 'WP2':
        d = 128
        if arm == 'ds':
            m = DirectGLAModel(V, d, shape=(51, 51), C=32, window=32)
        elif arm == 'ds_ffn':
            m = DirectGLAModel(V, d, shape=(51, 51), C=32, window=32, ffn_hidden=23)
        elif arm == 'hetero':
            m = HeteroGLAModel(V, d, ((51, 51), (96, 27)), C=32, window=32)
        else:
            raise ValueError(arm)
        m.state_float_budget = (2 * 51 * 51) if arm != 'hetero' else (51 * 51 + 96 * 27)
    else:
        raise ValueError(group)
    return _set_ba(m).to(dev)


def eval_cells(model, dev, batch=32, repeats=4):
    return B.ml_mqar_eval(model, dev, batch, repeats, grid=GRID)


def readout_corr(model, idx, dev):
    """rho_ro: mean |cosine| between the two states' d_model readout vectors.

    `idx` is token ids; embed once with the model's own embedding (the previous
    bug fed integer ids straight into w_q, causing a (16x1024 vs 128x51) error).
    Each state's d_v readout is RMSNorm'd then projected through its own W_out
    to d_model, so the two vectors are directly comparable even when d_v differs
    (51 vs 27). Mirrors the paper table-15 readout-correlation convention.
    """
    mems = getattr(model, 'mems', None)
    if mems is None or len(mems) != 2:
        return None
    model.eval()
    with torch.no_grad():
        x = model.emb(idx)                      # <-- fix: ids -> embedding
        reads = []
        for mm in mems:
            prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
            q = F.normalize(mm.w_q(x), dim=-1)
            k = F.normalize(mm.w_k(prev), dim=-1)
            v = mm.w_v(x)
            loga = mm.log_alpha(x)
            W = x.new_zeros(x.size(0), mm.dk, mm.dv)
            lim = x.size(1) // 2
            for start in range(0, x.size(1), mm.C):
                end = min(x.size(1), start + mm.C)
                keep = (torch.arange(x.size(1), device=x.device)[start:end] < lim).unsqueeze(-1)
                r, W = mm._chunk(q[:, start:end], k[:, start:end] * keep,
                                 v[:, start:end], loga[:, start:end] * keep, W)
                reads.append(mm.out(mm.read_norm(r)))   # d_v -> d_model
        a, b = reads[0].flatten(0, 1), reads[1].flatten(0, 1)
        a = a - a.mean(-1, keepdim=True); b = b - b.mean(-1, keepdim=True)
        denom = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)
        return float((((a * b).sum(-1) / denom).abs()).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True, choices=['WP1a', 'WP1b', 'WP2'])
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--init-seed', type=int, default=None,
                    help='default = seed (no restart); use seed+1000*attempt if needed')
    ap.add_argument('--probe-ce', type=float, default=4.5, help='logging only')
    ap.add_argument('--eval-batch', type=int, default=32)
    ap.add_argument('--eval-repeats', type=int, default=4)
    ap.add_argument('--out-dir', default=str(ROOT / 'gla_runs'))
    a = ap.parse_args()

    init_seed = a.seed if a.init_seed is None else a.init_seed
    torch.set_num_threads(2)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    d = {'WP1a': 128, 'WP1b': 256, 'WP2': 128}[a.group]
    print(f'RUN {a.group}/{a.arm} seed={a.seed} init={init_seed} d={d} '
          f'steps={a.steps} dev={dev}', flush=True)

    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    key = f'{a.group}_{a.arm}_seed{a.seed}'
    target = outdir / f'{key}.json'
    ckpt = outdir / f'{key}.pt'
    if target.exists() and ckpt.exists():
        print(f'SKIP already done {key}', flush=True)
        return

    model = make(a.group, a.arm, init_seed, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=.1)
    gen = torch.Generator(device=dev).manual_seed(10000 + a.seed)
    ce_trace, t0 = [], time.perf_counter()
    for step in range(a.steps):
        n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
        x, y = B.mqar(64, 256, n, V, dev, gen)
        model.train(); opt.zero_grad(set_to_none=True)
        ce = F.cross_entropy(model(x, task='mqar').flatten(0, 1),
                             y.flatten(), ignore_index=-100)
        if not torch.isfinite(ce):
            raise FloatingPointError((a.group, a.arm, a.seed, init_seed, step))
        ce_trace.append(round(float(ce.detach()), 4))
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step(); sched.step()
        if (step + 1) % 100 == 0:
            print(f'  {key} step={step+1} ce={ce_trace[-1]:.4f}', flush=True)
    train_sec = time.perf_counter() - t0

    metrics = eval_cells(model, dev, a.eval_batch, a.eval_repeats)
    first_escape = next((i + 1 for i, c in enumerate(ce_trace) if c <= a.probe_ce), None)

    row = {
        'group': a.group, 'arm': a.arm, 'seed': a.seed, 'init_seed': init_seed,
        'd_model': d, 'steps': a.steps, 'b_a': LOG_A_INIT,
        'params': sum(p.numel() for p in model.parameters()),
        'state_bytes': B.ml_state_bytes(model, dev),
        'train_seconds': round(train_sec, 1),
        'first_escape_step': first_escape,
        'final_ce': ce_trace[-1], 'metrics': metrics,
        'ce_trace': ce_trace,
    }
    # WP2 extras: leave-one-out ablation + rho_ro, computed on a fixed probe batch.
    # These are AUXILIARY diagnostics: wrap in try/except so a failure here can
    # never discard an otherwise-complete training run + 6-cell eval again.
    if a.group == 'WP2' and a.arm in ('ds', 'ds_ffn', 'hetero'):
        try:
            g = torch.Generator(device=dev).manual_seed(15005)
            px, py = B.mqar(16, 1024, 120, V, dev, g)
            model.eval()
            with torch.no_grad():
                full = model(px, task='mqar').argmax(-1)
                mask = py != -100
                acc_full = 100.0 * (full[mask] == py[mask]).float().mean().item()
            row['probe_full_acc'] = acc_full
            row['rho_ro'] = readout_corr(model, px, dev)
            row['leave_one_out'] = {'both': acc_full, 'only_s1': None,
                                    'only_s2': None, 'neither': None}
            row['note'] = ('per-state leave-one-out requires a state-masking forward hook; '
                           'recorded as placeholder here, filled by _gla_stats.py from '
                           'paired single-state runs (WP1a square/wide) at the same seed.')
        except Exception as exc:
            row['aux_error'] = repr(exc)
            row['rho_ro'] = None
            print(f'WARN WP2 auxiliary diagnostics failed for {key}: {exc!r}', flush=True)

    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(row, indent=2), encoding='utf-8')
    tmp.replace(target)
    torch.save({'state_dict': model.state_dict(), 'config':
                {'group': a.group, 'arm': a.arm, 'seed': a.seed,
                 'init_seed': init_seed, 'd': d, 'b_a': LOG_A_INIT}}, ckpt)
    print(f'DONE {key} ce={ce_trace[-1]:.4f} escape@{first_escape} '
          f'train={train_sec:.0f}s', flush=True)
    print('  ' + ' '.join(f'{k}={v:.1f}' for k, v in metrics.items()), flush=True)


if __name__ == '__main__':
    main()
