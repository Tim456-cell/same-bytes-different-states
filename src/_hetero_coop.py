"""Is the heterogeneous pair COOPERATING, or has one shape eaten the other?

The earlier dual-state probe showed that in the homogeneous control the slow state
carries essentially all the work (rms_slow/rms_fast ~ 8-18, fast state vestigial).
That raises the obvious objection for the heterogeneous arm: maybe the wide-key
96x27 state does everything and the 51x51 square state is dead weight, in which
case the honest headline is "single rectangular slow state dominates", not
"two shapes cooperate".

This measures, per checkpoint and per seed, four readouts:

    both       both states read and summed           (the deployed model)
    square     only 51x51 reads (96x27 zeroed)
    rect       only 96x27 reads (51x51 zeroed)
    neither    both zeroed                            (memory path removed)

plus the RMS of each state's read vector, so "dominance" is visible in both the
accuracy and the activation scale. Also reports the pair's linear correlation,
because two states that produce the same read are redundant even if both are
individually necessary.

Zero retraining: reads saved checkpoints only.
"""
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_cottt as B

ROOT = Path(__file__).resolve().parents[1]
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def zero_read(model):
    def f(xx, write_limit=None):
        return torch.zeros(xx.size(0), xx.size(1), model.emb.embedding_dim,
                           device=xx.device, dtype=xx.dtype)
    return f


@torch.no_grad()
def probe(model, T=1024, n=120, batch=16, seed=15003):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    x, y = B.mqar(batch, T, n, 256, dev, gen)
    mask = y != -100

    def acc():
        return float((model(x).argmax(-1)[mask] == y[mask]).float().mean() * 100)

    # capture each state's raw read for the RMS / correlation numbers
    captured = []
    origs = []
    for m in model.mems:
        origs.append(m.forward)
        def mk(m, idx):
            def g(xx, write_limit=None):
                r = origs[idx](xx, write_limit=write_limit)
                captured.append(r)
                return r
            return g
        m.forward = mk(m, len(origs) - 1)
    captured.clear()
    both = acc()
    reads = list(captured)
    for m, o in zip(model.mems, origs):
        m.forward = o

    out = {'both': both}
    for i, m in enumerate(model.mems):
        orig = m.forward
        m.forward = zero_read(model)
        out[f'only_{i}'] = acc()
        m.forward = orig
    saved = [m.forward for m in model.mems]
    for m in model.mems:
        m.forward = zero_read(model)
    out['neither'] = acc()
    for m, s in zip(model.mems, saved):
        m.forward = s

    if len(reads) >= 2:
        a, b = reads[0].flatten().float(), reads[1].flatten().float()
        out['rms_0'] = float(a.pow(2).mean().sqrt())
        out['rms_1'] = float(b.pow(2).mean().sqrt())
        out['rms_ratio_1_over_0'] = out['rms_1'] / max(out['rms_0'], 1e-12)
        if a.numel() == b.numel():
            out['corr_0_1'] = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    return out


def run_hetero():
    print('=== hetero: (51x51 square) + (96x27 rect), 6 seeds ===', flush=True)
    print(f"{'seed':>4s} {'both':>7s} {'only_sq':>8s} {'only_rect':>10s} {'neither':>8s} "
          f"{'g_sq':>7s} {'g_rect':>7s} {'rms0':>8s} {'rms1':>8s} {'ratio':>6s} {'corr':>7s}", flush=True)
    rows = []
    for seed in range(6):
        ck = ROOT / f'results_isoparam_6seeds_hetero_seed{seed}.pt'
        if not ck.exists():
            print(f'  (missing {ck.name})', flush=True); continue
        model = B.make_hetero_model(0, dev, d=128, shapes=((51, 51), (96, 27)), C=32, window=32)
        model.load_state_dict(torch.load(ck, map_location=dev)['model'])
        pr = probe(model)
        rows.append({'seed': seed, **pr})
        print(f"{seed:4d} {pr['both']:7.2f} {pr['only_0']:8.2f} {pr['only_1']:10.2f} {pr['neither']:8.2f} "
              f"{pr['both']-pr['only_0']:+7.2f} {pr['both']-pr['only_1']:+7.2f} "
              f"{pr.get('rms_0',float('nan')):8.4f} {pr.get('rms_1',float('nan')):8.4f} "
              f"{pr.get('rms_ratio_1_over_0',float('nan')):6.2f} {pr.get('corr_0_1',float('nan')):+7.3f}", flush=True)
        del model
        if dev.type == 'cuda': torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def probe_dual(model, T=1024, n=120, batch=16, seed=15003):
    """Same measurement for DualStateModel, whose single memory returns (fast, slow)."""
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    x, y = B.mqar(batch, T, n, 256, dev, gen)
    mask = y != -100
    orig = model.mem.forward
    box = {}

    def patched(xx, write_limit=None):
        a, b = orig(xx, write_limit=write_limit)
        box['a'], box['b'] = a, b
        return a, b

    def setmode(drop):
        def g(xx, write_limit=None):
            a, b = orig(xx, write_limit=write_limit)
            box['a'], box['b'] = a, b
            if drop == 1: return a, torch.zeros_like(b)
            if drop == 0: return torch.zeros_like(a), b
            return a, b
        model.mem.forward = g

    def acc():
        return float((model(x).argmax(-1)[mask] == y[mask]).float().mean() * 100)

    setmode(None); both = acc()
    a, b = box['a'].flatten().float(), box['b'].flatten().float()
    rms_f, rms_s = float(a.pow(2).mean().sqrt()), float(b.pow(2).mean().sqrt())
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    setmode(1); only_fast = acc()
    setmode(0); only_slow = acc()

    def gz(xx, write_limit=None):
        return torch.zeros_like(xx), torch.zeros_like(xx)
    model.mem.forward = gz
    neither = acc()
    model.mem.forward = orig
    return {'both': both, 'only_fast': only_fast, 'only_slow': only_slow,
            'neither': neither, 'rms_fast': rms_f, 'rms_slow': rms_s,
            'rms_ratio_slow_over_fast': rms_s / max(rms_f, 1e-12), 'corr_fast_slow': corr}


def run_direct():
    """Same measurement on the homogeneous control, for the dominance baseline."""
    print('\n=== ds_direct: two 51x51 states, 6 seeds (dominance baseline) ===', flush=True)
    print(f"{'seed':>4s} {'both':>7s} {'only_fast':>10s} {'only_slow':>10s} {'neither':>8s} "
          f"{'g_fast':>7s} {'g_slow':>7s} {'rms_s/f':>8s} {'corr':>7s}", flush=True)
    rows = []
    for seed in range(6):
        cands = [ROOT / f'results_ds_pair_seed03_ds_direct_seed{seed}.pt',
                 ROOT / f'results_ds_direct_more_ds_direct_seed{seed}.pt']
        ck = next((c for c in cands if c.exists()), None)
        if ck is None:
            print(f'  (missing ds_direct seed{seed})', flush=True); continue
        model = B.make_dualstate_model(0, dev, d=128, C=32, window=32, half_fast=16.,
                                       half_slow=1024., rank=8, lam=1., slow_write='direct')
        model.load_state_dict(torch.load(ck, map_location=dev)['model'])
        pr = probe_dual(model)
        rows.append({'seed': seed, **pr})
        print(f"{seed:4d} {pr['both']:7.2f} {pr['only_fast']:10.2f} {pr['only_slow']:10.2f} "
              f"{pr['neither']:8.2f} {pr['both']-pr['only_fast']:+7.2f} "
              f"{pr['both']-pr['only_slow']:+7.2f} {pr['rms_ratio_slow_over_fast']:8.2f} "
              f"{pr['corr_fast_slow']:+7.3f}", flush=True)
        del model
        if dev.type == 'cuda': torch.cuda.empty_cache()
    return rows


if __name__ == '__main__':
    out = {'hetero': run_hetero(), 'ds_direct': run_direct()}
    p = ROOT / 'results' / '_hetero_cooperation.json'
    p.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('\nwrote', p)
