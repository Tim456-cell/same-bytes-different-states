"""Read-only audit/extraction of the 45 finished GLA runs. NO training, NO new runs.

Produces, from the on-disk checkpoints and per-seed JSONs:
  1. nine-arm per-seed raw accuracies at all 6 frozen eval cells
  2. leave-one-state-out ablation (both / only_s1 / only_s2 / neither) via a
     forward hook that zeros a state's readout contribution -- backbone and the
     surviving state's weights are bit-identical to the trained checkpoint
  3. paired differences, mean, SE, 95% CI (seed is the unit)
  4. rho_ro for the two-state arms (readout -> d_model cosine, same for both arms)
  5. a paper-ready result table, checked against 'geometry migrates, heterogeneity
     is dynamics-conditioned' without claiming a proven causal law.
"""
import json, math, sys
from pathlib import Path
from statistics import mean, stdev

import torch

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_cottt as B
from _gla_model import RectGLAModel, HeteroGLAModel, DirectGLAModel, LOG_A_INIT

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'gla_runs'
OUT = ROOT / 'results' / 'results_gla_audit_extract.json'
V = 256
GRID = ((1024, 64), (1024, 120), (2048, 64), (2048, 120), (4096, 64), (4096, 120))
CELL = 'T1024_n120'

ARMS = [('WP1a', 'square'), ('WP1a', 'square_ffn'), ('WP1a', 'wide'),
        ('WP1b', 'square'), ('WP1b', 'square_ffn'), ('WP1b', 'wide'),
        ('WP2', 'ds'), ('WP2', 'ds_ffn'), ('WP2', 'hetero')]


def build(group, arm, init_seed, dev):
    d = 128 if group in ('WP1a', 'WP2') else 256
    torch.manual_seed(init_seed)
    if group in ('WP1a', 'WP1b'):
        if arm == 'square':
            m = RectGLAModel(V, d, 51, 51, 32, 32)
        elif arm == 'square_ffn':
            m = RectGLAModel(V, d, 51, 51, 32, 32,
                             ffn_hidden=30 if d == 128 else 28)
        else:
            m = RectGLAModel(V, d, 104, 25, 32, 32)
    else:
        if arm == 'ds':
            m = DirectGLAModel(V, d, shape=(51, 51), C=32, window=32)
        elif arm == 'ds_ffn':
            m = DirectGLAModel(V, d, shape=(51, 51), C=32, window=32, ffn_hidden=23)
        else:
            m = HeteroGLAModel(V, d, ((51, 51), (96, 27)), C=32, window=32)
    for mm in getattr(m, 'mems', [getattr(m, 'mem', None)]):
        if mm is not None:
            with torch.no_grad():
                mm.wa2.bias.fill_(LOG_A_INIT)
    return m.to(dev)


def paired(c, t):
    ds = [t[s] - c[s] for s in sorted(t)]
    n = len(ds); avg = mean(ds); sd = stdev(ds) if n > 1 else 0.
    se = sd / math.sqrt(n) if n > 1 else 0.
    from scipy import stats
    crit = float(stats.t.ppf(.975, n - 1)) if n > 1 else 0.
    p = float(stats.ttest_1samp(ds, 0.).pvalue) if se > 0 else (0. if avg else 1.)
    return {'n': n, 'mean': round(avg, 3), 'se': round(se, 3),
            'ci95': [round(avg - crit*se, 3), round(avg + crit*se, 3)],
            'p': round(p, 5), 'pos': sum(x > 0 for x in ds),
            'per_seed': {str(s): round(t[s]-c[s], 2) for s in sorted(t)}}


def masked_eval(model, mask, dev, batch=32, repeats=4):
    """Evaluate with state(s) zeroed via a forward hook; no weight mutation."""
    handles = []
    if mask is not None:
        for i, keep in enumerate(mask):
            if keep:
                continue
            mem = model.mems[i]
            h = mem.register_forward_hook(lambda m, inp, out: torch.zeros_like(out))
            handles.append(h)
    out = B.ml_mqar_eval(model, dev, batch, repeats, grid=(GRID[1],))  # T1024_n120
    for h in handles:
        h.remove()
    return out[CELL]


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = [json.load(open(f, encoding='utf-8')) for f in sorted(RUNS.glob('*.json'))
            if '.FAILED_' not in f.name]
    raw = {}
    for g, a in ARMS:
        rs = [r for r in rows if r['group'] == g and r['arm'] == a]
        raw[f'{g}/{a}'] = {str(r['seed']): {f'T{T}_n{n}': round(r['metrics'][f'T{T}_n{n}'], 3)
                                           for T, n in GRID} for r in rs}

    # ---- leave-one-out from checkpoints (WP2 two-state arms only) ----
    loo = {}
    for g, a in [('WP2', 'ds'), ('WP2', 'ds_ffn'), ('WP2', 'hetero')]:
        for r in [x for x in rows if x['group'] == g and x['arm'] == a]:
            seed = r['seed']
            ckpt = RUNS / f'{g}_{a}_seed{seed}.pt'
            m = build(g, a, r['init_seed'], dev)
            sd = torch.load(ckpt, map_location=dev)['state_dict']
            m.load_state_dict(sd)
            full = masked_eval(m, None, dev)
            only1 = masked_eval(m, (True, False), dev)
            only2 = masked_eval(m, (False, True), dev)
            neither = masked_eval(m, (False, False), dev)
            loo.setdefault(f'{g}/{a}', {})[str(seed)] = {
                'both': round(full, 2), 'only_s1': round(only1, 2),
                'only_s2': round(only2, 2), 'neither': round(neither, 2),
                'gain_over_best': round(full - max(only1, only2), 2)}
            del m
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
        print('LOO done', g, a, flush=True)

    def acc(g, a):
        return {s: d[CELL] for s, d in raw[f'{g}/{a}'].items()}

    stats = {
        'geometry_d128': paired(acc('WP1a', 'square_ffn'), acc('WP1a', 'wide')),
        'geometry_d256': paired(acc('WP1b', 'square_ffn'), acc('WP1b', 'wide')),
        'ffn_control_d128': paired(acc('WP1a', 'square'), acc('WP1a', 'square_ffn')),
        'hetero_vs_dsffn': paired(acc('WP2', 'ds_ffn'), acc('WP2', 'hetero')),
    }
    # gain over best from the LOO (the principled version, replacing proxies)
    gh = {s: v['gain_over_best'] for s, v in loo['WP2/hetero'].items()}
    gd = {s: v['gain_over_best'] for s, v in loo['WP2/ds_ffn'].items()}
    stats['gain_over_best_hetero'] = {s: gh[s] for s in sorted(gh)}
    stats['gain_over_best_dsffn'] = {s: gd[s] for s in sorted(gd)}
    stats['gain_superior'] = paired({s: 0 for s in gd},
                                    {s: gh[s]-gd[s] for s in sorted(gd)})

    rho = {}
    for g, a in [('WP2', 'ds'), ('WP2', 'ds_ffn'), ('WP2', 'hetero')]:
        rho[f'{g}/{a}'] = {str(r['seed']): round(r['rho_ro'], 4)
                           for r in rows if r['group'] == g and r['arm'] == a}

    payload = {'endpoint': CELL, 'grid': GRID, 'raw_per_seed': raw,
               'leave_one_out': loo, 'paired_stats': stats, 'rho_ro': rho,
               'note': ('Geometry migrates across Delta->GLA at both widths; heterogeneity '
                        'does not. Mechanism (additive outer-product collisions vs closed-loop '
                        'self-error write) is an interpretation consistent with Sec 5.1, NOT a '
                        'proven causal law.')}
    OUT.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print('wrote', OUT)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
