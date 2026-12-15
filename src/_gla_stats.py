"""GLA pre-registered statistical decision (PLAN_GLA_prereg.md section 7.3).

Runs only after all 45 runs are in results_gla_45runs.json. Seed is the unit.
Primary endpoint T1024_n120; effective workspace T1024_n64 if n120 square < 20%.
Hard thresholds (frozen, no post-hoc change):
  Geometry: 104x25 - 51x51+FFN positive on BOTH d=128 and d=256,
            mean>0, 95% CI excludes 0 (paired t), >=4/5 seeds positive.
  Hetero:   hetero - ds_direct_ffn mean>0, CI excludes 0, >=4/5 positive;
            gain over best member significantly above ds_direct; rho_ro lower.
Four outcomes: both / geometry-only / hetero-only / neither.
"""
import json, math, sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'results' / 'results_gla_45runs.json'
OUT = ROOT / 'results' / 'results_gla_decision.json'
PRIMARY = 'T1024_n120'
ALT = 'T1024_n64'


def paired(diffs):
    from scipy import stats
    n = len(diffs)
    if n < 2:
        return None
    avg = mean(diffs)
    var = sum((x - avg) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n) if var > 0 else 0.
    crit = float(stats.t.ppf(.975, n - 1))
    t = float(stats.ttest_1samp(diffs, 0.).statistic) if se > 0 else 0.
    p = float(stats.ttest_1samp(diffs, 0.).pvalue) if se > 0 else 1.
    return {'n': n, 'mean': avg, 'sd': math.sqrt(var), 'ci95': [avg - crit*se, avg + crit*se],
            't': t, 'p': p, 'pos': sum(x > 0 for x in diffs), 'neg': sum(x < 0 for x in diffs)}


def endpoint(rows, key):
    return {r['seed']: r['metrics'][key] for r in rows}


def main():
    payload = json.load(open(SRC, encoding='utf-8'))
    rows = payload['results']
    groups = {}
    for r in rows:
        groups.setdefault((r['group'], r['arm']), []).append(r)

    def need(g, arm):
        out = groups.get((g, arm), [])
        if len(out) != 5:
            raise RuntimeError(f'expected 5 runs for {g}/{arm}, got {len(out)}')
        return out

    sq128, sq128ffn, wide128 = need('WP1a', 'square'), need('WP1a', 'square_ffn'), need('WP1a', 'wide')
    sq256, sq256ffn, wide256 = need('WP1b', 'square'), need('WP1b', 'square_ffn'), need('WP1b', 'wide')
    ds, dsffn, hetero = need('WP2', 'ds'), need('WP2', 'ds_ffn'), need('WP2', 'hetero')

    # effective workspace: if square at n120 < 20%, use n64
    e = PRIMARY
    if mean(endpoint(sq128, PRIMARY).values()) < 20.0:
        e = ALT
    report = {'endpoint': e, 'geometry': {}, 'heterogeneity': {}, 'rho_ro': {}, 'outcome': None}

    for label, ctrl, arm in [('d128', sq128ffn, wide128), ('d256', sq256ffn, wide256)]:
        c, t = endpoint(ctrl, e), endpoint(arm, e)
        diffs = [t[s] - c[s] for s in sorted(t)]
        st = paired(diffs)
        st['pass'] = bool(st['mean'] > 0 and st['ci95'][0] > 0 and st['pos'] >= 4)
        report['geometry'][label] = st
    geo_pass = all(v['pass'] for v in report['geometry'].values())

    c, h = endpoint(dsffn, e), endpoint(hetero, e)
    diffs = [h[s] - c[s] for s in sorted(h)]
    st = paired(diffs)
    st['pass'] = bool(st['mean'] > 0 and st['ci95'][0] > 0 and st['pos'] >= 4)
    report['heterogeneity']['hetero_minus_dsffn'] = st

    # gain over best member. Hetero's two members are 51x51 (square) and 96x27
    # (proxied by the 104x25 wide arm); ds has two identical 51x51 members, so
    # its best member is square itself. Both are compared at the same endpoint.
    sq, wi, dsv = endpoint(sq128, e), endpoint(wide128, e), endpoint(ds, e)
    g_h = [h[s] - max(sq[s], wi[s]) for s in sorted(h)]
    g_d = [dsv[s] - sq[s] for s in sorted(dsv)]
    gh, gd = paired(g_h), paired(g_d)
    report['heterogeneity']['gain_over_best_hetero'] = gh
    report['heterogeneity']['gain_over_best_ds'] = gd
    report['heterogeneity']['gain_superior'] = bool(
        gh and gd and gh['mean'] > gd['mean'] and gh['ci95'][0] > 0)

    rhos = {r['seed']: r.get('rho_ro') for r in hetero}
    rhos_d = {r['seed']: r.get('rho_ro') for r in ds}
    if all(v is not None for v in rhos.values()) and all(v is not None for v in rhos_d.values()):
        report['rho_ro'] = {'hetero': mean(rhos.values()), 'ds': mean(rhos_d.values()),
                            'lower': mean(rhos.values()) < mean(rhos_d.values())}
    het_pass = bool(report['heterogeneity']['hetero_minus_dsffn']['pass']
                    and report['heterogeneity']['gain_superior']
                    and report['rho_ro'].get('lower', False))

    geo, het = geo_pass, het_pass
    report['outcome'] = ('both' if geo and het else 'geometry_only' if geo
                         else 'hetero_only' if het else 'neither')
    report['escaped_all'] = all(r['first_escape_step'] is not None for r in rows)
    report['n_runs'] = len(rows)
    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
