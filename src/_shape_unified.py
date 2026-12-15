"""Unified shape-law table across d_model, with data hygiene made explicit.

The raw protocol mean is contaminated whenever a seed exhausts its plateau retries
and then trains from an init that never escaped: that seed lands near 0.4% and
drags the mean down by 15-40pp. Reporting only that mean overstates how bad a shape
is; reporting only the survivors hides the escape difficulty, which is itself a
real property of the shape. So every cell reports three things:

    protocol   mean over ALL seeds (what the protocol actually produces)
    escaped    mean over seeds that cleared the 200-step probe on some attempt
    escape     fraction of seeds that cleared it (first try or after retry)

`eff_rank = min(dk, d_model)` is computed here rather than trusted from the run,
because the whole point of the d=256 experiment is that this cap moved.
"""
import json, glob, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ['T1024_n64', 'T1024_n120', 'T2048_n120', 'T4096_n120']


def collect():
    """(d_model, dk, dv) -> {seed: row}"""
    agg = {}
    files = [f for f in glob.glob(str(ROOT/'results_shape_*.json'))
             + glob.glob(str(ROOT/'results_rect_*.json'))
             if Path(f).name != 'results_shape_law_unified.json']
    for f in files:
        d = json.load(open(f, encoding='utf-8'))
        c = d.get('config', {})
        dm = c.get('d', 128)
        for tag, rows in d.get('results', {}).items():
            for r in rows:
                dk = r.get('dk', c.get('rect_dk'))
                dv = r.get('dv', c.get('rect_dv'))
                if dk is None or dv is None:
                    continue
                agg.setdefault((dm, dk, dv), {})[r['seed']] = r
    return agg


def fails(row):
    return sum(1 for a in (row.get('attempts') or [])
               if a.get('outcome') == 'plateau_full_restart')


ESCAPE_ACC = 30.0   # the plateau floor is ~0.4%; any escaped run is >60%


def cleared(row):
    """True if the seed cleared the probe on ANY attempt.

    The protocol runs 1 + probe_max_retries attempts but only records an attempt
    when another one will follow, so a pass on the FINAL attempt is never written
    to `attempts`. Reading only the recorded outcomes therefore understates the
    escape rate: a seed whose recorded attempts all failed may still have escaped
    on the last one.

    The two fates are separated by a 60x gap in accuracy (0.4% vs >60%), so the
    final attempt's outcome is recovered from the metric itself.
    """
    att = row.get('attempts') or []
    if any(a.get('outcome') == 'passed' for a in att):
        return True
    return row['metrics']['T1024_n120'] >= ESCAPE_ACC


def first_try(row):
    return cleared(row) and fails(row) == 0


def cell(rows):
    rows = list(rows)
    esc = [r for r in rows if cleared(r)]
    ft = [r for r in rows if first_try(r)]
    out = {'n': len(rows), 'n_escaped': len(esc), 'n_first_try': len(ft),
           'escape_rate': len(esc)/len(rows) if rows else 0.,
           'first_try_rate': len(ft)/len(rows) if rows else 0.}
    for k in KEYS:
        out[f'protocol_{k}'] = st.mean(r['metrics'][k] for r in rows) if rows else float('nan')
        out[f'escaped_{k}'] = st.mean(r['metrics'][k] for r in esc) if esc else float('nan')
    return out


agg = collect()
table = {}
for (dm, dk, dv), seeds in agg.items():
    table[f'd{dm}_{dk}x{dv}'] = {'d_model': dm, 'dk': dk, 'dv': dv,
                                 'ratio': dk/dv, 'eff_rank': min(dk, dm),
                                 'floats': dk*dv, **cell(seeds.values())}

print('=== n120@1024 : protocol mean | escaped-only mean | escape rate ===')
for dm in sorted({v['d_model'] for v in table.values()}):
    rows = {k: v for k, v in table.items() if v['d_model'] == dm}
    if not rows:
        continue
    print(f'\n--- d_model = {dm} ---')
    print(f"{'shape':9s} {'dk/dv':>6s} {'effrk':>6s} {'n':>3s} "
          f"{'protocol':>9s} {'escaped':>8s} {'escape':>7s} {'vs51x51':>8s}")
    base = rows.get(f'd{dm}_51x51', {}).get('escaped_T1024_n120', float('nan'))
    for k, v in sorted(rows.items(), key=lambda kv: -kv[1]['escaped_T1024_n120']
                       if kv[1]['escaped_T1024_n120'] == kv[1]['escaped_T1024_n120'] else 1e9):
        d = v['escaped_T1024_n120'] - base
        print(f"{f'{v[chr(100)+chr(107)]}x{v[chr(100)+chr(118)]}':9s} {v['ratio']:6.2f} {v['eff_rank']:6d} "
              f"{v['n']:3d} {v['protocol_T1024_n120']:9.2f} {v['escaped_T1024_n120']:8.2f} "
              f"{v['escape_rate']:6.0%} {d:+8.2f}")

print('\n=== n120@4096 : protocol | escaped | escape ===')
for dm in sorted({v['d_model'] for v in table.values()}):
    rows = {k: v for k, v in table.items() if v['d_model'] == dm}
    if not rows:
        continue
    print(f'--- d_model = {dm} ---')
    for k, v in sorted(rows.items(), key=lambda kv: kv[1]['dk']):
        print(f"  {v['dk']:3d}x{v['dv']:<3d} r={v['ratio']:5.2f} n={v['n']:2d} "
              f"protocol={v['protocol_T4096_n120']:6.2f} escaped={v['escaped_T4096_n120']:6.2f} "
              f"escape={v['escape_rate']:4.0%}")

(ROOT/'_shape_law_unified.json').write_text(json.dumps(table, indent=2), encoding='utf-8')
print('\nwrote _shape_law_unified.json')
