"""Compare leave-one-state-out between Delta (closed-loop) and GLA (open-loop).
Pure read of two on-disk JSONs, no training, no new runs.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
delta = json.load(open(ROOT / 'results' / '_hetero_cooperation.json', encoding='utf-8'))
gla = json.load(open(ROOT / 'results' / 'results_gla_audit_extract.json', encoding='utf-8'))['leave_one_out']


def gain(both, s1, s2):
    return both - max(s1, s2)


def active(s1, s2, floor=5.0):
    return sum(v > floor for v in (s1, s2))


print('ARCHITECTURE TERMINOLOGY: Delta = closed-loop self-error write; GLA = open-loop additive accumulation.')
print()
print('=== hetero (two DIFFERENT states) ===')
print('Delta closed-loop, _hetero_cooperation.json:')
dg = []
for r in delta['hetero']:
    g = gain(r['both'], r['only_0'], r['only_1']); dg.append(g)
    print(f"  seed{r['seed']}: both={r['both']:.1f} s0={r['only_0']:.1f} s1={r['only_1']:.1f} "
          f"gain={g:+.2f} active={active(r['only_0'],r['only_1'])}/2 corr={r['corr_0_1']:.3f}")
print(f"  mean gain={sum(dg)/len(dg):+.2f}; both-active={sum(active(r['only_0'],r['only_1'])==2 for r in delta['hetero'])}/6")
print()
print('GLA open-loop, checkpoint leave-one-out:')
gg = []
for s, v in gla['WP2/hetero'].items():
    g = v['gain_over_best']; gg.append(g)
    print(f"  seed{s}: both={v['both']:.1f} s1={v['only_s1']:.1f} s2={v['only_s2']:.1f} "
          f"gain={g:+.2f} active={active(v['only_s1'],v['only_s2'])}/2")
print(f"  mean gain={sum(gg)/len(gg):+.2f}; both-active={sum(active(v['only_s1'],v['only_s2'])==2 for v in gla['WP2/hetero'].values())}/5")
print()
print('=== ds_direct (two IDENTICAL squares) ===')
print('Delta closed-loop (only_fast/only_slow):')
dg2 = []
for r in delta['ds_direct']:
    g = gain(r['both'], r['only_fast'], r['only_slow']); dg2.append(g)
    print(f"  seed{r['seed']}: both={r['both']:.1f} fast={r['only_fast']:.1f} slow={r['only_slow']:.1f} "
          f"gain={g:+.2f} active={active(r['only_fast'],r['only_slow'])}/2 corr={r['corr_fast_slow']:.3f}")
print(f"  mean gain={sum(dg2)/len(dg2):+.2f}; both-active={sum(active(r['only_fast'],r['only_slow'])==2 for r in delta['ds_direct'])}/6")
print()
print('GLA open-loop ds (two identical squares):')
gs = []
for s, v in gla['WP2/ds'].items():
    g = v['gain_over_best']; gs.append(g)
    print(f"  seed{s}: both={v['both']:.1f} s1={v['only_s1']:.1f} s2={v['only_s2']:.1f} "
          f"gain={g:+.2f} active={active(v['only_s1'],v['only_s2'])}/2")
print(f"  mean gain={sum(gs)/len(gs):+.2f}; both-active={sum(active(v['only_s1'],v['only_s2'])==2 for v in gla['WP2/ds'].values())}/5")
