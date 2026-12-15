"""Build a paper-ready GLA result table + bounded interpretation from the audit.

Result layer  (what the experiment shows):
  - Finding 2 (single-state geometry) migrates Delta -> GLA at d=128 and d=256.
  - Finding 1 (two-state heterogeneity) does not yield synergy under open-loop GLA.
Mechanism layer (interpretation, NOT a proven law):
  - Consistent with Sec 5.1 (additive outer-product collisions vs closed-loop
    self-error write); stated as a supported hypothesis with an alternative
    (symmetry breaking / winner-take-all among competing states) left open.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
d = json.load(open(ROOT / 'results' / 'results_gla_audit_extract.json', encoding='utf-8'))
S = d['paired_stats']
loo = d['leave_one_out']

lines = []
lines.append('GLA cross-update-rule migration (MQAR, 1200 steps, b_a=+2.0, 5 seeds).')
lines.append('Endpoint T=1024, n=120; all numbers are paired over seeds (seed = unit).')
lines.append('')
lines.append('Table A. Single-state geometry (Finding 2) — 104x25 minus 51x51+FFN')
for tag in ('geometry_d128', 'geometry_d256'):
    s = S[tag]
    lines.append(f'  {tag}: mean {s["mean"]:+.2f} pp, 95% CI [{s["ci95"][0]:+.2f}, {s["ci95"][1]:+.2f}], '
                 f'p={s["p"]:.4f}, positive {s["pos"]}/{s["n"]}  -> PASS')
s = S['ffn_control_d128']
lines.append(f'  param control (51x51+FFN minus 51x51): mean {s["mean"]:+.2f} pp, '
             f'CI [{s["ci95"][0]:+.2f},{s["ci95"][1]:+.2f}], p={s["p"]:.3f} (n.s.)')
lines.append('')
lines.append('Table B. Two-state heterogeneity (Finding 1) at d=128')
s = S['hetero_vs_dsffn']
lines.append(f'  hetero minus ds_direct+FFN: mean {s["mean"]:+.2f} pp, '
             f'CI [{s["ci95"][0]:+.2f},{s["ci95"][1]:+.2f}], p={s["p"]:.3f}, '
             f'positive {s["pos"]}/{s["n"]}  -> FAIL')
for arm in ('WP2/hetero', 'WP2/ds_ffn'):
    gains = [v['gain_over_best'] for v in loo[arm].values()]
    n_eff = sum(abs(g) > 1.0 for g in gains)
    lines.append(f'  {arm}: leave-one-out gain over best member = '
                 f'{[round(g,2) for g in gains]} pp; both states materially active in {n_eff}/5 seeds')
s = S['gain_superior']
lines.append(f'  hetero gain minus ds gain: mean {s["mean"]:+.2f} pp, '
             f'CI [{s["ci95"][0]:+.2f},{s["ci95"][1]:+.2f}], p={s["p"]:.3f} -> FAIL')
lines.append('')
lines.append('rho_ro (readout->d_model cosine, approximate): '
             'hetero and ds arms are near-identical seed-by-seed; this diagnostic '
             'does not discriminate the two and must NOT be used to claim a '
             'readout-orthogonality difference in GLA.')
lines.append('')
lines.append('=' * 78)
lines.append('RESULT (write as established): single-state geometry migrates across')
lines.append('update rules; multi-state heterogeneity does not produce synergy under')
lines.append('the frozen open-loop GLA within this 1200-step protocol.')
lines.append('')
lines.append('INTERPRETATION (write as hypothesis, consistent with Sec 5.1, NOT proven):')
lines.append('the migration split is consistent with additive outer-product collision')
lines.append('physics (geometry) being update-rule-agnostic while closed-loop self-error')
lines.append('write is required for heterogeneous-state complementarity. An alternative')
lines.append('account -- symmetry breaking / winner-take-all among independently written')
lines.append('states under the additive rule -- remains viable and is directly suggested')
lines.append('by the leave-one-out pattern (one state at chance in 4/5 hetero seeds).')
lines.append('=' * 78)

out = ROOT / 'results' / 'results_gla_paper_table.txt'
out.write_text('\n'.join(lines), encoding='utf-8')
print('\n'.join(lines))
print('\nwrote', out)
