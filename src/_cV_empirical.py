"""Empirical c_V for the packing account of §2.3, read from the trained `_len_*` weights.

No training: only the value projection `w_v` and token embeddings `emb` of the
saved checkpoints. For the 240-token key/value pool [256, 496), the value template
written for token t is v_t = w_v @ emb[t] in R^{d_v}; the unit template is
u_t = v_t / ||v_t||. Then

    rho_max = max_{a != b} u_a . u_b ,   c_V = rho_max * sqrt(d_v)

against the two reference values used in §2.3:
  * random expectation  sqrt(2 ln V)   (V = 240 -> 3.311)
  * Welch packing floor sqrt((V - d_v)/(V - 1))  (~1)
"""
import json, math, glob, statistics as st
from pathlib import Path
import torch

HERE = Path(__file__).parent
KV_LO, KV_HI = 256, 496
V = KV_HI - KV_LO


def templates(w_v, emb, dv):
    E = emb[KV_LO:KV_HI]                     # (240, d)
    Vmat = w_v @ E.T                          # (dv, 240)
    U = Vmat / Vmat.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return U


def one(w_v, emb, dv):
    U = templates(w_v, emb, dv)
    G = (U.T @ U).clone()
    G.fill_diagonal_(-2.0)
    rho = float(G.max())
    cV = rho * math.sqrt(dv)
    return rho, cV


def main():
    rows = []
    files = sorted(glob.glob(str(HERE / '_len_*_seed*.pt')))
    for f in files:
        d = torch.load(f, map_location='cpu', weights_only=False)
        sd = d['model']; arm = d['arm']; seed = d['seed']
        emb = sd['emb.weight']
        if arm in ('51x51', '104x25'):
            dv = sd['mem.w_v.weight'].shape[0]
            rho, cV = one(sd['mem.w_v.weight'], emb, dv)
            rows.append(dict(file=Path(f).name, arm=arm, member='single', dv=dv,
                             rho=rho, cV=cV, seed=seed))
        elif arm == 'hetero':
            for i in range(2):
                dv = sd[f'mems.{i}.w_v.weight'].shape[0]
                rho, cV = one(sd[f'mems.{i}.w_v.weight'], emb, dv)
                rows.append(dict(file=Path(f).name, arm=arm, member=f'mems.{i}', dv=dv,
                                 rho=rho, cV=cV, seed=seed))
        elif arm == 'ds_direct_ffn':
            # consolidation memory: report the value projection that is actually
            # read out (w_v -> 64) for completeness, flagged as not single-state
            dv = sd['mem.w_v.weight'].shape[0]
            rho, cV = one(sd['mem.w_v.weight'], emb, dv)
            rows.append(dict(file=Path(f).name, arm=arm, member='mem', dv=dv,
                             rho=rho, cV=cV, seed=seed))

    print(f'{"arm":14s} {"member":7s} {"dv":>3s} {"rho_max":>8s} {"c_V":>6s} '
          f'{"Welch":>6s} {"rand":>6s} {"dv*(k=0)":>8s}')
    out = []
    for r in rows:
        dv = r['dv']
        welch = math.sqrt(max(0.0, (V - dv) / (V - 1)))
        rand = math.sqrt(2 * math.log(V))
        dv_star = 9 * r['cV'] ** 2 / 4
        print(f'{r["arm"]:14s} {r["member"]:7s} {dv:3d} {r["rho"]:8.4f} {r["cV"]:6.3f} '
              f'{welch:6.3f} {rand:6.3f} {dv_star:8.2f}')
        out.append(r)

    print('\n=== summary by (arm, member, dv) ===')
    groups = {}
    for r in rows:
        groups.setdefault((r['arm'], r['member'], r['dv']), []).append(r)
    for k, g in sorted(groups.items()):
        cvs = [x['cV'] for x in g]; rhos = [x['rho'] for x in g]
        print(f'{k[0]:14s} {k[1]:7s} dv={k[2]:3d}  n={len(g)}  '
              f'rho={st.mean(rhos):.4f}±{st.stdev(rhos) if len(g)>1 else 0:.4f}  '
              f'c_V={st.mean(cvs):.3f}±{st.stdev(cvs) if len(g)>1 else 0:.3f}  '
              f'dv*(k=0)={9*st.mean(cvs)**2/4:.2f}')
    (HERE / '_cV_empirical.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
