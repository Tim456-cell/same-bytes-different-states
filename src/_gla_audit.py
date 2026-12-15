"""GLA Pre-Flight gates 1-3: numerical equivalence, parameter/state audit,
paired-initialisation equality.  No training is performed here."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

import benchmark_cottt as B
from _gla_model import RectGLAMemory, RectGLAModel, HeteroGLAModel, DirectGLAModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'results_gla_param_audit.json'
PASS = []


def check(name, cond, detail=''):
    PASS.append((name, bool(cond), detail))
    print(('PASS ' if cond else 'FAIL ') + name + ('  ' + detail if detail else ''), flush=True)
    return bool(cond)


# ---------------------------------------------------------------- gate 1
def numerical_equivalence():
    torch.manual_seed(1234)
    d, dk, dv, C = 16, 7, 5, 32
    mem = RectGLAMemory(d, dk, dv, C)
    x = torch.randn(2, 128, d)
    prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
    q = F.normalize(mem.w_q(x), dim=-1)
    k = F.normalize(mem.w_k(prev), dim=-1)
    v = mem.w_v(x)
    loga = mem.log_alpha(x)

    W0 = torch.zeros(2, dk, dv)
    reads_fast, W_fast = mem._chunk(q, k, v, loga, W0)

    reads_step, W = [], W0.clone()
    for t in range(x.size(1)):
        reads_step.append(torch.einsum('bd,bdv->bv', q[:, t], W))
        W = torch.exp(loga[:, t])[:, :, None] * W + torch.einsum('bd,bv->bdv', k[:, t], v[:, t])
    reads_step = torch.stack(reads_step, 1)
    W_step = W

    df = float((reads_fast - reads_step).abs().max())
    dW = float((W_fast - W_step).abs().max())
    check('gate1 forward max_abs_diff < 1e-5', df < 1e-5, f'{df:.3e}')
    check('gate1 state max_abs_diff < 1e-5', dW < 1e-5, f'{dW:.3e}')

    # gradient through the chunk path
    x2 = x.clone().requires_grad_(True)
    mem.zero_grad()
    out = mem(x2)
    loss = out.float().pow(2).mean()
    loss.backward()
    g_fast = x2.grad.clone()

    x3 = x.clone().requires_grad_(True)
    mem.zero_grad()
    # identical module, but force the scalar loop by monkey-patching C=1 (no intra-chunk matrix)
    oldC = mem.C
    mem.C = 1
    out2 = mem(x3)
    out2.pow(2).mean().backward()
    mem.C = oldC
    g_step = x3.grad.clone()
    dg = float((g_fast - g_step).abs().max())
    check('gate1 grad max_abs_diff < 1e-4', dg < 1e-4, f'{dg:.3e}')


# ---------------------------------------------------------------- helpers
def nparams(m):
    return sum(p.numel() for p in m.parameters())


def param_groups(m):
    groups = {}
    for name, p in m.named_parameters():
        if 'ffn' in name:
            g = 'ffn_ctrl'
        elif name.endswith('emb.weight'):
            g = 'emb'
        elif 'swa' in name:
            g = 'swa'
        elif any(s in name for s in ('w_q', 'w_k', 'w_v', '.out.')):
            g = 'mem_qkv_out'
        elif 'wa1' in name or 'wa2' in name:
            g = 'mem_gate'
        elif 'read_norm' in name:
            g = 'mem_readnorm'
        elif name.endswith('head.weight') or 'norm' in name or 'gate.' in name or 'memory_log_scale' in name:
            g = 'head_and_norms'
        else:
            g = 'other'
        groups[g] = groups.get(g, 0) + p.numel()
    return groups


def solve_ffn(d, target_params, base_model_cls, base_kwargs):
    """Smallest h in [1,200] with 0 <= P_ctrl-P_target < 2d."""
    for h in range(1, 201):
        kw = dict(base_kwargs)
        kw['ffn_hidden'] = h
        m = base_model_cls(256, d, **kw)
        diff = nparams(m) - target_params
        if 0 <= diff < 2 * d:
            return h, nparams(m), diff
    raise AssertionError('no exact conservative FFN match found')


# ---------------------------------------------------------------- gate 2/3
def audit():
    dev = torch.device('cuda' if torch.cuda.is_available() else torch.device('cpu'))
    rows = []
    for d in (128, 256):
        target = RectGLAModel(256, d, 104, 25)
        h, pc, diff = solve_ffn(d, nparams(target), RectGLAModel,
                                dict(dk=51, dv=51))
        ctrl = RectGLAModel(256, d, 51, 51, ffn_hidden=h)
        b_t = nparams(target); b_c = nparams(ctrl)
        sb_t = B.ml_state_bytes(target.to(dev), dev)
        sb_c = B.ml_state_bytes(ctrl.to(dev), dev)
        ok = check(f'gate2 WP1 d={d} conservative param match', 0 <= diff < 2*d,
                   f'target={b_t} ctrl={b_c} h={h} diff=+{diff}')
        check(f'gate2 WP1 d={d} state bytes 10404/10400',
              sb_t == 10400 and sb_c == 10404, f'{sb_t}/{sb_c}')
        rows.append(dict(group=f'WP1_d{d}', d=d, arm='104x25', params=b_t,
                         state_bytes=sb_t, groups=param_groups(target)))
        rows.append(dict(group=f'WP1_d{d}', d=d, arm='51x51+FFN', params=b_c,
                         state_bytes=sb_c, ffn_hidden=h, surplus=diff,
                         groups=param_groups(ctrl)))

    d = 128
    hetero = HeteroGLAModel(256, d, ((51, 51), (96, 27)))
    h, pc, diff = solve_ffn(d, nparams(hetero), DirectGLAModel, dict(shape=(51, 51)))
    direct = DirectGLAModel(256, d, shape=(51, 51), ffn_hidden=h)
    b_h = nparams(hetero); b_d = nparams(direct)
    sb_h = B.ml_state_bytes(hetero.to(dev), dev)
    sb_d = B.ml_state_bytes(direct.to(dev), dev)
    check('gate2 WP2 conservative param match', 0 <= diff < 2*d,
          f'hetero={b_h} ds_direct_ffn={b_d} h={h} diff=+{diff}')
    check('gate2 WP2 state bytes 20772/20808', sb_h == 20772 and sb_d == 20808,
          f'{sb_h}/{sb_d}')
    # All non-memory, non-FFN modules must be identical; the only intended
    # difference is the memory projection+gate count (DeltaP_proj + DeltaP_gate).
    gh, gd = param_groups(hetero), param_groups(direct)
    # read_norm is part of the memory readout, so exclude it from neutral and
    # include it in the memory-delta accounting (standard GLA RMSNorm(d_v)).
    mem_keys = ('mem_qkv_out', 'mem_gate', 'mem_readnorm')
    neutral = [k for k in gh if k not in ('ffn_ctrl',) + mem_keys]
    same = all(gh.get(k, 0) == gd.get(k, 0) for k in neutral)
    mem_delta = sum(gh.get(k, 0) for k in mem_keys) - sum(gd.get(k, 0) for k in mem_keys)
    check('gate2 WP2 non-memory/non-FFN counts identical', same, f'{neutral}')
    check('gate2 WP2 memory delta = 6117 (6141 - readnorm 24)',
          mem_delta == 6117, f'{mem_delta}')
    rows.append(dict(group='WP2_d128', d=d, arm='hetero', params=b_h,
                     state_bytes=sb_h, groups=gh))
    rows.append(dict(group='WP2_d128', d=d, arm='ds_direct_ffn', params=b_d,
                     state_bytes=sb_d, ffn_hidden=h, surplus=diff, groups=gd))

    # gate 3: paired init equality on CPU
    torch.manual_seed(0); a = RectGLAModel(256, 128, 51, 51)
    torch.manual_seed(0); b = RectGLAModel(256, 128, 51, 51, ffn_hidden=h)
    sa, sb = a.state_dict(), b.state_dict()
    shared = [k for k in sa if k in sb]
    eq = all(torch.equal(sa[k], sb[k]) for k in shared)
    check('gate3 paired init bitwise equal', eq, f'{len(shared)} shared tensors')

    payload = {'ok': all(x[1] for x in PASS), 'checks': PASS, 'rows': rows,
               'r_g': 16, 'tau': 16.0, 'log_alpha_init': 2.0}
    OUT.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print('\nwrote', OUT)
    return payload['ok']


if __name__ == '__main__':
    ok1 = True
    try:
        numerical_equivalence()
    except Exception as e:
        print('FAIL gate1 exception:', repr(e)); ok1 = False
    ok2 = audit()
    raise SystemExit(0 if (ok1 and ok2) else 1)
