"""GLA cross-update-rule migration: isolated operator and model wrappers.

Only the fast-state update changes relative to benchmark_cottt.RectDeltaMemory:
    W_t = Diag(alpha_t) W_{t-1} + k_t v_t^T ,  y_t = RMSNorm(q_t W_{t-1}) W_out
with a low-rank per-key forget gate alpha_t in (0,1)^{dk}.  The only operator
correction over the raw open-loop GLA is the standard GLA readout RMSNorm(d_v)
applied on the d_v readout before W_out.  No self-error term, no extra output
gate, no short conv, no GroupNorm.  Backbone / residual topology / chunk size
are inherited unchanged from benchmark_cottt.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import benchmark_cottt as B

R_G = 16
TAU = 16.0
LOG_A_INIT = 2.0


class RectGLAMemory(nn.Module):
    """Chunk-parallel GLA fast state W in R^{dk x dv} (fp32)."""

    def __init__(self, d, dk, dv, C=32, r_g=R_G, tau=TAU, log_a_init=LOG_A_INIT):
        super().__init__()
        self.d, self.dk, self.dv, self.C = d, dk, dv, C
        self.r_g, self.tau = r_g, tau
        # ---- projections: same orientation/normalisation as RectDeltaMemory ----
        self.w_q = nn.Linear(d, dk, bias=False)
        self.w_k = nn.Linear(d, dk, bias=False)
        self.w_v = nn.Linear(d, dv, bias=False)
        # Standard GLA readout RMSNorm(d_v), placed on the d_v readout before W_out.
        self.read_norm = nn.RMSNorm(dv, eps=1e-6)
        self.out = nn.Linear(dv, d, bias=False)
        # ---- low-rank per-key forget gate ----
        self.wa1 = nn.Linear(d, r_g, bias=False)
        self.wa2 = nn.Linear(r_g, dk, bias=True)
        nn.init.constant_(self.wa2.bias, log_a_init)
        self.capture_state, self.last_state = False, {}

    def log_alpha(self, x):
        # alpha = exp(logsigmoid(z)/tau),  z = Wa2 Wa1 x + b_a
        z = self.wa2(self.wa1(x))
        return F.logsigmoid(z) / self.tau

    def _chunk(self, q, k, v, loga, W):
        """Exact chunk update.  Returns (reads, W_end).

        logP_i = sum_{j<=i} log alpha_j (inclusive, log space).
        read_t  = (q_t * P_{t-1}) W + sum_{i<t} (q_t.k_i) * (P_{t-1}/P_i) * v_i
        W_end   = P_C [ W + sum_i (k_i/P_i) v_i^T ]
        """
        logP = torch.cumsum(loga, dim=1)                       # B,L,dk
        logP_prev = F.pad(logP[:, :-1], (0, 0, 1, 0))          # B,L,dk, first=0
        base = (q * torch.exp(logP_prev)) @ W                   # B,L,dv

        L = q.size(1)
        idx = torch.arange(L, device=q.device)
        strict = (idx[:, None] > idx[None, :]).to(q.dtype)      # L,L ; t>i
        delta = (logP_prev[:, :, None, :] - logP[:, None, :, :])  # B,L(t),L(i),dk
        decay = torch.exp(delta) * strict[None, :, :, None]     # B,L,L,dk
        qkd = q[:, :, None, :] * k[:, None, :, :]               # B,L,L,dk
        # coefficient per (t,i): sum_d decay[t,i,d] * q[t,d] * k[i,d]
        coeff = (decay * qkd).sum(dim=-1)                       # B,L,L
        intra = coeff @ v                                       # B,L,dv
        reads = base + intra

        kw = k * torch.exp(-logP)                               # B,L,dk
        add = torch.einsum('bld,blv->bdv', kw, v)
        W_end = torch.exp(logP[:, -1])[:, :, None] * (W + add)
        return reads, W_end

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32:
            raise ValueError('GLA requires fp32')
        Bz, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T:
            raise ValueError('Invalid write_limit')

        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1)
        k = F.normalize(self.w_k(previous), dim=-1)
        v = self.w_v(x)
        loga = self.log_alpha(x)

        # No write beyond the MQAR half: alpha=1 and k=0, exactly like the Delta arm.
        if limit < T:
            keep = (torch.arange(T, device=x.device)[None, :] < limit).unsqueeze(-1)
            loga = torch.where(keep, loga, torch.zeros_like(loga))
            k = torch.where(keep, k, torch.zeros_like(k))

        W = x.new_zeros(Bz, self.dk, self.dv)
        outs = []
        for start in range(0, T, self.C):
            end = min(T, start + self.C)
            reads, W = self._chunk(q[:, start:end], k[:, start:end],
                                   v[:, start:end], loga[:, start:end], W)
            outs.append(reads)
        if self.capture_state:
            self.last_state = {'W': W.detach().clone()}
        # Standard GLA: y_t = RMSNorm(q_t W_{t-1}) W_out.
        reads = self.read_norm(torch.cat(outs, 1))
        return self.out(reads)


class _GLABlock(nn.Module):
    """Shared one-block residual topology with the frozen Delta models."""

    def __init__(self, V, d, window=32):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.swa = B.CausalSWA(d, window)
        self.gate = nn.Linear(d, d)
        self.prenorm = nn.LayerNorm(d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.ffn_norm, self.ffn = None, None

    def _init_ffn(self, d, ffn_hidden):
        # Called AFTER the memory modules so paired arms share identical RNG draws.
        if ffn_hidden:
            self.ffn_norm = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, ffn_hidden, bias=False),
                                     nn.GELU(),
                                     nn.Linear(ffn_hidden, d, bias=False))

    @property
    def final_norm(self):
        return self.norm

    def _readout(self, x, mem):
        if self.memory_rms:
            mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
        mem = self.memory_log_scale.exp() * mem
        h = self.prenorm(x)
        out = x + self.swa(h) + self.memory_gain * self.gate(h).sigmoid() * mem
        if self.ffn is not None:
            out = out + self.ffn(self.ffn_norm(out))
        return self.head(self.final_norm(out))


class RectGLAModel(_GLABlock):
    def __init__(self, V, d, dk, dv, C=32, window=32, ffn_hidden=None):
        super().__init__(V, d, window)
        self.mem = RectGLAMemory(d, dk, dv, C)
        self._init_ffn(d, ffn_hidden)
        self.state_float_budget = dk * dv

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1) // 2 if task == 'mqar' else None
        return self._readout(x, self.mem(x, write_limit=limit))


class HeteroGLAModel(_GLABlock):
    """Two independently written GLA states of different shapes."""

    def __init__(self, V, d, shapes, C=32, window=32):
        super().__init__(V, d, window)
        self.mems = nn.ModuleList([RectGLAMemory(d, dk, dv, C) for dk, dv in shapes])
        self.shapes = tuple(shapes)
        self.state_float_budget = sum(dk * dv for dk, dv in shapes)

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1) // 2 if task == 'mqar' else None
        mem = sum(m(x, write_limit=limit) for m in self.mems)
        return self._readout(x, mem)


class DirectGLAModel(_GLABlock):
    """Two identical 51x51 GLA states, independently written (homogeneous control)."""

    def __init__(self, V, d, shape=(51, 51), C=32, window=32, ffn_hidden=None):
        super().__init__(V, d, window)
        self.mems = nn.ModuleList([RectGLAMemory(d, *shape, C) for _ in range(2)])
        self._init_ffn(d, ffn_hidden)
        self.shapes = (shape, shape)
        self.state_float_budget = 2 * shape[0] * shape[1]

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1) // 2 if task == 'mqar' else None
        mem = sum(m(x, write_limit=limit) for m in self.mems)
        return self._readout(x, mem)
