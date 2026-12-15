"""Reproducible MQAR benchmark: legacy Co-TTT and OFDM-CoTTT.

OFDM uses a fixed DCT basis, bin-local forgetting, residual-gated delta writes,
content-assisted band routing, and key-only Hopfield event slots. Its W is
stored in DCT coordinates (algebraically equivalent to projecting with P_b).
The local attention implementation never constructs a full T-by-T matrix.

This is a one-layer synthetic benchmark, NOT a trained long-context LLM.
Fast-state size is constant in T; training activations are not constant in T.
Run --sanity-only for invariants, or --help for reproducible experiment flags.
"""
import argparse
import hashlib
import math, sys, time, json
from pathlib import Path
from statistics import mean, stdev
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- sanity check
def numerical_sanity_check(d_k=64, S=8, seed=0):
    torch.manual_seed(seed)
    Qm, _ = torch.linalg.qr(torch.randn(d_k, d_k))
    keys = Qm[:S]
    Vm, _ = torch.linalg.qr(torch.randn(d_k, d_k))
    vals = Vm[:S] * 2.0                      # orthogonal residual values
    W_kv = keys.T @ vals
    W_vk = vals.T @ keys / 4.0               # exact pseudo-inverse on stored subspace
    noise = Qm[S]
    q = F.normalize(0.45 * keys[0] + 0.35 * keys[1] + 0.82 * noise, dim=-1)

    def margin(qq, tgt=0):
        sc = (qq @ W_kv) @ vals.T
        return (sc[tgt] - torch.cat([sc[:tgt], sc[tgt + 1:]]).max()).item()

    def rel_margin(qq, tgt=0):  # scale-invariant: margin / norm of read-out
        o = qq @ W_kv
        sc = o @ vals.T / (o.norm() * vals.norm(dim=-1))
        return (sc[tgt] - torch.cat([sc[:tgt], sc[tgt + 1:]]).max()).item()

    echo = F.normalize(q @ W_kv @ W_vk, dim=-1)
    q_v2 = F.normalize(0.5 * q + 0.5 * echo, dim=-1)
    a = F.softmax(12.0 * keys @ q, dim=0)
    q_v3 = F.normalize(0.3 * q + 0.7 * F.normalize(keys.T @ a, dim=-1), dim=-1)
    r = lambda qq: ((qq @ keys[0]) / (qq @ keys[1])).item()
    print("=== [1] sanity check (orthonormal values) ===")
    print(f"target/distractor ratio  raw {r(q):.4f} | v2 {r(q_v2):.4f} | v3 {r(q_v3):.4f}")
    print(f"abs margin               raw {margin(q):.4f} | v2 {margin(q_v2):.4f} | v3 {margin(q_v3):.4f}")
    print(f"scale-free margin        raw {rel_margin(q):.4f} | v2 {rel_margin(q_v2):.4f} | v3 {rel_margin(q_v3):.4f}")

    # collapse test: memory with one dominant direction, two queries aimed at different minor keys
    W_dom = keys.T @ (vals * torch.tensor([5.0] + [1.0] * (S - 1)).unsqueeze(1))
    qa = F.normalize(0.3 * keys[0] + 0.6 * keys[2] + 0.74 * noise, dim=-1)
    qb = F.normalize(0.3 * keys[0] + 0.6 * keys[3] + 0.74 * noise, dim=-1)
    v1 = lambda qq: F.normalize(0.5 * qq + 0.5 * F.normalize(qq @ W_dom @ W_dom.T, dim=-1), dim=-1)
    def v3(qq):
        aa = F.softmax(12.0 * keys @ qq, dim=0)
        return F.normalize(0.3 * qq + 0.7 * F.normalize(keys.T @ aa, dim=-1), dim=-1)
    print(f"collapse test cos(qa,qb) raw {(qa@qb).item():.3f} | v1 {(v1(qa)@v1(qb)).item():.3f} | v3 {(v3(qa)@v3(qb)).item():.3f}")
    print(f"  v1 overlap w/ dominant key0: qa {(v1(qa)@keys[0]).item():.3f} (raw {(qa@keys[0]).item():.3f})\n")


# ---------------------------------------------------------------- model
class CausalSWA(nn.Module):
    """RoPE + blockwise local SDPA; O(T*w*d) rather than dense O(T^2*d)."""
    def __init__(self, d, w):
        super().__init__()
        if d % 2 or w < 1:
            raise ValueError('SWA requires even d and a positive window')
        self.w = w
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.register_buffer('inv_freq', 10000.0 ** (-torch.arange(0, d, 2).float() / d))

    def rope(self, x):
        pos = torch.arange(x.size(1), device=x.device).float()
        angles = pos[:, None] * self.inv_freq[None]
        cs, sn = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cs - b * sn, a * sn + b * cs), -1).flatten(-2)

    def forward(self, x):
        _, T, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q, k = self.rope(q), self.rope(k)
        outs = []
        for start in range(0, T, self.w):
            end, lo = min(T, start + self.w), max(0, start - self.w + 1)
            qi = torch.arange(start, end, device=x.device)
            ki = torch.arange(lo, end, device=x.device)
            dist = qi[:, None] - ki[None]
            mask = (dist >= 0) & (dist < self.w)
            out = F.scaled_dot_product_attention(
                q[:, None, start:end], k[:, None, lo:end], v[:, None, lo:end],
                attn_mask=mask, dropout_p=0.0)
            outs.append(out.squeeze(1))
        return self.o(torch.cat(outs, 1))


class TTTLayer(nn.Module):
    def __init__(self, d, d_k, C, S, mode):
        super().__init__()
        self.d_k, self.C, self.S, self.mode = d_k, C, S, mode
        self.w_q = nn.Linear(d, d_k, bias=False)
        self.w_k = nn.Linear(d, d_k, bias=False)
        self.w_v = nn.Linear(d, d_k, bias=False)
        self.w_prior_k = nn.Linear(d_k, d_k, bias=False)
        self.w_prior_q = nn.Linear(d_k, d_k, bias=False)
        self.w_eta = nn.Linear(d, 1)
        self.w_alpha = nn.Linear(d, 1)
        nn.init.constant_(self.w_alpha.bias, -4.0)   # start with little forgetting
        self.out = nn.Linear(d_k, d, bias=False)
        self.beta_hop, self.beta_repel, self.kappa = 10.0, 0.5, 10.0
        self.tau = 1.5 / S
        self.stats = {}
        self.collect_diagnostics = False

    @staticmethod
    def safe_slot_confidence(sim, attention, valid):
        """A sharp softmax alone is not evidence of a matching key.

        Require absolute cosine similarity AND separation from runner-up.
        Empty slots and ambiguous ties return zero, including the S=1 case.
        """
        valid = valid.expand_as(sim)
        count = valid.sum(-1, keepdim=True)
        ranked = sim.masked_fill(~valid, -1.0).topk(min(2, sim.size(-1)), -1).values
        best = ranked[..., :1]
        second = ranked[..., 1:2] if sim.size(-1) > 1 else torch.full_like(best, -1.0)
        gap = torch.where(count > 1, best - second, torch.ones_like(best))
        similarity = ((best - 0.65) / 0.25).clamp(0.0, 1.0)
        separation = ((gap - 0.05) / 0.15).clamp(0.0, 1.0)
        peak = attention.max(-1, keepdim=True).values
        uniform = 1.0 / count.clamp_min(1)
        contrast = ((peak - uniform) / (1.0 - uniform).clamp_min(1e-6)).clamp(0.0, 1.0)
        contrast = torch.where(count == 1, torch.ones_like(contrast), contrast)
        return similarity * separation * contrast * (count > 0)

    @staticmethod
    def safe_memory_read(query, reference, W, confidence):
        """Never amplify the reference read; bound absolute L2 gain as well.

        The prior output is kept separate. Slots gate [0.75, 1] without
        supplying values or altering the query in the gate-only variant.
        """
        read, baseline = query @ W, reference @ W
        norm = read.norm(dim=-1, keepdim=True)
        limit = baseline.norm(dim=-1, keepdim=True).clamp_max(math.sqrt(W.size(-1)))
        scale = torch.minimum(torch.ones_like(norm), limit / norm.clamp_min(1e-6))
        gate = 0.75 + 0.25 * confidence
        return read * scale * gate, scale * gate

    def forward(self, x):
        B, T, _ = x.shape
        C, dk, S, mode = self.C, self.d_k, self.S, self.mode
        M = math.ceil(T / C)
        x_prev = F.pad(x, (0, 0, 1, 0))[:, :-1]                 # token shift
        q_all = F.normalize(self.w_q(x), dim=-1)
        k_all = F.normalize(self.w_k(x_prev), dim=-1)
        v_all = self.w_v(x)
        co = mode.startswith('cottt')
        ab = getattr(self, 'ablate', set())
        e_all = v_all - self.w_prior_k(k_all) if (co and 'prior' not in ab) else v_all
        rn = e_all.norm(dim=-1, keepdim=True)
        u_all = torch.sigmoid(torch.log(rn + 1e-6))
        eta_all = 1.5 * torch.sigmoid(self.w_eta(x) + torch.log(rn + 1e-6))
        if mode == 'gdn' or 'eta' in ab:
            eta_all = 1.5 * torch.sigmoid(self.w_eta(x))
        if self.collect_diagnostics:
            self.stats['u'] = u_all.detach()

        W = x.new_zeros(B, dk, dk)
        Wvk = x.new_zeros(B, dk, dk)
        mu = x.new_zeros(B, dk)
        sk = x.new_zeros(B, S, dk)
        sv = x.new_zeros(B, S, dk)
        sp = x.new_full((B, S), -1.0)
        outs, safe_diagnostics = [], []
        safe_mode = mode in ('cottt_safe_gate', 'cottt_safe_blend')
        for i in range(M):
            sl = slice(i * C, (i + 1) * C)
            xc, qc, kc, ec, uc, etac = x[:, sl], q_all[:, sl], k_all[:, sl], e_all[:, sl], u_all[:, sl], eta_all[:, sl]
            q_star = qc
            confidence = torch.zeros_like(qc[..., :1])
            extra = 0
            if i > 0 and co and mode != 'cottt_v1':
                mh = F.normalize(mu, dim=-1).unsqueeze(1)
                qc_ = F.normalize(qc - self.beta_repel * (qc * mh).sum(-1, keepdim=True).clamp(min=0) * mh, dim=-1)
            else:
                qc_ = qc
            if i > 0 and mode == 'cottt_v1':
                p = F.normalize(qc @ W @ W.transpose(1, 2), dim=-1)
                q_star = F.normalize(0.5 * qc + 0.5 * p, dim=-1)
            elif i > 0 and mode == 'cottt_v2':
                echo = F.normalize(qc_ @ W @ Wvk, dim=-1)
                q_star = F.normalize(0.5 * qc_ + 0.5 * echo, dim=-1)
            elif i > 0 and mode in ('cottt_v3', 'cottt_v3kv'):
                valid = (sp >= 0).unsqueeze(1)
                lg = (self.beta_hop * qc_ @ sk.transpose(1, 2)).masked_fill(~valid, float('-inf'))
                lg = torch.where(valid.any(-1, keepdim=True), lg, torch.zeros_like(lg))
                a = F.softmax(lg, -1) * valid
                if mode == 'cottt_v3':
                    kat = F.normalize(a @ sk, dim=-1)
                    conf = a.max(-1, keepdim=True)[0]
                    bf = 0.75 * torch.sigmoid(self.kappa * (conf - self.tau))
                    q_star = F.normalize((1 - bf) * qc_ + bf * kat, dim=-1)
                else:
                    q_star = qc_
                    extra = a @ sv                                    # direct slot read
            if safe_mode and i > 0:
                valid = (sp >= 0).unsqueeze(1)
                sim = qc @ sk.transpose(1, 2)
                a = OFDMCoTTTLayer.masked_softmax(self.beta_hop * sim, valid)
                confidence = self.safe_slot_confidence(sim, a, valid)
                # Gate-only preserves the original query exactly. Weak blending
                # starts at zero when no absolute match is present, <= 0.15.
                q_star = qc
                if mode == 'cottt_safe_blend':
                    blend = 0.15 * confidence
                    attr = F.normalize(a @ sk, dim=-1)
                    q_star = F.normalize((1 - blend) * qc + blend * attr, dim=-1)
            if 'refocus' in ab:
                q_star = qc
            if safe_mode:
                o, gain = self.safe_memory_read(q_star, qc, W, confidence)
                if self.collect_diagnostics:
                    safe_diagnostics.append(torch.cat((confidence, gain), -1).detach())
            else:
                o = q_star @ W + extra
            if co and 'prior_q' not in ab:
                o = o + self.w_prior_q(qc)
            outs.append(o)

            # Two-stage MQAR protocol: freeze global memory after the prefill half.
            write_len = min(kc.size(1), max(0, T // 2 - i * C))
            if write_len == 0:
                continue
            xc, kc, ec, uc, etac = [z[:, :write_len] for z in (xc, kc, ec, uc, etac)]
            # ---- write (use actual tail-block length)
            c_len = kc.size(1)
            al = torch.sigmoid(self.w_alpha(xc).mean(1, keepdim=True))  # [B,1,1]
            if mode == 'ttt_kvb':
                W = W + kc.transpose(1, 2) @ ec / c_len
            else:
                kw = kc * etac
                W = (1 - al) * W - kw.transpose(1, 2) @ (kc @ W) / c_len + kw.transpose(1, 2) @ ec / c_len
            if mode == 'cottt_v2':
                en = F.normalize(ec, dim=-1); ew = en * etac
                Wvk = (1 - al) * Wvk - ew.transpose(1, 2) @ (en @ Wvk) / c_len + ew.transpose(1, 2) @ kc / c_len
            if co:
                mu = (1 - al.squeeze(-1)) * mu + (kc * (1 - uc)).mean(1)
            if mode in ('cottt_v3', 'cottt_v3kv', 'cottt_safe_gate', 'cottt_safe_blend'):
                prio = torch.cat([sp * (1 - al.squeeze(-1)), uc.squeeze(-1)], 1)   # [B, S+C]
                cand_k = torch.cat([sk, kc], 1)
                cand_v = torch.cat([sv, ec], 1)
                top_p, idx = prio.topk(S, dim=1)
                sp = top_p
                sk = cand_k.gather(1, idx.unsqueeze(-1).expand(-1, -1, dk))
                sv = cand_v.gather(1, idx.unsqueeze(-1).expand(-1, -1, dk))
        if safe_diagnostics:
            diag = torch.cat(safe_diagnostics, 1)[:, T // 2:]
            self.stats.update(slot_confidence=diag[..., 0].mean(), read_gain=diag[..., 1].mean())
        return self.out(torch.cat(outs, 1))


class OFDMCoTTTLayer(TTTLayer):
    """Fixed orthogonal frequency channels + residual/Hopfield Co-TTT.

    Bins cover the supplied prefill horizon, not future token contents. Soft
    routing suppresses (does not zero) other bands. Hard routing zeroes them.
    Bin-local decay preserves inactive rows of W exactly. Event slots contain
    keys/priorities/bin labels only, never values or gold query labels.
    """
    def __init__(self, d, d_k, C, S, mode='ofdm_cottt', bins=4, threshold=0.1):
        super().__init__(d, d_k, C, S, mode)
        if bins < 1 or d_k % bins or S < 1:
            raise ValueError('Require bins >= 1, d_k divisible by bins, slots >= 1')
        self.bins, self.rank, self.threshold = bins, d_k // bins, threshold
        j = torch.arange(d_k).float()[:, None]
        f = torch.arange(d_k).float()[None]
        basis = math.sqrt(2.0 / d_k) * torch.cos(math.pi / d_k * (j + 0.5) * f)
        basis[:, 0] /= math.sqrt(2.0)
        self.register_buffer('basis', basis)
        masks = F.one_hot(torch.arange(d_k) // self.rank, bins).T.float()
        self.register_buffer('band_masks', masks)
        self.router = nn.Linear(d_k, bins, bias=True)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.route_strength = nn.Parameter(torch.tensor(10.0))
        self.route_aux_loss = None
        self.last_state = None
        self.capture_state = False
        self.beta_hop = 16.0

    @staticmethod
    def masked_softmax(logits, valid):
        logits = logits.masked_fill(~valid, float('-inf'))
        logits = torch.where(valid.any(-1, keepdim=True), logits, torch.zeros_like(logits))
        return F.softmax(logits, -1) * valid

    def band_route(self, q0, qr, sk, sp, sb):
        # Query content is necessary: random MQAR write positions cannot be
        # inferred by an MLP of q alone. Slots provide content-based evidence.
        raw_sim = qr @ sk.transpose(1, 2)
        bands = torch.arange(self.bins, device=qr.device)
        valid = ((sp[:, None, None, :] >= 0) &
                 (sb[:, None, None, :] == bands[None, None, :, None]))
        denom = qr.reshape(*qr.shape[:-1], self.bins, self.rank).norm(dim=-1).clamp_min(1e-6)
        sim = (raw_sim.unsqueeze(-2) / denom.unsqueeze(-1)).masked_fill(~valid, -1.0)
        evidence = sim.max(-1).values
        logits = self.router(q0) + self.route_strength.clamp(0.0, 30.0) * evidence
        if self.mode == 'ofdm_no_router':
            weights = torch.ones_like(logits) / self.bins
        else:
            weights = F.softmax(logits, -1)
        if self.mode == 'ofdm_hard_router':
            weights = F.one_hot(weights.argmax(-1), self.bins).to(weights.dtype)
        return weights

    def forward(self, x):
        batch, T, _ = x.shape
        dk, C, S = self.d_k, self.C, self.S
        prefill = T // 2
        x_prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q0_all = F.normalize(self.w_q(x), dim=-1)
        k0_all = F.normalize(self.w_k(x_prev), dim=-1)
        qr_all, kr_all = q0_all @ self.basis, k0_all @ self.basis
        e_all = self.w_v(x) - self.w_prior_k(k0_all)
        rn = e_all.norm(dim=-1, keepdim=True)
        surprise = rn / (1.0 + rn)
        eta = 1.5 * torch.sigmoid(self.w_eta(x) + torch.log(rn + 1e-6))
        if self.mode != 'ofdm_no_sparse':
            eta = eta * (rn > self.threshold)
        W = x.new_zeros(batch, dk, dk)
        mu = x.new_zeros(batch, dk)
        mass = x.new_zeros(batch, 1)
        sk = x.new_zeros(batch, S, dk)
        sp = x.new_full((batch, S), -1.0)
        sb = torch.full((batch, S), -1, dtype=torch.long, device=x.device)
        outs, routes, safe_diagnostics = [], [], []
        safe_mode = self.mode in ('ofdm_safe_gate', 'ofdm_safe_blend')
        for start in range(0, T, C):
            end = min(T, start + C)
            q0, qr = q0_all[:, start:end], qr_all[:, start:end]
            weights = self.band_route(q0, qr, sk, sp, sb)
            carrier = weights @ self.band_masks
            demod = qr * carrier
            # Project the background into the same routed subspace: subtracting
            # unprojected mu after demodulation would reintroduce other bands.
            mh = F.normalize(mu.unsqueeze(1) * carrier, dim=-1)
            demod = F.normalize(demod - self.beta_repel * (
                demod * mh).sum(-1, keepdim=True).clamp_min(0) * mh, dim=-1)
            valid = (sp >= 0).unsqueeze(1)
            slot_band = sb.clamp_min(0).unsqueeze(1).expand(-1, end - start, -1)
            slot_route = weights.gather(-1, slot_band)
            if self.mode == 'ofdm_hard_router':
                valid = valid & (slot_route > 0)
            lg = self.beta_hop * (demod @ sk.transpose(1, 2)) + torch.log(slot_route.clamp_min(1e-8))
            a = self.masked_softmax(lg, valid)
            attr = F.normalize((a @ sk) * carrier, dim=-1)
            n_valid = valid.sum(-1, keepdim=True).clamp_min(1)
            peak = a.max(-1, keepdim=True).values
            # Relative to uniform attention, plus an absolute similarity check.
            contrast = ((peak - 1.0 / n_valid) / (1.0 - 1.0 / n_valid).clamp_min(1e-6)).clamp(0, 1)
            sim_peak = (demod @ sk.transpose(1, 2)).masked_fill(~valid, -1.0).max(-1, keepdim=True).values
            confidence = torch.where(n_valid == 1, torch.ones_like(contrast), contrast)
            blend = 0.75 * confidence * ((sim_peak - 0.1) / 0.4).clamp(0, 1)
            if self.mode == 'ofdm_no_hopfield':
                blend = torch.zeros_like(blend)
            if safe_mode:
                # The existing OFDM path already uses a similarity check; the
                # new modes add a stricter absolute match AND runner-up margin.
                confidence = self.safe_slot_confidence(demod @ sk.transpose(1, 2), a, valid)
                blend = (0.15 * confidence if self.mode == 'ofdm_safe_blend'
                         else torch.zeros_like(confidence))
            qstar = F.normalize((1.0 - blend) * demod + blend * attr, dim=-1)
            if safe_mode:
                read, gain = self.safe_memory_read(qstar, demod, W, confidence)
                if self.collect_diagnostics:
                    safe_diagnostics.append(torch.cat((confidence, gain, blend), -1).detach())
            else:
                read = qstar @ W
            outs.append(read + self.w_prior_q(q0))
            if self.collect_diagnostics:
                routes.append(weights)
            write_len = min(end, prefill) - start
            if write_len <= 0:
                continue
            pos = torch.arange(start, start + write_len, device=x.device)
            bands = (pos * self.bins // max(prefill, 1)).clamp_max(self.bins - 1)
            mask = self.band_masks[bands]
            kc = kr_all[:, start:start + write_len] * mask
            ec, etac = e_all[:, start:start + write_len], eta[:, start:start + write_len]
            uc = surprise[:, start:start + write_len]
            alpha = torch.sigmoid(self.w_alpha(x[:, start:start + write_len]).mean(1, keepdim=True))
            active = (mask[None] * (etac > 0)).amax(1).unsqueeze(-1)
            # Corrected forgetting: no global (1-alpha)*W, so inactive bins
            # are invariant. Parenthesization avoids an unnecessary dk^3 GEMM.
            prediction = kc @ W
            W = W - alpha * active * W + (kc * etac).transpose(1, 2) @ (ec - prediction) / write_len
            bg = (1.0 - uc) * (rn[:, start:start + write_len] <= self.threshold)
            total = mass + bg.sum(1)
            mu = (mu * mass + (kr_all[:, start:start + write_len] * bg).sum(1)) / total.clamp_min(1e-6)
            mass = total
            priority = uc.squeeze(-1).masked_fill(etac.squeeze(-1) <= 0, -1.0)
            candidates = torch.cat((sp, priority), 1)
            new_p, index = candidates.topk(S, 1)
            sk = torch.cat((sk, F.normalize(kc, dim=-1)), 1).gather(
                1, index.unsqueeze(-1).expand(-1, -1, dk))
            sb = torch.cat((sb, bands[None].expand(batch, -1)), 1).gather(1, index)
            sp = new_p
        self.stats = {
            'write_fraction': (eta.detach()[:, :prefill] > 0).float().mean(),
            'valid_slots': (sp >= 0).sum(-1).float().mean(),
        }
        if self.collect_diagnostics:
            self.stats.update(u=surprise.detach(), route=torch.cat(routes, 1).detach())
        if safe_diagnostics:
            diag = torch.cat(safe_diagnostics, 1)[:, prefill:]
            self.stats.update(slot_confidence=diag[..., 0].mean(), read_gain=diag[..., 1].mean(),
                              safe_blend=diag[..., 2].mean())
        if self.capture_state:
            self.last_state = {name: z.detach().clone() for name, z in
                               [('W', W), ('mu', mu), ('mass', mass), ('sk', sk), ('sp', sp), ('sb', sb)]}
        return self.out(torch.cat(outs, 1))


class DiagnosticGDN(TTTLayer):
    """GDN-only controls: residual prior, or fixed orthogonal bin memory.

    Same parameters, initialization order, token shift, eta range and SWA as
    GDN. No query prior, slots, background repel, Hopfield, or norm clipping.
    Oracle bands are explicit privileged inputs, never inferred from values.
    """
    def __init__(self, d, d_k, C, S, mode, bins=4, threshold=0.1):
        super().__init__(d, d_k, C, S, mode)
        if bins < 1 or d_k % bins:
            raise ValueError('Diagnostic bins must divide dk')
        self.bins, self.rank, self.threshold = bins, d_k // bins, threshold
        j, f = torch.arange(d_k).float()[:, None], torch.arange(d_k).float()[None]
        basis = math.sqrt(2.0 / d_k) * torch.cos(math.pi / d_k * (j + 0.5) * f)
        basis[:, 0] /= math.sqrt(2.0)
        self.register_buffer('basis', basis)
        self.register_buffer('band_masks', F.one_hot(torch.arange(d_k) // self.rank, bins).T.float())
        self.aux_loss = None
        self.capture_state, self.last_state = False, None
        self.route_logits, self.route_aux_loss = None, None

    def configure_router(self):
        """Call AFTER Model's shared layers: preserve paired initialization.

        The extra key-only second-moment sketch is [bins,dk,dk], constant in T
        but NOT equal-capacity to Oracle's W-only memory. No values or tokens
        are retained. A query-only router cannot locate randomly placed keys.
        """
        self.router = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.route_log_scale = nn.Parameter(torch.tensor(math.log(2.0)))

    def forward(self, x, oracle_bands=None):
        batch, T, _ = x.shape
        prefill, dk = T // 2, self.d_k
        residual = self.mode in ('gdn_res_only', 'gdn_res_no_aux')
        learned_router = self.mode == 'gdn_ofdm_router'
        banded = self.mode in ('gdn_ofdm_uniform', 'gdn_ofdm_oracle', 'gdn_ofdm_router')
        if self.mode == 'gdn_ofdm_oracle':
            if oracle_bands is None or oracle_bands.shape != x.shape[:2]:
                raise ValueError('Oracle mode requires explicit [batch,T] band labels')
            if oracle_bands.dtype != torch.long or ((oracle_bands < -1) | (oracle_bands >= self.bins)).any():
                raise ValueError('Oracle labels must be long in [-1,bins)')
        elif oracle_bands is not None:
            raise ValueError('Privileged band labels are forbidden in non-oracle modes')
        prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1)
        k = F.normalize(self.w_k(prev), dim=-1)
        v = self.w_v(x)
        self.aux_loss = x.new_zeros(())
        if residual:
            e = v - self.w_prior_k(k)
            # Only prefill; auxiliary gradients fit prior parameters, not the
            # trainable target or key projections. The task still trains both.
            if self.mode == 'gdn_res_only' and prefill:
                self.aux_loss = F.mse_loss(self.w_prior_k(k[:, :prefill].detach()), v[:, :prefill].detach())
        else:
            e = v
        self.route_logits, self.route_aux_loss = None, x.new_zeros(())
        eta_base = 1.5 * torch.sigmoid(self.w_eta(x))
        if learned_router:
            # This matches the prefill's shifted KEY projection, not values.
            query_key = F.normalize(self.w_k(x), dim=-1) @ self.basis
            key_gram = x.new_zeros(batch, self.bins, dk, dk)
            key_mass = x.new_zeros(batch, self.bins)
            router_logits, router_weights = [], []
        if banded:
            q, k = q @ self.basis, k @ self.basis
            qbands = F.normalize(q.reshape(batch, T, self.bins, self.rank), dim=-1)
            q_uniform = qbands.flatten(-2) / math.sqrt(self.bins)
        W = x.new_zeros(batch, dk, dk)
        outputs, etas, magnitudes = [], [], []
        for start in range(0, T, self.C):
            end = min(T, start + self.C)
            qc = q[:, start:end]
            if banded:
                qc = q_uniform[:, start:end]
                if self.mode == 'gdn_ofdm_oracle':
                    labels = oracle_bands[:, start:end]
                    selected = qbands[:, start:end].flatten(-2) * self.band_masks[labels.clamp_min(0)]
                    qc = torch.where((labels >= 0).unsqueeze(-1), selected, qc)
                elif learned_router:
                    qk = query_key[:, start:end]
                    evidence = torch.einsum('btd,bhde,bte->bth', qk, key_gram, qk)
                    evidence = evidence / key_mass[:, None].clamp_min(1e-6)
                    pieces = qbands[:, start:end]
                    bank = W.reshape(batch, self.bins, self.rank, dk)
                    reads = torch.einsum('bthr,bhrd->bthd', pieces, bank)
                    energy = reads.square().mean(-1).add(1e-8).log()
                    projection = q[:, start:end].reshape(batch, end-start, self.bins, self.rank).square().sum(-1)
                    def standardize(z):
                        return (z - z.mean(-1, keepdim=True)) / z.std(-1, unbiased=False, keepdim=True).clamp_min(1e-4)
                    features = torch.stack((standardize(evidence), standardize(energy), standardize(projection)), -1)
                    scores = self.route_log_scale.exp().clamp(max=20) * features[..., 0] + self.router(features).squeeze(-1)
                    # Empty banks have no valid target; first-chunk reads are 0.
                    valid = key_mass[:, None] > 0
                    scores = scores.masked_fill(~valid, -1e4)
                    weights = scores.softmax(-1)
                    router_logits.append(scores)
                    router_weights.append(weights.detach())
                    if not self.training:
                        weights = F.one_hot(scores.argmax(-1), self.bins).to(q.dtype)
                    qc = (pieces * weights[..., None]).flatten(-2)
            outputs.append(qc @ W)
            write_len = min(end, prefill) - start
            if write_len <= 0:
                continue
            xc = x[:, start:start + write_len]
            kc, ec = k[:, start:start + write_len], e[:, start:start + write_len]
            etac = eta_base[:, start:start + write_len]
            if residual:
                rn = ec.norm(dim=-1, keepdim=True)
                # Chunk-local statistics only: full-sequence normalization
                # would leak future prefill contents into earlier reads.
                rel = (rn - rn.mean(1, keepdim=True)) / rn.std(1, unbiased=False, keepdim=True).clamp_min(1e-5)
                etac = 1.5 * torch.sigmoid(self.w_eta(xc) + rel)
            else:
                rn = ec.norm(dim=-1, keepdim=True)
            alpha = torch.sigmoid(self.w_alpha(xc).mean(1, keepdim=True))
            if banded:
                positions = torch.arange(start, start + write_len, device=x.device)
                bands = (positions * self.bins // max(prefill, 1)).clamp_max(self.bins - 1)
                mask = self.band_masks[bands]
                if learned_router:
                    membership = F.one_hot(bands, self.bins).to(x.dtype)
                    active_bands = membership.amax(0)[None]
                    decay = 1 - alpha.squeeze(-1) * active_bands
                    key_gram = key_gram * decay[..., None, None] + torch.einsum(
                        'btd,bte,th->bhde', kc, kc, membership) / write_len
                    key_mass = key_mass * decay + membership.sum(0)[None] / write_len
                kc = F.normalize(kc * mask, dim=-1)
                # Only this write's rows decay: global forgetting would erase
                # inactive bands despite orthogonal projectors.
                active = mask.amax(0)[None, :, None]
                W = W - alpha * active * W + (kc * etac).transpose(1, 2) @ (ec - kc @ W) / write_len
            else:
                kw = kc * etac
                W = (1 - alpha) * W - kw.transpose(1, 2) @ (kc @ W) / write_len + kw.transpose(1, 2) @ ec / write_len
            if self.collect_diagnostics:
                etas.append(etac.detach()); magnitudes.append(rn.detach())
        self.stats = {}
        if learned_router:
            self.route_logits = torch.cat(router_logits, 1)
            if self.collect_diagnostics:
                self.stats['route'] = torch.cat(router_weights, 1)
        if self.collect_diagnostics:
            self.stats.update(eta=torch.cat(etas, 1), residual_norm=torch.cat(magnitudes, 1),
                              prior_mse=self.aux_loss.detach())
        if self.capture_state:
            self.last_state = {'W': W.detach().clone()}
            if learned_router:
                self.last_state.update(key_gram=key_gram.detach().clone(), key_mass=key_mass.detach().clone())
        return self.out(torch.cat(outputs, 1))


class Model(nn.Module):
    def __init__(self, V, d, d_k, w, C, S, mode, bins=4, threshold=0.1):
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(V, d)
        self.swa = CausalSWA(d, w)
        if mode != 'swa_only':
            if mode.startswith('gdn_'):
                self.ttt = DiagnosticGDN(d, d_k, C, S, mode, bins, threshold)
            else:
                self.ttt = (OFDMCoTTTLayer(d, d_k, C, S, mode, bins, threshold)
                            if mode.startswith('ofdm') else TTTLayer(d, d_k, C, S, mode))
            self.gate = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)
        if mode == 'gdn_ofdm_router':
            # Do not consume RNG before any shared baseline parameter.
            self.ttt.configure_router()

    def forward(self, idx, oracle_bands=None):
        if oracle_bands is not None and self.mode != 'gdn_ofdm_oracle':
            raise ValueError('Only the explicit oracle diagnostic may consume gold bands')
        x = self.emb(idx)
        h = x + self.swa(x)
        if self.mode != 'swa_only':
            ttt = (self.ttt(x, oracle_bands=oracle_bands) if self.mode.startswith('gdn_')
                   else self.ttt(x))
            h = h + torch.sigmoid(self.gate(x)) * ttt
        return self.head(self.norm(h))


# ---------------------------------------------------------------- data (vectorized)
def mqar(B, T, n, V, dev, g=None):
    if n < 1 or n > (T // 2) // 2 or 2 * n > V - 16:
        raise ValueError('MQAR needs enough disjoint write slots and key/value vocabulary')
    x = torch.randint(1, 16, (B, T), device=dev, generator=g)
    y = torch.full((B, T), -100, dtype=torch.long, device=dev)
    pool = torch.argsort(torch.rand(B, V - 16, device=dev, generator=g), 1) + 16
    keys, vals = pool[:, :n], pool[:, n:2 * n]
    # non-overlapping write slots: pairs at even positions within first half
    nslots = (T // 2) // 2
    pos = torch.argsort(torch.rand(B, nslots, device=dev, generator=g), 1)[:, :n] * 2
    b = torch.arange(B, device=dev)[:, None]
    x[b, pos] = keys; x[b, pos + 1] = vals
    perm = torch.argsort(torch.rand(B, n, device=dev, generator=g), 1)
    qpos = T - 2 * n + 2 * torch.arange(n, device=dev)[None].expand(B, n)
    x[b, qpos] = keys.gather(1, perm)
    y[b, qpos] = vals.gather(1, perm)
    return x, y


def oracle_query_bands(x, y, bins):
    """Privileged MQAR diagnostic, NOT a deployable router.

    Labels y select query positions only; target value identities are unused.
    Match each query key to its prefill key and use the following value-write
    position's bin (token shift), not the current query position's bin.
    """
    batch, T = x.shape
    prefill = T // 2
    labels = torch.full_like(x, -1)
    b, qp = (y != -100).nonzero(as_tuple=True)
    if qp.numel():
        match = x[b, :prefill] == x[b, qp, None]
        if not match.any(-1).all():
            raise ValueError('Oracle query key missing from prefill')
        key_pos = match.long().argmax(-1)
        bands = ((key_pos + 1) * bins // max(prefill, 1)).clamp_max(bins - 1)
        labels[b, qp] = bands
    return labels


def diagnostic_forward(model, x, y, bins):
    if model.mode == 'gdn_ofdm_oracle':
        return model(x, oracle_bands=oracle_query_bands(x, y, bins))
    return model(x)


def supervised_route_loss(model, x, y, bins):
    """Gold labels enter ONLY the TRAINING loss, never router forward/readout."""
    if model.mode != 'gdn_ofdm_router':
        return x.new_zeros((), dtype=model.emb.weight.dtype)
    if not model.training:
        raise ValueError('Router supervision is forbidden during evaluation')
    gold = oracle_query_bands(x, y, bins)
    valid = gold >= 0
    if not valid.any():
        return model.ttt.route_logits.sum() * 0
    return F.cross_entropy(model.ttt.route_logits[valid], gold[valid])


def binding_diagnostics(x, stats, threshold):
    prefill = x.size(1) // 2
    tokens = x[:, :prefill]
    previous = F.pad(tokens, (1, 0))[:, :-1]
    # MQAR generator puts key at even positions and value at odd positions.
    # Without the odd-position test, adjacent pairs mislabel the next key.
    odd = torch.arange(prefill, device=x.device) % 2 == 1
    binding = (tokens >= 16) & (previous >= 16) & odd[None]
    background = tokens < 16
    eta, rn = stats['eta'][..., 0], stats['residual_norm'][..., 0]
    result = {'prior_mse': float(stats['prior_mse']),
              'write_fraction': float((eta > 0).float().mean()),
              'effective_write_fraction': float((eta > threshold).float().mean())}
    for name, mask in (('bg', background), ('binding', binding)):
        if mask.any():
            result['eta_' + name] = float(eta[mask].mean())
            result['residual_' + name] = float(rn[mask].mean())
            result['effective_write_' + name] = float((eta[mask] > threshold).float().mean())
    return result


def ofdm_sanity_check(dev='cpu'):
    """Executable invariants; no performance or accuracy claims inferred here."""
    torch.manual_seed(123)
    layer = OFDMCoTTTLayer(16, 16, 8, 4, bins=4)
    D, masks = layer.basis.double(), layer.band_masks.double()
    orth_error = (D.T @ D - torch.eye(16, dtype=torch.double)).abs().max().item()
    assert orth_error < 1e-5, orth_error
    P = [(D * mask) @ D.T for mask in masks]
    cross_error = max((P[i] @ P[j]).abs().max().item()
                      for i in range(4) for j in range(4) if i != j)
    assert cross_error < 1e-5, cross_error
    W = torch.randn(2, 16, 16, dtype=torch.double)
    k = F.normalize(torch.randn(2, 7, 16, dtype=torch.double), dim=-1)
    e, eta = torch.randn(2, 7, 16, dtype=torch.double), torch.rand(2, 7, 1, dtype=torch.double)
    km = k * masks[2]
    active = masks[2][None, :, None]
    update = W - 0.1 * active * W + (km * eta).transpose(1, 2) @ (e - km @ W) / 7
    inactive_error = ((update - W) * (1 - active)).abs().max().item()
    assert inactive_error == 0.0
    # Explicit spatial P_b update matches DCT-coordinate storage.
    Wsp, ksp = D @ W, k @ D.T
    kp = ksp @ P[2]
    expected = Wsp - 0.1 * P[2] @ Wsp + (kp * eta).transpose(1, 2) @ (e - kp @ Wsp) / 7
    coordinate_error = (D @ update - expected).abs().max().item()
    assert coordinate_error < 1e-5, coordinate_error
    dev = torch.device(dev)
    swa = CausalSWA(16, 8).to(dev).eval()
    xx = torch.randn(2, 35, 16, device=dev)
    with torch.no_grad():
        qq, kk, vv = swa.qkv(xx).chunk(3, -1)
        qq, kk = swa.rope(qq), swa.rope(kk)
        pos = torch.arange(35, device=dev)
        dist = pos[:, None] - pos[None]
        scores = qq @ kk.transpose(1, 2) / 4.0
        scores = scores.masked_fill(~((dist >= 0) & (dist < 8)), float('-inf'))
        reference = swa.o(scores.softmax(-1) @ vv)
        swa_error = (swa(xx) - reference).abs().max().item()
    assert swa_error < 2e-5, swa_error
    model = Model(64, 16, 16, 8, 8, 4, 'ofdm_cottt', bins=4).to(dev)
    x = torch.randint(0, 64, (2, 70), device=dev)
    changed = x.clone(); changed[:, 13:] = torch.randint(0, 64, (2, 57), device=dev)
    model.eval()
    with torch.no_grad():
        base, other = model(x), model(changed)
    causal_error = (base[:, :13] - other[:, :13]).abs().max().item()
    assert causal_error < 2e-5, causal_error
    assert tuple(base.shape) == (2, 70, 64), base.shape
    model.ttt.capture_state = True
    with torch.no_grad():
        model(x); state1 = model.ttt.last_state
        changed = x.clone(); changed[:, 35:] = torch.randint(0, 64, (2, 35), device=dev)
        model(changed); state2 = model.ttt.last_state
    frozen_error = max((state1[name] - state2[name]).abs().max().item() for name in state1)
    assert frozen_error == 0.0, frozen_error
    slot_masks = model.ttt.band_masks[state1['sb'].clamp_min(0)]
    slot_error = (state1['sk'] * (1 - slot_masks)).abs().max().item()
    assert slot_error == 0.0, slot_error
    shapes1 = {name: tuple(z.shape) for name, z in state1.items()}
    with torch.no_grad():
        model(torch.randint(0, 64, (2, 130), device=dev))
    assert shapes1 == {name: tuple(z.shape) for name, z in model.ttt.last_state.items()}
    # Test all-invalid slots and the backward pass (nan_to_num alone is unsafe).
    model.ttt.threshold = 1e9
    model.train(); model.zero_grad(set_to_none=True)
    logits = model(x)
    F.cross_entropy(logits.flatten(0, 1), torch.randint(0, 64, (140,), device=dev)).backward()
    assert torch.isfinite(logits).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert (model.ttt.last_state['sp'] < 0).all()
    model.ttt.threshold = 0.1
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x).flatten(0, 1), torch.randint(0, 64, (140,), device=dev)).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    # Hard routing excludes all non-selected slot bands, even during Hopfield.
    model.ttt.mode = 'ofdm_hard_router'
    assert torch.isfinite(model(x)).all()
    result = {
        'dct_orthogonality_error': orth_error, 'projector_cross_error': cross_error,
        'inactive_bin_write_error': inactive_error, 'coordinate_equivalence_error': coordinate_error,
        'swa_dense_reference_error': swa_error, 'causality_error': causal_error,
        'query_phase_state_change': frozen_error, 'slot_offband_error': slot_error,
        'tail_block_shape_ok': True, 'constant_fast_state_shape': True,
        'empty_slots_backward_finite': True, 'populated_slots_backward_finite': True,
        'hard_router_forward_finite': True,
    }
    print('=== OFDM implementation sanity ===', flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return result


def safe_retrieval_sanity_check(dev='cpu'):
    """Regression tests for gate-only and bounded weak blending."""
    dev = torch.device(dev)
    sim = torch.tensor([[[0.3, 0.2], [0.95, 0.94], [0.95, 0.1]]], device=dev)
    valid = torch.ones_like(sim, dtype=torch.bool)
    a = OFDMCoTTTLayer.masked_softmax(16 * sim, valid)
    conf = TTTLayer.safe_slot_confidence(sim, a, valid)
    assert conf[0, 0, 0] == 0 and conf[0, 1, 0] == 0 and conf[0, 2, 0] > 0
    empty = torch.zeros_like(valid)
    ac = OFDMCoTTTLayer.masked_softmax(16 * sim, empty)
    assert (TTTLayer.safe_slot_confidence(sim, ac, empty) == 0).all()
    one_sim = torch.tensor([[[0.2], [0.95]]], device=dev)
    one_valid = torch.ones_like(one_sim, dtype=torch.bool)
    one_conf = TTTLayer.safe_slot_confidence(one_sim, torch.ones_like(one_sim), one_valid)
    assert one_conf[0, 0, 0] == 0 and one_conf[0, 1, 0] > 0
    W = torch.diag(torch.tensor([1.0, 20.0], device=dev)).unsqueeze(0).requires_grad_()
    reference = torch.tensor([[[1.0, 0.0]]], device=dev)
    query = torch.tensor([[[0.0, 1.0]]], device=dev)
    read, gain = TTTLayer.safe_memory_read(query, reference, W, torch.ones(1, 1, 1, device=dev))
    assert read.norm() <= (reference @ W).norm() + 1e-6 and gain.max() <= 1
    read.square().sum().backward()
    assert torch.isfinite(W.grad).all()
    zero = torch.zeros_like(reference)
    zero_read, _ = TTTLayer.safe_memory_read(query, zero, W.detach(), torch.zeros(1, 1, 1, device=dev))
    assert (zero_read == 0).all()
    for mode in ('cottt_safe_gate', 'cottt_safe_blend', 'ofdm_safe_gate', 'ofdm_safe_blend'):
        torch.manual_seed(123)
        model = Model(64, 16, 16, 8, 8, 4, mode, bins=4).to(dev)
        model.ttt.collect_diagnostics = True
        x = torch.randint(1, 64, (2, 70), device=dev)
        # CoTTT first chunks are empty; OFDM additionally tests a completely
        # empty memory via its sparse-write threshold.
        thresholds = (1e9, 0.1) if mode.startswith('ofdm') else (0.1,)
        for threshold in thresholds:
            model.ttt.threshold = threshold
            model.zero_grad(set_to_none=True)
            logits = model(x)
            F.cross_entropy(logits[:, 35:].flatten(0, 1),
                            torch.randint(0, 64, (70,), device=dev)).backward()
            assert torch.isfinite(logits).all()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            assert 0 <= model.ttt.stats['read_gain'] <= 1
        if mode.startswith('ofdm'):
            model.eval(); model.ttt.capture_state = True
            with torch.no_grad():
                base = model(x); before = model.ttt.last_state
                changed = x.clone(); changed[:, 35:] = torch.randint(1, 64, (2, 35), device=dev)
                other = model(changed); after = model.ttt.last_state
            assert (base[:, :35] - other[:, :35]).abs().max() < 2e-5
            assert all(torch.equal(before[k], after[k]) for k in before)
            assert model.ttt.stats.get('safe_blend', 0) <= 0.15 + 1e-6
    result = {'weak_match_fallback': True, 'ambiguous_match_fallback': True,
              'empty_slots_zero_confidence': True, 'single_slot_similarity_required': True,
              'read_never_amplifies_reference': True, 'zero_reference_zero_read': True,
              'four_modes_backward_finite': True, 'ofdm_causality_and_query_freeze': True}
    print('=== Safe retrieval sanity ===', flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return result


def atomic_sanity_check(dev='cpu'):
    dev = torch.device(dev)
    torch.manual_seed(321)
    baseline = Model(64, 16, 16, 8, 8, 4, 'gdn').to(dev).eval()
    torch.manual_seed(321)
    control = Model(64, 16, 16, 8, 8, 4, 'gdn_diag_base').to(dev).eval()
    x, y = mqar(2, 70, 4, 64, dev)
    with torch.no_grad():
        baseline_error = (baseline(x) - control(x)).abs().max().item()
    assert baseline_error == 0.0, baseline_error
    gold = oracle_query_bands(x, y, 4)
    assert (gold[y == -100] == -1).all() and (gold[y != -100] >= 0).all()
    shuffled_values = y.clone(); shuffled_values[y != -100] = 17
    assert torch.equal(gold, oracle_query_bands(x, shuffled_values, 4))
    result = {'gdn_diagnostic_baseline_error': baseline_error, 'oracle_does_not_use_target_values': True}
    for mode in ('gdn_res_only', 'gdn_res_no_aux', 'gdn_ofdm_uniform', 'gdn_ofdm_oracle'):
        torch.manual_seed(321)
        model = Model(64, 16, 16, 8, 8, 4, mode).to(dev)
        # Adding deterministic buffers must not change shared initialization.
        baseline_params = dict(baseline.named_parameters())
        assert all(torch.equal(p, baseline_params[name]) for name, p in model.named_parameters())
        model.ttt.capture_state = True; model.ttt.collect_diagnostics = True
        labels = gold if mode == 'gdn_ofdm_oracle' else None
        logits = model(x, oracle_bands=labels)
        if mode == 'gdn_res_only':
            model.ttt.aux_loss.backward(retain_graph=True)
            assert model.emb.weight.grad is None
            assert model.ttt.w_k.weight.grad is None and model.ttt.w_v.weight.grad is None
            assert model.ttt.w_prior_k.weight.grad is not None
            model.zero_grad(set_to_none=True)
        (F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
         + 0.1 * model.ttt.aux_loss).backward()
        assert torch.isfinite(logits).all()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            base = model(x, oracle_bands=labels); before = model.ttt.last_state['W']
            aux_before = model.ttt.aux_loss.clone()
            changed = x.clone(); changed[:, 35:] = torch.randint(1, 64, (2, 35), device=dev)
            other = model(changed, oracle_bands=labels); after = model.ttt.last_state['W']
            assert torch.equal(before, after)
            assert torch.equal(aux_before, model.ttt.aux_loss)
            assert (base[:, :35] - other[:, :35]).abs().max() < 2e-5
            changed = x.clone(); changed[:, 13:] = torch.randint(1, 64, (2, 57), device=dev)
            other = model(changed, oracle_bands=labels)
            assert (base[:, :13] - other[:, :13]).abs().max() < 2e-5
            if mode == 'gdn_ofdm_oracle':
                swapped = gold.clone(); swapped[swapped >= 0] = (swapped[swapped >= 0] + 1) % 4
                model(x, oracle_bands=swapped)
                assert torch.equal(before, model.ttt.last_state['W'])
        result[mode + '_finite_and_frozen'] = True
    # Unit-normalized modulated keys still have exact off-band zeros.
    masks = control.ttt.band_masks
    kk = F.normalize(torch.randn(2, 7, 16, device=dev) * masks[2], dim=-1)
    assert (kk * (1 - masks[2])).abs().max() == 0
    W = torch.randn(2, 16, 16, device=dev)
    ec, eta = torch.randn(2, 7, 16, device=dev), torch.rand(2, 7, 1, device=dev)
    active = masks[2][None, :, None]
    updated = W - 0.1 * active * W + (kk * eta).transpose(1, 2) @ (ec - kk @ W) / 7
    assert ((updated - W) * (1 - active)).abs().max() == 0
    result.update(auxiliary_detached_key_value=True, auxiliary_prefill_only=True,
                  shared_parameter_initialization_equal=True, normalized_keys_offband_zero=True,
                  inactive_bands_invariant=True, oracle_read_only=True)
    print('=== Atomic GDN diagnostic sanity ===', flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return result


def router_sanity_check(dev='cpu'):
    dev = torch.device(dev)
    torch.manual_seed(321)
    baseline = Model(64, 16, 16, 8, 8, 4, 'gdn').to(dev)
    torch.manual_seed(321)
    model = Model(64, 16, 16, 8, 8, 4, 'gdn_ofdm_router').to(dev)
    shared = dict(baseline.named_parameters())
    assert all(torch.equal(p, shared[name]) for name, p in model.named_parameters() if name in shared)
    g = torch.Generator(device=dev).manual_seed(45)
    x, y = mqar(2, 70, 4, 64, dev, g)
    model.ttt.capture_state = True; model.ttt.collect_diagnostics = True
    model.train()
    logits = diagnostic_forward(model, x, y, 4)
    route_loss = supervised_route_loss(model, x, y, 4)
    (F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100) + 0.1 * route_loss).backward()
    assert torch.isfinite(logits).all() and torch.isfinite(route_loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.ttt.router[-1].weight.grad is not None
    assert model.ttt.router[-1].weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        base = diagnostic_forward(model, x, y, 4)
        state = {k: v.clone() for k, v in model.ttt.last_state.items()}
        route = model.ttt.route_logits.clone()
        labels_changed = y.clone(); labels_changed[y != -100] = 17
        assert torch.equal(base, diagnostic_forward(model, x, labels_changed, 4))
        assert torch.equal(route, model.ttt.route_logits)
        assert torch.equal(base, diagnostic_forward(model, x, torch.full_like(y, -100), 4))
        changed = x.clone(); changed[:, 35:] = torch.randint(1, 64, (2, 35), device=dev)
        other = model(changed)
        assert all(torch.equal(state[k], model.ttt.last_state[k]) for k in state)
        assert (base[:, :35] - other[:, :35]).abs().max() < 2e-5
        changed = x.clone(); changed[:, 13:] = torch.randint(1, 64, (2, 57), device=dev)
        other = model(changed)
        assert (base[:, :13] - other[:, :13]).abs().max() < 2e-5
        assert (route[:, :13] - model.ttt.route_logits[:, :13]).abs().max() < 2e-5
        shapes = {k: tuple(v.shape) for k, v in state.items()}
        model(torch.randint(1, 64, (2, 130), device=dev))
        assert shapes == {k: tuple(v.shape) for k, v in model.ttt.last_state.items()}
        # Key-only sketch exactly equals a per-band second moment, not a KV cache.
        short = torch.randint(1, 64, (2, 64), device=dev)
        model(short)
        prev = F.pad(model.emb(short), (0, 0, 1, 0))[:, :-1]
        kk = F.normalize(model.ttt.w_k(prev), dim=-1) @ model.ttt.basis
        reference = kk[:, :8].transpose(1, 2) @ kk[:, :8] / 8
        assert (reference - model.ttt.last_state['key_gram'][:, 0]).abs().max() < 2e-5
    try:
        model(x, oracle_bands=oracle_query_bands(x, y, 4))
        raise AssertionError('learned router accepted gold band input')
    except ValueError:
        pass
    try:
        supervised_route_loss(model, x, y, 4)
        raise AssertionError('evaluation accepted supervised routing loss')
    except ValueError:
        pass
    result = {'router_shared_initialization_equal': True, 'router_gradients_finite_nonzero': True,
              'router_evaluation_label_independent': True, 'router_rejects_oracle_input': True,
              'router_auxiliary_training_only': True, 'router_and_memory_causal': True,
              'router_sketch_query_frozen': True, 'router_fast_state_constant_shape': True,
              'router_key_only_second_moment_reference': True}
    print('=== Learned routing sanity ===', flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return result


def storage_equivalence_check(dev='cpu', seeds=(0, 1, 2)):
    """Actual shared-W forward vs independent rectangular-state reference.

    No training, learned routing, residual gate, or accuracy claims. Tests the
    representation only, including blocks that cross bin/prefill boundaries.
    """
    import types
    dev = torch.device(dev)
    records = []

    def split_forward(layer, x, oracle_bands=None):
        batch, T, _ = x.shape
        prefill, rank, dk = T // 2, layer.rank, layer.d_k
        prev = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(layer.w_q(x), dim=-1) @ layer.basis
        k = F.normalize(layer.w_k(prev), dim=-1) @ layer.basis
        v = layer.w_v(x)
        eta = 1.5 * torch.sigmoid(layer.w_eta(x))
        pieces = F.normalize(q.reshape(batch, T, layer.bins, rank), dim=-1)
        states = [x.new_zeros(batch, rank, dk) for _ in range(layer.bins)]
        outputs = []
        for start in range(0, T, layer.C):
            end = min(T, start + layer.C)
            read_weights = x.new_full((batch, end-start, layer.bins), 1 / math.sqrt(layer.bins))
            if layer.mode == 'gdn_ofdm_oracle':
                labels = oracle_bands[:, start:end]
                selected = F.one_hot(labels.clamp_min(0), layer.bins).to(x.dtype)
                read_weights = torch.where((labels >= 0)[..., None], selected, read_weights)
            # Separate rectangular matrix products; never allocate a shared W.
            per_band = [pieces[:, start:end, b] @ states[b] for b in range(layer.bins)]
            outputs.append(sum(per_band[b] * read_weights[..., b:b+1] for b in range(layer.bins)))
            count = min(end, prefill) - start
            if count <= 0:
                continue
            xc = x[:, start:start+count]
            positions = torch.arange(start, start+count, device=x.device)
            bands = (positions * layer.bins // max(prefill, 1)).clamp_max(layer.bins-1)
            kc = k[:, start:start+count].reshape(batch, count, layer.bins, rank)
            ec, etac = v[:, start:start+count], eta[:, start:start+count]
            alpha = torch.sigmoid(layer.w_alpha(xc).mean(1, keepdim=True))
            for b in range(layer.bins):
                selected = (bands == b)[None, :, None]
                kb = F.normalize(kc[:, :, b] * selected, dim=-1)
                active = (bands == b).any().to(x.dtype)
                old = states[b]
                states[b] = old - alpha * active * old + (kb * etac).transpose(1, 2) @ (ec - kb @ old) / count
        layer.last_state = {'W': torch.cat([z.detach().clone() for z in states], 1)}
        return layer.out(torch.cat(outputs, 1))

    cases = ((256, 32, 4), (70, 8, 4), (130, 16, 4), (130, 16, 2))
    for dtype in (torch.float64, torch.float32):
        tolerance = 1e-9 if dtype == torch.float64 else 1e-4
        for seed in seeds:
            for T, C, bins in cases:
                for mode in ('gdn_ofdm_uniform', 'gdn_ofdm_oracle'):
                    torch.manual_seed(seed)
                    shared = Model(256, 64, 64, 16, C, 8, mode, bins).to(device=dev, dtype=dtype)
                    split = Model(256, 64, 64, 16, C, 8, mode, bins).to(device=dev, dtype=dtype)
                    split.load_state_dict(shared.state_dict())
                    split.ttt.forward = types.MethodType(split_forward, split.ttt)
                    shared.ttt.capture_state = True
                    g = torch.Generator(device=dev).manual_seed(4000 + seed)
                    x, y = mqar(2, T, 4, 256, dev, g)
                    labels = oracle_query_bands(x, y, bins) if mode == 'gdn_ofdm_oracle' else None
                    a, b = shared(x, oracle_bands=labels), split(x, oracle_bands=labels)
                    la = F.cross_entropy(a.flatten(0, 1), y.flatten(), ignore_index=-100)
                    lb = F.cross_entropy(b.flatten(0, 1), y.flatten(), ignore_index=-100)
                    la.backward(); lb.backward()
                    gradient_errors, missing = {}, []
                    split_params = dict(split.named_parameters())
                    for name, p in shared.named_parameters():
                        other = split_params[name]
                        if (p.grad is None) != (other.grad is None):
                            missing.append(name)
                        elif p.grad is not None:
                            assert torch.isfinite(p.grad).all() and torch.isfinite(other.grad).all(), name
                            gradient_errors[name] = (p.grad - other.grad).abs().max().item()
                    errors = {'logits': (a-b).abs().max().item(), 'loss': abs(la.item()-lb.item()),
                              'final_state': (shared.ttt.last_state['W']-split.ttt.last_state['W']).abs().max().item(),
                              'parameter_gradients': max(gradient_errors.values())}
                    passed = not missing and all(z <= tolerance for z in errors.values())
                    record = {'seed': seed, 'dtype': str(dtype), 'device': str(dev), 'T': T,
                              'chunk': C, 'bins': bins, 'mode': mode, 'tolerance': tolerance,
                              'errors': errors, 'gradient_errors': gradient_errors,
                              'gradient_presence_mismatches': missing, 'passed': passed,
                              'shared_value_state_elements': 64*64,
                              'split_value_state_elements': bins*(64//bins)*64}
                    records.append(record)
                    if not passed:
                        print(json.dumps(record, indent=2), flush=True)
                    del shared, split, a, b, la, lb
    result = {'protocol': 'shared 64x64 versus B independent (64/B)x64 states; identical weights and data; read before write; no optimizer',
              'scope': 'storage representation equivalence, NOT MERLIN reproduction or capacity/accuracy superiority',
              'records': records, 'passed': all(r['passed'] for r in records), 'test_count': len(records),
              'maximum_errors': {key: max(r['errors'][key] for r in records) for key in records[0]['errors']}}
    print('=== Shared vs split storage equivalence ===', flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2), flush=True)
    return result


# ---------------------------------------------------------------- dual-timescale experiments
DUAL_MODES = ('gdn_budget', 'merlin_budget', 'dual_same', 'dual_hetero',
              'dual_res_noroute', 'dual_route_noaux', 'dual_route', 'dual_evidence')


class DualTimescaleMemory(nn.Module):
    """Block-causal state controls; float32 persistent state, no token cache.

    All modes share the SAME slow projections and parameter initialization.
    Budget GDN: first 51 key/value coordinates. MERLIN-style: four 24x24
    states plus 8-dimensional key first/second moments and masses per bin.
    Dual: 16x16 and 48x48 blocks, prefix statistics (3 scalars), optionally
    a 48-element diagonal key sketch. No independent query-prior branch.
    Half-lives are in WRITE BLOCKS, not tokens. Every read precedes the block
    write. Prefix-normalized surprise at token t uses only tokens <= t.
    """
    def __init__(self, d, mode, C=32, half_fast=2.0, half_slow=64.0):
        super().__init__()
        if mode not in DUAL_MODES or C < 1 or min(half_fast, half_slow) <= 0:
            raise ValueError('Invalid dual mode, block size, or half-life')
        self.mode, self.C = mode, C
        self.half_fast, self.half_slow = half_fast, half_slow
        self.center_gdn_features = False  # Optional per-token feature centering, no persistent state.
        self.w_q, self.w_k, self.w_v = [nn.Linear(d, 64, bias=False) for _ in range(3)]
        self.w_prior = nn.Linear(64, 64, bias=False)
        self.w_eta = nn.Linear(d, 1)
        self.w_alpha = nn.Linear(d, 1)
        nn.init.zeros_(self.w_alpha.weight); nn.init.zeros_(self.w_alpha.bias)
        self.read_gate = nn.Linear(d + 2, 1)
        with torch.no_grad():
            self.read_gate.weight[:, -2:].zero_()
        self.out = nn.Linear(64, d, bias=False)
        j, f = torch.arange(64).float()[:, None], torch.arange(64).float()[None]
        basis = math.sqrt(2 / 64) * torch.cos(math.pi / 64 * (j + .5) * f)
        basis[:, 0] /= math.sqrt(2)
        self.register_buffer('basis', basis)
        self.capture_state = False
        self.last_state, self.stats = {}, {}
        self.collect_diagnostics = False
        self.aux_loss = None

    def gdn_features(self, features):
        if self.center_gdn_features:
            features = features - features.mean(-1, keepdim=True)
        return F.normalize(features, dim=-1)

    def decay(self, xc, half):
        # Bounded content adjustment keeps the selected half-life within a
        # factor exp(+/-0.5); bias=0 gives exactly the configured half-life.
        hazard = (math.log(2) / half) * torch.exp(.5 * torch.tanh(self.w_alpha(xc).mean(1)))
        return torch.exp(-hazard).unsqueeze(-1)

    @staticmethod
    def update(old, k, e, eta, decay):
        faded = old * decay
        return faded + (k * eta).transpose(1, 2) @ (e - k @ faded) / k.size(1)

    @staticmethod
    def prefix_surprise(rn, total, square, count):
        # Detached evidence statistics: auxiliary/task gradients do not flow
        # through a moving estimate of the target's own scale.
        r = rn.detach()
        n = count[:, None] + torch.arange(1, r.size(1)+1, device=r.device)[None, :, None]
        sums = total[:, None] + r.cumsum(1)
        squares = square[:, None] + r.square().cumsum(1)
        avg = sums / n
        std = (squares / n - avg.square()).clamp_min(1e-4).sqrt()
        relative = (rn - avg) / std
        return relative.clamp(-6, 6), sums[:, -1], squares[:, -1], n[:, -1]

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32:
            raise ValueError('Dual-state experiment uses float32, no AMP budget ambiguity')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T:
            raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        residual = self.mode in ('dual_res_noroute', 'dual_route_noaux', 'dual_route', 'dual_evidence')
        routed = self.mode in ('dual_route_noaux', 'dual_route', 'dual_evidence')
        evidence = self.mode == 'dual_evidence'
        self.aux_loss = x.new_zeros(())
        if residual:
            # Prior acts on the same orthogonal coordinates for every mode.
            e = v - self.w_prior(k)
            if limit and self.mode != 'dual_route_noaux':
                self.aux_loss = F.mse_loss(self.w_prior(k[:, :limit].detach()), v[:, :limit].detach())
        else:
            e = v
        if self.mode == 'gdn_budget':
            states = {'W': x.new_zeros(B, 51, 51)}
        elif self.mode == 'merlin_budget':
            states = {'W': x.new_zeros(B, 4, 24, 24),
                      'key_first': x.new_zeros(B, 4, 8),
                      'key_second': x.new_zeros(B, 4, 8, 8),
                      'mass': x.new_zeros(B, 4)}
        else:
            states = {'macro': x.new_zeros(B, 16, 16), 'micro': x.new_zeros(B, 48, 48),
                      'res_sum': x.new_zeros(B, 1), 'res_square': x.new_zeros(B, 1),
                      'res_count': x.new_zeros(B, 1)}
            if evidence:
                states['key_diagonal'] = x.new_zeros(B, 48)
        outs, diagnostics = [], {'u': [], 'eta_micro': [], 'eta_macro': [], 'gamma': [], 'residual': []}
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            xc = x[:, start:end]
            if self.mode == 'gdn_budget':
                qc = self.gdn_features(q[:, start:end, :51])
                out = F.pad(qc @ states['W'], (0, 13))
            elif self.mode == 'merlin_budget':
                qc = F.normalize(q[:, start:end, :24], dim=-1)
                qkey = F.normalize((self.w_k(xc) @ self.basis)[..., :8], dim=-1)
                mass = states['mass'][:, None].clamp_min(1e-6)
                means = torch.einsum('btd,bhd->bth', qkey, states['key_first']) / mass
                second = torch.einsum('btd,bhde,bte->bth', qkey, states['key_second'], qkey) / mass
                # Gaussian log-MGF approximation; no gold bands, soft mixture.
                scores = 4 * means + 8 * (second - means.square()).clamp_min(0)
                scores = scores.masked_fill(states['mass'][:, None] == 0, -1e4)
                weights = scores.softmax(-1)
                reads = torch.einsum('btd,bhde->bthe', qc, states['W'])
                out = F.pad((reads * weights[..., None]).sum(2), (0, 40))
            else:
                qa = F.normalize(q[:, start:end, :16], dim=-1)
                qb = F.normalize(q[:, start:end, 16:], dim=-1)
                oa, ob = qa @ states['macro'], qb @ states['micro']
                if evidence:
                    rho = (qb.square() * F.normalize(states['key_diagonal'], dim=-1)[:, None]).sum(-1, keepdim=True)
                    features = torch.cat((xc, torch.log1p(ob.norm(dim=-1, keepdim=True)), rho), -1)
                else:
                    features = torch.cat((xc, xc.new_zeros(B, end-start, 2)), -1)
                gamma = self.read_gate(features).sigmoid()
                out = torch.cat(((1-gamma)*oa, gamma*ob), -1)
                if self.collect_diagnostics:
                    diagnostics['gamma'].append(gamma.detach())
            outs.append(out @ self.basis.T)
            count = min(end, limit) - start
            if count <= 0:
                continue
            xw = xc[:, :count]
            kw, ew = k[:, start:start+count], e[:, start:start+count]
            eta = 1.5 * self.w_eta(xw).sigmoid()
            slow = self.decay(xw, self.half_slow)
            if self.mode == 'gdn_budget':
                states['W'] = self.update(states['W'], self.gdn_features(kw[..., :51]), ew[..., :51], eta, slow)
            elif self.mode == 'merlin_budget':
                # Four positional bins within the supplied write window.
                # Only known window length, never future token content or
                # query labels, determines bin assignment in either task.
                horizon = max(limit, 1)
                bands = (torch.arange(start, start+count, device=x.device)*4//horizon).clamp_max(3)
                membership = F.one_hot(bands, 4).to(x.dtype)
                kk = F.normalize(kw[..., :24], dim=-1)
                kr = F.normalize(kw[..., :8], dim=-1)
                bank = []
                for band in range(4):
                    selected = membership[:, band][None, :, None]
                    active = membership[:, band].amax()
                    dec = 1 - (1-slow)*active
                    bank.append(self.update(states['W'][:, band], kk*selected, ew[..., :24], eta, dec))
                states['W'] = torch.stack(bank, 1)
                decay = 1 - (1-slow.squeeze(-1))*membership.amax(0)[None]
                states['key_first'] = states['key_first']*decay[..., None] + torch.einsum('btd,th->bhd', kr, membership)/count
                states['key_second'] = states['key_second']*decay[..., None, None] + torch.einsum('btd,bte,th->bhde', kr, kr, membership)/count
                states['mass'] = states['mass']*decay + membership.sum(0)[None]/count
            else:
                rn = ew.norm(dim=-1, keepdim=True)
                if residual:
                    relative, total, square, n = self.prefix_surprise(rn, states['res_sum'], states['res_square'], states['res_count'])
                    states.update(res_sum=total, res_square=square, res_count=n)
                    u = relative.sigmoid()
                else:
                    u = torch.full_like(eta, .5)
                ka, kb = F.normalize(kw[..., :16], dim=-1), F.normalize(kw[..., 16:], dim=-1)
                fast = slow if self.mode == 'dual_same' else self.decay(xw, self.half_fast)
                ea, eb = eta*(1-u) if routed else eta, eta*u if routed else eta
                states['macro'] = self.update(states['macro'], ka, ew[..., :16], ea, fast)
                states['micro'] = self.update(states['micro'], kb, ew[..., 16:], eb, slow)
                if evidence:
                    states['key_diagonal'] = states['key_diagonal']*slow.squeeze(-1) + (kb.square()*eb).sum(1)/count
                if self.collect_diagnostics:
                    for name, tensor in (('u', u), ('eta_micro', eb), ('eta_macro', ea), ('residual', rn)):
                        diagnostics[name].append(tensor.detach())
        self.last_state = {name: tensor.detach().clone() for name, tensor in states.items()} if self.capture_state else {}
        self.stats = {name: torch.cat(values, 1) for name, values in diagnostics.items() if values}
        return self.out(torch.cat(outs, 1))


class DualBenchmarkModel(nn.Module):
    def __init__(self, V, d, mode, C=32, window=32, half_fast=2., half_slow=64.):
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(V, d)
        self.swa = CausalSWA(d, window)
        self.ttt = DualTimescaleMemory(d, mode, C, half_fast, half_slow)
        self.gate = nn.Linear(d, d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)
        # Fixed experiment controls: no parameters, RNG, or persistent tensor.
        self.swa_gain, self.memory_gain = 1.0, 1.0
        self.memory_rms = False  # Independent, non-affine read branch norm.
        self.memory_energy, self.memory_energy_c = False, .25
        self.memory_fixed_scale = 1.
        self.register_parameter('memory_log_scale', None)
        self.collect_readout_stats, self.readout_stats = False, {}

    def transform_memory(self, memory):
        if self.memory_energy:
            # Algebraic smooth energy normalization: finite derivative even at
            # the exactly-zero first block. Full gradients, no detached gate.
            memory = memory * torch.rsqrt(memory.square().mean(-1, keepdim=True) + self.memory_energy_c**2)
        elif self.memory_rms:
            memory = F.rms_norm(memory, (memory.size(-1),), weight=None, eps=1e-6)
        if self.memory_fixed_scale != 1.:
            memory = self.memory_fixed_scale * memory
        if self.memory_log_scale is not None:
            memory = self.memory_log_scale.exp() * memory
        return memory

    def forward(self, idx, task='mqar'):
        if task not in ('mqar', 'lm'):
            raise ValueError('Unknown task')
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        raw_memory = self.ttt(x, write_limit=limit)
        memory = self.transform_memory(raw_memory)
        local = self.swa(x)
        gate = self.gate(x).sigmoid()
        gated_memory = gate*memory
        if self.collect_readout_stats:
            chosen = slice(limit, None) if task == 'mqar' else slice(None)
            self.readout_stats = {name: float(tensor[:, chosen].detach().square().mean(-1).sqrt().mean())
                                  for name, tensor in (('raw_memory_rms', raw_memory), ('transformed_memory_rms', memory),
                                                       ('effective_memory_rms', self.memory_gain*gated_memory),
                                                       ('effective_swa_rms', self.swa_gain*local))}
            self.readout_stats['branch_gate_mean'] = float(gate[:, chosen].detach().mean())
            if self.memory_energy:
                r2 = raw_memory[:, chosen].detach().square().mean(-1)
                self.readout_stats['energy_gate_mean'] = float((r2 / (r2 + self.memory_energy_c**2)).sqrt().mean())
        # Preserve the exact original expression in the default control.
        if self.swa_gain == 1.0 and self.memory_gain == 1.0:
            hidden = x+local+gated_memory
        else:
            hidden = x+self.swa_gain*local+self.memory_gain*gated_memory
        return self.head(self.norm(hidden))


def dual_sanity_check(dev):
    checks = {}
    reference = None
    for mode in DUAL_MODES:
        torch.manual_seed(731)
        model = DualBenchmarkModel(256, 16, mode, C=8, window=8).to(dev)
        params = {n: p.detach().clone() for n, p in model.named_parameters()}
        if reference is None:
            reference = params
        assert all(torch.equal(p, reference[n]) for n, p in params.items())
        model.eval(); model.ttt.capture_state = True
        x = torch.randint(0, 256, (2, 70), device=dev)
        changed = x.clone(); changed[:, 13:] = (changed[:, 13:]+1)%256
        with torch.no_grad():
            for task in ('lm', 'mqar'):
                a = model(x, task=task); b = model(changed, task=task)
                error = (a[:, :13]-b[:, :13]).abs().max().item()
                assert error < 2e-5, (mode, task, error)
                checks[mode+'_'+task+'_causal_error'] = error
            model(x); frozen = {n:t.clone() for n,t in model.ttt.last_state.items()}
            query_changed = x.clone(); query_changed[:, 35:] = (query_changed[:, 35:]+13)%256
            model(query_changed)
            assert all(torch.equal(t, model.ttt.last_state[n]) for n,t in frozen.items()), mode
            model(x[:, :32], task='lm')
            byte_a = sum(t.numel()*t.element_size() for t in model.ttt.last_state.values())//2
            model(x, task='lm')
            byte_b = sum(t.numel()*t.element_size() for t in model.ttt.last_state.values())//2
            assert byte_a == byte_b and byte_b <= 2611*4, (mode, byte_a, byte_b)
            checks[mode+'_state_bytes'] = byte_b
        model.train(); model.zero_grad(set_to_none=True)
        loss = model(x, task='lm').square().mean() + .1*model.ttt.aux_loss
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if mode in ('dual_route', 'dual_evidence'):
            model.zero_grad(set_to_none=True); model(x, task='lm')
            model.ttt.aux_loss.backward()
            assert model.ttt.w_prior.weight.grad is not None
            assert all(p.grad is None for n,p in model.named_parameters() if 'w_prior' not in n), mode
        checks[mode+'_finite_gradients'] = True
    # Prefix normalization is invariant to both future values and batch peers.
    rn = torch.rand(2, 17, 1, device=dev)
    z = torch.zeros(2, 1, device=dev)
    a, *_ = DualTimescaleMemory.prefix_surprise(rn, z,z,z)
    changed = rn.clone(); changed[:, 9:] += 100; changed[1] += 200
    b, *_ = DualTimescaleMemory.prefix_surprise(changed, z,z,z)
    assert torch.equal(a[0, :9], b[0, :9])
    old = torch.randn(2, 48,48, device=dev)
    kk = F.normalize(torch.randn(2, 7,48, device=dev), dim=-1)
    zero = torch.zeros(2,7,1, device=dev)
    updated = DualTimescaleMemory.update(old, kk, torch.randn(2,7,48, device=dev), zero, torch.ones(2,1,1, device=dev))
    assert torch.equal(old, updated)
    checks.update(shared_slow_initialization=True, prefix_no_future_or_batch_peer_leak=True,
                  aux_only_prior_gradients=True, query_all_states_frozen=True,
                  zero_gate_zero_decay_no_change=True, state_size_independent_of_T=True)
    print('=== Dual-state sanity ===', json.dumps(checks), flush=True)
    return checks


def load_wikitext_mirror(path):
    """Fixed UTF-8 byte tokens, mirror-specific document splits, no fitting.

    Not official word-level WikiText PPL. Validation is last 10% of mirror
    TRAIN documents; mirror TEST is untouched. No extraction to filesystem.
    """
    import csv, io, tarfile
    path = Path(path)
    with tarfile.open(path) as archive:
        docs = {}
        for split in ('train', 'test'):
            name = 'wikitext-2/'+split+'.csv'
            text = archive.extractfile(name).read().decode('utf-8')
            rows = list(csv.reader(io.StringIO(text)))
            if not rows or any(len(r) != 1 for r in rows):
                raise ValueError('Unexpected WikiText mirror format')
            docs[split] = [r[0] for r in rows]
    cutoff = int(.9*len(docs['train']))
    partitions = {'train': docs['train'][:cutoff], 'valid': docs['train'][cutoff:], 'test': docs['test']}
    streams = {s: torch.tensor(list('\n'.join(rows).encode('utf-8')), dtype=torch.long) for s, rows in partitions.items()}
    metadata = {'source': 'https://s3.amazonaws.com/fast-ai-nlp/wikitext-2.tgz',
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'tokenizer': 'fixed UTF-8 bytes 0..255; no learned vocabulary; no OOV',
                'splits': 'first90% train documents / last10% validation / untouched mirror test',
                'official_wikitext_word_ppl': False,
                'documents': {s:len(rows) for s,rows in partitions.items()},
                'bytes': {s:t.numel() for s,t in streams.items()}}
    for s,t in streams.items():
        if t.numel() < 4096:
            raise ValueError('Corpus split too short: '+s)
    return streams, metadata


def dual_write_stats(x, stats):
    result = {}
    prefill = x.size(1)//2
    pos = torch.arange(prefill, device=x.device)
    previous = F.pad(x[:, :prefill], (1,0))[:, :-1]
    masks = {'background': x[:, :prefill]<16,
             'binding': (x[:, :prefill]>=16)&(previous>=16)&(pos[None]%2==1)}
    for feature in ('u', 'eta_macro', 'eta_micro', 'residual'):
        if feature in stats:
            value = stats[feature][..., 0]
            for name, mask in masks.items():
                if mask.any(): result[feature+'_'+name] = float(value[mask].mean())
    if 'eta_micro' in stats:
        result['micro_write_positive_fraction'] = float((stats['eta_micro']>0).float().mean())
        result['micro_write_above_0_1_fraction'] = float((stats['eta_micro']>.1).float().mean())
    if 'gamma' in stats:
        result['gamma_query_mean'] = float(stats['gamma'][:, prefill:].mean())
    return result


@torch.no_grad()
def dual_evaluate(model, args, dev, task, streams=None):
    model.eval(); model.ttt.collect_diagnostics = True
    result = {}
    if task == 'mqar':
        for i,(T,n) in enumerate(((256,16),(1024,16),(1024,32),(1024,64),(2048,16),(2048,32),(2048,64))):
            gen = torch.Generator(device=dev).manual_seed(15000+i)
            correct = count = 0
            for _ in range(args.eval_repeats):
                x,y = mqar(args.eval_batch,T,n,256,dev,gen)
                pred = model(x).argmax(-1); mask = y!=-100
                correct += int((pred[mask]==y[mask]).sum()); count += int(mask.sum())
            result[f'T{T}_n{n}'] = 100*correct/count
        result.update(dual_write_stats(x,model.ttt.stats))
        # No missing-key training: diagnostic only. Select a confidence
        # threshold on independent validation positives, NEVER test scores.
        scores = {}
        for split,seed in (('calibration',17001),('test',17002)):
            x,y = mqar(args.eval_batch,1024,16,256,dev,torch.Generator(device=dev).manual_seed(seed))
            mask = y!=-100
            scores[split] = model(x).softmax(-1).amax(-1)[mask]
            if split == 'test':
                absent = x.clone()
                keys = x[mask].reshape(args.eval_batch,16)
                hits = (absent[:, :512, None]==keys[:, None]).any(-1)
                absent[:, :512] = torch.where(hits, torch.ones_like(absent[:, :512]), absent[:, :512])
                scores['absent'] = model(absent).softmax(-1).amax(-1)[mask]
        threshold = torch.quantile(scores['calibration'], .05)
        pairs = scores['test'][:, None]-scores['absent'][None]
        result.update(missing_key_confidence_auroc=float((pairs>0).float().mean()+.5*(pairs==0).float().mean()),
                      missing_key_fpr=float((scores['absent']>=threshold).float().mean()),
                      present_key_tpr=float((scores['test']>=threshold).float().mean()),
                      confidence_threshold=float(threshold))
        representative = x
    else:
        for split in ('valid','test'):
            stream = streams[split][:args.lm_eval_tokens+1]
            for context in ((args.train_length,) if split=='valid' else (args.train_length,1024,2048)):
                nll, count = 0., 0
                full = (stream.numel()-1)//context
                for start in range(0,full,args.eval_batch):
                    ids = torch.arange(start,min(full,start+args.eval_batch))[:,None]*context + torch.arange(context)[None]
                    x,y = stream[ids].to(dev),stream[ids+1].to(dev)
                    logits = model(x,task='lm')
                    nll += float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum'))
                    count += y.numel()
                tail = full*context
                if tail < stream.numel()-1:
                    x,y = stream[tail:-1][None].to(dev),stream[tail+1:][None].to(dev)
                    nll += float(F.cross_entropy(model(x,task='lm').flatten(0,1),y.flatten(),reduction='sum'))
                    count += y.numel()
                average = nll/count
                result[f'{split}_T{context}_byte_nll'] = average
                result[f'{split}_T{context}_byte_ppl'] = math.exp(average)
                result[f'{split}_T{context}_bits_per_byte'] = average/math.log(2)
                result[f'{split}_T{context}_bytes_scored'] = count
        representative = streams['test'][:1024][None].to(dev)
    model.ttt.collect_diagnostics = False; model.ttt.capture_state = True
    model(representative,task=task)
    per_seq = {n:t.numel()*t.element_size()//representative.size(0) for n,t in model.ttt.last_state.items()}
    # 2611 floats = 10444B is the GDN reference cap. Any layer that intentionally
    # exceeds it must declare its own float budget, which is echoed in the audit.
    cap = int(getattr(model, 'state_float_budget', 2611))
    assert sum(per_seq.values()) <= cap*4, (sum(per_seq.values()), cap*4)
    model.ttt.capture_state = False; model.ttt.last_state.clear()
    if dev.type=='cuda': torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    for _ in range(3): model(representative,task=task)
    if dev.type=='cuda': torch.cuda.synchronize(dev)
    latency = (time.perf_counter()-start)*1000/3
    peak = torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None
    model.ttt.stats.clear()
    return result, {'bytes_per_sequence':sum(per_seq.values()), 'state_tensor_bytes':per_seq,
                    'forward_ms_per_batch':latency, 'latency_batch':representative.size(0),
                    'latency_length':representative.size(1), 'peak_eval_allocated_mib':peak}


def run_dual_experiments(args, dev):
    if args.amp:
        raise ValueError('Dual experiment fixes float32; disable --amp')
    sanity = dual_sanity_check(dev)
    target = Path(args.output).resolve()
    if args.output == str(Path(__file__).with_name('benchmark_cottt_results.json')):
        target = Path(__file__).with_name('results_dual_'+args.dual_task+'.json')
    if not target.parent.is_dir():
        raise FileNotFoundError('Output directory must already exist')
    streams, corpus = None, None
    if args.dual_task=='lm':
        if not args.lm_corpus: raise ValueError('LM requires --lm-corpus, a WikiText mirror .tgz')
        streams, corpus = load_wikitext_mirror(args.lm_corpus)
    payload = {'config':vars(args), 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'environment':{'torch':torch.__version__,'device':str(dev),'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None},
               'protocol':{'state_cap_bytes':2611*4,'budget':'COMMON UPPER BOUND, NOT EXACT EQUAL BYTES',
                           'budget_scope':'ALL persistent tensors INSIDE memory module; common SWA buffers/projections and training activations excluded; model peak memory reported separately',
                           'precision':'float32','residual_standardization':'causal per-sequence prefix; no peer or future statistics',
                           'decay_unit':'write block; half_fast/half_slow with bounded learned modulation',
                           'mqar':'prefill half writes; ALL fast state frozen in query half',
                           'lm':'continuous block-causal read-before-write; independent sampled windows; reset between windows',
                           'shared_slow_parameters':'same shapes, initialization order and count; unused prior/gate parameters included in ALL controls',
                           'mqar_missing_keys':'held-out diagnostic; untrained rejection; calibration threshold from independent positive validation set',
                           'merlin':'MERLIN-style local Gaussian moment-router control, NOT official model reproduction; four bins in supplied write window',
                           'mela':'functional same/heterogeneous dual-module controls only, NOT a Mela reproduction',
                           'query_prior':'none in ALL modes; isolates residual target from extra readout branch',
                           'multi_task_scope':'MQAR and LM are SEPARATELY TRAINED runs; architecture-level comparison, NOT joint PPL/recall of one checkpoint',
                           'scope':'small one-layer pilot, not pretrained LLM, no claim of official WikiText word PPL'}, 
               'corpus':corpus,'sanity':sanity,'results':{},'summary':{}}
    def save():
        temporary = target.with_suffix('.json.tmp')
        with temporary.open('w',encoding='utf-8') as file: json.dump(payload,file,ensure_ascii=False,indent=2)
        temporary.replace(target)
    save()
    if args.dual_sanity_only:
        return
    modes = args.dual_modes or list(DUAL_MODES)
    for mode in modes:
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = DualBenchmarkModel(256,args.d,mode,args.chunk,args.window,args.half_fast,args.half_slow).to(dev)
            optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,args.lr,total_steps=args.steps,pct_start=.1)
            generator = torch.Generator(device=dev).manual_seed(10000+seed)
            cpu_generator = torch.Generator().manual_seed(10000+seed)
            if dev.type=='cuda': torch.cuda.reset_peak_memory_stats(dev); torch.cuda.synchronize(dev)
            start, trace = time.perf_counter(), []
            for step in range(args.steps):
                if args.dual_task=='mqar':
                    n = int(torch.randint(4,25,(1,),device=dev,generator=generator))
                    x,y = mqar(args.batch_size,args.train_length,n,256,dev,generator)
                else:
                    offsets = torch.randint(0,streams['train'].numel()-args.train_length-1,(args.batch_size,),generator=cpu_generator)
                    ids = offsets[:,None]+torch.arange(args.train_length)[None]
                    x,y = streams['train'][ids].to(dev),streams['train'][ids+1].to(dev)
                model.train(); optimizer.zero_grad(set_to_none=True)
                log = step==0 or (step+1)%args.log_every==0 or step+1==args.steps
                model.ttt.collect_diagnostics = log
                logits = model(x,task=args.dual_task)
                task_loss = F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
                auxiliary = model.ttt.aux_loss
                loss = task_loss + args.prior_loss_weight*auxiliary
                if not torch.isfinite(loss): raise FloatingPointError((mode,seed,step))
                loss.backward()
                gradient = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step(); scheduler.step()
                if log:
                    record = {'step':step+1,'task_loss':float(task_loss.detach()),'prior_mse':float(auxiliary.detach()),
                              'total_loss':float(loss.detach()),'grad_norm':float(gradient)}
                    if args.dual_task=='mqar': record.update(dual_write_stats(x,model.ttt.stats))
                    trace.append(record)
                    print(f'{args.dual_task} {mode} seed={seed} step={step+1}/{args.steps} task_loss={record["task_loss"]:.4f} prior_mse={record["prior_mse"]:.4f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
            if dev.type=='cuda': torch.cuda.synchronize(dev)
            train_seconds = time.perf_counter()-start
            train_peak = torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None
            model.zero_grad(set_to_none=True)
            del optimizer,scheduler,logits,loss,task_loss,auxiliary
            if dev.type=='cuda': torch.cuda.empty_cache()
            model.ttt.collect_diagnostics = False
            metrics,audit = dual_evaluate(model,args,dev,args.dual_task,streams)
            record = {'seed':seed,'task':args.dual_task,'train_seconds':train_seconds,'peak_train_allocated_mib':train_peak,
                      'slow_parameters':sum(p.numel() for p in model.parameters()),'loss_trace':trace,
                      'metrics':metrics,'state_audit':audit}
            payload['results'].setdefault(mode,[]).append(record)
            payload['summary'][mode] = {name:{'mean':mean(r['metrics'][name] for r in payload['results'][mode]),
                                              'std':stdev(r['metrics'][name] for r in payload['results'][mode]) if len(payload['results'][mode])>1 else None}
                                        for name in metrics}
            save()
            print('DONE '+args.dual_task+' '+mode+' seed='+str(seed)+' '+json.dumps({'metrics':metrics,'state':audit}),flush=True)
            del model
            if dev.type=='cuda': torch.cuda.empty_cache()
    print('Results: '+str(target),flush=True)


def dual_diagnosis(args, dev):
    """Post-run audit plus FOUR exact training replays, not the 48-run suite.

    Original forward and optimizer are untouched. Replays save checkpoints;
    interventions alter ONLY evaluation reads, and do not prove training
    causality. All primary claims use the original completed result files.
    """
    root = Path(__file__).parent
    primary = {task: json.loads((root/('results_dual_'+task+'_600_3seeds.json')).read_text(encoding='utf-8'))
               for task in ('mqar', 'lm')}
    for payload in primary.values():
        assert sum(len(rows) for rows in payload['results'].values()) == 24
        assert all(len(rows)==3 for rows in payload['results'].values())
    summary = {}
    for mode in DUAL_MODES:
        mq, lm = primary['mqar'], primary['lm']
        records = mq['results'][mode]
        summary[mode] = {'mqar_n16':mq['summary'][mode]['T1024_n16'],
                         'mqar_n32':mq['summary'][mode]['T1024_n32'],
                         'mqar_n64':mq['summary'][mode]['T1024_n64'],
                         'lm_test_T256_byte_ppl':lm['summary'][mode]['test_T256_byte_ppl'],
                         'lm_test_T2048_byte_ppl':lm['summary'][mode]['test_T2048_byte_ppl'],
                         'mqar_seed_n16':[r['metrics']['T1024_n16'] for r in records],
                         'mqar_last_task_loss':[r['loss_trace'][-1]['task_loss'] for r in records],
                         'state_bytes':[r['state_audit']['bytes_per_sequence'] for r in records],
                         'seed_failed_to_learn_count':sum(r['metrics']['T1024_n16']<2 for r in records)}
        for key in ('u_background','u_binding','eta_micro_background','eta_micro_binding',
                    'gamma_query_mean','micro_write_positive_fraction','missing_key_confidence_auroc','missing_key_fpr'):
            if key in mq['summary'][mode]: summary[mode][key]=mq['summary'][mode][key]
    audit = {'completed_training_runs':48,'primary_source_sha_same':primary['mqar']['source_sha256']==primary['lm']['source_sha256'],
             'all_primary_states_within_cap':all(r['state_audit']['bytes_per_sequence']<=10444 for p in primary.values() for rows in p['results'].values() for r in rows),
             'all_primary_grad_norms_finite':all(math.isfinite(t['grad_norm']) for p in primary.values() for rows in p['results'].values() for r in rows for t in r['loss_trace']),
             'all_primary_slow_parameter_counts_same':len({r['slow_parameters'] for p in primary.values() for rows in p['results'].values() for r in rows})==1,
             'budget_cap_not_equal':True,'separately_trained_tasks':True,
             'byte_mirror_not_official_word_PPL':True,'test_prefix_bytes_only':32768,
             'no_memory_off_control_in_primary_LM':True,
             'no_token_incremental_fast_state_API':True,
             'latency_measurement_only_three_forwards_with_no_percentiles':True,
             'primary_checkpoints_not_saved':True,
             'not_official_MERLIN_or_Mela_reproductions':True}
    report = {'primary_summary':summary,'audit':audit,'replays':[],
              'replay_scope':'four 600-step exact-training replays for diagnosis, not new architecture comparisons; holdout read interventions only',
              'scope_limits':['Three seeds and a 600-step budget do not identify the sole root cause.',
                              'Finite gradients do not guarantee useful memory-branch gradients.',
                              'Missing-key confidence uses untrained max-softmax; not trained abstention.',
                              'Initialization sharing is not equality of active representation width.',
                              'Fixed orthogonal blocks remove cross-block interactions and also compress values.',
                              'LM and MQAR checkpoints are separate: no same-checkpoint Pareto claim.'],
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    target = Path(args.output).resolve()
    if args.output==str(root/'benchmark_cottt_results.json'):
        target = root/'results_dual_diagnosis.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    def save():
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(target)
    save()
    corpus, _ = load_wikitext_mirror(root/'wikitext-2.tgz')

    def group_gradients(model):
        groups = {}
        for name,p in model.named_parameters():
            group = ('embedding' if name.startswith('emb') else 'swa' if name.startswith('swa')
                     else 'head_norm' if name.startswith(('head','norm')) else 'branch_gate' if name.startswith('gate')
                     else 'key_query' if name.startswith(('ttt.w_k','ttt.w_q')) else 'value' if name.startswith('ttt.w_v')
                     else 'prior' if name.startswith('ttt.w_prior') else 'write_decay' if name.startswith(('ttt.w_eta','ttt.w_alpha'))
                     else 'read_gate' if name.startswith('ttt.read_gate') else 'memory_output')
            groups[group] = groups.get(group,0.) + (float(p.grad.square().sum()) if p.grad is not None else 0.)
        return {name:math.sqrt(value) for name,value in groups.items()}

    for task, mode, seed in (('mqar','gdn_budget',0),('mqar','gdn_budget',1),
                             ('mqar','dual_route',0),('lm','dual_route',0)):
        config = primary[task]['config']
        torch.manual_seed(seed)
        model = DualBenchmarkModel(256,config['d'],mode,config['chunk'],config['window'],config['half_fast'],config['half_slow']).to(dev)
        opt = torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt,config['lr'],total_steps=config['steps'],pct_start=.1)
        gen = torch.Generator(device=dev).manual_seed(10000+seed)
        cpu_gen = torch.Generator().manual_seed(10000+seed)
        traces, activation = [], {}
        def memory_hook(module, inputs, output):
            activation['memory_rms'] = float(output.detach().square().mean().sqrt())
        def emb_hook(module, inputs, output):
            activation['embedding_rms'] = float(output.detach().square().mean().sqrt())
        def swa_hook(module, inputs, output):
            activation['swa_rms'] = float(output.detach().square().mean().sqrt())
        watched = []
        t0 = time.perf_counter()
        for step in range(config['steps']):
            if task=='mqar':
                n = int(torch.randint(4,25,(1,),device=dev,generator=gen))
                x,y = mqar(config['batch_size'],config['train_length'],n,256,dev,gen)
            else:
                off = torch.randint(0,corpus['train'].numel()-config['train_length']-1,(config['batch_size'],),generator=cpu_gen)
                ids = off[:,None]+torch.arange(config['train_length'])[None]
                x,y = corpus['train'][ids].to(dev),corpus['train'][ids+1].to(dev)
            model.train(); opt.zero_grad(set_to_none=True)
            inspect = step+1 in (1,50,200,600)
            if inspect:
                watched = [model.ttt.register_forward_hook(memory_hook),model.emb.register_forward_hook(emb_hook),model.swa.register_forward_hook(swa_hook)]
            model.ttt.collect_diagnostics=inspect
            logits = model(x,task=task)
            ce = F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
            aux = model.ttt.aux_loss
            extra = {}
            if inspect and aux.requires_grad:
                p = model.ttt.w_prior.weight
                gt = torch.autograd.grad(ce,p,retain_graph=True,allow_unused=True)[0]
                ga = torch.autograd.grad(config['prior_loss_weight']*aux,p,retain_graph=True,allow_unused=True)[0]
                if gt is not None and ga is not None:
                    extra = {'prior_task_grad':float(gt.norm()),'prior_aux_grad_weighted':float(ga.norm()),
                             'prior_gradient_cosine':float((gt*ga).sum()/(gt.norm()*ga.norm()).clamp_min(1e-12))}
            total = ce+config['prior_loss_weight']*aux
            total.backward()
            if inspect:
                record = {'step':step+1,'task_loss':float(ce.detach()),'prior_mse':float(aux.detach()),
                          'activation':dict(activation),'gradient_groups_pre_clip':group_gradients(model),**extra}
                if task=='mqar': record.update(dual_write_stats(x,model.ttt.stats))
                traces.append(record)
                for hook in watched: hook.remove()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step(); sched.step()
        original = next(r for r in primary[task]['results'][mode] if r['seed']==seed)
        replay = {'task':task,'mode':mode,'seed':seed,'trace':traces,'replay_train_seconds':time.perf_counter()-t0,
                  'last_ce_difference_from_primary':abs(float(ce.detach())-original['loss_trace'][-1]['task_loss'])}
        checkpoint = root/f'diagnostic_dual_{task}_{mode}_seed{seed}.pt'
        torch.save({'model':model.state_dict(),'config':config,'task':task,'mode':mode,'seed':seed},checkpoint)
        replay['checkpoint']=str(checkpoint)
        del opt,sched,logits,total,ce,aux
        model.zero_grad(set_to_none=True); model.eval(); model.ttt.collect_diagnostics=False
        model.ttt.capture_state=True
        probe_x,_ = mqar(2,1024,16,256,dev,torch.Generator(device=dev).manual_seed(7302))
        with torch.no_grad(): model(probe_x,task=task)
        replay['state_geometry'] = {name:{'frobenius_norm_mean':float(t.norm(dim=(-2,-1)).mean()),
                                            'top_singular_to_frobenius':float((torch.linalg.svdvals(t)[...,0]/t.norm(dim=(-2,-1)).clamp_min(1e-8)).mean())}
                                    for name,t in model.ttt.last_state.items() if t.ndim==3}
        model.ttt.capture_state=False; model.ttt.last_state.clear()

        tests = [('original',1.,None),('memory_off',0.,None),('memory_gain_2',2.,None)]
        if mode.startswith('dual'):
            tests += [('equal_read_mix',1.,0.),('micro_only_read',1.,20.),('macro_only_read',1.,-20.)]
        interventions = {}
        for name,gain,gate in tests:
            hooks = []
            if gain!=1:
                hooks.append(model.ttt.register_forward_hook(lambda m,i,o,g=gain:o*g))
            if gate is not None:
                hooks.append(model.ttt.read_gate.register_forward_hook(lambda m,i,o,g=gate:torch.full_like(o,g)))
            with torch.no_grad():
                if task=='mqar':
                    gen_eval = torch.Generator(device=dev).manual_seed(15001)
                    correct,count,nll = 0,0,0.
                    for _ in range(config['eval_repeats']):
                        xx,yy = mqar(config['eval_batch'],1024,16,256,dev,gen_eval)
                        lg = model(xx); mask=yy!=-100
                        correct+=int((lg.argmax(-1)[mask]==yy[mask]).sum()); count+=int(mask.sum())
                        nll+=float(F.cross_entropy(lg[mask],yy[mask],reduction='sum'))
                    metrics={'T1024_n16':100*correct/count,'query_nll':nll/count}
                else:
                    stream=corpus['test'][:8193]; context=256; length=(stream.numel()-1)//context
                    nll,count=0.,0
                    for lo in range(0,length,8):
                        ids=torch.arange(lo,min(length,lo+8))[:,None]*context+torch.arange(context)[None]
                        xx,yy=stream[ids].to(dev),stream[ids+1].to(dev)
                        lg=model(xx,task='lm')
                        nll+=float(F.cross_entropy(lg.flatten(0,1),yy.flatten(),reduction='sum')); count+=yy.numel()
                    metrics={'test_prefix_8192_byte_nll':nll/count,'test_prefix_8192_byte_ppl':math.exp(nll/count)}
            for hook in hooks: hook.remove()
            interventions[name]=metrics
        replay['read_interventions']=interventions
        if task=='mqar':
            replay['reproduced_primary_acc']=abs(interventions['original']['T1024_n16']-original['metrics']['T1024_n16'])<1e-6
        report['replays'].append(replay); save()
        print('DIAG '+task+' '+mode+' seed='+str(seed)+' '+json.dumps(replay),flush=True)
        del model
        if dev.type=='cuda': torch.cuda.empty_cache()
    print('Diagnosis: '+str(target),flush=True)


def stability_sanity(dev):
    import importlib.util
    path = Path(__file__).with_name('benchmark_cottt.before_stability.py')
    spec = importlib.util.spec_from_file_location('stability_original',path)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    torch.manual_seed(410)
    original = old.DualBenchmarkModel(256,32,'gdn_budget',8,8).to(dev).eval()
    torch.manual_seed(410)
    model = DualBenchmarkModel(256,32,'gdn_budget',8,8).to(dev).eval()
    assert all(torch.equal(p,dict(original.named_parameters())[n]) for n,p in model.named_parameters())
    x,y = mqar(2,70,4,256,dev,torch.Generator(device=dev).manual_seed(444))
    with torch.no_grad():
        baseline_error = float((original(x)-model(x)).abs().max())
        assert baseline_error == 0
    checks = {'original_forward_max_error':baseline_error,'shared_initialization':True,'configs':{}}
    for name,swa_gain,memory_gain in (('control',1.,1.),('swa_0_1',.1,1.),('memory_4',1.,4.)):
        model.swa_gain,model.memory_gain=swa_gain,memory_gain
        model.eval(); model.ttt.capture_state=True
        changed=x.clone(); changed[:,13:]=(changed[:,13:]+1)%256
        with torch.no_grad():
            out=model(x); modified=model(changed)
            causal=float((out[:,:13]-modified[:,:13]).abs().max()); assert causal<2e-5
            model(x); state={n:t.clone() for n,t in model.ttt.last_state.items()}
            changed=x.clone();changed[:,35:]=(changed[:,35:]+1)%256
            model(changed);assert all(torch.equal(t,model.ttt.last_state[n]) for n,t in state.items())
            bytes_per_sequence=sum(t.numel()*t.element_size()//2 for t in state.values())
            assert bytes_per_sequence==10404
            xp=model.emb(x); raw=model.ttt(xp,write_limit=35)
            expected=model.head(model.norm(xp+swa_gain*model.swa(xp)+memory_gain*model.gate(xp).sigmoid()*raw))
            expression_error=float((model(x)-expected).abs().max());assert expression_error==0
        model.train();model.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100);loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        checks['configs'][name]={'causal_error':causal,'state_bytes':bytes_per_sequence,
                               'expression_error':expression_error,'frozen':True,'finite_gradients':True}
    print('=== Stability sanity === '+json.dumps(checks),flush=True)
    return checks


def run_stability(args,dev):
    configs=(('control',1.,1.),('swa_0_1',.1,1.),('memory_4',1.,4.))
    checks=stability_sanity(dev)
    target=Path(args.output).resolve()
    if args.output==str(Path(__file__).with_name('benchmark_cottt_results.json')):
        target=Path(__file__).with_name('results_gdn_stability.json')
    if not target.parent.is_dir():raise FileNotFoundError(target.parent)
    payload={'config':vars(args),'sanity':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'environment':{'torch':torch.__version__,'device':str(dev),'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else None},
             'protocol':{'model':'gdn_budget 51x51, not legacy GDN64','fast_state_bytes':10404,
                         'change':'exactly one fixed branch gain in each intervention; applied in BOTH training and evaluation',
                         'configs':{n:{'swa_gain':s,'memory_gain':m} for n,s,m in configs},
                         'same_data_optimizer_schedule':'yes; no auxiliary loss; same slow parameters and initialization',
                         'pre_registered_gains':'0.1 SWA or 4x memory; NOT tuned on test results',
                         'scope':'MQAR stability pilot, no residual routing, no LM, no proof of unique root cause',
                         'failure_indicator':'T1024_n16 <2% (descriptive threshold, not a statistical test)'},
             'results':{},'summary':{}}
    def save():
        tmp=target.with_suffix('.json.tmp');tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(target)
    save()
    if args.stability_sanity_only:return
    primary_path=Path(__file__).with_name('results_dual_mqar_600_3seeds.json')
    primary=json.loads(primary_path.read_text(encoding='utf-8')) if primary_path.exists() else None
    for name,swa_gain,memory_gain in configs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            model=DualBenchmarkModel(256,args.d,'gdn_budget',args.chunk,args.window,args.half_fast,args.half_slow).to(dev)
            model.swa_gain,model.memory_gain=swa_gain,memory_gain
            opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
            sched=torch.optim.lr_scheduler.OneCycleLR(opt,args.lr,total_steps=args.steps,pct_start=.1)
            gen=torch.Generator(device=dev).manual_seed(10000+seed)
            trace,activations=[],{}
            def capture(label):
                def hook(module,inputs,output):activations[label]=output.detach()
                return hook
            if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev);torch.cuda.synchronize(dev)
            start=time.perf_counter()
            for step in range(args.steps):
                n=int(torch.randint(4,25,(1,),device=dev,generator=gen))
                x,y=mqar(args.batch_size,args.train_length,n,256,dev,gen)
                model.train();opt.zero_grad(set_to_none=True)
                log=step==0 or (step+1)%args.log_every==0 or step+1==args.steps
                hooks=[]
                if log:
                    hooks=[model.emb.register_forward_hook(capture('emb')),model.swa.register_forward_hook(capture('swa')),
                           model.ttt.register_forward_hook(capture('memory')),model.gate.register_forward_hook(capture('gate'))]
                logits=model(x);loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
                if not torch.isfinite(loss):raise FloatingPointError((name,seed,step))
                loss.backward()
                diagnostics={}
                if log:
                    mask=y!=-100
                    rms=lambda t:float(t[mask].square().mean().sqrt())
                    gated=activations['gate'].sigmoid()*activations['memory']
                    diagnostics={'query_embedding_rms':rms(activations['emb']),
                                 'query_swa_raw_rms':rms(activations['swa']),
                                 'query_swa_effective_rms':rms(swa_gain*activations['swa']),
                                 'query_memory_raw_rms':rms(activations['memory']),
                                 'query_memory_effective_rms':rms(memory_gain*gated),
                                 'query_branch_gate_mean':float(activations['gate'].sigmoid()[mask].mean())}
                    for group,prefix in (('key_query',('ttt.w_k','ttt.w_q')),('value',('ttt.w_v',)),
                                         ('swa',('swa',)),('head_norm',('head','norm'))):
                        diagnostics['grad_'+group]=math.sqrt(sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None))
                    for hook in hooks:hook.remove()
                    activations.clear()
                grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();sched.step()
                if log:
                    record={'step':step+1,'task_loss':float(loss.detach()),'grad_norm':float(grad),**diagnostics};trace.append(record)
                    print(f'STABILITY {name} seed={seed} step={step+1}/{args.steps} loss={record["task_loss"]:.4f} swa_eff={record["query_swa_effective_rms"]:.4f} memory_eff={record["query_memory_effective_rms"]:.4f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
            if dev.type=='cuda':torch.cuda.synchronize(dev)
            seconds=time.perf_counter()-start
            train_peak=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None
            last_loss=float(loss.detach());model.zero_grad(set_to_none=True)
            del opt,sched,logits,loss
            if dev.type=='cuda':torch.cuda.empty_cache()
            # Save weights AND fixed gain config; gains are not state_dict tensors.
            checkpoint=target.parent/f'{target.stem}_{name}_seed{seed}.pt'
            torch.save({'model':model.state_dict(),'gain_config':{'swa_gain':swa_gain,'memory_gain':memory_gain},'config':vars(args),'seed':seed},checkpoint)
            metrics,audit=dual_evaluate(model,args,dev,'mqar')
            assert audit['bytes_per_sequence']==10404
            record={'seed':seed,'last_loss':last_loss,'train_seconds':seconds,'peak_train_allocated_mib':train_peak,
                    'parameters':sum(p.numel() for p in model.parameters()),'checkpoint':str(checkpoint),
                    'loss_trace':trace,'metrics':metrics,'state_audit':audit}
            if name=='control' and args.steps==600 and primary is not None:
                keys=('d','batch_size','train_length','chunk','window','lr','half_fast','half_slow','eval_batch','eval_repeats')
                if all(vars(args)[k]==primary['config'][k] for k in keys):
                    old=next((r for r in primary['results']['gdn_budget'] if r['seed']==seed),None)
                    if old is not None:
                        record['primary_reproduction']={'last_loss_abs_error':abs(last_loss-old['loss_trace'][-1]['task_loss']),
                                                       'T1024_n16_abs_error':abs(metrics['T1024_n16']-old['metrics']['T1024_n16'])}
            payload['results'].setdefault(name,[]).append(record)
            rows=payload['results'][name]
            payload['summary'][name]={'count':len(rows),'failed_seed_count':sum(r['metrics']['T1024_n16']<2 for r in rows),
                                      'metrics':{k:{'mean':mean(r['metrics'][k] for r in rows),
                                                   'std':stdev(r['metrics'][k] for r in rows) if len(rows)>1 else None} for k in metrics}}
            save();print('DONE STABILITY '+name+' seed='+str(seed)+' '+json.dumps(metrics),flush=True)
            del model
            if dev.type=='cuda':torch.cuda.empty_cache()
    print('Stability results: '+str(target),flush=True)


def distribution_summary(t):
    t = t.detach().float().flatten()
    if not t.numel():
        return {'count': 0}
    quantiles = torch.quantile(t, t.new_tensor([0., .05, .5, .95, 1.]))
    return {'count': t.numel(), 'mean': float(t.mean()), 'std': float(t.std(unbiased=False)),
            **{name: float(v) for name, v in zip(('min', 'p05', 'median', 'p95', 'max'), quantiles)}}


def key_geometry(t):
    """Separate uncentered Gram, across-token covariance, and pair cosines."""
    t = t.detach().double()
    gram = t.T @ t / max(t.size(0), 1)
    centered = t - t.mean(0, keepdim=True)
    cov = centered.T @ centered / max(t.size(0), 1)
    result = {'count': t.size(0), 'dimension': t.size(1),
              'token_mean_norm': float(t.mean(0).norm()),
              'feature_mean_abs': float(t.mean(-1).abs().mean())}
    for name, mat in (('uncentered', gram), ('centered', cov)):
        eig = torch.linalg.eigvalsh(mat).clamp_min(0)
        p = eig / eig.sum().clamp_min(1e-20)
        result[name + '_top_energy'] = float(p[-1])
        result[name + '_effective_rank'] = float(torch.exp(-(p * p.clamp_min(1e-20).log()).sum()))
    normalized = F.normalize(t, dim=-1)
    cos = normalized @ normalized.T
    mask = ~torch.eye(t.size(0), device=t.device, dtype=torch.bool)
    result['pair_cosine'] = distribution_summary(cos[mask])
    result['pair_abs_cosine_above_0_9'] = float((cos[mask].abs() > .9).double().mean()) if mask.any() else None
    return result


def matrix_geometry(t):
    s = torch.linalg.svdvals(t.detach().double())
    p = s.square() / s.square().sum(-1, keepdim=True).clamp_min(1e-20)
    return {'frobenius': distribution_summary(t.norm(dim=(-2, -1))),
            'top_singular_to_frobenius': distribution_summary(p[..., 0].sqrt()),
            'top_singular_energy_fraction': distribution_summary(p[..., 0]),
            'energy_effective_rank': distribution_summary(torch.exp(-(p * p.clamp_min(1e-20).log()).sum(-1)))}


def load_memory4_checkpoint(root, seed, dev, path=None):
    path = Path(path) if path is not None else root / f'results_gdn_stability_600_3seeds_memory_4_seed{seed}.pt'
    saved = torch.load(path, map_location=dev, weights_only=True)
    config = saved['config']
    model = DualBenchmarkModel(256, config['d'], 'gdn_budget', config['chunk'], config['window'],
                               config['half_fast'], config['half_slow']).to(dev)
    restore_memory4_readout(model, saved['gain_config'])
    model.load_state_dict(saved['model'], strict=True)
    assert model.swa_gain == 1. and model.memory_gain == 4.
    return model.eval(), config, path


@torch.no_grad()
def memory4_probe(model, dev, T=1024, batch=16):
    x, y = mqar(batch, T, 16, 256, dev, torch.Generator(device=dev).manual_seed(7302 + T))
    limit = T // 2
    layer = model.ttt
    model.ttt.capture_state = True
    logits = model(x)
    saved_state = layer.last_state['W'].clone()
    model.ttt.capture_state = False
    model.ttt.last_state.clear()
    embedded = model.emb(x)
    previous = F.pad(embedded, (0, 0, 1, 0))[:, :-1]
    raw_k = layer.w_k(previous)
    kw = F.normalize(raw_k, dim=-1) @ layer.basis
    kk = layer.gdn_features(kw[..., :51]) if hasattr(layer, 'gdn_features') else F.normalize(kw[..., :51], dim=-1)
    q = F.normalize(layer.w_q(embedded), dim=-1) @ layer.basis
    q = layer.gdn_features(q[..., :51]) if hasattr(layer, 'gdn_features') else F.normalize(q[..., :51], dim=-1)
    values = (layer.w_v(embedded) @ layer.basis)[..., :51]
    eta = 1.5 * layer.w_eta(embedded[:, :limit]).sigmoid()
    pos = torch.arange(limit, device=dev)[None]
    previous_ids = F.pad(x, (1, 0))[:, :-1]
    binding = (x[:, :limit] >= 16) & (previous_ids[:, :limit] >= 16) & (pos % 2 == 1)
    background = x[:, :limit] < 16
    state = torch.zeros_like(saved_state)
    decays, half_lives, blocks = [], [], []
    for start in range(0, limit, layer.C):
        end = min(start + layer.C, limit)
        decay = layer.decay(embedded[:, start:end], layer.half_slow)
        decays.append(decay.flatten())
        half_lives.append(math.log(2) / (-decay.flatten().log()))
        kblock, eblock, etablock = kk[:, start:end], values[:, start:end], eta[:, start:end]
        correction = (kblock * etablock).transpose(1, 2) @ (eblock - kblock @ (state * decay)) / (end - start)
        correction_norm = correction.norm(dim=(-2, -1))
        state = layer.update(state, kblock, eblock, etablock, decay)
        blocks.append({'end': end, 'alpha_mean': float((1 - decay).mean()),
                       'eta_mean': float(etablock.mean()), 'update_frobenius_mean': float(correction_norm.mean()),
                       'state_top_energy_mean': matrix_geometry(state)['top_singular_energy_fraction']['mean']})
    decays = torch.stack(decays, 1)
    mask = y != -100
    correct = logits.argmax(-1) == y
    qpos = mask.nonzero()[:, 1].reshape(batch, 16)
    query_ids = x.gather(1, qpos)
    matches = x[:, None, :limit] == query_ids[:, :, None]
    write_key_pos = matches.float().argmax(-1)
    write_value_pos = write_key_pos + 1
    ages = (limit - write_value_pos).float()
    age_acc = {}
    for band in range(4):
        selected = ((write_value_pos * 4 // limit).clamp_max(3) == band)
        cq = correct.gather(1, qpos)
        age_acc[str(band)] = {'count': int(selected.sum()),
                             'accuracy': float(cq[selected].float().mean() * 100) if selected.any() else None,
                             'age_tokens_mean': float(ages[selected].mean()) if selected.any() else None}
    binding_keys = kk[:, :limit][binding]
    aligned = q.gather(1, qpos[..., None].expand(-1, -1, 51))
    write_keys = kk.gather(1, write_value_pos[..., None].expand(-1, -1, 51))
    score = aligned @ write_keys.transpose(1, 2)
    token_emb = model.emb(torch.arange(16, 256, device=dev))
    token_keys = F.normalize(layer.w_k(token_emb), dim=-1) @ layer.basis
    token_queries = F.normalize(layer.w_q(token_emb), dim=-1) @ layer.basis
    feature = layer.gdn_features if hasattr(layer, 'gdn_features') else lambda z: F.normalize(z, dim=-1)
    token_keys, token_queries = feature(token_keys[..., :51]), feature(token_queries[..., :51])
    eta_out = {'all': distribution_summary(eta), 'background': distribution_summary(eta[..., 0][background]),
               'binding': distribution_summary(eta[..., 0][binding]),
               'sigmoid_below_0_01_fraction': float((eta / 1.5 < .01).float().mean()),
               'sigmoid_above_0_99_fraction': float((eta / 1.5 > .99).float().mean())}
    return {'T': T, 'batch': batch, 'probe_seed': 7302 + T,
            'accuracy_n16': float(correct[mask].float().mean() * 100),
            'query_nll': float(F.cross_entropy(logits[mask], y[mask])),
            'alpha_write_blocks': distribution_summary(1 - decays),
            'effective_half_life_blocks': distribution_summary(torch.cat(half_lives)),
            'decay_only_full_prefill_retention': distribution_summary(decays.prod(1)),
            'eta': eta_out, 'unique_foreground_token_key_geometry': key_geometry(token_keys),
            'binding_key_geometry': key_geometry(binding_keys),
            'first_sequence_all_prefill_key_geometry': key_geometry(kk[0, :limit]),
            'first_sequence_raw_binding_key_geometry': key_geometry(raw_k[0, :limit][binding[0]]),
            'same_token_query_key_cosine': distribution_summary((token_keys * token_queries).sum(-1)),
            'correct_binding_query_key_cosine': distribution_summary((aligned * write_keys).sum(-1)),
            # Signed argmax is NOT a validity criterion: successful models can learn q approximately -k.
            'query_key_only_top1_among_16': float((score.argmax(-1) == torch.arange(16, device=dev)[None]).float().mean() * 100),
            'query_key_absolute_top1_among_16': float((score.abs().argmax(-1) == torch.arange(16, device=dev)[None]).float().mean() * 100),
            'state_geometry': matrix_geometry(saved_state), 'state_reconstruction_max_error': float((state - saved_state).abs().max()),
            'write_position_accuracy': age_acc, 'block_trace': blocks,
            'state_bytes': saved_state.numel() * saved_state.element_size() // batch}


def seed3_gradient_probe(model, dev, T=1024, batch=16):
    """Read-only CE gradients on one held-out labeled-query probe, not training gradients."""
    model.eval()
    x, y = mqar(batch, T, 16, 256, dev, torch.Generator(device=dev).manual_seed(7302 + T))
    activations = {}
    def capture(name):
        def hook(module, inputs, output):
            activations[name] = output
        return hook
    hooks = [model.emb.register_forward_hook(capture('embedding')),
             model.ttt.register_forward_hook(capture('memory')),
             model.swa.register_forward_hook(capture('swa')),
             model.gate.register_forward_hook(capture('gate'))]
    try:
        logits = model(x)
    finally:
        for hook in hooks: hook.remove()
    mask = y != -100
    loss = F.cross_entropy(logits[mask], y[mask])
    groups = {'w_q': model.ttt.w_q, 'w_k': model.ttt.w_k, 'w_v': model.ttt.w_v,
              'swa': model.swa, 'write_eta': model.ttt.w_eta, 'branch_gate': model.gate}
    parameters = [(group, name, p) for group, module in groups.items() for name, p in module.named_parameters()]
    gradients = torch.autograd.grad(loss, [p for _, _, p in parameters], allow_unused=True)
    details, totals = {}, {group: 0. for group in groups}
    for (group, name, p), gradient in zip(parameters, gradients):
        norm = float(gradient.detach().norm()) if gradient is not None else 0.
        details[group + '.' + name] = {'gradient_norm': norm, 'parameter_norm': float(p.detach().norm()),
                                     'unused': gradient is None}
        totals[group] += norm**2
    raw = activations['memory']
    normalized = F.rms_norm(raw, (raw.size(-1),), weight=None, eps=1e-6)
    transformed = model.transform_memory(raw)
    gate = activations['gate'].sigmoid()
    effective_memory = model.memory_gain * gate * transformed
    effective_swa = model.swa_gain * activations['swa']
    def rms(t): return float(t[mask].detach().square().mean().sqrt())
    energy = {name: rms(t) for name, t in (('raw_memory', raw), ('normalized_memory', normalized),
              ('gamma_scaled_memory', transformed), ('outer_gain_memory_before_gate', model.memory_gain * transformed),
              ('effective_memory_after_gate', effective_memory), ('effective_swa', effective_swa),
              ('embedding', activations['embedding']))}
    energy['memory_to_swa_rms_ratio'] = energy['effective_memory_after_gate'] / max(energy['effective_swa'], 1e-20)
    energy['branch_gate_mean'] = float(gate[mask].detach().mean())
    with torch.no_grad():
        expected = model.head(model.norm(activations['embedding'] + effective_swa + effective_memory))
        expression_error = float((expected - logits).abs().max())
    assert expression_error == 0.
    assert all(p.grad is None for p in model.parameters()), 'Probe must not populate parameter gradients'
    return {'T': T, 'batch': batch, 'probe_seed': 7302 + T, 'query_count': int(mask.sum()),
            'query_nll': float(loss.detach()), 'accuracy_n16': float((logits.argmax(-1)[mask] == y[mask]).float().mean() * 100),
            'gradient_groups_preclip': {group: math.sqrt(value) for group, value in totals.items()},
            'parameter_gradients': details, 'query_branch_rms': energy, 'forward_expression_max_error': expression_error}


def diagnose_seed3(args, dev):
    """No training/updates: compare saved learned-gamma seeds and reconstructed initialization."""
    root = Path(__file__).parent
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_seed3_readonly_diagnosis.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError('Do not overwrite completed diagnosis: ' + str(target))
    report = {'protocol': {'training': 'NONE; autograd.grad without optimizer or parameter .grad writes',
              'configuration': 'learned_gamma025', 'probe': 'same independent T1024/n16, seed8326, batch16',
              'initial_gradient': 'reconstructed seed initialization on this probe; NOT historical step1 gradients',
              'historical_100_200_400_600_trace': 'unavailable: preceding trajectory retrieval withheld; no equivalent retrieval retry',
              'historical_trace_not_inferred': True, 'fast_state_bytes': 10404,
              'rms_scope': 'ONLY labeled query positions, global RMS over positions and features',
              'scope': 'No unique-root-cause, mathematical-saddle or SWA-monopolization proof'},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'seeds': []}
    for seed in (0, 1, 3):
        path = root / (f'results_replication_mqar_newseeds_learned_gamma025_seed{seed}.pt' if seed == 3 else
                       f'results_gated_readout_mqar_600_3seeds_learned_gamma025_seed{seed}.pt')
        file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        model, config, _ = load_memory4_checkpoint(root, seed, dev, path)
        weight_sha = tensor_state_sha256(model)
        final = seed3_gradient_probe(model, dev)
        geometry = memory4_probe(model, dev)
        assert geometry['state_bytes'] == 10404 and geometry['state_reconstruction_max_error'] == 0.
        assert tensor_state_sha256(model) == weight_sha
        assert hashlib.sha256(path.read_bytes()).hexdigest() == file_sha
        gamma = float(model.memory_log_scale.detach().exp())
        torch.manual_seed(seed)
        initial = DualBenchmarkModel(256, config['d'], 'gdn_budget', config['chunk'], config['window'],
                                     config['half_fast'], config['half_slow']).to(dev)
        configure_memory4(initial, 'learned_gamma025')
        initial_sha = tensor_state_sha256(initial)
        initial_probe = seed3_gradient_probe(initial, dev)
        initial_geometry = memory4_probe(initial, dev)
        assert tensor_state_sha256(initial) == initial_sha
        selectivity = geometry['eta']['binding']['mean'] / max(geometry['eta']['background']['mean'], 1e-20)
        row = {'seed': seed, 'checkpoint': str(path), 'checkpoint_sha256': file_sha, 'weights_unchanged': True,
               'checkpoint_file_unchanged': True, 'final_gamma': gamma, 'training_config': config,
               'final_probe': final, 'final_geometry': geometry, 'initial_probe': initial_probe,
               'initial_geometry': initial_geometry, 'eta_binding_to_background_ratio': selectivity}
        report['seeds'].append(row)
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
        print('SEED3 READONLY ' + json.dumps({'seed': seed, 'gamma': gamma, 'probe_accuracy': final['accuracy_n16'],
              'nll': final['query_nll'], 'initial_gradients': initial_probe['gradient_groups_preclip'],
              'final_gradients': final['gradient_groups_preclip'], 'energy': final['query_branch_rms'],
              'eta_background': geometry['eta']['background']['mean'], 'eta_binding': geometry['eta']['binding']['mean'],
              'selectivity': selectivity, 'alpha': geometry['alpha_write_blocks']['mean'],
              'key_rank': geometry['unique_foreground_token_key_geometry']['centered_effective_rank'],
              'W_top_energy': geometry['state_geometry']['top_singular_energy_fraction']['mean'],
              'state_bytes': geometry['state_bytes'], 'weights_unchanged': True}), flush=True)
        del model, initial
        if dev.type == 'cuda': torch.cuda.empty_cache()
    print('Read-only diagnosis: ' + str(target), flush=True)


class EarlySWADropout:
    """Training-only SWA output hook, independent RNG, no inference state/parameters."""
    def __init__(self, probability, until_step, dev, seed):
        if not 0. <= probability < 1. or until_step < 0:
            raise ValueError('Invalid SWA dropout schedule')
        self.probability, self.until_step = probability, until_step
        self.generator = torch.Generator(device=dev).manual_seed(seed)
        self.seed, self.step, self.collect = seed, 0, False
        self.last, self.active_calls = {}, 0

    def __call__(self, module, inputs, output):
        active = module.training and 1 <= self.step <= self.until_step and self.probability > 0.
        if active:
            keep = torch.rand(output.shape, device=output.device, generator=self.generator) >= self.probability
            transformed = output * keep.to(output.dtype) / (1. - self.probability)
            self.active_calls += 1
        else:
            transformed = output
        if self.collect:
            self.last = {'raw': output.detach(), 'after': transformed.detach(), 'active': active,
                         'zero_mask_fraction': float((~keep).float().mean()) if active else 0.}
        return transformed


def seed3_dropout_sanity(dev):
    """Fixed-mask causal comparison; eval identity, gradients, no changed weights/state."""
    torch.manual_seed(731)
    model = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
    configure_memory4(model, 'learned_gamma025')
    initial_sha = tensor_state_sha256(model)
    drop = EarlySWADropout(.2, 250, dev, 910003)
    hook = model.swa.register_forward_hook(drop)
    x, y = mqar(2, 70, 4, 256, dev, torch.Generator(device=dev).manual_seed(732))
    model.eval(); drop.step = 1
    rng = drop.generator.get_state().clone()
    with torch.no_grad():
        hooked = model(x)
    assert torch.equal(rng, drop.generator.get_state())
    hook.remove()
    with torch.no_grad(): expected = model(x)
    eval_error = float((hooked - expected).abs().max()); assert eval_error == 0.
    hook = model.swa.register_forward_hook(drop)
    model.train(); model.ttt.capture_state = True
    rng = drop.generator.get_state().clone()
    with torch.no_grad():
        original = model(x)
        state = {n: t.clone() for n, t in model.ttt.last_state.items()}
        changed = x.clone(); changed[:, 13:] = (changed[:, 13:] + 1) % 256
        drop.generator.set_state(rng)
        future = model(changed)
        causal_error = float((original[:, :13] - future[:, :13]).abs().max()); assert causal_error < 2e-5
        changed = x.clone(); changed[:, 35:] = (changed[:, 35:] + 1) % 256
        drop.generator.set_state(rng); model(changed)
        assert all(torch.equal(t, model.ttt.last_state[n]) for n, t in state.items())
        state_bytes = sum(t.numel() * t.element_size() // 2 for t in state.values()); assert state_bytes == 10404
    drop.step = 251; rng = drop.generator.get_state().clone()
    with torch.no_grad(): after250 = model(x)
    assert torch.equal(rng, drop.generator.get_state())
    hook.remove()
    with torch.no_grad(): identity = model(x)
    cutoff_error = float((after250 - identity).abs().max()); assert cutoff_error == 0.
    unit = nn.Identity().to(dev).train()
    probe_drop = EarlySWADropout(.2, 250, dev, 910003); probe_drop.step = 1
    ones = torch.ones(100000, device=dev, requires_grad=True)
    output = probe_drop(unit, (), ones); output.sum().backward()
    zero_fraction, mean_output = float((output == 0).float().mean()), float(output.detach().mean())
    assert abs(zero_fraction - .2) < .01 and abs(mean_output - 1.) < .02
    assert torch.equal(ones.grad, output.detach())
    model.ttt.capture_state = False; model.ttt.last_state.clear()
    model.zero_grad(set_to_none=True)
    hook = model.swa.register_forward_hook(drop); drop.step = 1
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    hook.remove(); model.zero_grad(set_to_none=True)
    assert tensor_state_sha256(model) == initial_sha
    result = {'eval_max_error': eval_error, 'cutoff_step251_max_error': cutoff_error,
              'same_mask_causal_error': causal_error, 'query_state_frozen': True, 'state_bytes': state_bytes,
              'dropout_mask_zero_fraction': zero_fraction, 'unit_output_mean': mean_output,
              'exact_mask_gradient': True, 'finite_model_gradients': True, 'weights_unchanged': True,
              'eval_and_after250_dropout_rng_unchanged': True}
    print('EARLY SWA DROPOUT SANITY ' + json.dumps(result), flush=True)
    return result


def seed3_eta_bias_sanity(dev):
    """Existing scalar bias only: initialization, causality, budget and strict restoration."""
    models = []
    for bias in (None, -2.):
        torch.manual_seed(3)
        model = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
        settings = configure_memory4(model, 'learned_gamma025')
        assert model.ttt.w_eta.bias is not None and model.ttt.w_eta.bias.numel() == 1
        if bias is not None:
            with torch.no_grad(): model.ttt.w_eta.bias.fill_(bias)
        models.append((model, settings))
    original, model = models[0][0], models[1][0]
    differences = [n for n, p in model.named_parameters() if not torch.equal(p, dict(original.named_parameters())[n])]
    assert differences == ['ttt.w_eta.bias']
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in original.parameters())
    x, y = mqar(2, 70, 4, 256, dev, torch.Generator(device=dev).manual_seed(734))
    model.eval(); model.ttt.capture_state = True
    with torch.no_grad():
        eta_original = 1.5 * original.ttt.w_eta(original.emb(x)).sigmoid()
        eta_changed = 1.5 * model.ttt.w_eta(model.emb(x)).sigmoid()
        assert torch.all(eta_changed < eta_original)
        before = model(x)
        state = {n: t.clone() for n, t in model.ttt.last_state.items()}
        changed = x.clone(); changed[:, 13:] = (changed[:, 13:] + 1) % 256
        causal_error = float((before[:, :13] - model(changed)[:, :13]).abs().max()); assert causal_error < 2e-5
        changed = x.clone(); changed[:, 35:] = (changed[:, 35:] + 1) % 256
        model(changed); assert all(torch.equal(t, model.ttt.last_state[n]) for n, t in state.items())
        state_bytes = sum(t.numel() * t.element_size() // 2 for t in state.values()); assert state_bytes == 10404
        clone = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
        restore_memory4_readout(clone, models[1][1]); clone.load_state_dict(model.state_dict(), strict=True)
        clone.eval(); restoration_error = float((clone(x) - before).abs().max()); assert restoration_error == 0.
    model.ttt.capture_state = False; model.ttt.last_state.clear()
    model.train(); model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100); loss.backward()
    assert model.ttt.w_eta.bias.grad is not None and torch.isfinite(model.ttt.w_eta.bias.grad)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    result = {'only_changed_parameters': differences, 'extra_slow_parameters': 0, 'state_bytes': state_bytes,
              'initial_eta_original': float(eta_original.mean()), 'initial_eta_bias_minus2': float(eta_changed.mean()),
              'all_token_eta_lower': True, 'causal_error': causal_error, 'query_state_frozen': True,
              'strict_restore_max_error': restoration_error, 'finite_gradients': True}
    print('SEED3 ETA BIAS SANITY ' + json.dumps(result), flush=True)
    return result


def run_seed3_projection_lr(args, dev):
    """Paired seed3, ONE intervention: projection LR, early dropout OR eta bias."""
    dropout_mode = bool(getattr(args, 'seed3_swa_dropout', False))
    bias_mode = bool(getattr(args, 'seed3_eta_bias', False))
    root = Path(__file__).parent
    old_path = root / 'results_replication_mqar_newseeds_learned_gamma025_seed3.pt'
    old_file_sha = hashlib.sha256(old_path.read_bytes()).hexdigest()
    saved = torch.load(old_path, map_location='cpu', weights_only=True)
    config = dict(saved['config'])
    assert config['steps'] == 600
    torch.set_num_threads(config['threads'])
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json':
        target = root / ('results_seed3_eta_bias.json' if bias_mode else
                         'results_seed3_swa_dropout.json' if dropout_mode else 'results_seed3_projection_lr.json')
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError('Do not overwrite previous intervention: ' + str(target))
    report = {'protocol': {'seed': 3, 'configuration': 'learned_gamma025', 'steps': 600,
              'single_change': 'only ttt.w_q/w_k/w_v learning rates x1.5 including OneCycle min/max/final',
              'base_max_lr': config['lr'], 'projection_max_lr': 1.5 * config['lr'],
              'AdamW_weight_decay': .01, 'clip_norm': 1., 'fast_state_bytes': 10404,
              'data_seed': 10003, 'no_dropout_routing_aux_or_decay_changes': True,
              'logging': 'new paired replays, NOT extracted historical trajectories',
              'evaluation': 'same independent validation and held-out test, repeats8; no test-based intervention tuning',
              'scope': 'one targeted seed; not proof of reliability or LM safety'},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'results': {}}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    if dropout_mode:
        report['protocol'].update(single_change='elementwise inverted SWA output dropout p=.2 ONLY steps1..250',
                                 projection_max_lr=config['lr'], no_dropout_routing_aux_or_decay_changes=False,
                                 no_lr_eta_init_decay_routing_aux_changes=True, dropout_probability=.2,
                                 dropout_until_step=250, dropout_seed=910003,
                                 dropout_rng='independent generator; never consumes data or model-init RNG',
                                 evaluation_dropout='NONE; hook removed after training',
                                 validation_repair_threshold_n16=95.)
        report['sanity'] = seed3_dropout_sanity(dev)
    if bias_mode:
        report['protocol'].update(single_change='ONLY existing ttt.w_eta.bias initialization set to -2.0',
                                 projection_max_lr=config['lr'], no_dropout_routing_aux_or_decay_changes=True,
                                 no_lr_swa_alpha_or_aux_changes=True, eta_bias_init=-2.,
                                 extra_slow_parameters=0, evaluation_dropout='NONE',
                                 validation_repair_threshold_n16=95.)
        report['sanity'] = seed3_eta_bias_sanity(dev)
    initial_sha, initial_parameters = None, None
    cases = (('control', 1.), ('eta_bias_minus2', 1.)) if bias_mode else (
        (('control', 1.), ('swa_dropout02_early250', 1.)) if dropout_mode else (('control', 1.), ('projection_lr15', 1.5)))
    for name, multiplier in cases:
        torch.manual_seed(3)
        model = DualBenchmarkModel(256, config['d'], 'gdn_budget', config['chunk'], config['window'],
                                   config['half_fast'], config['half_slow']).to(dev)
        settings = configure_memory4(model, 'learned_gamma025')
        base_initial_sha = tensor_state_sha256(model)
        if initial_parameters is None:
            initial_parameters = {n: p.detach().clone() for n, p in model.named_parameters()}
        if initial_sha is None: initial_sha = base_initial_sha
        assert base_initial_sha == initial_sha
        if bias_mode and name != 'control':
            assert model.ttt.w_eta.bias is not None and model.ttt.w_eta.bias.numel() == 1
            with torch.no_grad(): model.ttt.w_eta.bias.fill_(-2.)
        initial_changed_parameters = [n for n, p in model.named_parameters() if not torch.equal(p, initial_parameters[n])]
        assert initial_changed_parameters == (['ttt.w_eta.bias'] if bias_mode and name != 'control' else [])
        current_sha = tensor_state_sha256(model)
        settings['eta_bias_init'] = float(model.ttt.w_eta.bias.detach())
        if multiplier == 1.:
            optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=.01)
            max_lr = config['lr']
        else:
            projections, others = [], []
            for pn, p in model.named_parameters():
                (projections if pn.startswith(('ttt.w_q.', 'ttt.w_k.', 'ttt.w_v.')) else others).append(p)
            assert len(projections) == 3
            optimizer = torch.optim.AdamW([{'params': projections, 'lr': config['lr'] * multiplier},
                                           {'params': others, 'lr': config['lr']}], weight_decay=.01)
            max_lr = [config['lr'] * multiplier, config['lr']]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr, total_steps=600, pct_start=.1)
        gen = torch.Generator(device=dev).manual_seed(10003)
        data_sha, trace = hashlib.sha256(), []
        lr_sha = hashlib.sha256()
        dropout, dropout_hook = None, None
        if dropout_mode or bias_mode:
            dropout = EarlySWADropout(.2 if dropout_mode and name != 'control' else 0., 250, dev, 910003)
            dropout_hook = model.swa.register_forward_hook(dropout)
        lr_ratio_max_error = 0.
        start = time.perf_counter()
        for step in range(600):
            n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
            x, y = mqar(config['batch_size'], config['train_length'], n, 256, dev, gen)
            data_sha.update(x.cpu().contiguous().numpy().tobytes()); data_sha.update(y.cpu().contiguous().numpy().tobytes())
            model.train(); optimizer.zero_grad(set_to_none=True)
            log = step == 0 or (step + 1) % 50 == 0 or step == 599 or (dropout_mode and step + 1 in (249, 251))
            model.collect_readout_stats = log
            if dropout is not None:
                dropout.step, dropout.collect = step + 1, log
                model.ttt.capture_state = log
            lrs = [group['lr'] for group in optimizer.param_groups]
            lr_sha.update(json.dumps(lrs).encode('ascii'))
            if multiplier != 1.:
                lr_ratio_max_error = max(lr_ratio_max_error, abs(lrs[0] / lrs[1] - multiplier))
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            if not torch.isfinite(loss): raise FloatingPointError((name, step))
            loss.backward()
            gradients = {}
            if log:
                for group, module in (('w_q', model.ttt.w_q), ('w_k', model.ttt.w_k), ('w_v', model.ttt.w_v),
                                      ('swa', model.swa), ('write_eta', model.ttt.w_eta)):
                    gradients[group] = math.sqrt(sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None))
            dropout_stats = {}
            if log and dropout is not None:
                mask = y != -100
                rms = lambda t: float(t[mask].square().mean().sqrt())
                with torch.no_grad():
                    emb = model.emb(x[:, :config['train_length']//2])
                    eta = 1.5 * model.ttt.w_eta(emb).sigmoid()[..., 0]
                    previous_ids = F.pad(x, (1, 0))[:, :-1]
                    pos = torch.arange(eta.size(1), device=dev)[None]
                    binding = (x[:, :eta.size(1)] >= 16) & (previous_ids[:, :eta.size(1)] >= 16) & (pos % 2 == 1)
                    background = x[:, :eta.size(1)] < 16
                    alpha = torch.cat([(1. - model.ttt.decay(emb[:, lo:lo+model.ttt.C], model.ttt.half_slow)).flatten()
                                       for lo in range(0, emb.size(1), model.ttt.C)])
                    w = model.ttt.last_state['W']
                    dropout_stats = {'active': dropout.last['active'], 'mask_zero_fraction': dropout.last['zero_mask_fraction'],
                                     'labeled_query_swa_raw_rms': rms(dropout.last['raw']),
                                     'labeled_query_swa_after_dropout_rms': rms(dropout.last['after']),
                                     'eta_background_preupdate': float(eta[background].mean()),
                                     'eta_binding_preupdate': float(eta[binding].mean()),
                                     'eta_binding_to_background_ratio': float(eta[binding].mean() / eta[background].mean().clamp_min(1e-20)),
                                     'eta_bias_preupdate': float(model.ttt.w_eta.bias.detach()),
                                     'alpha_preupdate': float(alpha.mean()),
                                     'W_top_energy_preupdate': matrix_geometry(w)['top_singular_energy_fraction']['mean'],
                                     'state_bytes': w.numel() * w.element_size() // x.size(0)}
                    assert dropout_stats['state_bytes'] == 10404
                dropout.last.clear(); model.ttt.last_state.clear()
            gradient = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            if log:
                row = {'step': step + 1, 'task_loss': float(loss.detach()), 'learning_rates_used': lrs,
                       'gradient_groups_preclip': gradients, 'total_grad_preclip': float(gradient),
                       'query_half_readout_preupdate': dict(model.readout_stats),
                       'gamma_postupdate': float(model.memory_log_scale.detach().exp()),
                       ('write_diagnostics' if bias_mode else 'swa_dropout'): dropout_stats}
                trace.append(row)
                if dropout_mode or bias_mode:
                    print(('SEED3 ETA BIAS ' if bias_mode else 'SEED3 DROPOUT ') + name + ' ' + json.dumps({'step': step+1, 'loss': row['task_loss'],
                          'gamma': row['gamma_postupdate'], 'gradients': gradients, 'diagnostics': dropout_stats}), flush=True)
                else:
                    print('SEED3 LR ' + name + ' ' + json.dumps(row), flush=True)
        if dropout_hook is not None:
            dropout_hook.remove(); dropout.last.clear()
        model.ttt.capture_state = False; model.ttt.last_state.clear()
        if dev.type == 'cuda': torch.cuda.synchronize(dev)
        seconds, last_loss = time.perf_counter() - start, float(loss.detach())
        model.zero_grad(set_to_none=True); model.collect_readout_stats = False; model.readout_stats.clear()
        del optimizer, scheduler, logits, loss
        assert lr_ratio_max_error < 1e-12
        reproduction = None
        if name == 'control':
            reproduction = max(float((tensor.detach().cpu() - saved['model'][pn]).abs().max())
                               for pn, tensor in model.state_dict().items())
            assert reproduction == 0., ('Control must exactly reproduce saved seed3 weights', reproduction)
        settings['gamma_final'] = float(model.memory_log_scale.detach().exp())
        checkpoint = target.parent / (target.stem + '_' + name + '_seed3.pt')
        if checkpoint.exists(): raise FileExistsError(checkpoint)
        torch.save({'model': model.state_dict(), 'gain_config': settings, 'config': config, 'seed': 3,
                    'intervention': name, 'projection_lr_multiplier': multiplier,
                    'training_swa_dropout': {'probability': dropout.probability if dropout is not None else 0.,
                                            'until_step': 250, 'seed': 910003, 'evaluation': 'disabled'}}, checkpoint)
        evaluation = argparse.Namespace(**config); evaluation.eval_repeats = 8
        validation = memory4_validation(model, dev, config['eval_batch'], 8)
        metrics, audit = dual_evaluate(model, evaluation, dev, 'mqar')
        assert audit['bytes_per_sequence'] == 10404
        final_probe = seed3_gradient_probe(model, dev)
        geometry = memory4_probe(model, dev)
        assert geometry['state_reconstruction_max_error'] == 0.
        row = {'seed': 3, 'projection_lr_multiplier': multiplier, 'initial_weights_sha256': current_sha,
               'base_initial_weights_sha256': base_initial_sha, 'initial_changed_parameters': initial_changed_parameters,
               'slow_parameters': sum(p.numel() for p in model.parameters()),
               'training_data_sha256': data_sha.hexdigest(), 'learning_rate_sha256': lr_sha.hexdigest(),
               'lr_ratio_max_error': lr_ratio_max_error,
               'swa_dropout_active_steps': dropout.active_calls if dropout is not None else 0,
               'control_saved_weights_max_error': reproduction, 'last_loss': last_loss, 'loss_trace': trace,
               'train_seconds': seconds, 'checkpoint': str(checkpoint), 'settings': settings,
               'validation': validation, 'metrics': metrics, 'state_audit': audit,
               'final_probe': final_probe, 'final_geometry': geometry}
        report['results'][name] = row
        if name != 'control':
            assert row['training_data_sha256'] == report['results']['control']['training_data_sha256']
            report['same_all_training_data'] = True
            if dropout_mode or bias_mode:
                assert row['learning_rate_sha256'] == report['results']['control']['learning_rate_sha256']
                assert row['swa_dropout_active_steps'] == (250 if dropout_mode else 0)
                assert row['slow_parameters'] == report['results']['control']['slow_parameters']
                report['same_all_learning_rates'] = True
                report['same_slow_parameter_count'] = True
            if bias_mode:
                assert row['initial_changed_parameters'] == ['ttt.w_eta.bias']
                report['only_initial_eta_bias_changed'] = True
            report['validated_repair'] = validation['validation_n16'] >= 95.
            report['no_expansion_unless_repaired'] = True
        save()
        print(('DONE SEED3 ETA BIAS ' if bias_mode else 'DONE SEED3 DROPOUT ' if dropout_mode else 'DONE SEED3 LR ') + json.dumps({'name': name, 'last_loss': last_loss, 'gamma': settings['gamma_final'],
              'validation_n16': validation['validation_n16'], 'T1024_n16': metrics['T1024_n16'],
              'T2048_n64': metrics['T2048_n64'], 'state_bytes': audit['bytes_per_sequence'],
              'control_weights_error': reproduction}), flush=True)
        del model
        if dev.type == 'cuda': torch.cuda.empty_cache()
    assert hashlib.sha256(old_path.read_bytes()).hexdigest() == old_file_sha
    report['original_checkpoint_file_unchanged'] = True
    save()
    print(('Seed3 eta-bias result: ' if bias_mode else 'Seed3 early-SWA-dropout result: ' if dropout_mode else 'Seed3 projection-LR result: ') + str(target), flush=True)


def diagnose_memory4(args, dev):
    root = Path(__file__).parent
    primary = json.loads((root / 'results_gdn_stability_600_3seeds.json').read_text(encoding='utf-8'))
    if args.memory4_diagnose_results:
        source = json.loads(Path(args.memory4_diagnose_results).read_text(encoding='utf-8'))
        cases = [(name, row) for name, rows in source['results'].items() for row in rows]
    else:
        cases = [('memory_4', row) for row in primary['results']['memory_4']]
    report = {'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'protocol': {'training': 'NONE: saved checkpoint reads only', 'same_probe_for_all_seeds': True,
                           'decay': '1-exp[-ln(2)/half_slow * exp(0.5*tanh(mean(w_alpha(x))))]',
                           'alpha_initial_bias0': 1 - math.exp(-math.log(2) / 64),
                           'alpha_initial_bias_minus3': 1 - math.exp(-math.log(2) / 64 * math.exp(.5 * math.tanh(-3))),
                           'half_initial_bias_minus3': 64 * math.exp(-.5 * math.tanh(-3)),
                           'decay_retention_excludes_delta_overwrite': True,
                           'geometry': 'uncentered Gram, across-token centered covariance, W singular energy separately',
                           'probe_accuracy_not_primary_test_accuracy': True}, 'seeds': []}
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_memory4_checkpoint_diagnosis.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    for name, original in cases:
        seed = original['seed']
        model, config, path = load_memory4_checkpoint(root, seed, dev, original.get('checkpoint') if args.memory4_diagnose_results else None)
        metrics, audit = dual_evaluate(model, argparse.Namespace(**config), dev, 'mqar')
        error = max(abs(metrics[key] - original['metrics'][key]) for key in metrics if key.startswith('T'))
        assert error == 0., (name, seed, error)
        row = {'seed': seed, 'intervention': name, 'checkpoint': str(path),
               'restored_gains': {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain,
                                  'center_gdn_features': model.ttt.center_gdn_features, 'memory_rms': model.memory_rms},
               'primary_accuracy_max_error': error, 'primary_metrics': metrics, 'state_audit': audit,
               'trained_alpha_weight_norm': float(model.ttt.w_alpha.weight.detach().norm()),
               'trained_alpha_bias': float(model.ttt.w_alpha.bias.detach()),
               'probes': [memory4_probe(model, dev, T) for T in (256, 1024, 2048)]}
        report['seeds'].append(row)
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'); temporary.replace(target)
        p = row['probes'][1]
        print('CHECKPOINT DIAG ' + json.dumps({'intervention': name, 'seed': seed, 'reproduction_error': error,
              'primary_n16': metrics['T1024_n16'], 'alpha': p['alpha_write_blocks']['mean'],
              'eta': p['eta']['all']['mean'], 'binding_eta': p['eta']['binding']['mean'],
              'key_cov_top': p['unique_foreground_token_key_geometry']['centered_top_energy'],
              'key_cov_rank': p['unique_foreground_token_key_geometry']['centered_effective_rank'],
              'W_top_energy': p['state_geometry']['top_singular_energy_fraction']['mean'],
              'query_key_top1': p['query_key_only_top1_among_16']}), flush=True)
        del model
    print('Checkpoint diagnosis: ' + str(target), flush=True)


MEMORY4_CONTROLS = ('memory_4', 'slow_bias_minus3', 'center_qk', 'memory_rms', 'center_qk_memory_rms', 'control',
                    'energy_c025', 'learned_gamma025', 'fixed_gamma025')


def configure_memory4(model, name):
    if name not in MEMORY4_CONTROLS:
        raise ValueError(name)
    model.swa_gain, model.memory_gain = 1., (1. if name == 'control' else 4.)
    model.ttt.center_gdn_features = name in ('center_qk', 'center_qk_memory_rms')
    model.memory_rms = name in ('memory_rms', 'center_qk_memory_rms', 'learned_gamma025', 'fixed_gamma025')
    model.memory_energy, model.memory_energy_c = name == 'energy_c025', .25
    model.memory_fixed_scale = .25 if name == 'fixed_gamma025' else 1.
    if name == 'learned_gamma025':
        model.memory_log_scale = nn.Parameter(model.emb.weight.new_tensor(math.log(.25)))
    if name == 'slow_bias_minus3':
        with torch.no_grad(): model.ttt.w_alpha.bias.fill_(-3.)
    return {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain, 'center_gdn_features': model.ttt.center_gdn_features,
            'memory_rms': model.memory_rms, 'memory_energy': model.memory_energy, 'energy_c': model.memory_energy_c,
            'memory_fixed_scale': model.memory_fixed_scale, 'learned_scale': model.memory_log_scale is not None,
            'gamma_init': .25 if name in ('fixed_gamma025', 'learned_gamma025') else 1.,
            'alpha_bias_init': -3. if name == 'slow_bias_minus3' else 0.}


def restore_memory4_readout(model, settings):
    model.swa_gain, model.memory_gain = settings['swa_gain'], settings['memory_gain']
    model.ttt.center_gdn_features = settings.get('center_gdn_features', False)
    model.memory_rms = settings.get('memory_rms', False)
    model.memory_energy = settings.get('memory_energy', False)
    model.memory_energy_c = settings.get('energy_c', .25)
    model.memory_fixed_scale = settings.get('memory_fixed_scale', 1.)
    if settings.get('learned_scale', False):
        model.memory_log_scale = nn.Parameter(model.emb.weight.new_tensor(math.log(settings.get('gamma_init', .25))))


def memory4_intervention_sanity(dev):
    checks = {'regression': stability_sanity(dev), 'controls': {}}
    reference = None
    for name in MEMORY4_CONTROLS:
        torch.manual_seed(920)
        model = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
        if reference is None: reference = {n: p.detach().clone() for n, p in model.named_parameters()}
        settings = configure_memory4(model, name)
        assert all(torch.equal(p, reference[n]) for n, p in model.named_parameters()
                   if n != 'memory_log_scale' and not (name == 'slow_bias_minus3' and n == 'ttt.w_alpha.bias'))
        x, y = mqar(2, 70, 4, 256, dev, torch.Generator(device=dev).manual_seed(921))
        model.eval(); model.ttt.capture_state = True
        with torch.no_grad():
            out = model(x)
            changed = x.clone(); changed[:, 13:] = (changed[:, 13:] + 1) % 256
            error = float((out[:, :13] - model(changed)[:, :13]).abs().max())
            assert error < 2e-5
            lm_out = model(x, task='lm')
            lm_error = float((lm_out[:, :13] - model(changed, task='lm')[:, :13]).abs().max())
            assert lm_error < 2e-5
            model(x); state = {n: t.clone() for n, t in model.ttt.last_state.items()}
            changed = x.clone(); changed[:, 35:] = (changed[:, 35:] + 1) % 256
            model(changed)
            assert all(torch.equal(t, model.ttt.last_state[n]) for n, t in state.items())
            assert sum(t.numel() * t.element_size() // 2 for t in state.values()) == 10404
            z = torch.zeros(2, 3, 32, device=dev)
            assert torch.equal(z, F.rms_norm(z, (32,), weight=None, eps=1e-6))
            if model.ttt.center_gdn_features:
                features = model.ttt.gdn_features(torch.randn(2, 3, 51, device=dev))
                assert float(features.mean(-1).abs().max()) < 1e-6
            alpha = float((1 - model.ttt.decay(model.emb(x[:, :8]), 64)).mean())
        z = torch.zeros(2, 3, 32, device=dev, requires_grad=True)
        zero_out = model.transform_memory(z)
        assert torch.equal(zero_out, torch.zeros_like(zero_out))
        zero_out.sum().backward()
        assert torch.isfinite(z.grad).all()
        model.zero_grad(set_to_none=True)
        clone = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
        restore_memory4_readout(clone, settings)
        clone.load_state_dict(model.state_dict(), strict=True)
        clone.eval()
        with torch.no_grad():
            restore_error = max(float((clone(x, task=task) - model(x, task=task)).abs().max()) for task in ('mqar', 'lm'))
            assert restore_error == 0.
        model.train(); model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if model.memory_log_scale is not None:
            assert model.memory_log_scale.grad is not None and torch.isfinite(model.memory_log_scale.grad)
        checks['controls'][name] = {'settings': settings, 'causal_error': error, 'lm_causal_error': lm_error, 'state_bytes': 10404,
                                   'initial_alpha': alpha, 'finite_gradients': True, 'zero_signal_finite_gradient': True,
                                   'restore_max_error': restore_error, 'extra_slow_parameters': int(name == 'learned_gamma025'),
                                   'slow_parameters': sum(p.numel() for p in model.parameters())}
    base_count = sum(t.numel() for t in reference.values())
    assert all(r['slow_parameters'] == base_count + r['extra_slow_parameters'] for r in checks['controls'].values())
    return checks


@torch.no_grad()
def memory4_validation(model, dev, batch=16, repeats=2):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(44071)
    correct = count = 0
    loss = 0.
    for _ in range(repeats):
        x, y = mqar(batch, 1024, 16, 256, dev, gen)
        lg = model(x); mask = y != -100
        correct += int((lg.argmax(-1)[mask] == y[mask]).sum()); count += int(mask.sum())
        loss += float(F.cross_entropy(lg[mask], y[mask], reduction='sum'))
    return {'validation_n16': 100 * correct / count, 'validation_query_nll': loss / count,
            'seed': 44071, 'count': count}


def run_memory4_interventions(args, dev):
    root = Path(__file__).parent
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_memory4_interventions.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    checks = memory4_intervention_sanity(dev)
    task = args.memory4_task
    streams, corpus = None, None
    if task == 'lm':
        if not args.lm_corpus: raise ValueError('LM needs a local WikiText-2 byte mirror')
        streams, corpus = load_wikitext_mirror(args.lm_corpus)
    payload = {'config': vars(args), 'sanity': checks, 'results': {}, 'corpus': corpus,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'protocol': {'base': 'memory4 GDN51; gains active in train and eval',
                            'training': 'from scratch, same seeded data, AdamW and OneCycle schedule',
                            'state_bytes': 10404, 'slow_parameter_change': 'learned_gamma025 adds exactly ONE scalar; all other controls unchanged',
                            'energy': 'o / sqrt(mean(o^2)+c^2), c=.25 fixed BEFORE experiments; full gradients, finite at zero',
                            'energy_gain': 'weak signal amplification <=4 before the existing outer memory_gain4; no test tuning',
                            'gamma': 'RMSNorm times exp(log_gamma), gamma_init=.25, positive scalar; fixed_gamma025 isolates initialization from learning',
                            'center': 'per-token mean across 51 DCT coordinates; BOTH keys and queries; not across-token whitening',
                            'rms': 'non-affine independent memory output RMSNorm eps=1e-6, before branch gate',
                            'bias': 'half-life hazard modulation, NOT sigmoid alpha; initial half approximately105 blocks',
                            'combination': 'center_qk_memory_rms is TWO changes, interaction test, not single-variable',
                            'selection': 'independent MQAR validation seed44071 or held-out LM validation documents; test metrics exploratory',
                            'task': task, 'no_residual_routing_or_auxiliary': True,
                            'lm': f'separately trained byte models, same mirror/splits and first{args.lm_eval_tokens} byte evaluation; resets between windows',
                            'scope': 'small one-layer pilot; no official word PPL or joint-checkpoint multi-task claim'}}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    if args.memory4_intervention_sanity_only:
        print('Intervention sanity: ' + str(target), flush=True); return
    primary = json.loads((root / 'results_gdn_stability_600_3seeds.json').read_text(encoding='utf-8'))
    for name in args.intervention_configs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = DualBenchmarkModel(256, args.d, 'gdn_budget', args.chunk, args.window, args.half_fast, args.half_slow).to(dev)
            settings = configure_memory4(model, name)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
            gen = torch.Generator(device=dev).manual_seed(10000 + seed)
            cpu_gen = torch.Generator().manual_seed(10000 + seed)
            if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(dev); torch.cuda.synchronize(dev)
            start, trace = time.perf_counter(), []
            for step in range(args.steps):
                if task == 'mqar':
                    n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
                    x, y = mqar(args.batch_size, args.train_length, n, 256, dev, gen)
                else:
                    offsets = torch.randint(0, streams['train'].numel() - args.train_length - 1,
                                            (args.batch_size,), generator=cpu_gen)
                    ids = offsets[:, None] + torch.arange(args.train_length)[None]
                    x, y = streams['train'][ids].to(dev), streams['train'][ids + 1].to(dev)
                model.train(); opt.zero_grad(set_to_none=True)
                log = step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps
                model.collect_readout_stats = log
                logits = model(x, task=task)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                if not torch.isfinite(loss): raise FloatingPointError((name, seed, step))
                loss.backward()
                gradients = {}
                if log:
                    for group, prefix in (('key_query', ('ttt.w_k', 'ttt.w_q')), ('value', ('ttt.w_v',)), ('swa', ('swa',))):
                        gradients[group] = math.sqrt(sum(float(p.grad.square().sum()) for pn, p in model.named_parameters()
                                                         if pn.startswith(prefix) and p.grad is not None))
                grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step(); sched.step()
                if log:
                    trace.append({'step': step + 1, 'task_loss': float(loss.detach()), 'grad_norm': float(grad),
                                  'gradient_groups_preclip': gradients, 'readout': dict(model.readout_stats),
                                  'gamma': float(model.memory_log_scale.detach().exp()) if model.memory_log_scale is not None else model.memory_fixed_scale})
                    print(f'INTERVENTION {name} seed={seed} step={step+1}/{args.steps} loss={float(loss.detach()):.4f} elapsed={time.perf_counter()-start:.1f}s', flush=True)
            if dev.type == 'cuda': torch.cuda.synchronize(dev)
            seconds = time.perf_counter() - start
            last_loss = float(loss.detach())
            train_peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None
            model.zero_grad(set_to_none=True); del opt, sched, logits, loss
            model.collect_readout_stats = False; model.readout_stats.clear()
            settings['gamma_final'] = float(model.memory_log_scale.detach().exp()) if model.memory_log_scale is not None else model.memory_fixed_scale
            if dev.type == 'cuda': torch.cuda.empty_cache()
            path = target.parent / f'{target.stem}_{name}_seed{seed}.pt'
            torch.save({'model': model.state_dict(), 'gain_config': settings, 'config': vars(args), 'seed': seed,
                        'intervention': name}, path)
            validation = memory4_validation(model, dev, args.eval_batch, args.eval_repeats) if task == 'mqar' else {}
            metrics, audit = dual_evaluate(model, args, dev, task, streams)
            assert audit['bytes_per_sequence'] == 10404
            record = {'seed': seed, 'task': task, 'settings': settings, 'last_loss': last_loss, 'loss_trace': trace,
                      'train_seconds': seconds, 'peak_train_allocated_mib': train_peak,
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'checkpoint': str(path), 'validation': validation, 'metrics': metrics, 'state_audit': audit}
            if task == 'mqar' and name == 'memory_4' and args.steps == 600:
                original = next((r for r in primary['results']['memory_4'] if r['seed'] == seed), None)
                keys = ('d', 'chunk', 'window', 'batch_size', 'train_length', 'lr', 'half_fast', 'half_slow', 'eval_batch', 'eval_repeats')
                if original is not None and all(vars(args)[key] == primary['config'][key] for key in keys):
                    record['baseline_reproduction'] = {'loss_error': abs(last_loss - original['last_loss']),
                                                       'n16_error': abs(metrics['T1024_n16'] - original['metrics']['T1024_n16'])}
                    assert max(record['baseline_reproduction'].values()) == 0., record['baseline_reproduction']
            if task == 'lm' and name == 'control' and args.steps == 600:
                old = json.loads((root / 'results_dual_lm_600_3seeds.json').read_text(encoding='utf-8'))
                keys = ('d', 'chunk', 'window', 'batch_size', 'train_length', 'lr', 'half_fast', 'half_slow', 'eval_batch', 'lm_eval_tokens')
                if all(vars(args)[key] == old['config'][key] for key in keys):
                    previous = next(r for r in old['results']['gdn_budget'] if r['seed'] == seed)
                    error = max(abs(metrics[k] - previous['metrics'][k]) for k in metrics if k.endswith('byte_ppl'))
                    record['baseline_reproduction'] = {'byte_ppl_max_error': error,
                                                       'loss_error': abs(last_loss - previous['loss_trace'][-1]['task_loss'])}
                    assert max(record['baseline_reproduction'].values()) == 0., record['baseline_reproduction']
            payload['results'].setdefault(name, []).append(record); save()
            primary_metrics = {key: value for key, value in metrics.items()
                               if key in ('T1024_n16', 'T1024_n32', 'T1024_n64') or key.endswith('byte_ppl')}
            print('DONE INTERVENTION ' + json.dumps({'name': name, 'task': task, 'train_seed': seed,
                                                    **validation, **primary_metrics}), flush=True)
            del model
    print('Intervention results: ' + str(target), flush=True)


def tensor_state_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def lm_readout_scale_evaluate(model, config, dev, streams, lambdas):
    """Reuse identical causal branch outputs; only lambda*4 changes the read.

    No optimized fast state, no training, no test-based scale selection. Cached
    branch tensors are ephemeral evaluation activations, not a new memory.
    """
    model.eval()
    results, branch_stats, audit = {}, {}, {}
    initial_sha = tensor_state_sha256(model)
    for split in ('valid', 'test'):
        stream = streams[split][:config['lm_eval_tokens'] + 1]
        contexts = (config['train_length'],) if split == 'valid' else (config['train_length'], 1024, 2048)
        for context in contexts:
            totals = {lam: 0. for lam in lambdas}
            count = 0
            statistics = {name: [] for name in ('raw_memory_rms', 'normalized_memory_rms', 'gated_memory_rms',
                                               'effective_memory_rms_lambda1', 'local_swa_rms', 'embedding_rms',
                                               'branch_gate_mean')}
            full = (stream.numel() - 1) // context
            batches = []
            for start in range(0, full, config['eval_batch']):
                ids = torch.arange(start, min(full, start + config['eval_batch']))[:, None] * context + torch.arange(context)[None]
                batches.append((stream[ids], stream[ids + 1]))
            tail = full * context
            if tail < stream.numel() - 1:
                batches.append((stream[tail:-1][None], stream[tail+1:][None]))
            for batch_id, (inputs, targets) in enumerate(batches):
                x, y = inputs.to(dev), targets.to(dev)
                embedding = model.emb(x)
                capture = not audit
                model.ttt.capture_state = capture
                raw_memory = model.ttt(embedding, write_limit=None)
                state = {name: tensor.clone() for name, tensor in model.ttt.last_state.items()} if capture else {}
                memory = F.rms_norm(raw_memory, (raw_memory.size(-1),), weight=None, eps=1e-6) if model.memory_rms else raw_memory
                local = model.swa(embedding)
                gate = model.gate(embedding).sigmoid()
                gated_memory = gate * memory
                for lam in lambdas:
                    # At lambda1 retain the EXACT original parenthesization.
                    hidden = embedding + model.swa_gain * local + (model.memory_gain * lam) * gated_memory
                    logits = model.head(model.norm(hidden))
                    if capture and lam == 1.:
                        direct = model(x, task='lm')
                        max_error = float((logits - direct).abs().max())
                        assert max_error == 0., max_error
                        state_error = max(float((tensor - model.ttt.last_state[name]).abs().max()) for name, tensor in state.items())
                        assert state_error == 0., state_error
                        audit = {'cached_lambda1_logit_max_error': max_error, 'fast_state_max_error': state_error,
                                 'fast_state_bytes': sum(t.numel()*t.element_size()//x.size(0) for t in state.values())}
                        assert audit['fast_state_bytes'] == 10404
                    totals[lam] += float(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='sum'))
                count += y.numel()
                for name, tensor in (('raw_memory_rms', raw_memory), ('normalized_memory_rms', memory),
                                     ('gated_memory_rms', gated_memory),
                                     ('effective_memory_rms_lambda1', model.memory_gain * gated_memory),
                                     ('local_swa_rms', model.swa_gain * local), ('embedding_rms', embedding)):
                    statistics[name].append(tensor.square().mean(-1).sqrt().flatten().cpu())
                statistics['branch_gate_mean'].append(gate.mean(-1).flatten().cpu())
                model.ttt.capture_state = False
                model.ttt.last_state.clear()
            label = f'{split}_T{context}'
            results[label] = {str(lam): {'byte_nll': totals[lam]/count, 'byte_ppl': math.exp(totals[lam]/count),
                                       'bits_per_byte': totals[lam]/count/math.log(2), 'bytes_scored': count}
                              for lam in lambdas}
            branch_stats[label] = {name: distribution_summary(torch.cat(values)) for name, values in statistics.items()}
    audit['slow_parameters_unchanged'] = initial_sha == tensor_state_sha256(model)
    assert audit['slow_parameters_unchanged']
    model.ttt.stats.clear()
    return results, branch_stats, audit


def run_lm_readout_scales(args, dev):
    root = Path(__file__).parent
    source_path = Path(args.readout_results) if args.readout_results else root / 'results_memory4_lm_600_3seeds.json'
    source = json.loads(source_path.read_text(encoding='utf-8'))
    config = source['config']
    streams, corpus = load_wikitext_mirror(config['lm_corpus'])
    lambdas = (0., .1, .25, .5, 1.)
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_lm_readout_scales.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    payload = {'source_results': str(source_path), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'corpus': corpus, 'protocol': {'training': 'NONE; checkpoint read-only', 'lambdas': lambdas,
                                            'effective_memory_gain': [4*lam for lam in lambdas],
                                            'scale_location': 'after nonaffine memory RMSNorm and existing sigmoid branch gate, relative to original memory_gain4',
                                            'lambda0': 'only memory contribution disabled, NOT retraining a SWA-only model',
                                            'selection': 'ONE GLOBAL lambda minimizing mean validation_T256 byte NLL across three seeds; no test-based tuning',
                                            'test_all_lambdas': 'exploratory curves, not a selected test winner',
                                            'persistent_memory': 'same 51x51 float32 state, same write updates; temporary branch activations shared during evaluation',
                                            'interpretation': 'rescales test-time read only; neither recovery nor failure alone proves unique training cause',
                                            'no_residual_routing_or_auxiliary': True}, 'seeds': []}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    for original in source['results']['memory_rms']:
        seed = original['seed']
        model, restored_config, path = load_memory4_checkpoint(root, seed, dev, original['checkpoint'])
        assert model.memory_rms and not model.ttt.center_gdn_features
        assert all(restored_config[k] == config[k] for k in ('d', 'chunk', 'window', 'lm_eval_tokens', 'eval_batch'))
        before_file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        start = time.perf_counter()
        metrics, stats, audit = lm_readout_scale_evaluate(model, config, dev, streams, lambdas)
        error = max(abs(values['1.0']['byte_ppl'] - original['metrics'][label+'_byte_ppl']) for label, values in metrics.items())
        assert error == 0., (seed, error)
        audit.update(lambda1_primary_byte_ppl_max_error=error,
                     checkpoint_file_unchanged=before_file_sha == hashlib.sha256(path.read_bytes()).hexdigest())
        assert audit['checkpoint_file_unchanged']
        reference = {name: next(row for row in source['results'][name] if row['seed'] == seed)['metrics']
                     for name in ('control', 'memory_4')}
        row = {'seed': seed, 'checkpoint': str(path), 'metrics': metrics, 'branch_stats': stats,
               'reference': reference, 'audit': audit, 'seconds': time.perf_counter()-start}
        payload['seeds'].append(row); save()
        print('READOUT SEED ' + json.dumps({'seed': seed, 'audit': audit,
              'valid_ppl': {lam: item['byte_ppl'] for lam, item in metrics['valid_T256'].items()},
              'test256_ppl': {lam: item['byte_ppl'] for lam, item in metrics['test_T256'].items()}}), flush=True)
        del model
    curves = {}
    for label in payload['seeds'][0]['metrics']:
        curves[label] = {}
        for lam in lambdas:
            nll = [row['metrics'][label][str(lam)]['byte_nll'] for row in payload['seeds']]
            ppl = [row['metrics'][label][str(lam)]['byte_ppl'] for row in payload['seeds']]
            curves[label][str(lam)] = {'mean_byte_nll': mean(nll), 'mean_byte_ppl': mean(ppl),
                                     'std_byte_ppl': stdev(ppl), 'seed_byte_ppl': ppl}
    chosen = min(lambdas, key=lambda lam: curves['valid_T256'][str(lam)]['mean_byte_nll'])
    selected = []
    for row in payload['seeds']:
        item = {'seed': row['seed']}
        for label, metrics in row['metrics'].items():
            value = metrics[str(chosen)]
            memory4 = row['reference']['memory_4'][label+'_byte_ppl']
            control = row['reference']['control'][label+'_byte_ppl']
            old = metrics['1.0']['byte_ppl']
            item[label] = {'selected_byte_ppl': value['byte_ppl'], 'original_rms_byte_ppl': old,
                           'memory4_byte_ppl': memory4, 'control_byte_ppl': control,
                           'ppl_pct_change_vs_original_rms': 100*(value['byte_ppl']/old-1),
                           'ppl_pct_change_vs_memory4': 100*(value['byte_ppl']/memory4-1)}
        selected.append(item)
    payload.update(curves=curves, selected_lambda=chosen, selected_effective_gain=4*chosen,
                   selection_metric='mean validation byte NLL across three seeds', selected_paired_results=selected)
    save()
    print('READOUT SELECTED ' + json.dumps({'lambda': chosen, 'effective_gain': 4*chosen, 'curves': curves}), flush=True)
    print('Readout scale results: ' + str(target), flush=True)


def summarize_gated_readout(args):
    root = Path(__file__).parent
    tasks = {task: json.loads((root / f'results_gated_readout_{task}_600_3seeds.json').read_text(encoding='utf-8'))
             for task in ('mqar', 'lm')}
    baseline = {'mqar': json.loads((root / 'results_memory4_rms_600_3seeds.json').read_text(encoding='utf-8')),
                'lm': json.loads((root / 'results_memory4_lm_600_3seeds.json').read_text(encoding='utf-8'))}
    names = ('energy_c025', 'learned_gamma025', 'fixed_gamma025')
    result = {'protocol': {'new_runs': 18, 'steps': 600, 'separate_task_training': True,
                           'baseline': 'historical paired memory4 and RMSNorm runs; no re-selection of test data',
                           'candidate_rule': 'descriptive: all three MQAR validation n16>=95% AND all three LM validation PPL<=memory4; tests reported separately',
                           'no_residual_routing_or_auxiliary': True}, 'controls': {}}
    for name in names:
        item = {}
        for task in ('mqar', 'lm'):
            rows = tasks[task]['results'][name]
            assert sorted(r['seed'] for r in rows) == [0, 1, 2]
            assert all(r['state_audit']['bytes_per_sequence'] == 10404 for r in rows)
            metrics = ('T1024_n16', 'T1024_n32', 'T1024_n64', 'T2048_n16', 'T2048_n64') if task == 'mqar' else (
                'valid_T256_byte_ppl', 'test_T256_byte_ppl', 'test_T1024_byte_ppl', 'test_T2048_byte_ppl')
            item[task] = {'summary': {key: {'mean': mean(r['metrics'][key] for r in rows),
                                           'std': stdev(r['metrics'][key] for r in rows),
                                           'seed_values': [r['metrics'][key] for r in sorted(rows, key=lambda row: row['seed'])]}
                                      for key in metrics},
                          'gamma_final': [r['settings']['gamma_final'] for r in rows],
                          'slow_parameters': [r['parameters'] for r in rows], 'state_bytes': 10404}
            if task == 'mqar':
                item[task]['validation_seed_n16'] = [r['validation']['validation_n16'] for r in rows]
            else:
                paired = []
                for row in rows:
                    old = next(r for r in baseline['lm']['results']['memory_4'] if r['seed'] == row['seed'])
                    paired.append({'seed': row['seed'], **{key: {'new': row['metrics'][key], 'memory4': old['metrics'][key],
                                   'pct_change': 100*(row['metrics'][key]/old['metrics'][key]-1)} for key in metrics}})
                item[task]['paired_vs_memory4'] = paired
        item['validation_candidate'] = all(v >= 95 for v in item['mqar']['validation_seed_n16']) and all(
            r['valid_T256_byte_ppl']['pct_change'] <= 0 for r in item['lm']['paired_vs_memory4'])
        result['controls'][name] = item
    result['baseline_mqar_rms'] = {key: [r['metrics'][key] for r in baseline['mqar']['results']['memory_rms']]
                                  for key in ('T1024_n16', 'T1024_n32', 'T1024_n64')}
    result['baseline_lm'] = {name: {key: mean(r['metrics'][key] for r in rows)
                                   for key in ('valid_T256_byte_ppl', 'test_T256_byte_ppl', 'test_T1024_byte_ppl', 'test_T2048_byte_ppl')}
                             for name, rows in baseline['lm']['results'].items()}
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_gated_readout_summary.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Gated readout summary: ' + str(target), flush=True)


REPLICATION_CONTROLS = ('memory_4', 'fixed_gamma025', 'learned_gamma025')


def replication_sources(root):
    sources = {name: json.loads((root / file).read_text(encoding='utf-8')) for name, file in (
        ('base_mqar', 'results_gdn_stability_600_3seeds.json'),
        ('base_lm', 'results_memory4_lm_600_3seeds.json'),
        ('gated_mqar', 'results_gated_readout_mqar_600_3seeds.json'),
        ('gated_lm', 'results_gated_readout_lm_600_3seeds.json'))}
    result = {task: {} for task in ('mqar', 'lm')}
    for task in result:
        for name in REPLICATION_CONTROLS:
            key = 'base_'+task if name == 'memory_4' else 'gated_'+task
            rows = json.loads(json.dumps(sources[key]['results'][name]))
            assert sorted(row['seed'] for row in rows) == [0, 1, 2]
            for row in rows:
                if task == 'mqar' and name == 'memory_4':
                    row['checkpoint'] = str(root / f'results_gdn_stability_600_3seeds_memory_4_seed{row["seed"]}.pt')
                if not Path(row['checkpoint']).is_file(): raise FileNotFoundError(row['checkpoint'])
            result[task][name] = rows
    return result


def paired_statistics(differences, log_ratio=False):
    """Seed is the statistical unit. Exact signed-rank permutation handles ties."""
    from scipy import stats
    from itertools import product
    values = [float(value) for value in differences]
    n = len(values)
    if n < 2: raise ValueError('Need at least two paired seeds')
    average, deviation = mean(values), stdev(values)
    se = deviation / math.sqrt(n)
    critical = float(stats.t.ppf(.975, n-1))
    if deviation == 0:
        t_stat, p_t = (0., 1.) if average == 0 else (None, 0.)
    else:
        tested = stats.ttest_1samp(values, 0.)
        t_stat, p_t = float(tested.statistic), float(tested.pvalue)
    nonzero = [value for value in values if value != 0.]
    if nonzero:
        ranks = stats.rankdata([abs(value) for value in nonzero], method='average')
        total = float(sum(ranks))
        positive = float(sum(rank for rank, value in zip(ranks, nonzero) if value > 0))
        observed = abs(positive - total/2)
        outcomes = [abs(sum(rank for rank, bit in zip(ranks, bits) if bit) - total/2)
                    for bits in product((0, 1), repeat=len(nonzero))]
        p_w = sum(value >= observed - 1e-12 for value in outcomes) / len(outcomes)
        w_stat = min(positive, total-positive)
    else:
        p_w, w_stat = 1., 0.
    ci = [average-critical*se, average+critical*se]
    result = {'n_pairs': n, 'paired_differences': values, 'mean_difference': average,
              'sd_difference': deviation, 'ci95_mean_difference': ci,
              'paired_t_statistic': t_stat, 'paired_t_two_sided_p': p_t,
              'wilcoxon_statistic': w_stat, 'wilcoxon_exact_two_sided_p': p_w,
              'wilcoxon_nonzero_pairs': len(nonzero), 'positive_count': sum(value>0 for value in values),
              'negative_count': sum(value<0 for value in values), 'zero_count': sum(value==0 for value in values)}
    if log_ratio:
        result.update(paired_geometric_ppl_change_pct=100*math.expm1(average),
                      ci95_geometric_ppl_change_pct=[100*math.expm1(value) for value in ci])
    return result


def holm_adjust(entries):
    for field in ('paired_t_two_sided_p', 'wilcoxon_exact_two_sided_p'):
        ordered = sorted(range(len(entries)), key=lambda i: entries[i][field])
        running = 0.
        for rank, index in enumerate(ordered):
            running = max(running, min(1., (len(entries)-rank)*entries[index][field]))
            entries[index][field+'_holm'] = running


def replication_sanity(args, dev):
    from scipy import stats
    root = Path(__file__).parent
    sources = replication_sources(root)
    assert paired_statistics([0.]*8)['paired_t_two_sided_p'] == 1.
    assert paired_statistics([1., 2., 3., 4., 5.])['wilcoxon_exact_two_sided_p'] == .0625
    sample = [-.4, -.3, -.1, .2, .5, .7, 1., 1.2]
    assert abs(paired_statistics(sample)['wilcoxon_exact_two_sided_p'] - float(stats.wilcoxon(sample, method='exact').pvalue)) < 1e-12
    corrected = [{'paired_t_two_sided_p': .03, 'wilcoxon_exact_two_sided_p': .03},
                 {'paired_t_two_sided_p': .01, 'wilcoxon_exact_two_sided_p': .01}]
    holm_adjust(corrected)
    assert corrected[0]['paired_t_two_sided_p_holm'] == .03 and corrected[1]['paired_t_two_sided_p_holm'] == .02
    audit = {'saved_checkpoint_count': 18, 'stats_zero_safe': True, 'wilcoxon_n5_min_p': .0625,
             'exact_wilcoxon_matches_scipy_without_ties': True, 'holm_unit_check': True, 'reproduction': []}
    for task in ('mqar', 'lm'):
        for name in REPLICATION_CONTROLS:
            original = next(row for row in sources[task][name] if row['seed'] == 1)
            model, config, _ = load_memory4_checkpoint(root, 1, dev, original['checkpoint'])
            streams, _ = load_wikitext_mirror(config['lm_corpus']) if task == 'lm' else (None, None)
            metrics, state = dual_evaluate(model, argparse.Namespace(**config), dev, task, streams)
            keys = [key for key in metrics if key.startswith('T') or key.endswith('byte_ppl')]
            error = max(abs(metrics[key] - original['metrics'][key]) for key in keys)
            assert error == 0., (task, name, error)
            assert state['bytes_per_sequence'] == 10404
            audit['reproduction'].append({'task': task, 'control': name, 'seed': 1, 'max_metric_error': error})
            del model
    target = Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root / 'results_replication_sanity.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    target.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Replication sanity: ' + str(target), flush=True)


def merge_replication(args, dev):
    root = Path(__file__).parent
    sources = replication_sources(root)
    corpus_path = root / 'wikitext-2.tgz'
    streams, corpus = load_wikitext_mirror(corpus_path)
    for task in ('mqar', 'lm'):
        added = json.loads((root / f'results_replication_{task}_newseeds.json').read_text(encoding='utf-8'))
        payload = {'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'task': task,
                   'config': added['config'], 'corpus': corpus if task == 'lm' else None,
                   'protocol': {'seeds': list(range(8)), 'new_training_seeds': list(range(3, 8)),
                                'reuse_seeds': [0, 1, 2], 'training_steps': 600,
                                'eval_repeats_mqar': 8, 'lm_bytes_per_split': 131072,
                                'lm_new_tail': 'predicted bytes32769..131072; excludes all previously scored bytes1..32768',
                                'separate_tasks': True, 'state_bytes': 10404}, 'results': {}}
        target = root / f'results_replication_{task}_8seeds.json'
        def save():
            tmp = target.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
        save()
        for name in REPLICATION_CONTROLS:
            new_rows = added['results'][name]
            assert sorted(row['seed'] for row in new_rows) == list(range(3, 8))
            all_rows = sources[task][name] + new_rows
            for original in sorted(all_rows, key=lambda row: row['seed']):
                row = json.loads(json.dumps(original))
                seed = row['seed']
                model, restored, path = load_memory4_checkpoint(root, seed, dev, row['checkpoint'])
                original_sha = tensor_state_sha256(model)
                row['settings'] = {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain,
                                   'memory_rms': model.memory_rms, 'memory_fixed_scale': model.memory_fixed_scale,
                                   'learned_scale': model.memory_log_scale is not None,
                                   'gamma_final': float(model.memory_log_scale.detach().exp()) if model.memory_log_scale is not None else model.memory_fixed_scale}
                old_config = argparse.Namespace(**restored)
                if seed <= 2:
                    primary_metrics, _ = dual_evaluate(model, old_config, dev, task, streams if task == 'lm' else None)
                    keys = [key for key in primary_metrics if key.startswith('T') or key.endswith('byte_ppl')]
                    error = max(abs(primary_metrics[key]-original['metrics'][key]) for key in keys)
                    assert error == 0., (task, name, seed, error)
                    row['original_metric_reproduction_error'] = error
                    row['legacy_metrics'] = primary_metrics
                    extended = argparse.Namespace(**restored)
                    extended.eval_repeats, extended.lm_eval_tokens = 8, 131072
                    full, audit = dual_evaluate(model, extended, dev, task, streams if task == 'lm' else None)
                    row['metrics'], row['state_audit'] = full, audit
                    if task == 'mqar': row['validation'] = memory4_validation(model, dev, extended.eval_batch, 8)
                else:
                    full = row['metrics']
                if task == 'lm':
                    if seed <= 2:
                        prefix = row['legacy_metrics']
                    else:
                        prefix_args = argparse.Namespace(**restored)
                        prefix_args.lm_eval_tokens = 32768
                        prefix, _ = dual_evaluate(model, prefix_args, dev, 'lm', streams)
                    row['prefix32768_metrics'] = prefix
                    for split in ('valid', 'test'):
                        contexts = (256,) if split == 'valid' else (256, 1024, 2048)
                        for context in contexts:
                            label = f'{split}_T{context}'
                            count_full, count_prefix = full[label+'_bytes_scored'], prefix[label+'_bytes_scored']
                            assert count_full == 131072 and count_prefix == 32768
                            total = full[label+'_byte_nll']*count_full - prefix[label+'_byte_nll']*count_prefix
                            nll = total/(count_full-count_prefix)
                            row['metrics'][f'{split}_new_T{context}_byte_nll'] = nll
                            row['metrics'][f'{split}_new_T{context}_byte_ppl'] = math.exp(nll)
                            row['metrics'][f'{split}_new_T{context}_bytes_scored'] = count_full-count_prefix
                row['checkpoint_unchanged_during_eval'] = original_sha == tensor_state_sha256(model)
                assert row['checkpoint_unchanged_during_eval']
                row['parameters'] = sum(p.numel() for p in model.parameters())
                assert row['state_audit']['bytes_per_sequence'] == 10404
                payload['results'].setdefault(name, []).append(row); save()
                print('REPLICATION EVAL ' + json.dumps({'task': task, 'name': name, 'seed': seed,
                      'reused_training': seed <= 2, 'state_bytes': row['state_audit']['bytes_per_sequence']}), flush=True)
                del model
    replication_summary(root)


def replication_summary(root):
    tasks = {task: json.loads((root / f'results_replication_{task}_8seeds.json').read_text(encoding='utf-8'))
             for task in ('mqar', 'lm')}
    report = {'protocol': {'n_seeds': 8, 'training_steps': 600, 'new_trained_models': 30,
                           'statistical_unit': 'paired random seed, NOT token/window or independent repeated run',
                           'primary_lm': 'validation_T256 paired byte NLL, two candidates vs memory4; paired t primary, exact Wilcoxon sensitivity',
                           'secondary_lm': 'test_T256/T1024/T2048 NLL; six comparisons Holm adjusted',
                           'primary_mqar': 'T2048_n64 percentage point difference; two comparisons Holm adjusted',
                           'prospective_sensitivity': 'seeds3..7 only and unseen byte tail32769..131072; no cherry picking',
                           'selection_bias': 'seeds0..2 informed configuration selection; pooled8 is exploratory, not fully independent confirmation',
                           'p_gt_005_not_equivalence': True, 'no_noninferiority_margin_preagreed': True,
                           'ci': 't interval for mean paired seed differences; assumes approximate normality, small n',
                           'wilcoxon': 'two-sided exact sign enumeration of nonzero average ranks; symmetric-difference assumption',
                           'no_double_channel_or_auxiliary': True}, 'summary': {}, 'paired_tests': {}}
    for task in ('mqar', 'lm'):
        metrics = ('T1024_n16', 'T1024_n32', 'T1024_n64', 'T2048_n16', 'T2048_n32', 'T2048_n64') if task == 'mqar' else (
            'valid_T256_byte_ppl', 'test_T256_byte_ppl', 'test_T1024_byte_ppl', 'test_T2048_byte_ppl',
            'valid_new_T256_byte_ppl', 'test_new_T256_byte_ppl', 'test_new_T1024_byte_ppl', 'test_new_T2048_byte_ppl')
        report['summary'][task] = {}
        for name in REPLICATION_CONTROLS:
            rows = sorted(tasks[task]['results'][name], key=lambda row: row['seed'])
            assert [row['seed'] for row in rows] == list(range(8))
            report['summary'][task][name] = {key: {'mean': mean(row['metrics'][key] for row in rows),
                                                       'std': stdev(row['metrics'][key] for row in rows),
                                                       'seed_values': [row['metrics'][key] for row in rows]} for key in metrics}
            report['summary'][task][name]['gamma_final'] = [row['settings'].get('gamma_final', 1.) for row in rows]
    for population, seeds in (('pooled8_exploratory', list(range(8))), ('new_seeds5_sensitivity', list(range(3, 8)))):
        families = {'primary_lm_valid': [], 'secondary_lm_test': [], 'primary_mqar_high_load': [],
                    'new_bytes_lm_valid': [], 'new_bytes_lm_test': []}
        for name in ('fixed_gamma025', 'learned_gamma025'):
            for family, task, keys in (
                ('primary_lm_valid', 'lm', ('valid_T256_byte_nll',)),
                ('secondary_lm_test', 'lm', ('test_T256_byte_nll', 'test_T1024_byte_nll', 'test_T2048_byte_nll')),
                ('new_bytes_lm_valid', 'lm', ('valid_new_T256_byte_nll',)),
                ('new_bytes_lm_test', 'lm', ('test_new_T256_byte_nll', 'test_new_T1024_byte_nll', 'test_new_T2048_byte_nll')),
                ('primary_mqar_high_load', 'mqar', ('T2048_n64',))):
                control = {row['seed']: row for row in tasks[task]['results']['memory_4']}
                candidate = {row['seed']: row for row in tasks[task]['results'][name]}
                for key in keys:
                    values = [candidate[seed]['metrics'][key]-control[seed]['metrics'][key] for seed in seeds]
                    entry = paired_statistics(values, log_ratio=task == 'lm')
                    entry.update(control=name, metric=key, direction='negative better' if task == 'lm' else 'positive better')
                    families[family].append(entry)
        for entries in families.values(): holm_adjust(entries)
        report['paired_tests'][population] = families
    target = root / 'results_replication_statistics.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Replication statistics: ' + str(target), flush=True)


COLLISION_POLICIES = ('min_damage', 'hash_min_damage', 'key_hash', 'round_robin')


class CollisionBankMemory(DualTimescaleMemory):
    """Orthogonal key banks with explicit old-key interference and separate read evidence.

    Four16x24 W + four16x16 Gram + four masses =10256B, all counted.
    Decisions use a BEFORE-BLOCK snapshot, not sequential within-block greedy.
    Gram is a detached weighted historical-key measure, not exact membership.
    No privileged labels, prior, high-residual filter, migration or cuckoo eviction.
    """
    def __init__(self, d, policy, C=32, half_slow=64.):
        super().__init__(d, 'gdn_budget', C=C, half_slow=half_slow)
        if policy not in COLLISION_POLICIES: raise ValueError(policy)
        self.policy, self.banks, self.rank, self.value_dim = policy, 4, 16, 24
        self.read_temperature = 32.

    @staticmethod
    def overlap(keys, gram):
        return torch.einsum('bthr,bhrs,bths->bth', keys, gram, keys).clamp_min(0.)

    def forward(self, x, write_limit=None):
        B, T, _ = x.shape
        if x.dtype != torch.float32: raise ValueError('Collision prototype requires float32')
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        address = F.normalize(self.w_k(x), dim=-1) @ self.basis
        energy = k.reshape(B, T, 4, 16).square().sum(-1)
        k = F.normalize(k.reshape(B, T, 4, 16), dim=-1)
        q = F.normalize(q.reshape(B, T, 4, 16), dim=-1)
        address = F.normalize(address.reshape(B, T, 4, 16), dim=-1)
        values = (self.w_v(x) @ self.basis)[..., :24]
        W, G, mass = x.new_zeros(B, 4, 16, 24), x.new_zeros(B, 4, 16, 16), x.new_zeros(B, 4)
        outputs, routes, weights_saved, scores_saved = [], [], [], []
        self.aux_loss = x.new_zeros(())
        for start in range(0, T, self.C):
            end = min(start + self.C, T)
            qc, ac = q[:, start:end], address[:, start:end]
            evidence = self.overlap(ac, G) / mass[:, None].clamp_min(1e-8)
            read_logits = self.read_temperature * evidence
            read_logits = read_logits.masked_fill(mass[:, None] <= 0., -1e4)
            read_weights = read_logits.softmax(-1)
            reads = torch.einsum('bthr,bhrv->bthv', qc, W)
            outputs.append((reads * read_weights[..., None]).sum(2))
            if self.collect_diagnostics: weights_saved.append(read_weights.detach())
            count = min(end, limit) - start
            if count <= 0: continue
            xc, kc = x[:, start:start+count], k[:, start:start+count]
            eta = 1.5 * self.w_eta(xc).sigmoid()
            decay = self.decay(xc, self.half_slow)[:, None]
            faded = W * decay
            predicted = torch.einsum('bthr,bhrv->bthv', kc, faded)
            error = values[:, start:start+count, None] - predicted
            # The eta/count factor is common to all candidate banks per token.
            score = self.overlap(kc.detach(), G) * error.detach().square().sum(-1)
            if self.policy == 'min_damage':
                tied = score <= score.amin(-1, keepdim=True) + 1e-8
                tie_energy = energy[:, start:start+count].detach().masked_fill(~tied, -1.)
                chosen = tie_energy.argmax(-1)
            elif self.policy == 'hash_min_damage':
                # Key-determined candidate set keeps a reproducible key->bank map;
                # the collision score only picks among the top-2 addressable banks.
                block_energy = energy[:, start:start+count].detach()
                candidates = block_energy.topk(2, dim=-1).indices
                candidate_scores = score.gather(-1, candidates)
                chosen = candidates.gather(-1, candidate_scores.argmin(-1, keepdim=True)).squeeze(-1)
            elif self.policy == 'key_hash':
                chosen = energy[:, start:start+count].detach().argmax(-1)
            else:
                chosen = (torch.arange(start, start+count, device=x.device) % 4)[None].expand(B, -1)
            selection = F.one_hot(chosen, 4).to(x.dtype)
            weighted_keys = kc * (eta * selection)[..., None]
            W = faded + torch.einsum('bthr,bthv->bhrv', weighted_keys, error) / count
            # All banks share the same explicit block decay in every policy.
            G = G * decay + torch.einsum('bthr,bths->bhrs',
                    kc.detach() * selection[..., None], kc.detach()) / count
            mass = mass * decay[:, :, 0, 0] + selection.sum(1) / count
            if self.collect_diagnostics:
                routes.append(chosen.detach())
                scores_saved.append(score.gather(-1, chosen[..., None]).squeeze(-1).detach())
        self.last_state = {'W': W.detach().clone(), 'key_gram': G.detach().clone(), 'mass': mass.detach().clone()} if self.capture_state else {}
        self.stats = {'write_bins': torch.cat(routes, 1), 'read_weights': torch.cat(weights_saved, 1),
                      'selected_damage_without_common_eta': torch.cat(scores_saved, 1)} if self.collect_diagnostics and routes else {}
        reads = F.pad(torch.cat(outputs, 1), (0, 40)) @ self.basis.T
        return self.out(reads)


def make_collision_model(seed, policy, dev, d=128, C=32, window=32, half_slow=64.):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window, half_slow=half_slow).to(dev)
    layer = CollisionBankMemory(d, policy, C=C, half_slow=half_slow).to(dev)
    layer.load_state_dict(model.ttt.state_dict(), strict=True)
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    return model


@torch.no_grad()
def collision_route_probe(model, dev, T=1024, n=16, batch=16):
    x, y = mqar(batch, T, n, 256, dev, torch.Generator(device=dev).manual_seed(58000 + T + n))
    model.eval(); model.ttt.collect_diagnostics = True; model.ttt.capture_state = True
    logits = model(x); mask = y != -100
    routes, weights = model.ttt.stats['write_bins'], model.ttt.stats['read_weights']
    b, qp = mask.nonzero(as_tuple=True)
    write_positions = (x[b, :T//2] == x[b, qp, None]).long().argmax(-1) + 1
    written = routes[b, write_positions]
    guessed = weights[b, qp].argmax(-1)
    histogram = torch.bincount(routes.flatten(), minlength=4).float()
    foreground = x[:, :T//2] >= 16
    audit = {name: value.numel()*value.element_size()//batch for name, value in model.ttt.last_state.items()}
    result = {'T': T, 'n': n, 'accuracy': float((logits.argmax(-1)[mask] == y[mask]).float().mean()*100),
              'query_nll': float(F.cross_entropy(logits[mask], y[mask])),
              'read_top1_matches_write_bank_pct': float((written == guessed).float().mean()*100),
              'read_weight_on_written_bank': float(weights[b, qp, written].mean()),
              'write_bank_fraction': (histogram/histogram.sum()).tolist(),
              'foreground_write_bank_fraction': (torch.bincount(routes[foreground], minlength=4).float()/foreground.sum()).tolist(),
              'state_tensor_bytes': audit, 'state_bytes': sum(audit.values()),
              'W_geometry': matrix_geometry(model.ttt.last_state['W']),
              'scope': 'labels select diagnostic positions only; never enter model or route decisions'}
    assert result['state_bytes'] == 10256
    model.ttt.capture_state = False; model.ttt.last_state.clear(); model.ttt.collect_diagnostics = False; model.ttt.stats.clear()
    return result


def collision_sanity(dev):
    checks, reference = {}, None
    for policy in COLLISION_POLICIES:
        model = make_collision_model(811, policy, dev, d=32, C=8, window=8)
        current = tensor_state_sha256(model)
        if reference is None: reference = current
        assert current == reference
        x, y = mqar(2, 70, 4, 256, dev, torch.Generator(device=dev).manual_seed(812))
        model.eval(); model.ttt.capture_state = True
        with torch.no_grad():
            original = model(x); state = {n: v.clone() for n, v in model.ttt.last_state.items()}
            changed = x.clone(); changed[:, 13:] = (changed[:, 13:] + 1) % 256
            error = float((original[:, :13] - model(changed)[:, :13]).abs().max()); assert error < 2e-5
            changed = x.clone(); changed[:, 35:] = (changed[:, 35:] + 1) % 256
            model(changed); assert all(torch.equal(v, model.ttt.last_state[n]) for n, v in state.items())
            total = sum(v.numel()*v.element_size()//2 for v in state.values()); assert total == 10256
            model(x, task='lm'); modified = x.clone(); modified[:, 13:] = (modified[:, 13:]+1)%256
            lm_error = float((model(x, task='lm')[:, :13] - model(modified, task='lm')[:, :13]).abs().max()); assert lm_error < 2e-5
        model.ttt.capture_state = False; model.ttt.last_state.clear(); model.train(); model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100); loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        checks[policy] = {'mqar_causal_error': error, 'lm_causal_error': lm_error, 'state_bytes': total,
                          'frozen_query_state': True, 'shared_initial_parameters': True, 'finite_gradients': True}
    # An exact ONE-TOKEN write damage identity, not a bound on final retrieval.
    gen = torch.Generator(device=dev).manual_seed(813)
    oldkeys = F.normalize(torch.randn(4, 9, 16, device=dev, generator=gen), dim=-1)
    newkey = F.normalize(torch.randn(4, 16, device=dev, generator=gen), dim=-1)
    residual = torch.randn(4, 24, device=dev, generator=gen)
    delta = .8 * newkey[:, :, None] * residual[:, None]
    direct = (oldkeys @ delta).square().sum((-2, -1))
    gram = oldkeys.transpose(-1, -2) @ oldkeys
    formula = .8**2 * residual.square().sum(-1) * torch.einsum('hr,hrs,hs->h', newkey, gram, newkey)
    relative = float(((direct-formula).abs()/direct.clamp_min(1e-8)).max()); assert relative < 2e-5
    # Same Gram can coexist with zero state: values can cancel. W energy is not occupancy.
    identical = torch.eye(16, device=dev)[0]
    zero_state = identical[:, None] * torch.ones(1, 24, device=dev) - identical[:, None] * torch.ones(1, 24, device=dev)
    assert float(zero_state.square().sum()) == 0.
    checks['math'] = {'single_token_damage_identity_relative_error': relative,
                      'zero_W_does_not_imply_empty_key_history': True,
                      'same_block_collision_cross_terms_not_in_score': True,
                      'cuckoo_relocation_not_implemented': True}
    print('COLLISION SANITY ' + json.dumps(checks), flush=True)
    return checks


@torch.no_grad()
def collision_microtest(dev):
    """No learning: exact token-wise bank routing, actual read vs diagnostic oracle."""
    results = []
    for n in (16, 64):
        for anisotropic in (False, True):
            gen = torch.Generator(device=dev).manual_seed(90200+n+int(anisotropic))
            keys = torch.randn(n, 4, 16, device=dev, generator=gen)
            if anisotropic: keys[..., 0] += 3.
            key_energy = keys.square().sum(-1)
            keys = F.normalize(keys, dim=-1)
            values = F.normalize(torch.randn(n, 24, device=dev, generator=gen), dim=-1)
            for policy in COLLISION_POLICIES:
                W, G, mass = keys.new_zeros(4, 16, 24), keys.new_zeros(4, 16, 16), keys.new_zeros(4)
                assigned, cumulative_damage = [], 0.
                for t in range(n):
                    k = keys[t]; residual = values[t][None] - torch.einsum('hr,hrv->hv', k, W)
                    geometry = torch.einsum('hr,hrs,hs->h', k, G, k).clamp_min(0)
                    score = geometry * residual.square().sum(-1)
                    if policy == 'min_damage': chosen = int(score.argmin())
                    elif policy == 'hash_min_damage':
                        cand = key_energy[t].topk(2).indices.tolist()
                        chosen = min(cand, key=lambda h: float(score[h]))
                    elif policy == 'key_hash': chosen = int(key_energy[t].argmax())
                    else: chosen = t % 4
                    cumulative_damage += float(.8**2 * score[chosen])
                    W[chosen] += .8 * k[chosen, :, None] * residual[chosen, None]
                    G[chosen] += k[chosen, :, None] * k[chosen, None]; mass[chosen] += 1
                    assigned.append(chosen)
                reads = torch.einsum('thr,hrv->thv', keys, W)
                evidence = torch.einsum('thr,hrs,ths->th', keys, G, keys) / mass[None].clamp_min(1)
                weights = (32*evidence).masked_fill(mass[None] <= 0, -1e4).softmax(-1)
                actual = (reads * weights[..., None]).sum(1)
                oracle = reads[torch.arange(n, device=dev), torch.tensor(assigned, device=dev)]
                truth = torch.arange(n, device=dev)
                results.append({'n': n, 'anisotropic': anisotropic, 'policy': policy,
                                'cumulative_one_write_damage': cumulative_damage,
                                'actual_read_accuracy_pct': float(((actual @ values.T).argmax(-1)==truth).float().mean()*100),
                                'oracle_written_bank_accuracy_pct': float(((oracle @ values.T).argmax(-1)==truth).float().mean()*100),
                                'read_bank_matches_write_pct': float((weights.argmax(-1)==torch.tensor(assigned,device=dev)).float().mean()*100),
                                'bank_counts': mass.tolist(), 'oracle_not_runtime_state': True})
    print('COLLISION MICROTEST ' + json.dumps(results), flush=True)
    return results


def run_collision_experiment(args, dev):
    root, target = Path(__file__).parent, Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root/'results_collision_routing.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError(target)
    report = {'sanity': collision_sanity(dev), 'microtest': collision_microtest(dev), 'results': {},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'protocol': {'policies': list(COLLISION_POLICIES), 'key_partition': 'fixed DCT64, four orthogonal rank16 candidates',
                           'memory_state': 'W[4,16,24], G[4,16,16], mass[4]; ALL included', 'state_bytes':10256,
                           'budget': 'exact same10256B between routing policies; <=10404B GDN cap, NOT exact equal to GDN',
                           'value_compression': '24 shared DCT value coordinates vs51 in GDN; capacity cost disclosed',
                           'write': 'minimum estimated single-write old-key squared disturbance; before-block snapshot',
                           'intrablock_limit': 'multiple writes may collide inside a block; scores ignore cross terms',
                           'read': 'key-encoder address, Gram/mass alignment softmax temperature32, not value-response energy',
                           'routing_gradient': 'hard write argmin, detached Gram and residual scores; no STE or router CE',
                           'no_prior_aux_dropout_or_multiscale': True, 'cuckoo': 'analogy only; no relocation/eviction/index',
                           'scope': 'one-layer pilot, no novelty guarantee, no guaranteed read-bank identification'},
              'literature': [{'title':'Interference-Aware DeltaNet for Streaming Data','url':'https://arxiv.org/html/2611.34985',
                              'difference':'prior: optimize write direction WITHIN one state; prototype: choose AMONG orthogonal banks'}]}
    def save():
        tmp=target.with_suffix('.json.tmp'); tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(target)
    save()
    if args.collision_sanity_only:
        print('Collision sanity/microtest: '+str(target),flush=True);return
    if args.steps < 11: raise ValueError('OneCycle requires >=11 steps')
    initial_hashes, data_hashes = {}, {}
    for policy in args.collision_policies:
        for seed in args.seeds:
            model=make_collision_model(seed,policy,dev,args.d,args.chunk,args.window,args.half_slow)
            initial_hash=tensor_state_sha256(model)
            if seed in initial_hashes: assert initial_hash==initial_hashes[seed]
            initial_hashes[seed]=initial_hash
            opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
            scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,args.lr,total_steps=args.steps,pct_start=.1)
            gen=torch.Generator(device=dev).manual_seed(10000+seed)
            data_hash,trace=hashlib.sha256(),[];start=time.perf_counter()
            for step in range(args.steps):
                n=int(torch.randint(4,25,(1,),device=dev,generator=gen))
                x,y=mqar(args.batch_size,args.train_length,n,256,dev,gen)
                data_hash.update(x.cpu().numpy().tobytes());data_hash.update(y.cpu().numpy().tobytes())
                model.train();opt.zero_grad(set_to_none=True)
                log=step==0 or (step+1)%args.log_every==0 or step+1==args.steps
                model.collect_readout_stats=log;model.ttt.collect_diagnostics=log
                logits=model(x);loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
                if not torch.isfinite(loss):raise FloatingPointError((policy,seed,step))
                loss.backward();grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();scheduler.step()
                if log:
                    routes=model.ttt.stats['write_bins'];counts=torch.bincount(routes.flatten(),minlength=4).float()
                    row={'step':step+1,'task_loss':float(loss.detach()),'gradient_norm':float(grad),
                         'bank_fraction':(counts/counts.sum()).tolist(),'query_half_readout':dict(model.readout_stats),
                         'gamma':float(model.memory_log_scale.detach().exp())}
                    trace.append(row);print('COLLISION TRAIN '+policy+' seed='+str(seed)+' '+json.dumps(row),flush=True)
            seconds=time.perf_counter()-start;last_loss=float(loss.detach())
            model.zero_grad(set_to_none=True);del opt,scheduler,logits,loss
            model.collect_readout_stats=False;model.readout_stats.clear();model.ttt.collect_diagnostics=False;model.ttt.stats.clear()
            if seed in data_hashes:assert data_hash.hexdigest()==data_hashes[seed]
            data_hashes[seed]=data_hash.hexdigest()
            validation=memory4_validation(model,dev,args.eval_batch,args.eval_repeats)
            metrics,audit=dual_evaluate(model,args,dev,'mqar');assert audit['bytes_per_sequence']==10256
            probes=[collision_route_probe(model,dev,1024,n,args.eval_batch) for n in (16,64)]
            path=target.parent/f'{target.stem}_{policy}_seed{seed}.pt'
            if path.exists():raise FileExistsError(path)
            settings={'swa_gain':model.swa_gain,'memory_gain':model.memory_gain,'memory_rms':True,'learned_scale':True,'gamma_init':.25}
            torch.save({'model':model.state_dict(),'config':vars(args),'gain_config':settings,'policy':policy,'seed':seed},path)
            report['results'].setdefault(policy,[]).append({'seed':seed,'last_loss':last_loss,'loss_trace':trace,
                   'validation':validation,'metrics':metrics,'state_audit':audit,'route_probes':probes,'checkpoint':str(path),
                   'initial_weights_sha256':initial_hash,'training_data_sha256':data_hash.hexdigest(),
                   'slow_parameters':sum(p.numel() for p in model.parameters()),'train_seconds':seconds})
            save();print('DONE COLLISION '+json.dumps({'policy':policy,'seed':seed,**validation,
                     'T1024_n16':metrics['T1024_n16'],'T1024_n64':metrics['T1024_n64'],'T2048_n64':metrics['T2048_n64'],
                     'state_bytes':audit['bytes_per_sequence']}),flush=True)
            del model
            if dev.type=='cuda':torch.cuda.empty_cache()
    report['same_initial_parameters_and_data_across_policies']=True;save()
    print('Collision experiment: '+str(target),flush=True)


def run_collision_replication(args, dev):
    """key_hash eight-seed MQAR/LM replication with paired statistics vs learned_gamma025."""
    root, target = Path(__file__).parent, Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root/f'results_collision_{args.collision_task}_8seeds.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError(target)
    task = args.collision_task
    streams, corpus = (None, None)
    if task == 'lm':
        if not args.lm_corpus: raise ValueError('LM needs --lm-corpus')
        streams, corpus = load_wikitext_mirror(args.lm_corpus)
    payload = {'config': vars(args), 'task': task, 'policy': 'key_hash', 'corpus': corpus,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'protocol': {'seeds': list(args.seeds), 'steps': args.steps, 'state_bytes': 10256,
                            'baseline': 'learned_gamma025 8-seed results_replication files, 10404B',
                            'budget': '10256B is BELOW the 10404B GDN cap but value dim is 24 vs 51',
                            'routing': 'deterministic key-block energy argmax; no labels, no index table',
                            'read': 'key-encoder Gram/mass evidence softmax tau32; no value-response energy',
                            'bank_metrics': 'read-bank top1 match and write-bank load on MQAR probes only',
                            'lm': 'separate from-scratch byte models; per-window state reset',
                            'scope': 'one-layer pilot; no official word PPL, no joint-checkpoint claim'},
               'results': [], 'summary': {}, 'statistics': {}}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    for seed in args.seeds:
        model = make_collision_model(seed, 'key_hash', dev, args.d, args.chunk, args.window, args.half_slow)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
        gen = torch.Generator(device=dev).manual_seed(10000+seed)
        cpu_gen = torch.Generator().manual_seed(10000+seed)
        data_hash, trace = hashlib.sha256(), []
        start = time.perf_counter()
        for step in range(args.steps):
            if task == 'mqar':
                n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
                x, y = mqar(args.batch_size, args.train_length, n, 256, dev, gen)
            else:
                offsets = torch.randint(0, streams['train'].numel()-args.train_length-1,
                                        (args.batch_size,), generator=cpu_gen)
                ids = offsets[:, None]+torch.arange(args.train_length)[None]
                x, y = streams['train'][ids].to(dev), streams['train'][ids+1].to(dev)
            data_hash.update(x.cpu().numpy().tobytes()); data_hash.update(y.cpu().numpy().tobytes())
            model.train(); opt.zero_grad(set_to_none=True)
            log = step == 0 or (step+1) % args.log_every == 0 or step+1 == args.steps
            model.collect_readout_stats = log; model.ttt.collect_diagnostics = log and task == 'mqar'
            logits = model(x, task=task)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            if not torch.isfinite(loss): raise FloatingPointError((seed, step))
            loss.backward(); grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step(); scheduler.step()
            if log:
                row = {'step': step+1, 'task_loss': float(loss.detach()), 'gradient_norm': float(grad),
                       'gamma': float(model.memory_log_scale.detach().exp())}
                if task == 'mqar':
                    counts = torch.bincount(model.ttt.stats['write_bins'].flatten(), minlength=4).float()
                    row['bank_fraction'] = (counts/counts.sum()).tolist()
                trace.append(row)
                print('COLLISION8 '+task+' seed='+str(seed)+' '+json.dumps(row), flush=True)
        if dev.type == 'cuda': torch.cuda.synchronize(dev)
        seconds, last_loss = time.perf_counter()-start, float(loss.detach())
        model.zero_grad(set_to_none=True); del opt, scheduler, logits, loss
        model.collect_readout_stats = False; model.readout_stats.clear()
        model.ttt.collect_diagnostics = False; model.ttt.stats.clear()
        if dev.type == 'cuda': torch.cuda.empty_cache()
        probes = []
        validation = memory4_validation(model, dev, args.eval_batch, args.eval_repeats) if task == 'mqar' else {}
        if task == 'mqar':
            probes = [collision_route_probe(model, dev, 1024, n, args.eval_batch) for n in (16, 64)]
        metrics, audit = dual_evaluate(model, args, dev, task, streams)
        assert audit['bytes_per_sequence'] == 10256
        path = target.parent/f'{target.stem}_seed{seed}.pt'
        torch.save({'model': model.state_dict(), 'config': vars(args), 'policy': 'key_hash', 'seed': seed,
                    'gain_config': {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain,
                                    'memory_rms': True, 'learned_scale': True, 'gamma_init': .25}}, path)
        payload['results'].append({'seed': seed, 'last_loss': last_loss, 'loss_trace': trace,
                                   'validation': validation, 'metrics': metrics, 'state_audit': audit,
                                   'route_probes': probes, 'checkpoint': str(path),
                                   'training_data_sha256': data_hash.hexdigest(),
                                   'slow_parameters': sum(p.numel() for p in model.parameters()),
                                   'train_seconds': seconds})
        keys = [k for k in metrics if k.startswith('T') or k.endswith('byte_ppl')]
        payload['summary'] = {k: {'mean': mean(r['metrics'][k] for r in payload['results']),
                                  'std': stdev(r['metrics'][k] for r in payload['results']) if len(payload['results']) > 1 else None,
                                  'min': min(r['metrics'][k] for r in payload['results']),
                                  'max': max(r['metrics'][k] for r in payload['results'])} for k in keys}
        save()
        print('DONE COLLISION8 '+json.dumps({'task': task, 'seed': seed, **validation,
              'T1024_n16': metrics.get('T1024_n16'), 'T1024_n64': metrics.get('T1024_n64'),
              'T2048_n64': metrics.get('T2048_n64'), 'valid_T256_ppl': metrics.get('valid_T256_byte_ppl'),
              'test_T256_ppl': metrics.get('test_T256_byte_ppl'), 'state_bytes': audit['bytes_per_sequence']}), flush=True)
        del model
        if dev.type == 'cuda': torch.cuda.empty_cache()
    baseline_file = root/f'results_replication_{task}_8seeds.json'
    baseline = json.loads(baseline_file.read_text(encoding='utf-8'))
    base_rows = {row['seed']: row for row in baseline['results']['learned_gamma025']}
    assert sorted(base_rows) == sorted(args.seeds)
    comparisons = {}
    if task == 'mqar':
        for metric in ('T1024_n16', 'T1024_n64', 'T2048_n64'):
            diffs = [r['metrics'][metric]-base_rows[r['seed']]['metrics'][metric] for r in payload['results']]
            comparisons[metric] = paired_statistics(diffs)
    else:
        for metric in ('valid_T256_byte_nll', 'test_T256_byte_nll', 'test_T1024_byte_nll', 'test_T2048_byte_nll'):
            diffs = [r['metrics'][metric]-base_rows[r['seed']]['metrics'][metric] for r in payload['results']]
            comparisons[metric] = paired_statistics(diffs, log_ratio=True)
    holm_adjust(list(comparisons.values()))
    payload['statistics'] = {'baseline': 'learned_gamma025 8 seeds', 'unit': 'paired seed',
                             'caveat': 'p>0.05 is not equivalence; no non-inferiority margin was pre-registered',
                             'comparisons': comparisons}
    save()
    print('Collision replication: '+str(target), flush=True)


FULL_BANK_HALVES = (2., 8., 32., 64.)


class FullBankMemory(CollisionBankMemory):
    """key_hash banks + heterogeneous per-bank half-lives + decoupled prior residual + overflow.

    State stays W[4,16,24]+G[4,16,16]+mass[4]=10256B. Prior adds SLOW parameters only.
    Auxiliary MSE trains w_prior on detached targets; main task does not update prior.
    Overflow splits a write between the key's top-2 banks only when estimated damage is high.
    """
    def __init__(self, d, C=32, halves=FULL_BANK_HALVES, prior=True, overflow=True,
                 overflow_tau=.5, aux_weight=.1):
        super().__init__(d, 'key_hash', C=C, half_slow=halves[-1])
        if len(halves) != 4: raise ValueError('Need four bank half-lives')
        self.halves, self.use_prior, self.use_overflow = tuple(halves), prior, overflow
        self.overflow_tau, self.aux_weight = overflow_tau, aux_weight

    def bank_decay(self, xc):
        return torch.stack([self.decay(xc, half) for half in self.halves], 1)

    def forward(self, x, write_limit=None):
        B, T, _ = x.shape
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        limit = T if write_limit is None else int(write_limit)
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        qfull = F.normalize(self.w_q(x), dim=-1) @ self.basis
        kfull = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        afull = F.normalize(self.w_k(x), dim=-1) @ self.basis
        vfull = self.w_v(x) @ self.basis
        energy = kfull.reshape(B, T, 4, 16).square().sum(-1)
        k = F.normalize(kfull.reshape(B, T, 4, 16), dim=-1)
        q = F.normalize(qfull.reshape(B, T, 4, 16), dim=-1)
        address = F.normalize(afull.reshape(B, T, 4, 16), dim=-1)
        if self.use_prior:
            prior = self.w_prior(kfull)
            target = vfull - prior
            self.aux_loss = F.mse_loss(self.w_prior(kfull[:, :limit].detach()),
                                       vfull[:, :limit].detach()) if limit else x.new_zeros(())
        else:
            target = vfull
            self.aux_loss = x.new_zeros(())
        values = target[..., :24]
        W, G, mass = x.new_zeros(B, 4, 16, 24), x.new_zeros(B, 4, 16, 16), x.new_zeros(B, 4)
        outputs, routes, weights_saved, overflow_saved = [], [], [], []
        for start in range(0, T, self.C):
            end = min(start+self.C, T)
            qc, ac = q[:, start:end], address[:, start:end]
            evidence = self.overlap(ac, G)/mass[:, None].clamp_min(1e-8)
            logits = (self.read_temperature*evidence).masked_fill(mass[:, None] <= 0., -1e4)
            weights = logits.softmax(-1)
            reads = torch.einsum('bthr,bhrv->bthv', qc, W)
            outputs.append((reads*weights[..., None]).sum(2))
            if self.collect_diagnostics: weights_saved.append(weights.detach())
            count = min(end, limit)-start
            if count <= 0: continue
            xc, kc = x[:, start:start+count], k[:, start:start+count]
            eta = 1.5*self.w_eta(xc).sigmoid()
            decay = self.bank_decay(xc)  # [B,4,1,1]: one scalar per bank per block
            faded = W*decay
            predicted = torch.einsum('bthr,bhrv->bthv', kc, faded)
            error = values[:, start:start+count, None]-predicted
            score = self.overlap(kc.detach(), G)*error.detach().square().sum(-1)
            primary = energy[:, start:start+count].detach().argmax(-1)
            top2 = energy[:, start:start+count].detach().topk(2, dim=-1).indices
            selection = F.one_hot(primary, 4).to(x.dtype)
            overflow_flag = torch.zeros_like(eta)
            if self.use_overflow:
                chosen_score = score.gather(-1, primary[..., None]).squeeze(-1)
                mean_score = score.mean(-1)
                overflow_flag = (chosen_score > self.overflow_tau*mean_score).to(x.dtype)
                secondary = top2[..., 1]
                second_sel = F.one_hot(secondary, 4).to(x.dtype)
                # Half write to each candidate only under high estimated damage.
                selection = selection*(1.-.5*overflow_flag[..., None]) + second_sel*(.5*overflow_flag[..., None])
            weighted = kc*(eta[..., None]*selection[..., None])
            W = faded + torch.einsum('bthr,bthv->bhrv', weighted, error)/count
            G = G*decay + torch.einsum('bthr,bths->bhrs', kc.detach()*selection[..., None], kc.detach())/count
            mass = mass*decay[:, :, 0, 0] + selection.sum(1)/count
            if self.collect_diagnostics:
                routes.append(primary.detach()); overflow_saved.append(overflow_flag.detach())
        self.last_state = {'W': W.detach().clone(), 'key_gram': G.detach().clone(),
                           'mass': mass.detach().clone()} if self.capture_state else {}
        self.stats = {'write_bins': torch.cat(routes, 1), 'read_weights': torch.cat(weights_saved, 1),
                      'overflow_fraction': torch.cat(overflow_saved, 1).mean()} if self.collect_diagnostics and routes else {}
        return self.out(F.pad(torch.cat(outputs, 1), (0, 40)) @ self.basis.T)


def make_full_model(seed, dev, d=128, C=32, window=32, prior=True, overflow=True, halves=FULL_BANK_HALVES,
                    overflow_tau=.5, aux_weight=.1):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window, half_slow=halves[-1]).to(dev)
    layer = FullBankMemory(d, C=C, halves=halves, prior=prior, overflow=overflow,
                           overflow_tau=overflow_tau, aux_weight=aux_weight).to(dev)
    layer.load_state_dict(model.ttt.state_dict(), strict=True)
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    return model


def run_full_bank_experiment(args, dev):
    """Route B: full mechanism vs key_hash vs GDN baseline, same data/seed/steps."""
    root, target = Path(__file__).parent, Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root/f'results_full_bank_{args.collision_task}.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError(target)
    task = args.collision_task
    streams, corpus = (None, None)
    if task == 'lm':
        if not args.lm_corpus: raise ValueError('LM needs --lm-corpus')
        streams, corpus = load_wikitext_mirror(args.lm_corpus)
    payload = {'config': vars(args), 'task': task, 'corpus': corpus, 'results': {}, 'summary': {}, 'statistics': {},
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'protocol': {'variants': list(args.full_variants), 'state_bytes': 10256,
                            'halves': list(FULL_BANK_HALVES), 'routing': 'deterministic key-block energy argmax',
                            'prior': 'w_prior(k) subtracted from value target; aux MSE on detached targets only',
                            'overflow': 'top-2 split only when estimated damage exceeds tau*mean',
                            'baseline': 'learned_gamma025 8-seed replication files', 'steps': args.steps},
               'scope': 'one-layer pilot; LM and MQAR separately trained'}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    def build(seed, variant):
        halves = tuple(args.full_halves) if args.full_halves else FULL_BANK_HALVES
        tau, aux_w = args.overflow_tau, args.prior_aux_weight
        if variant == 'full': return make_full_model(seed, dev, args.d, args.chunk, args.window, True, True, halves, tau, aux_w)
        if variant == 'no_prior': return make_full_model(seed, dev, args.d, args.chunk, args.window, False, True, halves, tau, aux_w)
        if variant == 'no_overflow': return make_full_model(seed, dev, args.d, args.chunk, args.window, True, False, halves, tau, aux_w)
        if variant == 'homogeneous': return make_full_model(seed, dev, args.d, args.chunk, args.window, False, False,
                                                           (halves[-1],)*4, tau, aux_w)
        raise ValueError(variant)
    for variant in args.full_variants:
        for seed in args.seeds:
            model = build(seed, variant)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
            gen = torch.Generator(device=dev).manual_seed(10000+seed)
            cpu_gen = torch.Generator().manual_seed(10000+seed)
            trace, start = [], time.perf_counter()
            for step in range(args.steps):
                if task == 'mqar':
                    n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
                    x, y = mqar(args.batch_size, args.train_length, n, 256, dev, gen)
                else:
                    offsets = torch.randint(0, streams['train'].numel()-args.train_length-1,
                                            (args.batch_size,), generator=cpu_gen)
                    ids = offsets[:, None]+torch.arange(args.train_length)[None]
                    x, y = streams['train'][ids].to(dev), streams['train'][ids+1].to(dev)
                model.train(); opt.zero_grad(set_to_none=True)
                log = step == 0 or (step+1) % args.log_every == 0 or step+1 == args.steps
                model.collect_readout_stats = log; model.ttt.collect_diagnostics = log and task == 'mqar'
                logits = model(x, task=task)
                ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                aux = getattr(model.ttt, 'aux_loss', None)
                if aux is None: aux = x.new_zeros(())
                loss = ce + getattr(model.ttt, 'aux_weight', 0.)*aux
                if not torch.isfinite(loss): raise FloatingPointError((variant, seed, step))
                loss.backward(); grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step(); scheduler.step()
                if log:
                    row = {'step': step+1, 'task_loss': float(ce.detach()), 'prior_mse': float(aux.detach()),
                           'gradient_norm': float(grad), 'gamma': float(model.memory_log_scale.detach().exp())}
                    if task == 'mqar':
                        counts = torch.bincount(model.ttt.stats['write_bins'].flatten(), minlength=4).float()
                        row['bank_fraction'] = (counts/counts.sum()).tolist()
                        row['overflow_fraction'] = float(model.ttt.stats.get('overflow_fraction', 0.))
                    trace.append(row)
                    print('FULLBANK '+variant+' '+task+' seed='+str(seed)+' '+json.dumps(row), flush=True)
            if dev.type == 'cuda': torch.cuda.synchronize(dev)
            seconds, last_ce = time.perf_counter()-start, float(ce.detach())
            model.zero_grad(set_to_none=True); del opt, scheduler, logits, loss, ce, aux
            model.collect_readout_stats = False; model.readout_stats.clear()
            model.ttt.collect_diagnostics = False; model.ttt.stats.clear()
            if dev.type == 'cuda': torch.cuda.empty_cache()
            validation = memory4_validation(model, dev, args.eval_batch, args.eval_repeats) if task == 'mqar' else {}
            probes = [collision_route_probe(model, dev, 1024, n, args.eval_batch) for n in (16, 64)] if task == 'mqar' else []
            metrics, audit = dual_evaluate(model, args, dev, task, streams)
            assert audit['bytes_per_sequence'] == 10256
            path = target.parent/f'{target.stem}_{variant}_seed{seed}.pt'
            torch.save({'model': model.state_dict(), 'config': vars(args), 'variant': variant, 'seed': seed,
                        'gain_config': {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain,
                                        'memory_rms': True, 'learned_scale': True, 'gamma_init': .25}}, path)
            payload['results'].setdefault(variant, []).append({'seed': seed, 'last_ce': last_ce, 'loss_trace': trace,
                    'validation': validation, 'metrics': metrics, 'state_audit': audit, 'route_probes': probes,
                    'checkpoint': str(path), 'slow_parameters': sum(p.numel() for p in model.parameters()),
                    'train_seconds': seconds})
            keys = [k for k in metrics if k.startswith('T') or k.endswith('byte_ppl')]
            payload['summary'][variant] = {k: {'mean': mean(r['metrics'][k] for r in payload['results'][variant]),
                                              'std': stdev(r['metrics'][k] for r in payload['results'][variant])
                                              if len(payload['results'][variant]) > 1 else None} for k in keys}
            save()
            print('DONE FULLBANK '+json.dumps({'variant': variant, 'task': task, 'seed': seed, **validation,
                  'T1024_n16': metrics.get('T1024_n16'), 'T1024_n64': metrics.get('T1024_n64'),
                  'T2048_n64': metrics.get('T2048_n64'), 'test_T256_ppl': metrics.get('test_T256_byte_ppl'),
                  'state_bytes': audit['bytes_per_sequence']}), flush=True)
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
    if len(args.seeds) > 1:
        baseline = json.loads((root/f'results_replication_{task}_8seeds.json').read_text(encoding='utf-8'))
        base_rows = {row['seed']: row for row in baseline['results']['learned_gamma025']}
        stats = {}
        for variant, rows in payload['results'].items():
            if any(r['seed'] not in base_rows for r in rows): continue
            entry = {}
            metric_list = ('T1024_n16', 'T1024_n64', 'T2048_n64') if task == 'mqar' else \
                          ('valid_T256_byte_nll', 'test_T256_byte_nll', 'test_T2048_byte_nll')
            for metric in metric_list:
                diffs = [r['metrics'][metric]-base_rows[r['seed']]['metrics'][metric] for r in rows]
                entry[metric] = paired_statistics(diffs, log_ratio=metric.endswith('nll'))
            holm_adjust(list(entry.values()))
            stats[variant] = entry
        payload['statistics'] = {'baseline': 'learned_gamma025', 'unit': 'paired seed',
                                 'caveat': 'p>0.05 is not equivalence', 'comparisons': stats}
        save()
    print('Full-bank experiment: '+str(target), flush=True)


class HashBankMemory(DualTimescaleMemory):
    """Deterministic key-hash banks with NO Gram state; value dim widened to fill budget.

    Same w_k encoder produces the bank index at write (token t) and at read (query t),
    so write-read consistency needs no stored index and no second-order sketch.
    4x16xV W + 4 mass floats: V=40 -> 10256B, V=51 -> 13072B.
    """
    def __init__(self, d, C=32, half_slow=64., value_dim=40, prior=True, aux_weight=.1):
        super().__init__(d, 'gdn_budget', C=C, half_slow=half_slow)
        if value_dim < 1 or value_dim > 64: raise ValueError('value_dim must be 1..64')
        self.value_dim, self.use_prior, self.aux_weight = value_dim, prior, aux_weight
        self.banks = 4

    def forward(self, x, write_limit=None):
        B, T, _ = x.shape
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        qfull = F.normalize(self.w_q(x), dim=-1) @ self.basis
        kfull = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        araw = (self.w_k(x) @ self.basis).reshape(B, T, 4, 16)
        # Bank choice must use the UNNORMALIZED block energy: after per-block
        # L2 normalization every block has energy exactly 1 and argmax would
        # be constant (the bug already found in the microtest).
        # Write routes on the KEY token (previous position), read routes on the
        # QUERY token; in MQAR the cue is the same token on both sides, so the
        # two maps agree exactly. Routing the write on the current token instead
        # would break write-read consistency for every bound pair.
        key_energy = kfull.reshape(B, T, 4, 16).square().sum(-1)
        address_energy = araw.square().sum(-1)
        vfull = self.w_v(x) @ self.basis
        q = F.normalize(qfull.reshape(B, T, 4, 16), dim=-1)
        k = F.normalize(kfull.reshape(B, T, 4, 16), dim=-1)
        address = F.normalize(araw, dim=-1)
        if self.use_prior:
            prior = self.w_prior(kfull)
            target = vfull - prior
            self.aux_loss = F.mse_loss(self.w_prior(kfull[:, :limit].detach()),
                                       vfull[:, :limit].detach()) if limit else x.new_zeros(())
        else:
            target, self.aux_loss = vfull, x.new_zeros(())
        values = target[..., :self.value_dim]
        W = x.new_zeros(B, 4, 16, self.value_dim)
        mass = x.new_zeros(B, 4)
        outputs, routes = [], []
        for start in range(0, T, self.C):
            end = min(start+self.C, T)
            qc, ac = q[:, start:end], address[:, start:end]
            bank = address_energy[:, start:end].argmax(-1)
            gathered = W.gather(1, bank[:, :, None, None].expand(-1, -1, 16, self.value_dim))
            outputs.append(torch.einsum('btr,btrv->btv', qc.gather(2, bank[:, :, None, None].expand(-1, -1, 16, 1)).squeeze(-1), gathered))
            if self.collect_diagnostics: routes.append(bank.detach())
            count = min(end, limit)-start
            if count <= 0: continue
            xc, kc = x[:, start:start+count], k[:, start:start+count]
            bc = key_energy[:, start:start+count].argmax(-1)
            eta = 1.5*self.w_eta(xc).sigmoid()
            # Homogeneous decay: one content-dependent scalar per chunk, shared
            # by all four banks, so `faded` stays [B,4,16,V] broadcastable.
            decay = self.decay(xc, self.half_slow).mean(1)
            faded = W*decay[:, :, None, None]
            predicted = torch.einsum('btr,btrv->btv', kc.gather(2, bc[:, :, None, None].expand(-1, -1, 16, 1)).squeeze(-1),
                                     faded.gather(1, bc[:, :, None, None].expand(-1, -1, 16, self.value_dim)))
            error = values[:, start:start+count] - predicted
            selection = F.one_hot(bc, 4).to(x.dtype)
            W = faded + torch.einsum('bthr,btv->bhrv', kc*(eta[..., None]*selection[..., None]), error)/count
            mass = mass*decay + selection.sum(1)/count
        self.last_state = {'W': W.detach().clone(), 'mass': mass.detach().clone()} if self.capture_state else {}
        self.stats = {'write_bins': torch.cat(routes, 1)} if self.collect_diagnostics and routes else {}
        return self.out(F.pad(torch.cat(outputs, 1), (0, 64-self.value_dim)) @ self.basis.T)


def make_hash_model(seed, dev, d=128, C=32, window=32, value_dim=40, prior=True, aux_weight=.1):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = HashBankMemory(d, C=C, value_dim=value_dim, prior=prior, aux_weight=aux_weight).to(dev)
    layer.load_state_dict(model.ttt.state_dict(), strict=True)
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    # Declared, audited fast-state budget (floats per sequence) for this layer.
    model.state_float_budget = value_dim*16*4+4 if isinstance(layer, HashBankMemory) else 4*16*24+4*16*16+4
    return model


def hash_bank_sanity(dev):
    """Structural checks for the Gram-free deterministic-bank layer.

    Reports exactly what is and is not established: no claim about accuracy,
    no claim that the shared w_k encoder is a collision-free hash.
    """
    checks = {}
    cases = (('hash40_prior', 40, True, 10256, lambda: make_hash_model(811, dev, 32, 8, 8, 40, True)),
             ('hash40_noprior', 40, False, 10256, lambda: make_hash_model(811, dev, 32, 8, 8, 40, False)),
             ('hash51_prior', 51, True, 13072, lambda: make_hash_model(811, dev, 32, 8, 8, 51, True)),
             ('asym2_prior', 51, True, 10208, lambda: make_asym_model(811, dev, 32, 8, 8, 2, 25)),
             ('asym4_prior', 51, True, 9808, lambda: make_asym_model(811, dev, 32, 8, 8, 4, 12)),
             ('asym2_prior_ov', 51, True, 10208, lambda: make_asym_model(811, dev, 32, 8, 8, 2, 25, overflow_tau=.5)))
    for variant, value_dim, prior, budget, builder in cases:
        model = builder()
        banks = model.ttt.banks
        torch.manual_seed(811)
        reference = DualBenchmarkModel(256, 32, 'gdn_budget', C=8, window=8).to(dev)
        shared = all(torch.equal(v, reference.ttt.state_dict()[k]) for k, v in model.ttt.state_dict().items())
        assert shared and set(model.ttt.state_dict()) == set(reference.ttt.state_dict())
        x, y = mqar(2, 70, 4, 256, dev, torch.Generator(device=dev).manual_seed(812))
        model.eval(); model.ttt.capture_state = True; model.ttt.collect_diagnostics = True
        with torch.no_grad():
            original = model(x)
            state = {n: v.clone() for n, v in model.ttt.last_state.items()}
            changed = x.clone(); changed[:, 13:] = (changed[:, 13:] + 1) % 256
            causal = float((original[:, :13] - model(changed)[:, :13]).abs().max())
            assert causal < 2e-5, causal
            changed = x.clone(); changed[:, 35:] = (changed[:, 35:] + 1) % 256
            model(changed); frozen = all(torch.equal(v, model.ttt.last_state[n]) for n, v in state.items())
            assert frozen
            bytes_per_sequence = sum(v.numel()*v.element_size()//2 for v in state.values())
            assert bytes_per_sequence == budget, (bytes_per_sequence, budget)
            routes = model.ttt.stats['write_bins']
            counts = torch.bincount(routes.flatten(), minlength=banks).float()
            fraction = (counts/counts.sum()).tolist()
            assert max(fraction) < .95, fraction
            model(x, task='lm'); modified = x.clone(); modified[:, 13:] = (modified[:, 13:]+1) % 256
            lm_causal = float((model(x, task='lm')[:, :13] - model(modified, task='lm')[:, :13]).abs().max())
            assert lm_causal < 2e-5, lm_causal
            # Write-limit freeze: replaying the query half must not touch state.
            features = model.emb(x)
            model.ttt(features, write_limit=32)
            limited = {n: v.clone() for n, v in model.ttt.last_state.items()}
            model.ttt(features[:, :32])
            replay = all(torch.equal(v, model.ttt.last_state[n]) for n, v in limited.items())
            assert replay
        model.ttt.capture_state = False; model.ttt.last_state.clear()
        model.ttt.collect_diagnostics = False; model.ttt.stats.clear()
        model.train(); model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert finite
        # The auxiliary prior loss sees detached inputs only, so it must not move
        # the key/query/value projections; the task loss may still reach w_prior
        # through the residual target, which is reported, not hidden.
        model.zero_grad(set_to_none=True)
        aux_isolated, prior_grad = None, None
        if prior:
            model.ttt(model.emb(x))
            assert model.ttt.aux_loss.requires_grad, 'aux loss has no graph: prior would never train'
            model.ttt.aux_loss.backward()
            aux_isolated = all(getattr(model.ttt, n).weight.grad is None or
                               float(getattr(model.ttt, n).weight.grad.abs().max()) == 0.
                               for n in ('w_q', 'w_k', 'w_v'))
            prior_grad = float(model.ttt.w_prior.weight.grad.abs().max())
            assert aux_isolated and prior_grad > 0.
        model.zero_grad(set_to_none=True)
        checks[variant] = {'state_bytes_per_sequence': bytes_per_sequence, 'budget': budget,
                           'causal_error': causal, 'lm_causal_error': lm_causal,
                           'query_state_frozen': frozen, 'write_limit_replay_exact': replay,
                           'shared_initial_parameters': shared, 'write_bank_fraction': fraction,
                           'finite_gradients': finite, 'aux_isolated_from_projections': aux_isolated,
                           'aux_prior_grad_max': prior_grad,
                           'task_gradient_reaches_w_prior': prior,
                           'shared_encoder_is_not_collision_free': True,
                           'no_index_table_no_labels_no_gram': True}
        del model, reference
        if dev.type == 'cuda': torch.cuda.empty_cache()
    return checks


ASYM_CONFIGS = {'asym2': (2, 25), 'asym4': (4, 12)}
# Non-memory submodules that can be transplanted from a donor seed. The memory
# layer (ttt) is NEVER transplanted: the point is to leave the failing seed's
# fast-weight path untouched and move only the shared trunk.
TRANSPLANT_GROUPS = {'transplant_none': (),
                     'transplant_emb': ('emb',),
                     'transplant_head': ('head',),
                     'transplant_emb_head': ('emb', 'head'),
                     'transplant_swa_norm': ('swa', 'norm'),
                     'transplant_gate': ('gate',),
                     'transplant_all': ('emb', 'head', 'swa', 'norm', 'gate')}


class AsymBankMemory(DualTimescaleMemory):
    """Full-width value banks with stateless shared-address routing.

    No Gram, no index table: the routing address is a slow projection, so it
    costs zero fast-state bytes and the whole budget goes to values.
      2 banks x 25 key dim x 51 value + 2 mass = 2552 floats = 10208 B
      4 banks x 12 key dim x 51 value + 4 mass = 2452 floats =  9808 B
    Read fuses banks by (address energy share) x (bank readout L2 norm), so an
    empty or unmatched bank contributes ~0 without any stored occupancy bit.
    """
    def __init__(self, d, banks, key_dim, C=32, half_slow=64., value_dim=51,
                 prior=True, aux_weight=.1, overflow_tau=None, read_mode='norm', residual_read=False,
                 residual_eta=False, residual_eta_lambda=1.):
        super().__init__(d, 'gdn_budget', C=C, half_slow=half_slow)
        if banks*key_dim > 64: raise ValueError('banks*key_dim must fit the 64-d basis')
        if read_mode not in ('norm', 'share', 'hard'): raise ValueError(read_mode)
        self.banks, self.key_dim, self.value_dim = banks, key_dim, value_dim
        self.use_prior, self.aux_weight = prior, aux_weight
        self.overflow_tau, self.read_mode = overflow_tau, read_mode
        self.residual_read = residual_read and prior
        # Zero-state write-step control: an already-stored pair has a small Delta
        # residual and gets a smaller write, so it is not erased and rewritten.
        self.residual_eta, self.residual_eta_lambda = residual_eta, residual_eta_lambda

    def split(self, full, B, T):
        blocks = full[:, :, :self.banks*self.key_dim].reshape(B, T, self.banks, self.key_dim)
        return F.normalize(blocks, dim=-1), blocks.square().sum(-1)

    def forward(self, x, write_limit=None):
        B, T, _ = x.shape
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        qraw = self.w_q(x) @ self.basis
        kraw = self.w_k(previous) @ self.basis
        araw = self.w_k(x) @ self.basis
        qb, _ = self.split(qraw, B, T)
        kb, key_energy = self.split(kraw, B, T)
        ab, address_energy = self.split(araw, B, T)
        vfull = self.w_v(x) @ self.basis
        if self.use_prior:
            kfull = F.normalize(kraw, dim=-1)
            prior = self.w_prior(kfull)
            target = vfull - prior
            self.aux_loss = F.mse_loss(self.w_prior(kfull[:, :limit].detach()),
                                       vfull[:, :limit].detach()) if limit else x.new_zeros(())
        else:
            target, self.aux_loss = vfull, x.new_zeros(())
        values = target[..., :self.value_dim]
        W = x.new_zeros(B, self.banks, self.key_dim, self.value_dim)
        mass = x.new_zeros(B, self.banks)
        outputs, routes, overflow_flags = [], [], []
        for start in range(0, T, self.C):
            end = min(start+self.C, T)
            qc, ac = qb[:, start:end], ab[:, start:end]
            share = address_energy[:, start:end]
            share = share / share.sum(-1, keepdim=True).clamp_min(1e-8)
            reads = torch.einsum('bthr,bhrv->bthv', qc, W)
            if self.read_mode == 'hard':
                bank = address_energy[:, start:end].argmax(-1)
                outputs.append(reads.gather(2, bank[:, :, None, None].expand(-1, -1, 1, self.value_dim)).squeeze(2))
            else:
                weight = share * reads.norm(dim=-1) + 1e-6*share if self.read_mode == 'norm' else share
                weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
                outputs.append((reads*weight[..., None]).sum(2))
            count = min(end, limit)-start
            if count <= 0: continue
            xc, kc = x[:, start:start+count], kb[:, start:start+count]
            bc = key_energy[:, start:start+count].argmax(-1)
            eta = 1.5*self.w_eta(xc).sigmoid()
            decay = self.decay(xc, self.half_slow).mean(1)
            faded = W*decay[:, :, None, None]
            gathered = faded.gather(1, bc[:, :, None, None].expand(-1, -1, self.key_dim, self.value_dim))
            predicted = torch.einsum('btr,btrv->btv', kc.gather(2, bc[:, :, None, None].expand(-1, -1, self.key_dim, 1)).squeeze(-1), gathered)
            error = values[:, start:start+count] - predicted
            if self.residual_eta:
                # Small residual => the pair is already stored, so the write is
                # damped and the existing entry is not erased and rewritten.
                rel = error.norm(dim=-1) / values[:, start:start+count].norm(dim=-1).clamp_min(1e-6)
                eta = eta / (1. + self.residual_eta_lambda*rel[..., None])
            selection = F.one_hot(bc, self.banks).to(x.dtype)
            if self.overflow_tau is not None:
                # Instantaneous, stateless collision test: relative Delta residual.
                flag = (error.norm(dim=-1) > self.overflow_tau*values[:, start:start+count].norm(dim=-1)).to(x.dtype)
                second = key_energy[:, start:start+count].topk(2, dim=-1).indices[..., 1]
                selection = selection*(1.-.5*flag[..., None]) + F.one_hot(second, self.banks).to(x.dtype)*(.5*flag[..., None])
                if self.collect_diagnostics: overflow_flags.append(flag.detach())
            W = faded + torch.einsum('bthr,btv->bhrv', kc*(eta[..., None]*selection[..., None]), error)/count
            mass = mass*decay + selection.sum(1)/count
            if self.collect_diagnostics: routes.append(bc.detach())
        self.last_state = {'W': W.detach().clone(), 'mass': mass.detach().clone()} if self.capture_state else {}
        self.stats = {'write_bins': torch.cat(routes, 1)} if self.collect_diagnostics and routes else {}
        if overflow_flags: self.stats['overflow'] = torch.cat(overflow_flags, 1)
        read = torch.cat(outputs, 1)
        if self.residual_read:
            # Direction A: the slow prior restores the predictable part at read
            # time, so the fast state only has to hold the unpredictable residual.
            read = read + prior[..., :self.value_dim]
        return self.out(F.pad(read, (0, 64-self.value_dim)) @ self.basis.T)


def make_asym_model(seed, dev, d=128, C=32, window=32, banks=2, key_dim=25,
                    prior=True, aux_weight=.1, overflow_tau=None, read_mode='norm', residual_read=False,
                    residual_eta=False, residual_eta_lambda=1.):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = AsymBankMemory(d, banks, key_dim, C=C, prior=prior, aux_weight=aux_weight,
                           overflow_tau=overflow_tau, read_mode=read_mode,
                           residual_read=residual_read, residual_eta=residual_eta,
                           residual_eta_lambda=residual_eta_lambda).to(dev)
    layer.load_state_dict(model.ttt.state_dict(), strict=True)
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = banks*key_dim*51+banks
    return model


def make_transplant_model(seed, donor, modules, dev, d=128, C=32, window=32, aux_weight=.1):
    """Seed `seed` everywhere, then copy ONLY `modules` from the donor seed.

    The memory layer (ttt), the optimizer, the data stream and every other
    parameter stay exactly as the failing seed produced them, so any change in
    the outcome is attributable to the transplanted trunk modules alone.
    """
    model = make_asym_model(seed, dev, d, C, window, 2, 25, True, aux_weight, None, 'hard')
    if not modules: return model
    source = make_asym_model(donor, dev, d, C, window, 2, 25, True, aux_weight, None, 'hard')
    for name in modules:
        getattr(model, name).load_state_dict(getattr(source, name).state_dict())
    del source
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return model


def transplant_audit(model, seed, donor, modules, dev, d=128, C=32, window=32, aux_weight=.1):
    """Prove the transplant moved exactly the intended modules and nothing else."""
    plain = make_asym_model(seed, dev, d, C, window, 2, 25, True, aux_weight, None, 'hard')
    ref = make_asym_model(donor, dev, d, C, window, 2, 25, True, aux_weight, None, 'hard')
    audit = {}
    for name in ('emb', 'swa', 'gate', 'norm', 'head', 'ttt'):
        got = getattr(model, name).state_dict()
        same_as_failing = all(torch.equal(v, getattr(plain, name).state_dict()[k]) for k, v in got.items())
        same_as_donor = all(torch.equal(v, getattr(ref, name).state_dict()[k]) for k, v in got.items())
        seed_free = same_as_failing and same_as_donor
        audit[name] = {'equals_failing_seed_init': same_as_failing, 'equals_donor_init': same_as_donor,
                       'seed_independent_init': seed_free}
        if name == 'ttt':
            assert same_as_failing, 'memory layer must never be transplanted'
            continue
        if seed_free:
            # LayerNorm initialises to (weight=1, bias=0), so it is identical in
            # every seed. T2 therefore moves the SWA block only; that is recorded,
            # not silently treated as a successful transplant.
            assert name == 'norm', (name, 'unexpected seed-free module')
            continue
        expected_donor = name in modules
        assert same_as_donor == expected_donor, (name, expected_donor, same_as_donor)
        assert same_as_failing != expected_donor, (name, expected_donor, same_as_failing)
    del plain, ref
    if dev.type == 'cuda': torch.cuda.empty_cache()
    return audit


EXTENDED_GRID = ((1024, 64), (1024, 120), (2048, 64), (2048, 120), (4096, 64), (4096, 120))
# n=120 is the hard ceiling for V=256: mqar() needs 2n distinct key/value tokens
# out of the 240 non-filler tokens, so n=128 is not constructible at this vocabulary.


def load_asym_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config, variant = saved['config'], saved['variant']
    model = make_asym_model(saved['seed'], dev, config['d'], config['chunk'], config['window'],
                            2, 25, True, config['prior_aux_weight'], None, 'hard',
                            variant.endswith('_res'), variant.endswith('_rw'),
                            config.get('residual_eta_lambda', 1.))
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), config


class HadamardKeyMemory(DualTimescaleMemory):
    """Direction A: state-free nonlinear key/value feature modulation.

    The fast state W[51,51], the global-decay Delta write and the read equation
    are byte-for-byte the baseline_gdn code (no change). Only the SLOW feature
    generators change:

      k_t = L2Norm( w_k(xprev) * SiLU(w_k2(xprev)) ) @ basis      (Hadamard 2nd-order key)
      q_t = L2Norm( w_q(x)   * SiLU(w_q2(x))   ) @ basis
      v_t = w_v(x) @ basis, with a context gate on the 51 value dims

    Added slow weights do NOT touch the fast-state budget. Initialization is
    EXACT identity: w_q2/w_k2 weight=0, bias=1.5 => SiLU ~ constant, which L2
    normalize cancels; value gate mix=0. So step 0 equals baseline bit-for-bit,
    and the content-selective modulation is learned from there.
    """
    def __init__(self, d, C=32):
        super().__init__(d, 'gdn_budget', C=C)
        self.w_q2 = nn.Linear(d, 64)
        self.w_k2 = nn.Linear(d, 64)
        nn.init.zeros_(self.w_q2.weight); nn.init.constant_(self.w_q2.bias, 1.5)
        nn.init.zeros_(self.w_k2.weight); nn.init.constant_(self.w_k2.bias, 1.5)
        self.w_v_gate = nn.Linear(d, 51)
        self.v_gate_mix = nn.Parameter(torch.zeros(()))

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x) * F.silu(self.w_q2(x)), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous) * F.silu(self.w_k2(previous)), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        gate = torch.sigmoid(self.w_v_gate(x))
        vmod = v[..., :51] * (1. + self.v_gate_mix * (gate - .5))
        v = torch.cat((vmod, v[..., 51:]), dim=-1)
        self.aux_loss = x.new_zeros(())
        W = x.new_zeros(B, 51, 51)
        outs, sel = [], []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            qc = self.gdn_features(q[:, start:end, :51])
            outs.append(F.pad(qc @ W, (0, 13)) @ self.basis.T)
            count = min(end, limit)-start
            if count <= 0: continue
            xw = x[:, start:start+count]
            kw = self.gdn_features(k[:, start:start+count, :51])
            ew = v[:, start:start+count, :51]
            eta = 1.5*self.w_eta(xw).sigmoid()
            faded = W*self.decay(xw, self.half_slow)
            W = faded + (kw*eta).transpose(1, 2) @ (ew - kw @ faded)/count
            if self.collect_diagnostics:
                sel.append(F.silu(self.w_k2(xw)).detach().std(-1).mean(-1).unsqueeze(1))
        self.last_state = {'W': W.detach().clone()} if self.capture_state else {}
        self.stats = {'key_gate_selectivity': torch.cat(sel, 1)} if sel else {}
        return self.out(torch.cat(outs, 1))


def make_hadamard_model(seed, dev, d=128, C=32, window=32):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = HadamardKeyMemory(d, C=C).to(dev)
    missing, unexpected = layer.load_state_dict(model.ttt.state_dict(), strict=False)
    assert set(missing) == {'w_q2.weight', 'w_q2.bias', 'w_k2.weight', 'w_k2.bias',
                            'w_v_gate.weight', 'w_v_gate.bias', 'v_gate_mix'}, (missing, unexpected)
    assert not unexpected, unexpected
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = 2611
    return model


def load_hadamard_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config = saved['config']
    model = make_hadamard_model(saved['seed'], dev, config['d'], config['chunk'], config['window'])
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), config


def load_iter_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config, variant = saved['config'], saved['variant']
    scale = 0.5 if variant == 'iter_delta_half' else config.get('iter_second_scale', 1.)
    model = make_iter_model(saved['seed'], dev, config['d'], config['chunk'], config['window'], scale)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), config


def load_bi_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config, variant = saved['config'], saved['variant']
    beta = 1. if variant == 'bi_read_full' else config.get('bi_beta_init', 0.)
    model = make_bi_model(saved['seed'], dev, config['d'], config['chunk'], config['window'], beta)
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), config


@torch.no_grad()
def extended_stress_eval(args, dev):
    """Read-only capacity comparison on a harder grid than either model was trained on.

    Training used n in [4,24]; every n here is out of distribution, so this measures
    how the state saturates under conflict density, not memorisation of the trainer.
    Both families see identical sequences because the generator is keyed by (T,n).
    """
    root = Path(__file__).parent
    if args.stress_baseline_results:
        baseline_json = json.loads(Path(args.stress_baseline_results).read_text(encoding='utf-8'))
        base_family, base_loader = 'baseline_gdn', 'same_loop'
    else:
        baseline_json = json.loads((root/'results_replication_mqar_8seeds.json').read_text(encoding='utf-8'))
        base_family, base_loader = 'learned_gamma025', 'legacy'
    asym_json = json.loads(Path(args.stress_asym_results).read_text(encoding='utf-8'))
    payload = {'config': vars(args), 'grid': [list(p) for p in EXTENDED_GRID],
               'eval_batch': args.stress_batch, 'eval_repeats': args.stress_repeats,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'note': 'out-of-distribution conflict density; identical sequences for both families',
               'families': {}, 'paired': {}}
    def measure(model):
        model.eval(); out = {}
        for i, (T, n) in enumerate(EXTENDED_GRID):
            gen = torch.Generator(device=dev).manual_seed(31000+i)
            correct = count = 0
            for _ in range(args.stress_repeats):
                x, y = mqar(args.stress_batch, T, n, 256, dev, gen)
                pred = model(x).argmax(-1); mask = y != -100
                correct += int((pred[mask] == y[mask]).sum()); count += int(mask.sum())
            out[f'T{T}_n{n}'] = 100*correct/count
        return out
    target = args.stress_asym_variant
    for family in (base_family, target):
        rows = {}
        for entry in (baseline_json['results'][base_family] if family == base_family
                      else asym_json['results'][target]):
            seed = entry['seed']
            if seed not in args.seeds: continue
            if family == base_family:
                if base_loader == 'same_loop':
                    model, config = load_gdn_checkpoint(entry['checkpoint'], dev)
                else:
                    model, config, _ = load_memory4_checkpoint(root, seed, dev, entry['checkpoint'])
                budget = 2611
            else:
                if target.startswith('ehm_'):
                    model, config = load_ehm_checkpoint(entry['checkpoint'], dev)
                    budget = 2601
                elif target.startswith('bi_read'):
                    model, config = load_bi_checkpoint(entry['checkpoint'], dev)
                    budget = 2601
                elif target.startswith('iter_delta'):
                    model, config = load_iter_checkpoint(entry['checkpoint'], dev)
                    budget = 2601
                elif target.startswith('hadamard'):
                    model, config = load_hadamard_checkpoint(entry['checkpoint'], dev)
                    budget = 2601
                else:
                    model, config = load_asym_checkpoint(entry['checkpoint'], dev)
                    budget = 2*25*51+2
            rows[seed] = {'metrics': measure(model), 'checkpoint': entry['checkpoint'], 'state_floats': budget}
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
            print('STRESS '+family+' seed='+str(seed)+' '+json.dumps(rows[seed]['metrics']), flush=True)
        payload['families'][family] = rows
    shared = sorted(set(payload['families'][base_family]) & set(payload['families'][target]), key=int)
    for key in [f'T{T}_n{n}' for T, n in EXTENDED_GRID]:
        diffs = [payload['families'][target][s]['metrics'][key]
                 - payload['families'][base_family][s]['metrics'][key] for s in shared]
        payload['paired'][key] = {'n_pairs': len(diffs), 'mean_difference': mean(diffs),
                                  'sd_difference': stdev(diffs) if len(diffs) > 1 else None,
                                  'min': min(diffs), 'max': max(diffs),
                                  'wins': sum(d > 0 for d in diffs), 'losses': sum(d < 0 for d in diffs)}
    path = Path(args.output).resolve()
    if path.exists(): raise FileExistsError(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('STRESS DONE '+str(path), flush=True)


def make_baseline_model(seed, dev, d=128, C=32, window=32):
    """Single-state GDN reference trained by the exact same loop as the bank models."""
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = 2611
    return model


def load_gdn_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config = saved['config']
    model = DualBenchmarkModel(256, config['d'], 'gdn_budget', config['chunk'], config['window']).to(dev)
    restore_memory4_readout(model, saved['gain_config'])
    model.load_state_dict(saved['model'], strict=True)
    model.state_float_budget = 2611
    return model.eval(), config


class EHMMemory(DualTimescaleMemory):
    """Energy-Conserving Elastic Holographic Memory (EHM-Delta).

    Single state W[51,51] = 10404B, byte-identical budget to GDN. Two slow
    scalars only (gamma and the Frobenius ceiling); no extra fast state.
      p = W k_hat                       (local potential probe)
      W~ = W + (beta*(v-p) - gamma*p) k_hat^T
      W  = W~ / max(1, ||W~||_F / tau)  (homeostatic breathing)
    gamma>0 forgets only along the written key direction; an orthogonal old
    key sees exactly zero decay from that factor.
    """
    def __init__(self, d, C=32, gamma_init=.25, energy_tau=1., breathing=True, spec='v1'):
        super().__init__(d, 'gdn_budget', C=C)
        if not 0. < gamma_init < 1. or energy_tau <= 0.: raise ValueError('Invalid EHM parameters')
        if spec not in ('v1', 'v2'): raise ValueError(spec)
        self.spec, self.breathing = spec, breathing
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(gamma_init/(1.-gamma_init))))
        self.log_energy_tau = nn.Parameter(torch.tensor(math.log(energy_tau)))
        self.w_gamma = nn.Linear(d, 1)
        nn.init.zeros_(self.w_gamma.weight); nn.init.zeros_(self.w_gamma.bias)

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('EHM requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        self.aux_loss = x.new_zeros(())
        W = x.new_zeros(B, 51, 51)
        tau = self.log_energy_tau.exp()
        outs, gammas, pressures = [], [], []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            qc = self.gdn_features(q[:, start:end, :51])
            outs.append(F.pad(qc @ W, (0, 13)) @ self.basis.T)
            count = min(end, limit)-start
            if count <= 0: continue
            xw = x[:, start:start+count]
            kh = self.gdn_features(k[:, start:start+count, :51])
            ve = v[:, start:start+count, :51]
            beta = (1.5*self.w_eta(xw).sigmoid()) if self.spec == 'v1' else self.w_eta(xw).sigmoid()
            gamma = (self.gamma_logit.sigmoid() if self.spec == 'v1'
                     else self.w_gamma(xw).sigmoid())
            p = torch.einsum('btr,bhr->bth', kh, W)
            delta = beta*(ve-p) - gamma*p
            W = W + torch.einsum('bth,btv->bhv', kh, delta)/count
            if self.breathing:
                energy = W.square().sum((1, 2), keepdim=True).sqrt()
                W = W / energy.div(tau).clamp_min(1.)
            if self.collect_diagnostics:
                gammas.append(gamma.detach().expand(B, count) if self.spec == 'v1' else gamma.detach().squeeze(-1))
                pressures.append((p.square().sum(-1)/(W.square().sum((1, 2))[:, None]+1e-8)).detach())
        self.last_state = {'W': W.detach().clone()} if self.capture_state else {}
        self.stats = {'gamma': torch.cat(gammas, 1), 'pressure': torch.cat(pressures, 1)} \
            if self.collect_diagnostics and gammas else {}
        return self.out(torch.cat(outs, 1))


def make_ehm_model(seed, dev, d=128, C=32, window=32, breathing=True, spec='v1'):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = EHMMemory(d, C=C, breathing=breathing, spec=spec,
                      energy_tau=(math.sqrt(51.) if spec == 'v2' else 1.)).to(dev)
    missing, unexpected = layer.load_state_dict(model.ttt.state_dict(), strict=False)
    assert set(missing) == ({'w_gamma.weight', 'w_gamma.bias', 'gamma_logit', 'log_energy_tau'}
                            if spec == 'v2' else {'gamma_logit', 'log_energy_tau'})
    assert not unexpected, unexpected
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = 2611
    return model


def load_ehm_checkpoint(path, dev):
    saved = torch.load(path, map_location=dev, weights_only=True)
    config, variant = saved['config'], saved['variant']
    model = make_ehm_model(saved['seed'], dev, config['d'], config['chunk'], config['window'],
                           variant in ('ehm_v2', 'ehm_full'),
                           'v2' if 'v2' in variant else 'v1')
    model.load_state_dict(saved['model'], strict=True)
    return model.eval(), config


class IterativeDeltaMemory(DualTimescaleMemory):
    """Chunk-wise two-step Delta refinement, single 51x51 state, global decay.

    Pass 1 is the standard GDN block update against the before-block state.
    Pass 2 re-evaluates the same block residual against the pass-1 state and
    applies a second rank-correcting Delta step, so keys overwritten earlier
    inside the same chunk get a second chance to calibrate their error.
    Reads still use the before-block state: strictly causal, no leakage.
    Fast state remains W[51,51] = 10404B; no auxiliary statistics.
    """
    def __init__(self, d, C=32, second_scale=1.):
        super().__init__(d, 'gdn_budget', C=C)
        self.second_scale = float(second_scale)

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        self.aux_loss = x.new_zeros(())
        W = x.new_zeros(B, 51, 51)
        outs, second_norms = [], []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            qc = self.gdn_features(q[:, start:end, :51])
            outs.append(F.pad(qc @ W, (0, 13)) @ self.basis.T)
            count = min(end, limit)-start
            if count <= 0: continue
            xw = x[:, start:start+count]
            kw = self.gdn_features(k[:, start:start+count, :51])
            ew = v[:, start:start+count, :51]
            eta = 1.5*self.w_eta(xw).sigmoid()
            faded = W*self.decay(xw, self.half_slow)
            first = (kw*eta).transpose(1, 2) @ (ew - kw @ faded)/count
            W1 = faded + first
            second = (kw*eta).transpose(1, 2) @ (ew - kw @ W1)/count
            W = W1 + self.second_scale*second
            if self.collect_diagnostics: second_norms.append(second.detach().norm(dim=(1, 2)).unsqueeze(1))
        self.last_state = {'W': W.detach().clone()} if self.capture_state else {}
        self.stats = {'second_step_norm': torch.cat(second_norms, 1)} if second_norms else {}
        return self.out(torch.cat(outs, 1))


def make_iter_model(seed, dev, d=128, C=32, window=32, second_scale=1.):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = IterativeDeltaMemory(d, C=C, second_scale=second_scale).to(dev)
    layer.load_state_dict(model.ttt.state_dict(), strict=True)
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = 2611
    return model


class TransposedGateMemory(DualTimescaleMemory):
    """Direction 2: bidirectional transposed gated readout on a SQUARE state.

    Fast state is one W[51,51] = 10404B, identical to baseline_gdn. The write
    path is the exact global-decay Delta rule of baseline_gdn (no change).
    The read path additionally uses the SAME matrix transposed:

        read = q1 @ W  +  beta * sigmoid(w_gate(x)) * (q2 @ W.T)

    q1 is the baseline query projection; q2 comes from a separate slow
    projection w_q2. All new parameters are SLOW weights: zero extra fast
    state bytes. The outer transform_memory supplies the RMSNorm of the spec
    (memory_rms + learned_gamma025), so this layer does not normalize twice.
    With beta == 0 the readout equals baseline_gdn bit-for-bit, which keeps
    the paired initialisation and the early-platform escape dynamics fair.
    """
    def __init__(self, d, C=32, beta_init=0.):
        super().__init__(d, 'gdn_budget', C=C)
        self.w_q2 = nn.Linear(d, 64, bias=False)
        self.w_gate = nn.Linear(d, 51)
        nn.init.zeros_(self.w_gate.weight)
        nn.init.zeros_(self.w_gate.bias)
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        q2 = F.normalize(self.w_q2(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        self.aux_loss = x.new_zeros(())
        W = x.new_zeros(B, 51, 51)
        outs, rev_energies, gate_means = [], [], []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            xc = x[:, start:end]
            qc1 = self.gdn_features(q[:, start:end, :51])
            qc2 = self.gdn_features(q2[:, start:end, :51])
            fwd = qc1 @ W
            rev = qc2 @ W.transpose(1, 2)
            gate = torch.sigmoid(self.w_gate(xc))
            read = fwd + self.beta * gate * rev
            outs.append(F.pad(read, (0, 13)) @ self.basis.T)
            count = min(end, limit)-start
            if count <= 0: continue
            xw = xc[:, :count]
            kw = self.gdn_features(k[:, start:start+count, :51])
            ew = v[:, start:start+count, :51]
            eta = 1.5*self.w_eta(xw).sigmoid()
            faded = W*self.decay(xw, self.half_slow)
            W = faded + (kw*eta).transpose(1, 2) @ (ew - kw @ faded)/count
            if self.collect_diagnostics:
                rev_energies.append(rev.detach().square().sum(-1))
                gate_means.append(gate.detach().mean(-1))
        self.last_state = {'W': W.detach().clone()} if self.capture_state else {}
        self.stats = {}
        if rev_energies:
            self.stats['rev_energy'] = torch.cat(rev_energies, 1)
            self.stats['gate_mean'] = torch.cat(gate_means, 1)
        return self.out(torch.cat(outs, 1))


def make_bi_model(seed, dev, d=128, C=32, window=32, beta_init=0.):
    torch.manual_seed(seed)
    model = DualBenchmarkModel(256, d, 'gdn_budget', C=C, window=window).to(dev)
    layer = TransposedGateMemory(d, C=C, beta_init=beta_init).to(dev)
    missing, unexpected = layer.load_state_dict(model.ttt.state_dict(), strict=False)
    assert set(missing) == {'w_q2.weight', 'w_gate.weight', 'w_gate.bias', 'beta'}, (missing, unexpected)
    assert not unexpected, unexpected
    model.ttt = layer
    configure_memory4(model, 'learned_gamma025')
    model.state_float_budget = 2611
    return model


class StackBlock(nn.Module):
    """One pre-norm residual block: x + SWA(x) + gate(x) * memory(x)."""
    def __init__(self, d, mode, C, window, half_fast=2., half_slow=64.):
        super().__init__()
        self.swa = CausalSWA(d, window)
        self.ttt = DualTimescaleMemory(d, mode, C, half_fast, half_slow)
        self.gate = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.memory_gain = 1.
        self.memory_rms = False
        self.register_parameter('memory_log_scale', None)

    def forward(self, x, limit=None):
        # Standard Pre-Norm: every sub-layer consumes the normalized residual
        # stream, so the second block's RoPE attention never sees a high-variance
        # stream (which saturated QK^T and killed the gradient to block0).
        h = self.norm(x)
        raw = self.ttt(h, write_limit=limit)
        mem = raw
        if self.memory_rms:
            mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
        if self.memory_log_scale is not None:
            mem = self.memory_log_scale.exp() * mem
        local = self.swa(h)
        g = self.gate(h).sigmoid()
        return x + local + self.memory_gain * g * mem


class MultiLayerGDNModel(nn.Module):
    """L independent single-state GDN blocks. Total state = L * 10404 B.

    This is the Iso-Total-State-Budget control: no cross-layer sharing, each
    block owns its own W[51,51]. It is the reference any cross-layer design
    must beat at equal total bytes.
    """
    def __init__(self, V, d, layers, mode='gdn_budget', C=32, window=32,
                 half_fast=2., half_slow=64.):
        super().__init__()
        if layers < 1: raise ValueError('layers must be >= 1')
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([StackBlock(d, mode, C, window, half_fast, half_slow)
                                     for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)  # norm == final_norm
        self.layers = layers
        self.collect_readout_stats, self.readout_stats = False, {}

    @property
    def final_norm(self):
        return self.norm

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        for blk in self.blocks:
            x = blk(x, limit)
        return self.head(self.final_norm(x))


def configure_ml(model, name='learned_gamma025'):
    """Apply the封版 readout config to every block (same as configure_memory4)."""
    for blk in model.blocks:
        blk.memory_gain = 1. if name == 'control' else 4.
        blk.memory_rms = name in ('memory_rms', 'center_qk_memory_rms', 'learned_gamma025', 'fixed_gamma025')
        blk.ttt.center_gdn_features = name in ('center_qk', 'center_qk_memory_rms')
        if name == 'learned_gamma025':
            blk.memory_log_scale = nn.Parameter(blk.ttt.w_q.weight.new_tensor(math.log(.25)))
    return model


def make_ml_model(seed, dev, d=128, layers=2, C=32, window=32):
    torch.manual_seed(seed)
    model = MultiLayerGDNModel(256, d, layers, 'gdn_budget', C, window).to(dev)
    configure_ml(model, 'learned_gamma025')
    model.state_float_budget = 2601 * layers  # actual fast-state floats, exact Iso-Total
    return model


@torch.no_grad()
def ml_state_bytes(model, dev, T=1024):
    """Sum of per-sequence fast-state bytes; works for independent-block and
    shared-backbone models."""
    model.eval()
    x = torch.randint(0, 256, (2, T), device=dev)
    if hasattr(model, 'mems'):
        for m in model.mems: m.capture_state = True
        model(x)
        total = sum(t.numel()*t.element_size()//x.size(0)
                    for m in model.mems for t in m.last_state.values())
        for m in model.mems: m.capture_state = False; m.last_state.clear()
        return total
    if hasattr(model, 'mem'):
        model.mem.capture_state = True
        model(x)
        total = sum(t.numel() * t.element_size() // x.size(0) for t in model.mem.last_state.values())
        model.mem.capture_state = False; model.mem.last_state.clear()
        return total
    if hasattr(model, 'shared'):
        model.shared.capture_state = True
        model(x)
        total = sum(t.numel() * t.element_size() // x.size(0) for t in model.shared.last_state.values())
        model.shared.capture_state = False; model.shared.last_state.clear()
        return total
    for blk in model.blocks: blk.ttt.capture_state = True
    model(x)
    total = 0
    for blk in model.blocks:
        for _, t in blk.ttt.last_state.items():
            total += t.numel() * t.element_size() // x.size(0)
    for blk in model.blocks:
        blk.ttt.capture_state = False; blk.ttt.last_state.clear()
    return total


@torch.no_grad()
def ml_mqar_eval(model, dev, batch=16, repeats=2, grid=((256,16),(1024,16),(1024,64),(1024,120),(2048,64),(2048,120),(4096,64),(4096,120))):
    model.eval(); out = {}
    for i, (T, n) in enumerate(grid):
        gen = torch.Generator(device=dev).manual_seed(15000+i)
        correct = count = 0
        for _ in range(repeats):
            x, y = mqar(batch, T, n, 256, dev, gen)
            pred = model(x).argmax(-1); mask = y != -100
            correct += int((pred[mask] == y[mask]).sum()); count += int(mask.sum())
        out[f'T{T}_n{n}'] = 100*correct/count
    return out


class SharedBackboneMemory(DualTimescaleMemory):
    """Direction 3: one high-rank SHARED backbone written by the anchor layer,
    read by ALL layers; plus a per-layer light private GDN state.

    Fast state:
      W_shared [D,D]           written ONLY by the anchor (block 0)
      W_priv^l [dp,dp]         one per layer, standard GDN

    Causal chunk protocol: every layer reads the SAME pre-write W_shared of the
    current chunk; the anchor then writes W_shared once. No cross-layer write
    contention, chunk-wise parallelism preserved, zero future leakage.
    Shared query/output projections are per-layer slow weights (Iso-Param check
    reported separately); fast-state bytes are exactly D^2 + L*dp^2.
    """
    def __init__(self, d, D, dp, layers, C=32, half_slow=64.):
        super().__init__(d, 'gdn_budget', C=C)
        self.D, self.dp, self.layers = D, dp, layers
        self.half_slow = half_slow
        # Per-layer read projections into the shared backbone.
        self.w_qs = nn.ModuleList([nn.Linear(d, D, bias=False) for _ in range(layers)])
        self.w_os = nn.ModuleList([nn.Linear(D, d, bias=False) for _ in range(layers)])
        # Per-layer private GDN projections (dp dims).
        self.w_qp = nn.ModuleList([nn.Linear(d, dp, bias=False) for _ in range(layers)])
        self.w_kp = nn.ModuleList([nn.Linear(d, dp, bias=False) for _ in range(layers)])
        self.w_vp = nn.ModuleList([nn.Linear(d, dp, bias=False) for _ in range(layers)])
        self.w_etap = nn.ModuleList([nn.Linear(d, 1) for _ in range(layers)])
        self.w_op = nn.ModuleList([nn.Linear(dp, d, bias=False) for _ in range(layers)])
        # Anchor write projections into the shared backbone (Layer 0 only).
        self.w_ks = nn.Linear(d, D, bias=False)
        self.w_vs = nn.Linear(d, D, bias=False)
        self.w_etas = nn.Linear(d, 1)
        # Per-layer fusion gate.
        self.w_fuse = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.aux_loss = None

    def _basis(self, n):
        j, f = torch.arange(n).float()[:, None], torch.arange(n).float()[None]
        b = math.sqrt(2 / n) * torch.cos(math.pi / n * (j + .5) * f)
        b[:, 0] /= math.sqrt(2)
        return b.to(self.w_qs[0].weight.device)

    def forward(self, x, write_limit=None, layer_inputs=None):
        """layer_inputs: list of per-layer input tensors [B,T,d] (post-residual)."""
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        D, dp = self.D, self.dp
        bs, bp = self._basis(D), self._basis(dp)
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        ins = layer_inputs if layer_inputs is not None else [x]*self.layers
        # Per-layer queries/private keys/values.
        qs = [F.normalize(self.w_qs[l](ins[l]), dim=-1) @ bs for l in range(self.layers)]
        qp = [F.normalize(self.w_qp[l](ins[l]), dim=-1) @ bp for l in range(self.layers)]
        kp = [F.normalize(self.w_kp[l](ins[l]), dim=-1) @ bp for l in range(self.layers)]
        vp = [self.w_vp[l](ins[l]) @ bp for l in range(self.layers)]
        # Anchor write features (from the layer-0 input).
        ka = F.normalize(self.w_ks(previous), dim=-1) @ bs
        va = self.w_vs(x) @ bs
        self.aux_loss = x.new_zeros(())
        W = x.new_zeros(B, D, D)
        priv = [x.new_zeros(B, dp, dp) for _ in range(self.layers)]
        outs = [[] for _ in range(self.layers)]
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            count = min(end, limit)-start
            # ALL layers read the SAME pre-write W (strict causality).
            for l in range(self.layers):
                ys = F.normalize(qs[l][:, start:end], dim=-1) @ W
                yp = F.normalize(qp[l][:, start:end], dim=-1) @ priv[l]
                fuse = self.w_fuse[l](ins[l][:, start:end]).sigmoid()
                read = self.w_os[l](ys) + fuse * self.w_op[l](yp)
                outs[l].append(read)
            if count <= 0: continue
            xw = x[:, start:start+count]
            # Anchor writes the shared backbone ONCE per chunk.
            eta_a = 1.5*self.w_etas(xw).sigmoid()
            faded = W*self.decay(xw, self.half_slow)
            W = faded + (ka[:, start:start+count]*eta_a).transpose(1, 2) @ (va[:, start:start+count] - ka[:, start:start+count] @ faded)/count
            # Each layer updates its own private state.
            for l in range(self.layers):
                eta = 1.5*self.w_etap[l](ins[l][:, start:start+count]).sigmoid()
                fd = priv[l]*self.decay(ins[l][:, start:start+count], self.half_slow)
                kk = kp[l][:, start:start+count]
                priv[l] = fd + (kk*eta).transpose(1, 2) @ (vp[l][:, start:start+count] - kk @ fd)/count
        self.last_state = {}
        if self.capture_state:
            self.last_state = {'W_shared': W.detach().clone()}
            for l in range(self.layers): self.last_state[f'W_priv{l}'] = priv[l].detach().clone()
        self.stats = {}
        return [torch.cat(outs[l], 1) for l in range(self.layers)]


def topr_lowrank(net, r, oversample=8, power_iters=2, seed=0):
    """Top-r truncated SVD of a batch of square matrices, via randomized range
    finding (Halko, Martinsson & Tropp 2011).

    Why not call torch.linalg.svd directly: batched exact SVD costs ~234 ms per
    call on this GPU (measured), so 8 chunks x 600 steps = 4800 calls = 19 min
    per run, which dominates everything else. Randomized range finding costs two
    matmuls plus a QR and a small (k x n) SVD, ~1 ms, and recovers the top-r
    subspace to well under 1% relative Frobenius error on the spectra actually
    observed here (verified in _verify_topr.py). The projection is seeded, so
    the whole run stays bit-reproducible.
    """
    n = net.size(-1)
    if r >= n:
        # No truncation requested: the projection is the identity. Skip the
        # factorization entirely (this arm exists to isolate rank from write rule).
        return net, net.new_zeros(net.size(0), n)
    k = min(n, r + oversample)
    g = torch.Generator(device=net.device).manual_seed(seed)
    omega = torch.randn(net.size(0), n, k, device=net.device, dtype=net.dtype, generator=g)
    Y = net @ omega
    for _ in range(power_iters):
        Y, _ = torch.linalg.qr(net.transpose(1, 2) @ Y)
        Y, _ = torch.linalg.qr(net @ Y)
    Q, _ = torch.linalg.qr(Y)
    Ub, S, Vh = torch.linalg.svd(Q.transpose(1, 2) @ net, full_matrices=False)
    U = Q @ Ub
    r = min(r, S.size(-1))
    return (U[..., :r] * S[..., :r].unsqueeze(-2)) @ Vh[..., :r, :], S[..., :r]


class ConsolidationMemory(nn.Module):
    """Blueprint 2: hippocampus(fast) -> neocortex(slow) matrix consolidation.

    Two states, each W[51,51] (2601 floats; total 5202 = 20808 B, exactly the
    2-layer independent-block budget):
      W1  fast layer: standard GDN Delta with STRONG global decay (half_fast),
          consumes the raw token stream.
      W2  slow layer: alpha2 ~ 1 (half_slow), does NOT consume raw tokens.
          At each chunk boundary it receives a top-r spectral distillation of
          the fast layer's NET WRITE for that chunk:
              W2 <- alpha2*W2 + lam * TopR( W1_new - faded )
          TopR keeps only the r highest singular directions, i.e. the modes the
          fast layer wrote with the most coherent energy (high SNR), discarding
          the low-energy noise modes.

    Causality: both reads use the PRE-write states of the current chunk; W2 is
    consolidated only AFTER the chunk is read, so no future leakage. The deep
    layer never sees raw tokens, which is the whole point: it is shielded from
    the T4096 raw-noise accumulation that kills a plain global-decay state.
    """
    def __init__(self, d, C=32, half_fast=16., half_slow=1024., rank=8, lam=1.,
                 slow_write='distill'):
        super().__init__()
        if slow_write not in ('direct', 'direct_lowrank', 'distill',
                              'closed_ema', 'replay'):
            raise ValueError(slow_write)
        self.C, self.rank, self.lam = C, rank, float(lam)
        self.half_fast, self.half_slow = half_fast, half_slow
        self.slow_write = slow_write
        self.w_q, self.w_k, self.w_v = [nn.Linear(d, 64, bias=False) for _ in range(3)]
        self.w_q2 = nn.Linear(d, 64, bias=False)
        self.w_eta = nn.Linear(d, 1)
        self.w_alpha = nn.Linear(d, 1)
        self.w_alpha2 = nn.Linear(d, 1)
        nn.init.zeros_(self.w_alpha.weight); nn.init.zeros_(self.w_alpha.bias)
        nn.init.zeros_(self.w_alpha2.weight); nn.init.zeros_(self.w_alpha2.bias)
        self.out1, self.out2 = nn.Linear(64, d, bias=False), nn.Linear(64, d, bias=False)
        j, f = torch.arange(64).float()[:, None], torch.arange(64).float()[None]
        basis = math.sqrt(2 / 64) * torch.cos(math.pi / 64 * (j + .5) * f)
        basis[:, 0] /= math.sqrt(2)
        self.register_buffer('basis', basis)
        self.capture_state, self.last_state, self.collect_diagnostics = False, {}, False
        self.aux_loss = None

    def gdn_features(self, features):
        return F.normalize(features, dim=-1)

    def decay(self, xc, half, layer2=False):
        proj = self.w_alpha2(xc) if layer2 else self.w_alpha(xc)
        hazard = (math.log(2) / half) * torch.exp(.5 * torch.tanh(proj.mean(1)))
        return torch.exp(-hazard).unsqueeze(-1)

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1) @ self.basis
        q2 = F.normalize(self.w_q2(x), dim=-1) @ self.basis
        k = F.normalize(self.w_k(previous), dim=-1) @ self.basis
        v = self.w_v(x) @ self.basis
        self.aux_loss = x.new_zeros(())
        W1 = x.new_zeros(B, 51, 51); W2 = x.new_zeros(B, 51, 51)
        o1, o2, cons = [], [], []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            # Both reads use PRE-write states (strict causality).
            r1 = self.gdn_features(q[:, start:end, :51]) @ W1
            r2 = self.gdn_features(q2[:, start:end, :51]) @ W2
            o1.append(F.pad(r1, (0, 13)) @ self.basis.T)
            o2.append(F.pad(r2, (0, 13)) @ self.basis.T)
            count = min(end, limit)-start
            if count <= 0: continue
            xw = x[:, start:start+count]
            kw = self.gdn_features(k[:, start:start+count, :51])
            ew = v[:, start:start+count, :51]
            eta = 1.5*self.w_eta(xw).sigmoid()
            faded = W1*self.decay(xw, self.half_fast)
            net = (kw*eta).transpose(1, 2) @ (ew - kw @ faded)/count   # net write this chunk
            W1 = faded + net
            if self.slow_write == 'direct':
                # CONTROL ARM: the slow state is an ordinary GDN state written
                # straight from the tokens, only with a much longer half-life.
                # Identical parameters, identical bytes, identical depth: the
                # ONLY difference from the distill arm is how W2 is written.
                faded2 = W2*self.decay(xw, self.half_slow, layer2=True)
                W2 = faded2 + (kw*eta).transpose(1, 2) @ (ew - kw @ faded2)/count
            elif self.slow_write == 'direct_lowrank':
                # FACTORIAL CELL (rank-truncated + self-error): same delta rule as
                # the control, but the write is rank-truncated to r. Isolates the
                # capacity cost of truncation from the change of error signal.
                faded2 = W2*self.decay(xw, self.half_slow, layer2=True)
                with torch.no_grad():
                    lowrank, S = topr_lowrank(
                        ((kw*eta).transpose(1, 2) @ (ew - kw @ faded2)/count).detach(), self.rank)
                W2 = faded2 + self.lam*lowrank
                if self.collect_diagnostics:
                    cons.append(S.mean(-1, keepdim=True).detach())
            elif self.slow_write in ('closed_ema', 'replay'):
                # Closed-loop STATE consolidation (pull toward the fast state's
                # high-SNR subspace) vs open-loop replay (accumulate its content).
                #
                #   closed_ema: W2 <- a2*W2 + lam*(Top_r(W1) - a2*W2)
                #               = (1-lam)*a2*W2 + lam*Top_r(W1)   -> an EMA.
                #               Restores negative feedback toward a target, but an
                #               EMA forgets at rate lam, so it cannot hold 128
                #               chunks of distinct associations.
                #   replay    : W2 <- a2*W2 + lam*Top_r(W1)
                #               Accumulates each chunk's content; retains history,
                #               at the cost of superposing overlapping chunks.
                with torch.no_grad():
                    target, S = topr_lowrank(W1.detach(), self.rank)
                faded2 = W2*self.decay(xw, self.half_slow, layer2=True)
                if self.slow_write == 'closed_ema':
                    W2 = faded2 + self.lam*(target - faded2)
                else:
                    W2 = faded2 + self.lam*target
                if self.collect_diagnostics:
                    cons.append(S.mean(-1, keepdim=True).detach())
            else:
                # The SVD is a structural spectral filter (no gradient path): backward
                # through a near-singular SVD is numerically unstable (1/(s_i^2-s_j^2)
                # blows up), and the fast layer already receives its own readout
                # gradient. The deep layer adapts through its own query/output weights.
                with torch.no_grad():
                    lowrank, S = topr_lowrank(net.detach(), self.rank)
                W2 = W2*self.decay(xw, self.half_slow, layer2=True) + self.lam*lowrank
                if self.collect_diagnostics:
                    cons.append(S.mean(-1, keepdim=True).detach())
        self.last_state = {'W1': W1.detach().clone(), 'W2': W2.detach().clone()} if self.capture_state else {}
        self.stats = {'distill_sv': torch.cat(cons, 1)} if cons else {}
        return [self.out1(torch.cat(o1, 1)), self.out2(torch.cat(o2, 1))]


class ConsolidationModel(nn.Module):
    """2-block model: block0 reads the fast state, block1 reads the slow state."""
    def __init__(self, V, d, C=32, window=32, half_fast=16., half_slow=1024., rank=8, lam=1.):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.mem = ConsolidationMemory(d, C, half_fast, half_slow, rank, lam)
        self.swa = nn.ModuleList([CausalSWA(d, window) for _ in range(2)])
        self.gate = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        # Strict Pre-Norm stack: each sub-layer consumes norm_l(h), and the head
        # reads final_norm(h). Without the per-layer norms the second block's
        # SWA/gate/memory all see a variance-amplified residual stream, which is
        # exactly the failure mode that locked the 2-layer baseline.
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)  # norm == final_norm
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.collect_readout_stats, self.readout_stats = False, {}

    @property
    def final_norm(self):
        return self.norm

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        mems = self.mem(x, write_limit=limit)
        h = x
        for l in range(2):
            hn = self.norms[l](h)                      # pre-norm residual stream
            mem = mems[l]
            if self.memory_rms: mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
            mem = self.memory_log_scale.exp() * mem
            h = h + self.swa[l](hn) + self.memory_gain * self.gate[l](hn).sigmoid() * mem
        return self.head(self.final_norm(h))


def make_consolidation_model(seed, dev, d=128, C=32, window=32, half_fast=16., half_slow=1024., rank=8, lam=1.):
    torch.manual_seed(seed)
    model = ConsolidationModel(256, d, C, window, half_fast, half_slow, rank, lam).to(dev)
    model.state_float_budget = 2*2601
    return model


class DualStateModel(nn.Module):
    """ONE pre-norm block holding TWO fast states of equal size.

    This is the trainable testbed for the fast->slow consolidation claim. The
    2-block version of the same idea falls into the uniform plateau (a 1-layer
    stack escapes from ~1/3 of its inits, a 2-layer stack from ~0), so testing
    the WRITE RULE inside a single block removes the depth confound entirely:

        W1 [51,51]  fast, strong decay, written from the raw tokens
        W2 [51,51]  slow, alpha~1, write rule selected by `slow_write`
                      'direct'  : ordinary GDN write from the tokens (CONTROL)
                      'distill' : top-r spectral distillation of W1's net chunk
                                  write (TREATMENT)

    Both arms are the same class with the same parameter count and the same
    5202 floats (20,808 B) of fast state. The single variable is how W2 is
    written, which is exactly the mechanism under test.
    """
    def __init__(self, V, d, C=32, window=32, half_fast=16., half_slow=1024.,
                 rank=8, lam=1., slow_write='distill', ffn_hidden=None):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.mem = ConsolidationMemory(d, C, half_fast, half_slow, rank, lam, slow_write)
        self.swa = CausalSWA(d, window)
        self.gate = nn.Linear(d, d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)  # norm == final_norm
        self.prenorm = nn.LayerNorm(d)
        # Optional live FFN used ONLY by the parameter-matched control: the
        # heterogeneous arm carries more slow parameters because a rectangular
        # state needs a wider key projection. Giving the homogeneous control a
        # real FFN with MORE parameters than that difference removes parameter
        # count as an explanation for any remaining gap.
        if ffn_hidden:
            self.ffn_norm = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, ffn_hidden), nn.GELU(),
                                     nn.Linear(ffn_hidden, d))
        else:
            self.ffn_norm = None
            self.ffn = None
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.collect_readout_stats, self.readout_stats = False, {}

    @property
    def final_norm(self):
        return self.norm

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        m1, m2 = self.mem(x, write_limit=limit)
        mem = m1 + m2
        if self.memory_rms:
            mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
        mem = self.memory_log_scale.exp() * mem
        h = self.prenorm(x)
        out = x + self.swa(h) + self.memory_gain * self.gate(h).sigmoid() * mem
        if self.ffn is not None:
            # Pre-norm FFN, identical placement to the stack blocks. Every weight
            # here is on the main residual path: no sliced/dropped dimension, so
            # the extra parameters are all live in forward AND backward.
            out = out + self.ffn(self.ffn_norm(out))
        return self.head(self.final_norm(out))


def make_dualstate_model(seed, dev, d=128, C=32, window=32, half_fast=16., half_slow=1024.,
                         rank=8, lam=1., slow_write='distill', ffn_hidden=None):
    torch.manual_seed(seed)
    model = DualStateModel(256, d, C, window, half_fast, half_slow, rank, lam,
                           slow_write, ffn_hidden).to(dev)
    model.state_float_budget = 2*2601
    return model


class SharedPrivateModel(nn.Module):
    """L-block model where all blocks read one shared backbone + own private."""
    def __init__(self, V, d, layers, D, dp, C=32, window=32, half_slow=64.):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.shared = SharedBackboneMemory(d, D, dp, layers, C, half_slow)
        self.swa = nn.ModuleList([CausalSWA(d, window) for _ in range(layers)])
        self.gate = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)
        self.layers = layers
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.collect_readout_stats, self.readout_stats = False, {}

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        # Two-pass over blocks so each layer's memory reads its own input.
        h = x
        layer_inputs = []
        for l in range(self.layers):
            layer_inputs.append(h)
            h = h + self.swa[l](h)  # provisional; memory added after joint read
        mems = self.shared(x, write_limit=limit, layer_inputs=layer_inputs)
        h = x
        for l in range(self.layers):
            mem = mems[l]
            if self.memory_rms: mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
            mem = self.memory_log_scale.exp() * mem
            h = h + self.swa[l](h) + self.memory_gain * self.gate[l](h).sigmoid() * mem
        return self.head(self.norm(h))


def make_sp_model(seed, dev, d=128, layers=2, D=68, dp=17, C=32, window=32):
    torch.manual_seed(seed)
    model = SharedPrivateModel(256, d, layers, D, dp, C, window).to(dev)
    model.state_float_budget = D*D + layers*dp*dp
    return model


@torch.no_grad()
def slow_branch_probe(model, dev, T=1024, n=120, batch=16, seed=15003):
    """Liveness gate for the two-state models.

    Three different write rules all scored 56.2 on T4096_n120. They were not
    three instances of one law: ablating the slow readout entirely changed
    accuracy by <0.4pp in all three, i.e. the optimiser had switched the slow
    branch off and the model was running on the fast state alone. Any arm whose
    slow branch is dead cannot support a claim about a slow-state mechanism, so
    every two-state run records this probe next to its accuracy.
    """
    if not (hasattr(model, 'mem') and hasattr(model.mem, 'slow_write')):
        return {}
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    x, y = mqar(batch, T, n, 256, dev, gen)
    m1, m2 = model.mem(model.emb(x), write_limit=T//2)
    r1, r2 = float(m1.pow(2).mean().sqrt()), float(m2.pow(2).mean().sqrt())
    mask = y != -100
    acc = float((model(x).argmax(-1)[mask] == y[mask]).float().mean()*100)
    orig = model.mem.forward
    def no_slow(xx, write_limit=None):
        a, b = orig(xx, write_limit=write_limit)
        return a, torch.zeros_like(b)
    model.mem.forward = no_slow
    acc_ns = float((model(x).argmax(-1)[mask] == y[mask]).float().mean()*100)
    model.mem.forward = orig
    model.train()
    return {'rms_fast': r1, 'rms_slow': r2, 'rms_ratio': r2/max(r1, 1e-9),
            'acc_T1024_n120': acc, 'acc_without_slow': acc_ns,
            'slow_branch_gain': acc - acc_ns,
            'slow_branch_alive': (acc - acc_ns) > 5.}


class RectDeltaMemory(nn.Module):
    """Rectangular (asymmetric) fast state: W in R^{dk x dv}.

    Every linear-attention family (GDN, GLA, Mamba-2, RetNet) defaults to a
    square state or a wide-value one. For exact associative retrieval what binds
    is the KEY dimension: W = sum_i k_i v_i^T can hold n independent pairs only
    if the keys are linearly independent, which needs dk >= n. The value
    dimension only has to encode the value alphabet, so dv can be tiny.

    NOTE on the real ceiling: k = normalize(W_k x) with x in R^d_model, so the
    keys span at most min(dk, d_model) dimensions. Setting dk > d_model buys
    nominal key slots that no vector can reach. This is why the two arms below
    are run together: 16x162 (dk > d_model) vs 128x20 (dk = d_model).

    Keeps everything the control needed to survive: exact closed-loop self-error
    Delta write, learned global decay, chunk-parallel execution.
    """
    def __init__(self, d, dk, dv, C=32, half=64.):
        super().__init__()
        self.dk, self.dv, self.C, self.half = dk, dv, C, half
        self.w_q = nn.Linear(d, dk, bias=False)
        self.w_k = nn.Linear(d, dk, bias=False)
        self.w_v = nn.Linear(d, dv, bias=False)
        self.w_eta = nn.Linear(d, 1)
        self.w_alpha = nn.Linear(d, 1)
        nn.init.zeros_(self.w_alpha.weight); nn.init.zeros_(self.w_alpha.bias)
        self.out = nn.Linear(dv, d, bias=False)
        self.capture_state, self.last_state = False, {}

    def decay(self, xc):
        hazard = (math.log(2)/self.half) * torch.exp(.5*torch.tanh(self.w_alpha(xc).mean(1)))
        return torch.exp(-hazard).unsqueeze(-1)

    def forward(self, x, write_limit=None):
        if x.dtype != torch.float32: raise ValueError('Requires float32')
        B, T, _ = x.shape
        limit = T if write_limit is None else int(write_limit)
        if not 0 <= limit <= T: raise ValueError('Invalid write limit')
        previous = F.pad(x, (0, 0, 1, 0))[:, :-1]
        q = F.normalize(self.w_q(x), dim=-1)
        k = F.normalize(self.w_k(previous), dim=-1)
        v = self.w_v(x)
        W = x.new_zeros(B, self.dk, self.dv)
        outs = []
        for start in range(0, T, self.C):
            end = min(T, start+self.C)
            outs.append(q[:, start:end] @ W)          # read PRE-write state
            count = min(end, limit)-start
            if count <= 0: continue
            xw = x[:, start:start+count]
            kw = k[:, start:start+count]
            ew = v[:, start:start+count]
            eta = 1.5*self.w_eta(xw).sigmoid()
            faded = W*self.decay(xw)
            W = faded + (kw*eta).transpose(1, 2) @ (ew - kw @ faded)/count
        if self.capture_state:
            self.last_state = {'W': W.detach().clone()}
        return self.out(torch.cat(outs, 1))


class RectModel(nn.Module):
    """One pre-norm block with a rectangular fast state (single state, one block)."""
    def __init__(self, V, d, dk, dv, C=32, window=32, half=64.):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.mem = RectDeltaMemory(d, dk, dv, C, half)
        self.swa = CausalSWA(d, window)
        self.gate = nn.Linear(d, d)
        self.prenorm = nn.LayerNorm(d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)  # norm == final_norm
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.collect_readout_stats, self.readout_stats = False, {}

    @property
    def final_norm(self):
        return self.norm

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        mem = self.mem(x, write_limit=limit)
        if self.memory_rms:
            mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
        mem = self.memory_log_scale.exp() * mem
        h = self.prenorm(x)
        out = x + self.swa(h) + self.memory_gain * self.gate(h).sigmoid() * mem
        return self.head(self.final_norm(out))


def make_rect_model(seed, dev, d=128, dk=162, dv=16, C=32, window=32, half=64.):
    torch.manual_seed(seed)
    model = RectModel(256, d, dk, dv, C, window, half).to(dev)
    model.state_float_budget = dk*dv
    return model


class HeteroDualModel(nn.Module):
    """Two fast states of DIFFERENT shapes, both with the exact closed-loop
    self-error Delta write and global decay.

    Motivation from the shape sweep: at a fixed 2,601-float budget the best single
    shape is interior (dk~96, dv~27) because dk buys key capacity and dv buys
    value SNR, and the product is fixed. A single shape therefore has to
    compromise. Here the budget is doubled (20,808 B) and split between a
    wide-value square state (dk=dv=51, best value SNR, protects long-T and LM)
    and a wide-key rectangular state (dk=96, dv=27, best key capacity).

    Both states keep the property the liveness probe showed is mandatory: W is
    updated against ITS OWN error, not against another state's residual.
    """
    def __init__(self, V, d, shapes, C=32, window=32, half=64.):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.mems = nn.ModuleList([RectDeltaMemory(d, dk, dv, C, half) for dk, dv in shapes])
        self.shapes = tuple(shapes)
        self.swa = CausalSWA(d, window)
        self.gate = nn.Linear(d, d)
        self.prenorm = nn.LayerNorm(d)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, V)  # norm == final_norm
        self.memory_gain = 4.
        self.memory_rms = True
        self.memory_log_scale = nn.Parameter(torch.tensor(math.log(.25)))
        self.collect_readout_stats, self.readout_stats = False, {}

    @property
    def final_norm(self):
        return self.norm

    def forward(self, idx, task='mqar'):
        x = self.emb(idx)
        limit = idx.size(1)//2 if task == 'mqar' else None
        mem = sum(m(x, write_limit=limit) for m in self.mems)
        if self.memory_rms:
            mem = F.rms_norm(mem, (mem.size(-1),), weight=None, eps=1e-6)
        mem = self.memory_log_scale.exp() * mem
        h = self.prenorm(x)
        out = x + self.swa(h) + self.memory_gain * self.gate(h).sigmoid() * mem
        return self.head(self.final_norm(out))


def make_hetero_model(seed, dev, d=128, shapes=((51, 51), (96, 27)), C=32, window=32):
    torch.manual_seed(seed)
    model = HeteroDualModel(256, d, shapes, C, window).to(dev)
    model.state_float_budget = sum(dk*dv for dk, dv in shapes)
    return model


def run_multilayer_experiment(args, dev):
    """Multi-layer Iso-Total-State-Budget pilot: L independent GDN blocks."""
    root, target = Path(__file__).parent, Path(args.output).resolve()
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError(target)
    layers = args.ml_layers
    payload = {'config': vars(args), 'task': 'mqar', 'layers': layers,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'protocol': {'budget': f'baseline_gdn_2L: {layers} x 2601 = {layers*2601} floats ({layers*10404} B); '
                                      f'sp_shared: D={args.sp_backbone_dim} -> {args.sp_backbone_dim**2} + {layers} x {args.sp_private_dim**2} '
                                      f'= {args.sp_backbone_dim**2 + layers*args.sp_private_dim**2} floats',
                            'iso_total_state': 'sp_shared total bytes equal baseline_gdn_2L (verified by assertion)',
                            'scope': 'Iso-Total-State-Budget; sp_shared uses single-anchor write + multi-layer read',
                            'early_probe': {'step': args.probe_steps, 'ce': args.probe_ce, 'retries': args.probe_max_retries}},
               'results': {}, 'summary': {}, 'audit': {}}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    for variant in args.ml_variants:
        for seed in args.seeds:
            attempts, trace, model = [], [], None
            max_attempts = 1 + (args.probe_max_retries if args.probe_steps else 0)
            start = time.perf_counter()
            for attempt in range(max_attempts):
                init_seed = seed + 1000*attempt
                if variant.startswith('consolidation'):
                    model = make_consolidation_model(init_seed, dev, args.d, args.chunk, args.window,
                                                     args.consol_half_fast, args.consol_half_slow,
                                                     args.consol_rank, args.consol_lam)
                    expected_floats = 2*2601
                elif variant.startswith('hetero'):
                    shapes = ((51, 51), (args.rect_dk, args.rect_dv))
                    model = make_hetero_model(init_seed, dev, args.d, shapes, args.chunk, args.window)
                    expected_floats = sum(dk*dv for dk, dv in shapes)
                elif variant.startswith('rect'):
                    model = make_rect_model(init_seed, dev, args.d, args.rect_dk, args.rect_dv,
                                            args.chunk, args.window)
                    expected_floats = args.rect_dk*args.rect_dv
                elif variant.startswith('ds_'):
                    sw = variant[3:]
                    rank = args.consol_rank
                    ffn_hidden = None
                    if sw.endswith('_ffn'):
                        # Parameter-matched control: identical write rule, plus a
                        # fully live FFN that covers the hetero arm's surplus.
                        sw, ffn_hidden = sw[:-4], args.ffn_hidden
                    if sw == 'distill_fullrank':   # isolate write rule at full rank
                        sw, rank = 'distill', 51
                    model = make_dualstate_model(init_seed, dev, args.d, args.chunk, args.window,
                                                 args.consol_half_fast, args.consol_half_slow,
                                                 rank, args.consol_lam, sw, ffn_hidden)
                    expected_floats = 2*2601
                elif variant.startswith('sp_'):
                    D = args.sp_backbone_dim; dp = args.sp_private_dim
                    model = make_sp_model(init_seed, dev, args.d, layers, D, dp, args.chunk, args.window)
                    expected_floats = D*D + layers*dp*dp
                else:
                    model = make_ml_model(init_seed, dev, args.d, layers, args.chunk, args.window)
                    expected_floats = 2601 * layers
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
                gen = torch.Generator(device=dev).manual_seed(10000+seed)
                trace, probe_failed = [], False
                for step in range(args.steps):
                    n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
                    x, y = mqar(args.batch_size, args.train_length, n, 256, dev, gen)
                    model.train(); opt.zero_grad(set_to_none=True)
                    log = step == 0 or (step+1) % args.log_every == 0 or step+1 == args.steps
                    logits = model(x, task='mqar')
                    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                    if not torch.isfinite(ce): raise FloatingPointError((variant, seed, step))
                    ce.backward(); grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    opt.step(); sched.step()
                    if args.probe_steps and step+1 == args.probe_steps and attempt+1 < max_attempts:
                        probe_ce = float(ce.detach())
                        if probe_ce > args.probe_ce:
                            attempts.append({'attempt': attempt, 'init_seed': init_seed,
                                             'probe_step': step+1, 'probe_ce': probe_ce,
                                             'outcome': 'plateau_full_restart'})
                            probe_failed = True
                            print('PROBE FAIL '+variant+' seed='+str(seed)+' attempt='+str(attempt)+' ce='+str(probe_ce), flush=True)
                            break
                        attempts.append({'attempt': attempt, 'init_seed': init_seed,
                                         'probe_step': step+1, 'probe_ce': probe_ce, 'outcome': 'passed'})
                        print('PROBE PASS '+variant+' seed='+str(seed)+' attempt='+str(attempt)+' ce='+str(probe_ce), flush=True)
                    if log:
                        row = {'step': step+1, 'task_loss': float(ce.detach()), 'gradient_norm': float(grad)}
                        trace.append(row)
                if not probe_failed: break
                model.zero_grad(set_to_none=True); del opt, sched, model, logits, ce
                if dev.type == 'cuda': torch.cuda.empty_cache()
            if dev.type == 'cuda': torch.cuda.synchronize(dev)
            seconds, last_ce = time.perf_counter()-start, float(ce.detach())
            model.zero_grad(set_to_none=True); del opt, sched, logits, ce
            if dev.type == 'cuda': torch.cuda.empty_cache()
            metrics = ml_mqar_eval(model, dev, args.eval_batch, args.eval_repeats)
            liveness = slow_branch_probe(model, dev)
            audit = ml_state_bytes(model, dev)
            assert audit == expected_floats*4, (audit, expected_floats*4)
            path = target.parent/f'{target.stem}_{variant}_seed{seed}.pt'
            torch.save({'model': model.state_dict(), 'config': vars(args), 'variant': variant,
                        'seed': seed, 'layers': layers}, path)
            payload['results'].setdefault(variant, []).append(
                {'seed': seed, 'last_ce': last_ce, 'loss_trace': trace, 'metrics': metrics,
                 'slow_branch': liveness,
                 'state_bytes': audit, 'checkpoint': str(path),
                 'slow_parameters': sum(p.numel() for p in model.parameters()),
                 'train_seconds': seconds, 'attempts': attempts, 'n_attempts': len(attempts) or 1})
            payload['audit'][variant] = {'state_bytes_per_sequence': audit, 'layers': layers}
            keys = list(metrics)
            payload['summary'][variant] = {k: {'mean': mean(r['metrics'][k] for r in payload['results'][variant]),
                                              'std': stdev([r['metrics'][k] for r in payload['results'][variant]])
                                              if len(payload['results'][variant]) > 1 else None} for k in keys}
            save()
            print('DONE ML '+json.dumps({'variant': variant, 'seed': seed, 'layers': layers,
                  'state_bytes': audit, **{k: metrics[k] for k in keys}}), flush=True)
            if liveness:
                print('  slow_branch ' + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                     for k, v in liveness.items()}), flush=True)
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
    print('ML DONE '+str(target), flush=True)


def run_hash_bank_experiment(args, dev):
    """Capacity-recovered deterministic banks: no Gram state, widened value dims."""
    root, target = Path(__file__).parent, Path(args.output).resolve()
    if target.name == 'benchmark_cottt_results.json': target = root/f'results_hashbank_{args.collision_task}.json'
    if not target.parent.is_dir(): raise FileNotFoundError(target.parent)
    if target.exists(): raise FileExistsError(target)
    task = args.collision_task
    streams, corpus = (None, None)
    if task == 'lm':
        if not args.lm_corpus: raise ValueError('LM needs --lm-corpus')
        streams, corpus = load_wikitext_mirror(args.lm_corpus)
    payload = {'config': vars(args), 'task': task, 'corpus': corpus, 'results': {}, 'summary': {}, 'statistics': {},
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'protocol': {'variants': list(args.hash_variants), 'routing': 'argmax block energy of w_k(x); SAME encoder at write and read',
                            'no_gram': True, 'no_index_table': True, 'no_labels': True,
                            'state': 'W[4,16,V]+mass[4]; V=40 ->10256B, V=51 ->13072B',
                            'budget': 'V=40 is BELOW the 10404B GDN cap; V=51 is a ceiling reference, NOT same-budget',
                            'prior': 'w_prior residual, aux MSE on detached targets only',
                            'early_probe': {'enabled': bool(args.probe_steps), 'step': args.probe_steps,
                                            'ce_threshold': args.probe_ce, 'max_retries': args.probe_max_retries,
                                            'retry_changes': 'global init only; data stream, structure, parameters and state bytes are identical',
                                            'measured_separation': 'escaping runs reach CE<3.0 by step 180-200; plateau runs stay at 5.48-5.52'},
                            'scope': 'one-layer pilot; LM and MQAR separately trained'}}
    def save():
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(target)
    save()
    def build_core(seed, variant):
        if variant == 'baseline_gdn': return make_baseline_model(seed, dev, args.d, args.chunk, args.window)
        if variant in ('iter_delta', 'iter_delta_half'):
            scale = args.iter_second_scale if variant == 'iter_delta' else 0.5
            return make_iter_model(seed, dev, args.d, args.chunk, args.window, scale)
        if variant in ('bi_read', 'bi_read_full'):
            beta = 1. if variant == 'bi_read_full' else args.bi_beta_init
            return make_bi_model(seed, dev, args.d, args.chunk, args.window, beta)
        if variant == 'hadamard_key':
            return make_hadamard_model(seed, dev, args.d, args.chunk, args.window)
        if variant in ('ehm_full', 'ehm_nobreathe'):
            return make_ehm_model(seed, dev, args.d, args.chunk, args.window, variant == 'ehm_full')
        if variant in ('ehm_v2', 'ehm_v2_nobreathe'):
            return make_ehm_model(seed, dev, args.d, args.chunk, args.window,
                                  variant == 'ehm_v2', 'v2')
        if variant == 'hash40_prior': return make_hash_model(seed, dev, args.d, args.chunk, args.window, 40, True, args.prior_aux_weight)
        if variant == 'hash40_noprior': return make_hash_model(seed, dev, args.d, args.chunk, args.window, 40, False, args.prior_aux_weight)
        if variant == 'hash51_prior': return make_hash_model(seed, dev, args.d, args.chunk, args.window, 51, True, args.prior_aux_weight)
        if variant in TRANSPLANT_GROUPS:
            return make_transplant_model(seed, args.transplant_source, TRANSPLANT_GROUPS[variant],
                                         dev, args.d, args.chunk, args.window, args.prior_aux_weight)
        for prefix, (banks, key_dim) in ASYM_CONFIGS.items():
            if variant.startswith(prefix):
                tau = args.asym_overflow_tau if '_ov' in variant else None
                mode = 'hard' if '_hard' in variant else ('share' if '_share' in variant else 'norm')
                return make_asym_model(seed, dev, args.d, args.chunk, args.window, banks, key_dim,
                                       'noprior' not in variant, args.prior_aux_weight, tau, mode,
                                       variant.endswith('_res'), variant.endswith('_rw'),
                                       args.residual_eta_lambda)
        raise ValueError(variant)
    def build(seed, variant):
        model = build_core(seed, variant)
        if args.fixed_io_init >= 0 and variant not in TRANSPLANT_GROUPS:
            # Decouple the I/O pair from the run seed. The transplant experiment
            # showed the plateau is an emb/head init lottery, so holding the pair
            # fixed removes the lottery while leaving the seed to vary the trunk
            # and the fast-weight layer. No parameters or state bytes are added.
            donor = make_asym_model(args.fixed_io_init, dev, args.d, args.chunk, args.window,
                                    2, 25, True, args.prior_aux_weight, None, 'hard')
            model.emb.load_state_dict(donor.emb.state_dict())
            model.head.load_state_dict(donor.head.state_dict())
            del donor
            if dev.type == 'cuda': torch.cuda.empty_cache()
        return model
    def floats(variant):
        if variant == 'baseline_gdn': return 2601
        if variant.startswith('ehm_'): return 2601
        if variant.startswith('iter_delta'): return 2601
        if variant.startswith('bi_read'): return 2601
        if variant == 'hadamard_key': return 2601
        if variant in TRANSPLANT_GROUPS: return 2*25*51+2
        for prefix, (banks, key_dim) in ASYM_CONFIGS.items():
            if variant.startswith(prefix): return banks*key_dim*51+banks
        return 4*16*(40 if '40' in variant else 51)+4
    for variant in args.hash_variants:
        for seed in args.seeds:
            expected = floats(variant)
            attempts, trace, model = [], [], None
            max_attempts = 1 + (args.probe_max_retries if args.probe_steps else 0)
            start = time.perf_counter()
            for attempt in range(max_attempts):
                # Data stream is keyed to the ORIGINAL seed and therefore identical
                # across attempts; only the initialisation is re-drawn. No structure,
                # parameter count or fast-state byte changes on a retry.
                init_seed = seed + 1000*attempt
                model = build(init_seed, variant)
                if variant in TRANSPLANT_GROUPS and attempt == 0:
                    payload.setdefault('transplant_audit', {})[variant] = transplant_audit(
                        model, init_seed, args.transplant_source, TRANSPLANT_GROUPS[variant],
                        dev, args.d, args.chunk, args.window, args.prior_aux_weight)
                    save()
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
                scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=.1)
                gen = torch.Generator(device=dev).manual_seed(10000+seed)
                cpu_gen = torch.Generator().manual_seed(10000+seed)
                trace, probe_failed = [], False
                for step in range(args.steps):
                    if task == 'mqar':
                        n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
                        x, y = mqar(args.batch_size, args.train_length, n, 256, dev, gen)
                    else:
                        offsets = torch.randint(0, streams['train'].numel()-args.train_length-1,
                                                (args.batch_size,), generator=cpu_gen)
                        ids = offsets[:, None]+torch.arange(args.train_length)[None]
                        x, y = streams['train'][ids].to(dev), streams['train'][ids+1].to(dev)
                    model.train(); opt.zero_grad(set_to_none=True)
                    log = step == 0 or (step+1) % args.log_every == 0 or step+1 == args.steps
                    model.collect_readout_stats = log; model.ttt.collect_diagnostics = log and task == 'mqar'
                    logits = model(x, task=task)
                    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                    aux = getattr(model.ttt, 'aux_loss', None)
                    if aux is None: aux = x.new_zeros(())
                    loss = ce + getattr(model.ttt, 'aux_weight', 0.)*aux
                    if not torch.isfinite(loss): raise FloatingPointError((variant, seed, step))
                    loss.backward(); grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    opt.step(); scheduler.step()
                    if args.probe_steps and step+1 == args.probe_steps and attempt+1 < max_attempts:
                        probe_ce = float(ce.detach())
                        if probe_ce > args.probe_ce:
                            # Uniform-guess plateau: abandon this initialisation and
                            # retrain from a fresh one. The probe costs probe_steps.
                            attempts.append({'attempt': attempt, 'init_seed': init_seed,
                                             'probe_step': step+1, 'probe_ce': probe_ce,
                                             'outcome': 'plateau_full_restart'})
                            probe_failed = True
                            print('PROBE FAIL '+variant+' '+task+' seed='+str(seed)+' attempt='+str(attempt)
                                  +' ce='+str(probe_ce), flush=True)
                            break
                        attempts.append({'attempt': attempt, 'init_seed': init_seed,
                                         'probe_step': step+1, 'probe_ce': probe_ce, 'outcome': 'passed'})
                        print('PROBE PASS '+variant+' '+task+' seed='+str(seed)+' attempt='+str(attempt)
                              +' ce='+str(probe_ce), flush=True)
                    if args.plateau_restart_step and step+1 == args.plateau_restart_step and float(ce) > args.plateau_restart_ce:
                        # Deterministic escape from the uniform plateau. The transplant
                        # experiment showed the plateau is an emb/head init lottery, not
                        # a memory defect, so the re-draw set is selectable.
                        # No fast-state bytes and no extra parameters are added.
                        saved = torch.get_rng_state()
                        try:
                            torch.manual_seed(77000+seed)
                            with torch.no_grad():
                                if args.plateau_restart_modules in ('io', 'both'):
                                    for mod in (model.emb, model.head): mod.reset_parameters()
                                if args.plateau_restart_modules in ('memory', 'both'):
                                    for name in ('w_q', 'w_k', 'w_v', 'w_prior', 'w_eta'):
                                        getattr(model.ttt, name).reset_parameters()
                        finally:
                            torch.set_rng_state(saved)
                        print('PLATEAU RESTART '+variant+' '+task+' seed='+str(seed)+' ce='+str(float(ce))
                              +' modules='+args.plateau_restart_modules, flush=True)
                    if log:
                        row = {'step': step+1, 'task_loss': float(ce.detach()), 'prior_mse': float(aux.detach()),
                               'gradient_norm': float(grad), 'gamma': float(model.memory_log_scale.detach().exp())}
                        if task == 'mqar' and 'write_bins' in model.ttt.stats:
                            counts = torch.bincount(model.ttt.stats['write_bins'].flatten(), minlength=4).float()
                            row['bank_fraction'] = (counts/counts.sum()).tolist()
                        trace.append(row)
                        print('HASHBANK '+variant+' '+task+' seed='+str(seed)+' '+json.dumps(row), flush=True)
                if not probe_failed: break
                model.zero_grad(set_to_none=True)
                del opt, scheduler, model, logits, loss, ce, aux
                if dev.type == 'cuda': torch.cuda.empty_cache()
            if dev.type == 'cuda': torch.cuda.synchronize(dev)
            seconds, last_ce = time.perf_counter()-start, float(ce.detach())
            model.zero_grad(set_to_none=True); del opt, scheduler, logits, loss, ce, aux
            model.collect_readout_stats = False; model.readout_stats.clear()
            model.ttt.collect_diagnostics = False; model.ttt.stats.clear()
            if dev.type == 'cuda': torch.cuda.empty_cache()
            validation = memory4_validation(model, dev, args.eval_batch, args.eval_repeats) if task == 'mqar' else {}
            metrics, audit = dual_evaluate(model, args, dev, task, streams)
            assert audit['bytes_per_sequence'] == expected*4, (audit['bytes_per_sequence'], expected*4)
            path = target.parent/f'{target.stem}_{variant}_seed{seed}.pt'
            torch.save({'model': model.state_dict(), 'config': vars(args), 'variant': variant, 'seed': seed,
                        'gain_config': {'swa_gain': model.swa_gain, 'memory_gain': model.memory_gain,
                                        'memory_rms': True, 'learned_scale': True, 'gamma_init': .25}}, path)
            payload['results'].setdefault(variant, []).append({'seed': seed, 'last_ce': last_ce, 'loss_trace': trace,
                    'validation': validation, 'metrics': metrics, 'state_audit': audit,
                    'checkpoint': str(path), 'slow_parameters': sum(p.numel() for p in model.parameters()),
                    'train_seconds': seconds, 'attempts': attempts,
                    'n_attempts': len(attempts) if attempts else 1,
                    'extra_probe_steps': args.probe_steps*max(0, len(attempts)-1)})
            keys = [k for k in metrics if k.startswith('T') or k.endswith('byte_ppl')]
            payload['summary'][variant] = {k: {'mean': mean(r['metrics'][k] for r in payload['results'][variant]),
                                              'std': stdev([r['metrics'][k] for r in payload['results'][variant]])
                                              if len(payload['results'][variant]) > 1 else None} for k in keys}
            save()
            print('DONE HASHBANK '+json.dumps({'variant': variant, 'task': task, 'seed': seed, **validation,
                  'T1024_n16': metrics.get('T1024_n16'), 'T1024_n64': metrics.get('T1024_n64'),
                  'T2048_n64': metrics.get('T2048_n64'), 'test_T256_ppl': metrics.get('test_T256_byte_ppl'),
                  'state_bytes': audit['bytes_per_sequence']}), flush=True)
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
    if len(args.seeds) > 1:
        baseline = json.loads((root/f'results_replication_{task}_8seeds.json').read_text(encoding='utf-8'))
        base_rows = {row['seed']: row for row in baseline['results']['learned_gamma025']}
        stats = {}
        for variant, rows in payload['results'].items():
            if any(r['seed'] not in base_rows for r in rows): continue
            entry = {}
            metric_list = ('T1024_n16', 'T1024_n64', 'T2048_n64') if task == 'mqar' else \
                          ('valid_T256_byte_nll', 'test_T256_byte_nll', 'test_T2048_byte_nll')
            for metric in metric_list:
                diffs = [r['metrics'][metric]-base_rows[r['seed']]['metrics'][metric] for r in rows]
                entry[metric] = paired_statistics(diffs, log_ratio=metric.endswith('nll'))
            holm_adjust(list(entry.values()))
            stats[variant] = entry
        payload['statistics'] = {'baseline': 'learned_gamma025', 'unit': 'paired seed',
                                 'caveat': 'p>0.05 is not equivalence', 'comparisons': stats}
        save()
    print('Hash-bank experiment: '+str(target), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy_steps', type=int, nargs='?', help='Compatibility: positional step count')
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--modes', nargs='+', default=['swa_only', 'gdn', 'cottt_v3', 'ofdm_cottt'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--d', type=int, default=128)
    parser.add_argument('--dk', type=int, default=64)
    parser.add_argument('--bins', type=int, default=4)
    parser.add_argument('--slots', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=32)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch', type=int, default=32)
    parser.add_argument('--eval-repeats', type=int, default=4)
    parser.add_argument('--train-length', type=int, default=256)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--prior-loss-weight', type=float, default=0.1)
    parser.add_argument('--route-loss-weight', type=float, default=0.1)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--log-every', type=int, default=200)
    parser.add_argument('--amp', action='store_true', help='CUDA bf16 autocast (not constant-memory training)')
    parser.add_argument('--sanity-only', action='store_true')
    parser.add_argument('--equivalence-only', action='store_true', help='Compare shared and independent rectangular states; no training')
    parser.add_argument('--replication-sanity-only', action='store_true', help='Check seed-upgrade sources, exact tests and saved checkpoint reproduction')
    parser.add_argument('--replication-merge', action='store_true', help='Merge new seeds with old checkpoints and extend held-out evaluation')
    parser.add_argument('--replication-statistics', action='store_true', help='Compute paired seed statistics from merged evaluations')
    parser.add_argument('--gated-readout-summary', action='store_true', help='Summarize completed paired gated readout trials')
    parser.add_argument('--lm-readout-scales', action='store_true', help='Read-only five-lambda rescaling of saved Byte LM RMSNorm checkpoints')
    parser.add_argument('--readout-results', help='Source JSON listing saved Byte LM checkpoints')
    parser.add_argument('--multi-layer', action='store_true', help='Iso-Total-State-Budget L-block GDN pilot')
    parser.add_argument('--ml-layers', type=int, default=2, help='Number of independent GDN blocks')
    parser.add_argument('--ml-variants', nargs='+', default=['baseline_gdn_2L'],
                        help='Multi-layer variants: baseline_gdn_2L (independent blocks), '
                             'consolidation (2 blocks, W1/W2), ds_direct (1 block, slow state written '
                             'from tokens) or ds_distill (1 block, slow state consolidated from W1)')
    parser.add_argument('--sp-backbone-dim', type=int, default=68,
                        help='Shared backbone rank D (2L MVP: 68; 4L: 96)')
    parser.add_argument('--sp-private-dim', type=int, default=17,
                        help='Per-layer private state dim dp')
    parser.add_argument('--rect-dk', type=int, default=162,
                        help='Rectangular fast state: key dim dk (state = dk x dv floats)')
    parser.add_argument('--rect-dv', type=int, default=16,
                        help='Rectangular fast state: value dim dv')
    parser.add_argument('--ffn-hidden', type=int, default=33,
                        help='Hidden width of the parameter-matching FFN in ds_*_ffn arms. '
                             'd=128 -> 2*128*h + h + 2*128 params; h=33 gives 8,737, which '
                             'covers the 8,577-parameter hetero surplus with margin.')
    parser.add_argument('--consol-half-fast', type=float, default=16.,
                        help='Fast (hippocampus) half-life in write blocks')
    parser.add_argument('--consol-half-slow', type=float, default=1024.,
                        help='Slow (neocortex) half-life; alpha2 ~ 1')
    parser.add_argument('--consol-rank', type=int, default=8,
                        help='Top-r spectral distillation rank')
    parser.add_argument('--consol-lam', type=float, default=1.,
                        help='Distillation strength into the slow state')
    parser.add_argument('--hash-bank', action='store_true', help='Deterministic hash banks without Gram state, widened value dims')
    parser.add_argument('--hash-sanity-only', action='store_true', help='Structural checks for the Gram-free hash-bank layer')
    parser.add_argument('--hash-variants', nargs='+',
                        choices=('iter_delta','iter_delta_half','bi_read','bi_read_full','hadamard_key','hash40_prior','hash40_noprior','hash51_prior','baseline_gdn','ehm_full','ehm_nobreathe','ehm_v2','ehm_v2_nobreathe',
                                 'asym2_prior','asym2_noprior','asym2_prior_ov',
                                 'asym2_prior_hard','asym2_prior_share','asym2_prior_hard_ov',
                                 'asym2_prior_hard_res','asym2_prior_hard_rw',
                                 'asym4_prior','asym4_noprior','asym4_prior_ov',
                                 'asym4_prior_hard',
                                 'transplant_none','transplant_emb','transplant_head',
                                 'transplant_emb_head','transplant_swa_norm',
                                 'transplant_gate','transplant_all'),
                        default=['hash40_prior'])
    parser.add_argument('--asym-overflow-tau', type=float, default=.5,
                        help='Instantaneous relative residual threshold for the half-split write')
    parser.add_argument('--plateau-restart-step', type=int, default=0,
                        help='Re-draw memory-branch projections once at this step if CE is still above threshold')
    parser.add_argument('--plateau-restart-ce', type=float, default=4.0,
                        help='CE threshold that marks the uniform plateau')
    parser.add_argument('--transplant-source', type=int, default=0,
                        help='Donor seed for non-memory module transplants')
    parser.add_argument('--plateau-restart-modules', choices=('memory', 'io', 'both'), default='memory',
                        help='Which initialisation to re-draw when the plateau fires')
    parser.add_argument('--fixed-io-init', type=int, default=-1,
                        help='Draw emb/head from this fixed seed for every run seed (removes the I/O lottery)')
    parser.add_argument('--probe-steps', type=int, default=0,
                        help='Early plateau probe: after this many steps, restart from a fresh init if CE is high')
    parser.add_argument('--probe-ce', type=float, default=4.5,
                        help='Probe CE threshold; escaped runs are far below it by step 200')
    parser.add_argument('--probe-max-retries', type=int, default=3,
                        help='Maximum number of fresh initialisations per seed')
    parser.add_argument('--extended-stress', action='store_true',
                        help='Read-only n128/T4096 capacity comparison from saved checkpoints')
    parser.add_argument('--stress-asym-results', default=None,
                        help='Results JSON holding the asym2_prior_hard checkpoints')
    parser.add_argument('--stress-asym-variant', default='asym2_prior_hard',
                        help='Variant key inside --stress-asym-results to evaluate')
    parser.add_argument('--stress-baseline-results', default=None,
                        help='Use a GDN baseline JSON produced by the same training loop')
    parser.add_argument('--stress-batch', type=int, default=16)
    parser.add_argument('--stress-repeats', type=int, default=2)
    parser.add_argument('--residual-eta-lambda', type=float, default=1.,
                        help='Damping strength for the zero-state residual write-step control')
    parser.add_argument('--iter-second-scale', type=float, default=1.,
                        help='Scale of the second in-chunk Delta refinement pass')
    parser.add_argument('--bi-beta-init', type=float, default=0.,
                        help='Initial strength of the transposed readout branch; 0 == baseline bit-for-bit')
    parser.add_argument('--collision-replicate', action='store_true', help='key_hash eight-seed MQAR or byte-LM replication with paired statistics')
    parser.add_argument('--full-bank', action='store_true', help='Route B: full mechanism (heterogeneous banks + prior residual + overflow) vs controls')
    parser.add_argument('--full-variants', nargs='+', choices=('full','no_prior','no_overflow','homogeneous'), default=['full'])
    parser.add_argument('--full-halves', nargs=4, type=float, default=None, help='Four bank half-lives in write blocks')
    parser.add_argument('--overflow-tau', type=float, default=.5, help='Overflow only when damage exceeds tau*mean')
    parser.add_argument('--prior-aux-weight', type=float, default=.1)
    parser.add_argument('--collision-task', choices=('mqar','lm'), default='mqar')
    parser.add_argument('--collision-routing', action='store_true', help='Train orthogonal-bank min-damage routing and same-budget controls')
    parser.add_argument('--collision-sanity-only', action='store_true', help='Collision formula, causal/budget checks and no-training microtest')
    parser.add_argument('--collision-policies', nargs='+', choices=COLLISION_POLICIES, default=list(COLLISION_POLICIES))
    parser.add_argument('--seed3-eta-bias', action='store_true', help='Paired seed3: ONLY existing w_eta.bias init=-2, fixed600 steps')
    parser.add_argument('--seed3-eta-sanity-only', action='store_true', help='Check eta bias intervention without training')
    parser.add_argument('--seed3-swa-dropout', action='store_true', help='Paired seed3: p=.2 SWA dropout ONLY training steps1..250; fixed600 steps')
    parser.add_argument('--seed3-dropout-sanity-only', action='store_true', help='Check early SWA dropout without training')
    parser.add_argument('--seed3-projection-lr', action='store_true', help='Paired seed3 control vs q/k/v learning-rate x1.5, fixed600 steps')
    parser.add_argument('--seed3-diagnose', action='store_true', help='Read-only paired seed0/1/3 learned-gamma gradient and geometry probes')
    parser.add_argument('--memory4-diagnose', action='store_true', help='Read saved memory4 checkpoints without training')
    parser.add_argument('--memory4-diagnose-results', help='Read intervention checkpoints listed in a result JSON')
    parser.add_argument('--memory4-interventions', action='store_true', help='Train paired memory4 normalization/decay controls')
    parser.add_argument('--memory4-task', choices=('mqar', 'lm'), default='mqar')
    parser.add_argument('--memory4-intervention-sanity-only', action='store_true')
    parser.add_argument('--intervention-configs', nargs='+', choices=MEMORY4_CONTROLS, default=list(MEMORY4_CONTROLS))
    parser.add_argument('--stability-only', action='store_true', help='Run three fixed branch-gain GDN controls')
    parser.add_argument('--stability-sanity-only', action='store_true', help='Check stability controls without training')
    parser.add_argument('--dual-diagnose', action='store_true', help='Audit completed dual results and replay four diagnostic checkpoints')
    parser.add_argument('--dual-task', choices=['mqar', 'lm'], default=None)
    parser.add_argument('--dual-modes', nargs='+', choices=DUAL_MODES, default=None)
    parser.add_argument('--dual-sanity-only', action='store_true')
    parser.add_argument('--half-fast', type=float, default=2.0, help='Fast half-life in WRITE BLOCKS')
    parser.add_argument('--half-slow', type=float, default=64.0, help='Slow half-life in WRITE BLOCKS')
    parser.add_argument('--lm-corpus', default=None, help='WikiText-2 public mirror .tgz')
    parser.add_argument('--lm-eval-tokens', type=int, default=32768, help='Held-out bytes scored per split')
    parser.add_argument('--output', default=str(Path(__file__).with_name('benchmark_cottt_results.json')))
    parser.add_argument('--checkpoint-dir', default=None)
    args = parser.parse_args()
    if args.legacy_steps is not None:
        args.steps = args.legacy_steps
    valid_modes = {'swa_only', 'ttt_kvb', 'gdn', 'cottt_v1', 'cottt_v2', 'cottt_v3', 'cottt_v3kv',
                   'ofdm_cottt', 'ofdm_no_router', 'ofdm_no_hopfield', 'ofdm_no_sparse', 'ofdm_hard_router',
                   'cottt_safe_gate', 'cottt_safe_blend', 'ofdm_safe_gate', 'ofdm_safe_blend',
                   'gdn_diag_base', 'gdn_res_only', 'gdn_res_no_aux', 'gdn_ofdm_uniform', 'gdn_ofdm_oracle',
                   'gdn_ofdm_router'}
    if set(args.modes) - valid_modes:
        parser.error('Unknown modes: ' + str(set(args.modes) - valid_modes))
    if args.steps < 11 or min(args.batch_size, args.eval_batch, args.eval_repeats, args.log_every) < 1:
        parser.error('Need steps >= 11 (OneCycle warmup) and positive batch/repeats/log-every')
    if min(args.prior_loss_weight, args.route_loss_weight) < 0:
        parser.error('Auxiliary loss weights must be nonnegative')
    if min(args.half_fast, args.half_slow) <= 0 or args.lm_eval_tokens < 2048:
        parser.error('Positive half-lives and lm-eval-tokens >= 2048 required')
    if args.dual_sanity_only and args.dual_task is None:
        args.dual_task = 'mqar'
    return args


def evaluate(model, args, dev):
    cases = [(256, 16), (512, 16), (1024, 16), (1024, 8), (1024, 32), (1024, 64)]
    result = {}
    model.eval()
    if hasattr(model, 'ttt'):
        model.ttt.collect_diagnostics = True
    with torch.no_grad():
        for case_id, (T, n) in enumerate(cases):
            g = torch.Generator(device=dev).manual_seed(999 + case_id)
            correct, count, routed, route_count = 0, 0, 0, 0
            for _ in range(args.eval_repeats):
                x, y = mqar(args.eval_batch, T, n, 256, dev, g)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=args.amp and dev.type == 'cuda'):
                    prediction = diagnostic_forward(model, x, y, args.bins).argmax(-1)
                mask = y != -100
                correct += (prediction[mask] == y[mask]).sum().item()
                count += mask.sum().item()
                if model.mode.startswith('ofdm') or model.mode == 'gdn_ofdm_router':
                    # Gold bin used ONLY for reporting, never passed to forward.
                    qpos = mask.nonzero(as_tuple=False)[:, 1].view(args.eval_batch, n)
                    query_keys = x.gather(1, qpos)
                    match = x[:, None, :T // 2] == query_keys[:, :, None]
                    write_key_pos = match.float().argmax(-1)
                    gold_band = ((write_key_pos + 1) * args.bins // (T // 2)).clamp_max(args.bins - 1)
                    route = model.ttt.stats['route'].argmax(-1).gather(1, qpos)
                    routed += (route == gold_band).sum().item()
                    route_count += gold_band.numel()
            key = f'T{T}_n{n}'
            result[key] = round(100.0 * correct / count, 3)
            if route_count:
                result[key + '_route_acc'] = round(100.0 * routed / route_count, 3)
        if model.mode.startswith(('cottt', 'ofdm')):
            g = torch.Generator(device=dev).manual_seed(2026)
            x, _ = mqar(args.eval_batch, 512, 16, 256, dev, g)
            model(x)
            u = model.ttt.stats['u'][:, :256, 0]
            # Actual key->value bindings only: value follows a non-background
            # key in the prefill. Keys alone are not mislabeled as value writes.
            key_token = x[:, :255] >= 16
            is_binding = F.pad(key_token, (1, 0), value=False) & (x[:, :256] >= 16)
            is_bg = x[:, :256] < 16
            result['u_binding'] = round(u[is_binding].mean().item(), 4)
            result['u_bg'] = round(u[is_bg].mean().item(), 4)
            if model.mode.startswith('ofdm'):
                result['write_fraction'] = float(model.ttt.stats['write_fraction'])
                result['valid_slots'] = float(model.ttt.stats['valid_slots'])
            for metric in ('slot_confidence', 'read_gain', 'safe_blend'):
                if metric in model.ttt.stats:
                    result[metric] = float(model.ttt.stats[metric])
        if model.mode.startswith('gdn_'):
            g = torch.Generator(device=dev).manual_seed(2026)
            x, y = mqar(args.eval_batch, 512, 16, 256, dev, g)
            diagnostic_forward(model, x, y, args.bins)
            result.update(binding_diagnostics(x, model.ttt.stats, args.threshold))
    if hasattr(model, 'ttt'):
        model.ttt.collect_diagnostics = False
        model.ttt.stats.clear()
    return result


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but this PyTorch installation cannot use CUDA')
    if args.extended_stress:
        if not args.stress_asym_results: raise ValueError('--extended-stress needs --stress-asym-results')
        extended_stress_eval(args, dev)
        return
    if args.hash_sanity_only:
        checks = hash_bank_sanity(dev)
        path = Path(__file__).parent/'results_hash_bank_sanity.json'
        if path.exists(): raise FileExistsError(path)
        path.write_text(json.dumps({'checks': checks,
                                    'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                    'scope': 'structural only; no accuracy, no collision-freeness, no LM claim'},
                                   ensure_ascii=False, indent=2), encoding='utf-8')
        print('HASH SANITY '+json.dumps(checks, ensure_ascii=False), flush=True)
        return
    if args.multi_layer:
        run_multilayer_experiment(args, dev)
        return
    if args.hash_bank:
        run_hash_bank_experiment(args, dev)
        return
    if args.full_bank:
        run_full_bank_experiment(args, dev)
        return
    if args.collision_replicate:
        run_collision_replication(args, dev)
        return
    if args.collision_routing or args.collision_sanity_only:
        run_collision_experiment(args, dev)
        return
    if args.replication_sanity_only:
        replication_sanity(args, dev)
        return
    if args.replication_merge:
        merge_replication(args, dev)
        return
    if args.replication_statistics:
        replication_summary(Path(__file__).parent)
        return
    if args.gated_readout_summary:
        summarize_gated_readout(args)
        return
    if args.lm_readout_scales:
        run_lm_readout_scales(args, dev)
        return
    if sum((args.seed3_swa_dropout, args.seed3_projection_lr, args.seed3_eta_bias)) > 1:
        raise ValueError('Do not combine eta bias, early dropout and projection-LR interventions')
    if args.seed3_eta_sanity_only:
        seed3_eta_bias_sanity(dev)
        return
    if args.seed3_dropout_sanity_only:
        seed3_dropout_sanity(dev)
        return
    if args.seed3_swa_dropout or args.seed3_projection_lr or args.seed3_eta_bias:
        run_seed3_projection_lr(args, dev)
        return
    if args.seed3_diagnose:
        diagnose_seed3(args, dev)
        return
    if args.memory4_diagnose:
        diagnose_memory4(args, dev)
        return
    if args.memory4_interventions or args.memory4_intervention_sanity_only:
        run_memory4_interventions(args, dev)
        return
    if args.stability_only or args.stability_sanity_only:
        run_stability(args, dev)
        return
    if args.dual_diagnose:
        dual_diagnosis(args, dev)
        return
    if args.dual_task:
        run_dual_experiments(args, dev)
        return
    if args.equivalence_only:
        # Safe default: do not overwrite an existing training-result file.
        default_output = str(Path(__file__).with_name('benchmark_cottt_results.json'))
        target = Path(args.output if args.output != default_output else
                      str(Path(__file__).with_name('results_storage_equivalence.json'))).resolve()
        if not target.parent.is_dir():
            raise FileNotFoundError('Output parent must already exist')
        report = storage_equivalence_check(dev, args.seeds)
        report.update(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      environment={'torch': torch.__version__, 'device': str(dev)})
        with target.open('w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print('Results: ' + str(target), flush=True)
        if not report['passed']:
            raise AssertionError('Storage equivalence checks failed; see result file')
        return
    numerical_sanity_check()
    sanity = ofdm_sanity_check(dev)
    sanity.update(safe_retrieval_sanity_check(dev))
    if args.sanity_only or any(mode.startswith('gdn_') for mode in args.modes):
        sanity.update(atomic_sanity_check(dev))
    if args.sanity_only or 'gdn_ofdm_router' in args.modes:
        sanity.update(router_sanity_check(dev))
    if args.sanity_only:
        return
    output = Path(args.output).resolve()
    if not output.parent.is_dir():
        raise FileNotFoundError('Output parent must already exist: ' + str(output.parent))
    if args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
        if not checkpoint_dir.is_dir():
            raise FileNotFoundError('Checkpoint directory must already exist')
    payload = {'config': vars(args), 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'environment': {'python': sys.version, 'torch': torch.__version__,
               'device': str(dev), 'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None},
               'protocol': {'prefill': 'first half; memory frozen throughout query half',
                            'swa': 'RoPE + truly local blockwise attention for ALL modes',
                            'routing': 'OFDM legacy: MLP+slot evidence; gdn_ofdm_uniform: all-band read; gdn_ofdm_oracle: explicit privileged gold write-bin read; gdn_ofdm_router: shared MLP with key-only second-moment sketch and read-energy evidence',
                            'router_training': 'soft weighted read + supervised query-bin CE; gold bins enter auxiliary loss ONLY',
                            'router_evaluation': 'hard argmax read; no gold-bin input or auxiliary loss',
                            'router_capacity': 'extra [bins,dk,dk] key-only Gram sketch + [bins] masses, constant in T but not equal fast-state capacity to W-only Oracle',
                            'oracle_modes': ['gdn_ofdm_oracle'],
                            'prior_objective': 'prefill-only per-element MSE; detached keys/values; weighted by prior_loss_weight',
                            'residual_gate': 'chunk-local standardized residual norm; no query-phase statistics',
                            'bin_rank': args.dk // args.bins,
                            'safe_retrieval': 'gate-only or <=0.15 blend; cosine >=0.65 and gap >0.05; bounded reference read',
                            'scope': 'one-layer synthetic MQAR, not a multi-layer LLM'},
               'sanity': sanity, 'results': {}, 'summary': {}}
    def save():
        with output.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    save()
    for mode in args.modes:
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = Model(256, args.d, args.dk, args.window, args.chunk, args.slots,
                          mode, args.bins, args.threshold).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
            # Separate generator ensures identical training data across models.
            train_g = torch.Generator(device=dev).manual_seed(10000 + seed)
            if dev.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
            t0, loss_trace = time.perf_counter(), []
            for step in range(args.steps):
                n = int(torch.randint(4, 25, (1,), device=dev, generator=train_g).item())
                x, y = mqar(args.batch_size, args.train_length, n, 256, dev, train_g)
                model.train(); opt.zero_grad(set_to_none=True)
                log_step = (step + 1) % args.log_every == 0 or step == 0 or step + 1 == args.steps
                if mode.startswith('gdn_'):
                    model.ttt.collect_diagnostics = log_step
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                    enabled=args.amp and dev.type == 'cuda'):
                    logits = diagnostic_forward(model, x, y, args.bins)
                    task_loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                    aux = model.ttt.aux_loss if mode.startswith('gdn_') else task_loss.new_zeros(())
                    route_aux = supervised_route_loss(model, x, y, args.bins)
                    if mode == 'gdn_ofdm_router':
                        model.ttt.route_aux_loss = route_aux.detach()
                    loss = task_loss + args.prior_loss_weight * aux + args.route_loss_weight * route_aux
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss: mode={mode} seed={seed} step={step}')
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step(); sched.step()
                if log_step:
                    loss_value = loss.item()
                    trace = {'step': step + 1, 'loss': loss_value, 'task_loss': task_loss.item(),
                             'prior_mse': float(aux.detach()), 'route_loss': float(route_aux.detach()),
                             'grad_norm': float(grad_norm)}
                    if mode.startswith('gdn_'):
                        trace.update(binding_diagnostics(x, model.ttt.stats, args.threshold))
                    if mode == 'gdn_ofdm_router':
                        gold = oracle_query_bands(x, y, args.bins)
                        valid = gold >= 0
                        trace['route_acc'] = float(100 * (model.ttt.route_logits.detach().argmax(-1)[valid] == gold[valid]).float().mean())
                    loss_trace.append(trace)
                    elapsed = time.perf_counter() - t0
                    extra = (' eta_bg={:.3f} eta_binding={:.3f} prior_mse={:.4f}'.format(
                        trace.get('eta_bg', 0), trace.get('eta_binding', 0), float(aux.detach()))
                        if mode.startswith('gdn_') else '')
                    if mode == 'gdn_ofdm_router':
                        extra += f" route_loss={trace['route_loss']:.4f} route_acc={trace['route_acc']:.2f}%"
                    print(f'{mode} seed={seed} step={step+1}/{args.steps} loss={loss_value:.4f} '
                          f'elapsed={elapsed:.1f}s rate={(step+1)/max(elapsed, 1e-6):.1f} steps/s' + extra, flush=True)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            train_seconds = time.perf_counter() - t0
            train_peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == 'cuda' else None
            metrics = evaluate(model, args, dev)
            record = {'seed': seed, 'last_loss': loss.item(), 'last_task_loss': task_loss.item(),
                      'last_route_loss': float(route_aux.detach()),
                      'oracle_privileged': mode == 'gdn_ofdm_oracle', 'train_seconds': train_seconds,
                      'peak_train_allocated_mib': train_peak, 'parameters': sum(p.numel() for p in model.parameters()),
                      'loss_trace': loss_trace, 'metrics': metrics}
            if mode.startswith('ofdm') or mode.startswith('gdn_ofdm'):
                model.ttt.capture_state = True
                with torch.no_grad():
                    state_x, state_y = mqar(1, 256, 8, 256, dev,
                        torch.Generator(device=dev).manual_seed(333))
                    diagnostic_forward(model, state_x, state_y, args.bins)
                record['fast_state_bytes_per_sequence'] = sum(
                    z.numel() * z.element_size() for z in model.ttt.last_state.values())
            if args.checkpoint_dir:
                cp = checkpoint_dir / f'{mode}_seed{seed}.pt'
                torch.save({'model': model.state_dict(), 'config': vars(args), 'record': record}, cp)
                record['checkpoint'] = str(cp.resolve())
            payload['results'].setdefault(mode, []).append(record)
            payload['summary'][mode] = {
                key: {'mean': mean(r['metrics'][key] for r in payload['results'][mode]),
                      'std': stdev(r['metrics'][key] for r in payload['results'][mode])
                             if len(payload['results'][mode]) > 1 else None}
                for key in metrics}
            save()
            print(f'DONE {mode} seed={seed} time={train_seconds:.1f}s metrics={metrics}', flush=True)
            del model, opt, sched, logits, loss, task_loss, aux, route_aux
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
    print('\n=== mean +/- sample std over seeds (accuracy %) ===', flush=True)
    metric_keys = [f'T{T}_n{n}' for T, n in [(256,16), (512,16), (1024,16), (1024,8), (1024,32), (1024,64)]]
    for mode, summary in payload['summary'].items():
        print(mode + ': ' + ' | '.join(f"{key} {summary[key]['mean']:.2f} +/- " +
              (f"{summary[key]['std']:.2f}" if summary[key]['std'] is not None else 'n/a')
              for key in metric_keys), flush=True)
    print('Results: ' + str(output), flush=True)


if __name__ == '__main__':
    main()
