# Same Bytes, Different States

**Geometry and heterogeneity set the usable capacity of fixed-budget linear memory.**

Reference implementation and experimental results for the paper *"Same Bytes, Different States: Geometry and Heterogeneity Set the Usable Capacity of Fixed-Budget Linear Memory"*.

We study linear associative memory under a **fixed inference-time byte budget**. Two design choices are usually inherited rather than budgeted: the *shape* of a single fast state, and whether a second state is genuinely *different*. This repository contains the code that isolates both.

---

## Findings

1. **A second state helps only if it is a different state.** At a fixed two-state budget (20,808 B), a heterogeneous square + wide-key pair gains **+25.73 pp over its best member** (6/6 seeds cooperating), where a parameter-matched homogeneous control gains +2.35 pp. Duplicating the square state lands 1.5 pp *below* the single state it contains. This heterogeneity benefit is **specific to the closed-loop (Delta) write**: under the open-loop GLA rule the pair collapses to a single active state in 4/5 seeds.

2. **Geometry bounds usable capacity, and more compute does not lift the bound.** A single `104×25` wide-key state (2,601 floats = 10,404 B) beats the square by **+7.4 to +8.3 pp** at every backbone width from 128 to 1024, survives zero-shot to `T=8192` (32× the training length), and the margin moves by only −0.39 / −0.30 pp when the budget is doubled. This geometry effect **transfers across update rules**: on Gated Linear Attention (GLA) the wide-key state wins by +6.93 pp (`d=128`, 5/5) and +5.49 pp (`d=256`, 4/5).

3. **What training reaches is a separate, weaker quantity.** Both wide-key arms reach a usable solution equally often after restarts but differ in escape speed and spread; we report this as an *operating envelope*, not a third result.

Update rules are kept distinct throughout: **DeltaNet-style Delta is a closed-loop architecture** (writes against its own prediction error), while **GLA is an open-loop architecture** (additive accumulation with no error erase). Mechanism-level statements about why heterogeneity needs the closed-loop write are stated as hypotheses consistent with the experiments, not as proven causal laws.

---

## Repository layout

```
.
├── README.md
├── LICENSE
├── src/                         # experiment source
│   ├── benchmark_cottt.py       # core MQAR / LM benchmark engine, model variants, sanity checks
│   ├── _gla_model.py            # GLA operator + RectGLAModel / HeteroGLAModel / DirectGLAModel
│   ├── _gla_run.py              # single-run worker for the GLA 45-run sweep
│   ├── _gla_queue.py            # 45-run scheduler (resume-safe, atomic writes)
│   ├── _gla_audit.py            # pre-flight gates: numerical equivalence, param/state-bytes audit
│   ├── _gla_stats.py            # preregistered paired-statistics decision (four-way outcome)
│   ├── _gla_audit_extract.py    # read-only checkpoint extraction: per-seed accuracy, leave-one-out
│   ├── _gla_paper_table.py      # paper-facing result tables with fact/interpretation boundary
│   ├── _gla_smoke.py            # single-seed smoke test
│   ├── _shape_unified.py        # single-state geometry sweep across scales
│   ├── _hetero_coop.py          # Delta closed-loop two-state cooperation / leave-one-out
│   ├── _hetero_states.py        # homogeneous vs heterogeneous state construction
│   ├── _loo_compare.py          # Delta (closed-loop) vs GLA (open-loop) leave-one-out comparison
│   ├── _verify_paper_numbers.py # re-derive headline numbers from saved results
│   └── _cV_empirical.py         # empirical packing constant c_V from trained weights
└── results/                     # saved results (text/JSON only; no model checkpoints)
    ├── PLAN_GLA_prereg.md       # preregistration of the GLA experiment and gate criteria
    ├── results_gla_decision.json       # preregistered four-way decision = geometry_only
    ├── results_gla_audit_extract.json  # per-seed accuracy + leave-one-out ablations
    ├── results_gla_param_audit.json    # parameter / state-byte audit
    ├── results_gla_gate_status.json    # pre-flight gate status
    ├── results_gla_restart_probe.json  # protocol-restart / 1200-step diagnosis
    ├── results_gla_diag_gpu.json       # GPU diagnostic trace
    ├── _hetero_cooperation.json # Delta leave-one-out detail (paired seeds)
    └── _hetero_coop_d256.json   # same at d=256
```

Model checkpoints (`.pt`) and raw run directories (`gla_runs/`) are **not** included because of size; the saved per-run results and all statistics needed to reproduce the reported numbers are included.

---

## Requirements

- Python 3.10+
- PyTorch 2.x (CUDA optional; GPU strongly recommended for the full sweeps)
- `scipy` (paired t-tests and confidence intervals in `_gla_stats.py`)
- `numpy`

Install:

```bash
pip install torch numpy scipy
```

---

## Reproducing the key results

All scripts are run from the `src/` directory and resolve data paths relative to the repository root.

**1. Check the pre-flight invariants for the GLA implementation** (chunk-parallel vs stepwise recurrence, parameter and state-byte audit):

```bash
cd src
python _gla_audit.py
```

**2. Verify the reported headline numbers from saved results** (read-only, no training):

```bash
python _loo_compare.py          # Delta vs GLA leave-one-out comparison
python _gla_paper_table.py      # emits paper-facing tables (writes results/results_gla_paper_table.txt)
python _gla_stats.py            # recompute the preregistered decision (needs scipy)
```

These run entirely from the JSON in `results/` and need no checkpoints (only `scipy` for `_gla_stats.py`). `_gla_audit_extract.py` additionally expects `gla_runs/` checkpoints if you want to recompute the leave-one-out numbers from weights; without them use the precomputed `results_gla_audit_extract.json`.

Reproducibility note: `_verify_paper_numbers.py` was an early script referencing shape-result filenames that no longer exist in the project; it is intentionally **not** shipped here. The numbers it covered are re-derived by `_gla_paper_table.py` / `_loo_compare.py` from the current saved results.

**3. Re-run the GLA 45-run sweep from scratch** (expensive; this re-trains):

```bash
python _gla_queue.py            # schedules 45 runs, resumable, writes results/gla_runs/
python _gla_stats.py            # recompute the preregistered decision
```

The protocol is fixed in `results/PLAN_GLA_prereg.md`: 1200 steps, standard GLA read-out RMSNorm, one preregistered restart (`init_seed = seed + 1000`), low-rank per-key forget gate, paired seeds, fixed bytes.

**4. Re-run the Delta closed-loop geometry and heterogeneity experiments:**

```bash
python _shape_unified.py
python _hetero_coop.py
```

---

## Protocol and scope

- **Bytes, not parameter count, are the matched resource.** Single state: `51×51 = 2,601 floats = 10,404 B`; two-state pairs: `20,808 B`.
- **Seeds are the unit of analysis.** Geometry effects use paired statistics over 5 seeds; the Delta heterogeneity result uses 6 paired seeds; the GLA transfer check uses 5.
- **Restarts are a declared protocol**, not selective reporting: `init_seed = seed + 1000 × attempt`, and every attempt is logged in `results/PLAN_GLA_prereg.md`.
- **Result vs interpretation.** The tables report measured outcomes. The claim that the closed-loop self-error write is *required* for robust heterogeneity is a mechanism hypothesis consistent with the Delta/GLA contrast; GLA also differs in its per-key forget gate and read-out normalisation, so a single causal variable is not isolated.

---

## Citation

```bibtex
@article{samebytes2026,
  title  = {Same Bytes, Different States: Geometry and Heterogeneity
            Set the Usable Capacity of Fixed-Budget Linear Memory},
  author = {Xie, Jiangshuo},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT — see [LICENSE](LICENSE).
