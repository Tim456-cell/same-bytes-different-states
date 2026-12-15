# GLA 跨更新规则迁移：预注册与实现门禁（投稿前唯一新增实验组）

状态：**45-run 全量已完成；四选一判定 = geometry_only（几何迁移跨规则成立，异构迁移不成立）。详见 results_gla_decision.json。**
本文件先于任何 GLA 训练写入。主判据、种子、对照臂或 Eval 网格全程未改。协议步数经用户授权由 600 改为 1200（Delta 主实验本就有 1200 预算档；GLA 需该预算才脱离 ln256 地板）。

> 终局实测见 `results_gla_gate_status.json`：按用户严格限定选项 1，切回 CUDA（torch 2.8.0+cu128，RTX 5060）后补标准 GLA 读出 `RMSNorm(d_v)`、`b_a` 锁 `+2.0`，重跑 Pre-Flight 1–3 全 PASS（含新增 `d_v` 参数后的保守配平：WP1 +149/+149、WP2 +27，均 < 2d），再跑完整 600 步单种子 smoke。`51×51` 在 step 350 逃逸至 CE 0.2172，但 `104×25` 仍卡在 CE 5.4837，未过 `CE≤4.5` 探针。
> 决定性证据：`104×25` 的 loss 曲线在加 RMSNorm 前后逐点几乎完全相同（5.6904→5.4836 vs 5.6904→5.4837），且读出 RMS 正常（卡住的臂 0.903、逃逸的臂 0.398），排除"读出尺度"病根，指向窄 value 形状在该开环规则下的系统性优化失败。按预注册硬止损条款（补 RMSNorm 后仍卡地板即止损），不再动用 `init_seed=1000` 重启、不再试任何改法，GLA 整组放弃。
> 封板件：`paper/_baseline_locked_2026-12-15/main.pdf` 与根目录 `SameBytes_NeurIPS2025.pdf`（251,797 B，与锁版逐字节一致）。

---

## 阶段一：零算力清理与基线锁版（已完成，证据如下）

- 参考文献：按 arXiv/ICML 官方页面核对后修正 9 条 `\bibitem`（5 处严重幻觉 + `[12]/[41]/[16]` 细节），citation key 不变。
- 正文尾差：`§4.1–4.3 and §4.5`、FFN 覆盖两个配平臂、`checkpoints` 重复词/Checklist `4 arms` 核查、投影参数差措辞、`+16.0 (Table 4)`、表 14 `ρ_ro` —— 全部清零。
- 图：Figure 1 重画为矢量并插入；Figure 2 当前已由 `fig2_arch.pdf` 插入正文 `\S3`。
- 编译门禁：PDF 22 页；`??` 悬空引用计数 **0**；无 overfull / undefined；正文内容止于第 9 页，References 自第 9 页后半接排（未越过 9 页正文边界）；表 3 / 表 8 目测无右边界溢出。
- 独立基线锁版目录：`paper/_baseline_locked_2026-12-15/`（含 `main.tex`、`body.tex`、`main.pdf`、manifest）。

> 阶段一不再改论点、不重写正文；直接进入阶段二实现门禁。

---

## 阶段二：GLA 算子与状态定义（先锁死，再写代码）

### 1. 唯一变量：闭环 Delta → 开环门控加性 GLA
骨干、`CausalSWA(w=32, RoPE)`、残差拓扑、chunk=32、读出接口、字节预算、种子映射、Eval 网格全部冻结不变。

### 2. `RectGLAMemory`
- 状态 `W ∈ R^{dk×dv}`，fp32；单状态 `51×51` = 10,404 B，`104×25` = 10,400 B；双状态 `ds_direct(_ffn)` = `2×51×51` = 20,808 B，`hetero (51×51+96×27)` = 20,772 B。
- 投影（全部 `bias=False`）：`W_q,W_k: d→dk`，`W_v: d→dv`，`W_out: dv→d`；`q,k` 与 Delta 同样 L2 归一化。
- **禁止**额外输出门控（SwiGLU）、short conv1d、GroupNorm；不引入主模型不存在的计算路径。
- 更新与读出（标准 GLA 递推）：

$$
W_t=\operatorname{Diag}(\alpha_t)W_{t-1}+k_t^\top v_t,\qquad y_t=q_tW_{t-1}
$$

- 低秩逐键遗忘门（按 GLA 原论文）：

$$
\alpha_t=\exp\!\Big(\frac{\operatorname{logsigmoid}(W_{\alpha2}W_{\alpha1}x_t+b_\alpha)}{\tau}\Big)\in(0,1)^{dk}
$$

固定 `r_g = 16`：`W_{\alpha1}: d→16` (no bias)，`W_{\alpha2}: 16→dk` (bias `b_α`，长度 `dk`)，`τ = 16`，`b_α` 初始化 `+2.0`（初始 `α≈0.992`，避免开环状态 5 步内忘光）。
- chunk-parallel：chunk=32，chunk 内用 log-space 累积衰减构造 `32×32` 因果衰减矩阵，chunk 间精确状态递推；fp32，no approximation。

### 3. 三个模型封装
`RectGLAModel`（单状态）、`HeteroGLAModel`（`(51,51)+(96,27)`，两个状态各自独立写、无 cross-write）、`DirectGLAModel`（两个相同 `(51,51)`，`ds_direct(_ffn)` 加 FFN 配平）。

---

## 4. 参数核算与严格配平（防计算路径偏移）

### 4.1 公式
- 投影差：`ΔP_proj = 2·d_model·Δ(dk+dv)`
- 门控差：`ΔP_gate = (r_g+1)·Δdk = 17·Δdk`
- 对照臂 FFN：`LayerNorm(d) → Linear(d,h,bias=False) → GELU → Linear(h,d,bias=False)`，参数 `2·d_model·(h+1)`；只挂在块级残差流，**绝不改 GLA 内部门控/读出/递推**。
- 动态保守取整：`h = ceil(ΔP / (2·d_model)) - 1`，保证 `0 ≤ P_control − P_target < 2·d_model`（余数一律留在对照臂，宽键/异构臂绝不比对照多 1 个参数）。

### 4.2 数值表（以代码审计输出为准）

| 对照 | d_model | ΔP_proj | ΔP_gate | ΔP_total | h | FFN 参数 | 配平净差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WP1 `104×25` vs `51×51` | 128 | 6,912 | 901 | 7,813 | 30 | 7,936 | +123 (+0.07%) |
| WP1 `104×25` vs `51×51` | 256 | 13,824 | 901 | 14,725 | 28 | 14,848 | +123 (+0.02%) |
| WP2 `hetero` vs `ds_direct` | 128 | 5,376 | 765 | 6,141 | 23 | 6,144 | +3 (<0.01%) |

### 4.3 初始化一致性
同一 seed 下，`51×51` 与 `51×51+FFN`、`ds_direct` 与 `ds_direct_ffn` 的共享权重（emb / SWA / GLA 投影与门控 / head）必须来自完全相同 RNG 状态；启动前 assertion `torch.equal == True`。

---

## 5. 冻结实验矩阵与种子复用

MQAR，600 步，AdamW `lr=2e-3`，OneCycleLR(`total_steps=600`, `pct_start=.1`)，batch 64，`T_train=256`，chunk 32，window 32，配对种子 `0–4`；200 步逃逸探针 `CE≤4.5`，最多 3 次重启，`init_seed = seed + 1000·attempt`。

| 阶段 | d_model | 臂 | 新增 run | 复用 |
| --- | --- | --- | --- | --- |
| WP1a 几何迁移 | 128 | `51×51`, `51×51+FFN`, `104×25` | 3×5=15 | 落盘 `51×51` 供 WP2 复用 |
| WP1b 跨宽度 | 256 | 同上三臂 | 3×5=15 | 独立宽度验证 |
| WP2 异构迁移 | 128 | 新增 `ds_direct`, `ds_direct_ffn`, `hetero(51×51+96×27)` | 3×5=15 | 复用 WP1a `51×51`，零重复训练 |

**总计 45 个 600-step run**； Eval 网格冻结为 6 格：`n∈{64,120} × T∈{1024,2048,4096}`。

---

## 6. 启动门禁：4 项全部 PASS 才允许进入 Smoke Test / 全量

1. **数值等价单元测试**：`B=2, T=128` 随机输入，chunk-parallel 前向/反向 vs 逐步标量递推；前向 `max_abs_diff < 1e-5`，梯度 `< 1e-4`（fp32）。
2. **分模块参数与 state_bytes 审计表**：打印 9 臂分项 `emb / swa / mem_qkv_out / mem_gate / ffn_ctrl / head / total`；断言 `state_bytes` 误差 ≤0.2%，每对 `0 ≤ P_ctrl − P_target < 2d`，除 `ffn_ctrl` 外其余模块参数量与层数一致。
3. **配对初始化校验**：seed=0 的 `51×51` 与 `51×51+FFN` 共享张量 `torch.equal == True`。
4. **单 seed Smoke Test**：`d=128, seed=0`，仅 `51×51` 与 `104×25`，50–600 步内检查无 NaN/Inf、loss 脱离 `ln256≈5.545` 地板、CE 正常下降、记录真实墙钟与峰值显存，据此估算 45-run 总时长。若开环衰减初始化导致两臂全卡地板，**仅允许在 Smoke Test 阶段微调一次全局 `b_α` 初始偏置**（固定给全部 9 臂共用，不按臂调参），确认收敛后立即锁码。

> 当前指令边界：**只做到实现 + Smoke Test，禁止直接开 45-run 全量队列**；Smoke 结果贴给你复核后再放行。

---

## 7. 强制落盘与预注册统计判据

### 7.1 每条 run 保存
`seed`、`init_seed`、`probe_attempts`（全量）、loss 曲线（每 50 步）、6 格 Eval 准确率、墙钟、峰值显存、state_bytes、params、checkpoint。
WP2 双状态额外保存：逐状态留一消融（`both / only_s1 / only_s2 / neither`）、逐 seed `gain over best member`、`min_marginal`、验证集 `ρ_ro`（与正文表 15 同口径）。

### 7.2 主终点与统计量
- 主终点 `T=1024, n=120`；伴随终点 `T=1024, n=64`（若 `n=120` 下 `51×51` 低于 20%，以 `n=64` 为有效工作区，但两格均报告）。
- 逃逸种子交集上配对 `mean Δ`、SD、双侧配对 t、双侧 95% CI、胜出种子数 `k/n`；同时给 protocol mean 与失败种子清单。

### 7.3 判定阈值（硬尺子，跑完不改）
- **几何迁移成立**：`d=128` 与 `d=256` 两宽度上，`104×25 − 51×51+FFN` 在主终点（或有效工作区）均 `mean>0`、95% CI 严格不含 0（`p<0.05`）、`≥4/5` 种子为正。
- **异构迁移成立**：`d=128` 同时满足 (a) `hetero − ds_direct_ffn` 的 `mean>0`、CI 不含 0、`≥4/5` 为正；(b) `hetero` 的 `gain over best member` 显著高于 `ds_direct`；(c) `ρ_ro(hetero) < ρ_ro(ds_direct)`。

### 7.4 四类结局唯一写法
- 双迁移 → 升级为跨更新规则设计原则；
- 仅几何 → 几何为跨规则结论，异构协同精确归因为依赖闭环写入（与 §5.1 互证）；
- 仅异构 → 如实报告差异，不合并；
- 均阴性 → 保留 Delta 体系内发现，明确适用边界；**不追加任何实验**。

---

## 8. 冻结清单

不跑：`ds_rect`、2–4 层堆叠、Variable Tracking、`F^{-1/3}` 标度律、2×2 优化析因、WT-103 扩展、T=2048 重训、额外 MQAR seeds、`76×34` 插值、50M+ 模型。阴性结果不是追加实验的理由。
