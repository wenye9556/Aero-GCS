# 连续高度最优剖面原型：算法、数值设置与评估

> 实现文件：`src/aero_gcs/height_profile.py`
> 测试文件：`tests/test_height_profile.py`
> 理论依据：`docs/theory/continuous_height_derivation.md`
>
> **范围说明**：本模块求解**给定水平路径**（弧长 `L` 与净空下界 `h(s)` 固定）下的连续高度最优剖面
> `min_z ∫ ψ**(z'(s), W) ds`，并实现 T-2 双斜率物理可实现化（`realize_height_profile`）与折线净空提取
> （`clearance_from_oracle_path`）。它已接入 `src/aero_gcs/trajectory.py` 的
> `VisibilityHeightPlanner`（LP 模式）；快速解析可行剖面模式用于批量定价查询。它**不**解决
> 水平路径类别枚举完备性（推导 §9/T-1），保证范围以论文 Section 3.5 的声明规划器类为准。

---

## 1. 算法与实现

### 1.1 点态速度消元 `ψ(r, W)`

对固定轨迹斜率 `r = z'(s)`，按定义

```
ψ(r, W) = inf_{vh ∈ U(r)} P(vh, r·vh, W) / vh
```

其中 `P` 直接调用 `physics.evaluate_gong_power` / `physics.gong_power_vec`（当前仓库 BEMT 实现），
可行水平速度区间 `U(r)` 由以下约束确定：

- 速度包络：`vh ∈ (0, 15]`，`vz ∈ [-3,-0.5] ∪ {0} ∪ [0.5,6]`；
- 角度限制：爬升 `r ≤ tan25°`，下降 `-r ≤ tan20°`；
- 因此可行斜率集是 `R = {0} ∪ [1/30, tan25°] ∪ [-tan20°, -1/30]`，死区
  `(0,1/30) ∪ (-1/30,0)` 上 `ψ = +inf`。

实现 `psi(r, W)`（`feasible_vh_interval` + 向量化网格 + 有界 Brent 精化）：

- `r = 0`：`U(0) = (0,15]`（排除 `vh=0`，否则悬停时间无限、能距比发散）；
- `r > 0`：`U(r) = [0.5/r, min(15, 6/r)]`；
- `r < 0`：`U(r) = [0.5/|r|, min(15, 3/|r|)]`；
- 区间单点时直接计算；否则先在 65 点均匀网格上向量化求最优，再在最优邻域用
  `scipy.optimize.minimize_scalar(method="bounded", xatol=1e-10)` 精化；
- 死区/域外/非有限输入返回 `+inf`。

纯垂直能距比（端点垂直机动用）由 `vertical_energy_rates(W)` 计算：

```
β_up = min_{vz∈[0.5,6]} P(0,vz,W)/vz
β_dn = min_{vz∈[-3,-0.5]} P(0,vz,W)/|vz|
```

W=25 N 时（当前 `physics.py`）：`ψ(0)=20.3331529 J/m`（`vh*=15`），
`β_up=123.1005 J/m`（`vz*≈5.579 m/s`），`β_dn=124.7723 J/m`（`vz*=-3.0 m/s`）。

> **与推导文档数值表的差异**：本模块始终直接调用当前 `src/aero_gcs/physics.py` 的
> BEMT 函数（其中 `up_in/dn_in` 已统一使用 `n·area` 口径）；`continuous_height_derivation.md`
> §5 的示例表为旧口径历史数值，如有差异以当前 `physics.py` 数值为准。

### 1.2 凸化 `ψ**`（下凸包）

`PsiEnvelope` / `get_psi_envelope(W, ...)` 构造步骤：

1. **斜率采样**：负支 `[-tan20°, -1/30]` 与正支 `[1/30, tan25°]` 各取
   `n_slope_per_branch=161` 个均匀点，并显式加入 `r=0`、死区边界 `±1/30`、角度端点，
   以及可行 `vh` 上界切换的**关键折点**：
   - 下降支 `r = -3/15 = -0.2`（`vh` 上界由 15 切换为 `3/|r|`）；
   - 爬升支 `r = 6/15 = +0.4`（`vh` 上界由 15 切换为 `6/r`）。
   若不加入这些折点，离散凸包会漏掉尖锐局部下凹（例如 `r=-0.2` 处凸包高估 `ψ` 约 0.028 J/m）。
2. **下凸包**：对 `(r_i, ψ(r_i))` 按 x 排序做单调链下凸包（`_lower_convex_hull`）。
3. **自适应加密**：对每条凸包边，在相对位置 `1/4, 1/2, 3/4`（跳过死区内部）计算 `ψ` 与弦值之差
   `gap = chord - ψ`。若 `gap > adaptive_tol`（默认 `2e-4 J/m`），把该点加入采样并重建凸包；
   最多 5 轮。`slope_validation_gap` 记录最终轮最大观测 gap。
4. **凸链简化**：对凸包顶点链做贪心弦简化（`_simplify_convex_chain`），要求被合并顶点到弦的
   垂直偏差 `≤ lin_tol`（默认 `2e-4 J/m`），并**强制保留 `r=0` 顶点**（保证 `ψ**(0)=ψ(0)` 精确）。
   得到简化凸折线 `break_r, break_psi` 与每段仿射式 `ℓ_j(r)=a_j r + b_j`。
5. **LP 表示**：对凸折线有 `ψ**(r) = max_j ℓ_j(r)`（`r∈[R_MIN,R_MAX]`），供 LP 的 epigraph
   约束直接使用；`psi_star(r)` 用断点线性插值求值，域外返回 `+inf`。

W=25/20/30 N 的实测统计（当前 `physics.py`）：

| W (N) | 凸包顶点数 | 仿射段数 `n_lines` | 验证 gap (J/m) | `max(ψ**approx - ψ)` (J/m) |
|---:|---:|---:|---:|---:|
| 20 | 276 | 198 | 1.99e-4 | 1.98e-4 |
| 25 | 323 | 199 | 1.95e-4 | 2.11e-4 |
| 30 | 350 | 206 | 1.97e-4 | 2.22e-4 |

**凸化间隙观察**：以当前 `physics.py` 与全局下凸包（定义域 `conv(R)=[-tan20°,tan25°]`）计算，
W=25 N 时最大凸化间隙出现在死区边界 `r=-1/30`：`ψ=26.5955`，`ψ**≈21.3214`，
间隙约 `5.274 J/m`（W=20/30 分别为 `3.856 / 6.838 J/m`）。这远大于推导文档 §6 所报
`0.6434 J/m`（该值可由仅对下降支内部做凸包复现，未包含跨越死区到 `r=0` 的弦）。
这不是数值错误：VRS 死区使浅下降常斜率极贵，而混合“陡降 + 平飞”的凸包弦可显著降低能耗。
按定理 4/5（T-2），该能量值可由有限斜率切换的分段线性剖面实现。

### 1.3 净空剖面 `h(s)` 与避障提取

`ClearanceProfile` 用闭区间线性段 `(s0, s1, h0, h1)` 表示分段线性/分段常数净空下界：

- `h(s) = max{ 区间内线性插值 }`，未被任何段覆盖处为 0；区间端点闭合，
  在跳变点取相邻段较大值（与连续高度剖面的连续性和建筑窗口闭集语义一致）。
- `clearance_from_windows(L, [(s0,s1,H),...])`：分段常数闭窗口；
- `clearance_from_points(L, [(s,h),...])`：连续分段线性（首尾按最近值常数延拓）；
- `clearance_from_oracle(oracle, p1, p2)`：与 `TangentOracle3D.check_los_obstruction`
  完全一致的口径——对每栋建筑用 `safety_margin_2d` 膨胀 footprint，若水平线段与其相交，
  在交点窗口内要求高度 `≥ building.height + oracle.h_safe`（`_seg_poly_t_windows` 提取窗口），
  多栋建筑重叠窗口取最大值。端点所在建筑的窗口同样保留；若端点高度低于该阈值，
  由端点垂直机动处理（见 §1.4）。

### 1.4 凸障碍问题 LP

求解

```
min_z ∫_0^L ψ**(z'(s), W) ds
s.t. z(0)=z0, z(L)=z1, z(s) ≥ h(s)   （物理剖面，含端点垂直机动）
```

实现为在 s 网格上的线性规划（`scipy.optimize.linprog(method="highs")`）：

1. **s 网格**：包含 `h(s)` 的全部断点 `0=s_0<...<s_N=L`，并在每个断点区间内按
   目标 `L / n_segments` 均匀细分（`n_segments` 默认 200）；因此每个最短子区间上
   `h(s)` 为常数或线性，节点约束 `z_i ≥ h(s_i)` 等价于该区间上的连续约束。
2. **变量**：节点高度 `z_0..z_N` 与段比能 `t_0..t_{N-1}`；分段斜率
   `r_i = (z_{i+1}-z_i)/ds_i`。
3. **目标**：

   ```
   ∑_i ds_i t_i + β_up·(z_0 - z0) + β_dn·(z_N - z1)
   ```

   约束 `z_0 ≥ max(h(0), z0)`、`z_N ≥ max(h(L), z1)`、内部 `z_i ≥ h(s_i)`。
   即允许 `s=0` 处纯垂直爬升到水平起点高度、`s=L` 处纯垂直下降到最终高度，
   能量按最优纯垂直能距比 `β_up` / `β_dn` 计。限制起点只爬升、终点只下降
   不失一般性：净空只是下界（抬高水平剖面只会放宽约束），且水平段能耗只依赖斜率。
4. **斜率包络**：`R_MIN·ds_i ≤ z_{i+1}-z_i ≤ R_MAX·ds_i`。
5. **epigraph 支撑线约束**：对每段 `i`、每条仿射段 `j`：

   ```
   a_j·(z_{i+1}-z_i) + b_j·ds_i ≤ ds_i·t_i
   ```

   （稀疏 `coo_matrix` 构造，HiGHS 求解）。
6. **后验检查与结果**：由 LP 解重算斜率、`ψ**`、水平/垂直能量分量，检查斜率越界
   `≤1e-5`、净空裕度 `≥-1e-5`；LP 不可行抛 `HeightProfileInfeasibleError`（含 `L,z0,z1,max h`、
   斜率域与 HiGHS 状态信息），输入非法抛 `ValueError`。

**端点垂直机动的零长度与屋顶场景**：

- `h(0+) > z0`（例如起点在建筑 footprint 内、屋顶净空要求高于端点高度）时，
  `z_0 ≥ h(0+)`，垂直爬升能量 `β_up(z_0-z0)` 自动计入；
- `h(L-) > z1` 时，`z_N ≥ h(L-)`，末端垂直下降能量 `β_dn(z_N-z1)` 自动计入；
- `L=0` 时退化为纯垂直机动解析解；
- 返回的 `HeightProfile` 区分物理端点 `(0,z0)/(L,z1)` 与水平 AC 剖面 `z(s)`
  （`z[0]=z_start_horizontal ≥ z0`、`z[-1]=z_end_horizontal ≥ z1`）；
  `full_polyline()` 显式给出含端点垂直段的完整物理折线。

### 1.5 离散化误差与收敛控制

- **斜率层**：`n_slope_per_branch`、`adaptive_tol`、`lin_tol` 控制 `ψ**` 近似；
  当前设置下 `ψ**approx` 相对真 `ψ` 的最大高估约 `2.2e-4 J/m`（见 §1.2 表），
  即每 100 m 水平路径能量误差约 `≤0.022 J`，相对典型弧能量（10³–10⁵ J）可忽略。
  但这是**数值验证**（在 `1/4,1/2,3/4` 点检查）而非区间算术认证。
- **s 网格层**：由于最优值为分段线性凸问题，若 `h` 断点与线性凸包断点对齐，
  LP 能量对均匀细分基本不敏感。实测（L=200, z0=z1=10, W=25, 台阶 h=50 on [70,130]）：

  | `n_segments` | 能量 (J) |
  |---:|---:|
  | 25 | 10920.638054 |
  | 50 | 10920.638054 |
  | 100 | 10920.638054 |
  | 200 | 10920.638054 |
  | 400 | 10920.638054 |

  真实 60 节点弧 `9->52`（`n_segments=60/120/240/480`）能量均为 `14935.50804 J`。
  对含非断点切换的构造，误差随网格加密下降；可用 `auto_refine=True`（默认关闭）在
  `n_segments, 2n, 4n` 上比较相对变化，直到 `≤ refine_tol`（默认 `1e-5`）。
- **h(s) 输入**：显式 `ClearanceProfile` 的断点必被纳入网格，节点约束等价连续约束；
  若传 callable，则仅在网格节点采样并按分段线性处理，窄峰可能被漏采，建议优先用
  `ClearanceProfile` / 辅助构造函数。

---

## 2. 数值结果与比较

### 2.1 无遮挡 `h=0`：与 `physics.optimal_profile_energy` 对照

`W=25 N, L=100 m`（`z0=50`，能量仅依赖 `Δz=z1-z0`；`E_opt` 为
`optimal_profile_energy(L, up=max(Δz,0), dn=max(-Δz,0), W)`）：

| Δz (m) | `E_cont` (J) | `E_opt` (J) | 改进 |
|---:|---:|---:|---:|
| 0 | 2033.315 | 2033.315 | 0.00% |
| +5 | 2332.168 | 2423.731 | +3.78% |
| +10 | 2631.021 | 2814.148 | +6.51% |
| -5 | 2181.564 | 2348.225 | +7.10% |
| -10 | 2329.813 | 2663.136 | +12.52% |

- 水平飞行 `Δz=0` 与 `optimal_profile_energy` 在机器精度内一致；
- 其余情形 `E_cont ≤ E_opt`：连续高度解可利用凸化后的“平飞+最优斜率混合”、
  端点垂直机动（纯垂直能距比）以及 15 m/s 包络上界，优于现有三相/常斜率候选；
- 物理单调性测试通过：爬升侧随正 `Δz` 递增，下降侧随 `|Δz|` 递增；
  固定端点时随 `L` 增大而递增（`L=50,100,200,400`）。

### 2.2 简单分段净空（台阶 / 线性）

`L=200, z0=z1=10, W=25, h(s)=H on [70,130]`（overtop 候选用
`optimal_profile_energy(L, H-z0, H-z1, W, entry=0.35, exit=0.65)`）：

| H (m) | `E_cont` (J) | `E_overtop_cand` (J) | 改进 |
|---:|---:|---:|---:|
| 20 | 4960.834 | 5477.283 | +9.43% |
| 50 | 10920.638 | 13981.591 | +21.89% |
| 100 | 23314.275 | 26375.292 | +11.61% |

- 台阶解满足全部节点 `z_i ≥ h_i`、端点物理固定、斜率在 `[R_MIN,R_MAX]` 内；
- H=50/100 时最优解在 `s=0` 使用垂直爬升（因为最大爬升斜率 `tan25°` 在到达
  `s=70` 前无法单独达到 H），说明端点垂直机动对可行性和最优性都必要；
- 连续分段线性净空（tent，断点 `[0,60,100,140,200]`，峰值 30 m）测试同样满足
  所有断点处 `z(s) ≥ h(s)` 与端点约束；
- 端点高净空测试（`h=40 on [0,20]`, `h=35 on [180,200]`, `z0=10,z1=12`）验证
  `z_h(0)=40`、`z_h(L)=35`，端点垂直能量分别为 `β_up·30`、`β_dn·23`，
  物理折线从 `(0,10)` 垂直爬到 `(0,40)`、水平飞行、在 `L` 垂直下降到 `(L,12)`。

### 2.3 真实 60 节点算例抽样弧

数据：`data/instances/shenzhen_futian_60nodes.json`，固定载荷 `0.5 kg`
（`W = 20 + 0.5·9.81 = 24.905 N`），`use_optimal_speed=True` 口径下的
overtop/direct 候选为 `optimal_profile_energy`（blocked 时取 overtop 峰值/窗口，
unblocked 时取 direct）。所有抽样弧端点均满足 `h(0) ≤ z0, h(L) ≤ z1`
（`clearance_from_oracle` 检查），故无需端点垂直机动；`n_segments=120`。

| 弧 | 类型 | L (m) | h_max (m) | `E_cont` (J) | oracle 候选 (J) | 改进 | oracle 分支/UB (J)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50→51 | overtop | 804.9 | 105.0 | 26823.36 | 40962.92 | +34.52% | bypass / 30725.31 |
| 9→52 | overtop | 555.0 | 40.0 | 14935.51 | 18153.45 | +17.73% | overtop / 18153.45 |
| 35→12 | overtop | 605.2 | 45.0 | 13264.37 | 13573.39 | +2.28% | overtop / 13573.39 |
| 3→4 | overtop | 332.9 | 65.0 | 9687.81 | 10587.61 | +8.50% | overtop / 10587.61 |
| 2→48 | overtop | 320.9 | 105.0 | 23747.32 | 29876.34 | +20.51% | overtop / 29876.34 |
| 19→54 | overtop | 631.1 | 110.0 | 27977.55 | 36960.81 | +24.30% | overtop / 36960.81 |
| 11→43 | overtop | 546.9 | 29.0 | 11778.63 | 12572.76 | +6.32% | overtop / 12572.76 |
| 33→27 | overtop | 598.3 | 45.0 | 14723.36 | 17900.08 | +17.75% | bypass / 16074.33 |
| 43→54 | direct | 644.0 | 0.0 | 13038.84 | 13038.84 | +0.00% | direct / 13038.84 |
| 3→26 | direct | 405.9 | 19.0 | 8963.03 | 9190.25 | +2.47% | direct / 9190.25 |
| 56→51 | direct | 228.3 | 0.0 | 4622.16 | 4622.16 | +0.00% | direct / 4622.16 |
| 48→39 | direct | 169.1 | 0.0 | 5210.33 | 5251.11 | +0.78% | direct / 5251.11 |
| 39→48 | direct | 169.1 | 0.0 | 4307.47 | 4475.92 | +3.76% | direct / 4475.92 |
| 26→13 | direct | 231.8 | 19.0 | 4958.50 | 5256.30 | +5.67% | direct / 5256.30 |

\* 末列分支/UB 来自另行调用
`oracle.evaluate_3d_arc_branches(p1, p2, 0.5, use_optimal_speed=True)` 的记录；
测试本身为避免部分弧上 bypass 的全局可见图 A* 耗时（如 50→51 约 16 s），
主测试只计算并校验 overtop/direct 候选，未对每条弧调用 `evaluate_3d_arc_branches`。

汇总：

- **受阻/overtop 候选**（8 条）：平均改进 **+16.49%**，最小 **+2.28%**，最大 **+34.52%**；
  全部满足 `E_cont ≤ E_overtop_candidate`；
- **直飞/direct 候选**（6 条）：平均改进 **+2.11%**，最小 0.00%，最大 +5.67%；
  全部满足 `E_cont ≤ E_direct_candidate`；
- 在两条 oracle 选择 bypass 的受阻弧上（50→51、33→27），`E_cont` 仍低于
  oracle 的 `min(bypass, overtop)` UB（26823 < 30725；14723 < 16074）。
  注意这只是抽样观察，不构成对任意弧“直线连续高度 ≤ bypass”的普遍结论；
  另一水平路径类（绕行）的能量比较依赖具体地理与弧长。

---

## 3. 已知局限（诚实边界）

1. **水平路径类完备性未解决**：本原型只对给定水平路径 `γ`（直线或任意由 `L,h(s)`
   描述的水平路径）求最优高度剖面。它不能证明全局 3D 最优；推导 §9/T-1 的
   “候选路径枚举完备性”以及分层可见图方案不在本原型范围内。
   当前比较只针对同一水平直线路径上的 overtop/direct 候选；bypass 是不同水平路径，
   一般不可直接比较，但本原型的输出可作为分层可见图/路径生成中的弧能量评估器。
2. **端点垂直机动方向限制与内部垂直段**：LP 只允许 `s=0` 处纯垂直爬升（`z_h(0)≥z0`）
   和 `s=L` 处纯垂直下降（`z_h(L)≥z1`）。这在不设高度上限、仅下界净空的模型下
   对端点机动不失一般性，但**不允许内部 `s∈(0,L)` 的纯垂直段**（例如在障碍边界
   原地垂直起降越过建筑）。若允许内部垂直段，问题会退化为“平飞 + 垂直跳跃”的
   更简 LP（每米水平成本 ψ(0) 加垂直能距比），本原型未纳入。
3. **端点在建筑 footprint 内**：`clearance_from_oracle` 会给出端点净空阈值；
   若 `h(0+) > z0` 或 `h(L-) > z1`，求解器按纯垂直机动计价，不会产生非法数值剖面。
   但物理上，端点高度远低于屋顶净空（例如 60 节点实例中节点 24：
   `z=19 m` 但所在 footprint 净空阈值 `221 m`，差 202 m）时，垂直下降会穿过/贴近
   建筑体；这是现有净空语义（只看高度阈值、不检查垂直段与建筑体积相交）的建模
   约定。集成时建议对 `h(endpoint) > z_endpoint + tol` 的弧单独标记或拒绝。
4. **凸化剖面的物理可实现性**：LP 在 `ψ**` 的定义域 `conv(R)=[-tan20°,tan25°]`
   上求解，返回的 `z(s)` 斜率可能落在 VRS 死区或 `ψ**` 弦上（例如浅爬升平均斜率
   在 `(0,1/30)`）。这是定理 4 松弛解；按定理 5/T-2，可在每个混合段用凸包边
   两端斜率 `{r1,r2}` 以“先陡后缓”顺序替换，保持端点高度、净空与能量不变。
   `realize_height_profile` 现已自动生成该物理可实现的两斜率剖面（端点垂直机动 +
   每段先大斜率后小斜率），并在输出前逐点校验 `z(s) >= h(s)` 与斜率域。
5. **`ψ**` 数值近似的非认证性**：自适应采样与凸链简化是数值构造，`slope_validation_gap`
   与 `lin_tol` 给出约 `2e-4 J/m` 的最大高估量级，但并非区间算术/解析认证；
   与 `physics.py` 中 20 面认证包络不同，不能作为严格 LB 证书直接用于认证链，
   仅用于原型评估与算法比较。
6. **几何净空的简化**：`h(s)` 以 `safety_margin_2d` 膨胀 footprint 的二维交窗口
   与 `height+h_safe` 阈值给出，复刻 `check_los_obstruction` 的语义；未处理
   skybridge/建筑 z_min 分层空腔、三维侧面距离随高度变化等更细几何（`_clean_buildings`
   将 skybridge 并作普通建筑高度处理）。
7. **性能与缓存**：`PsiEnvelope` 仅按 `W` 缓存；每个新 `W` 需构建约 0.5 s，
   LP 每条弧（`n_lines≈199`, `n_segments=120`）约 0.15–0.3 s（HiGHS，Python 环境）。
   实际集成若载荷连续变化，应按载荷网格预计算 `PsiEnvelope` 或按 Gram 批量缓存；
   `_ENVELOPE_CACHE` 目前无上限，长期多 W 运行需自行清理。
8. **认证域**：模块只校验 `W>0` 有限；`physics.py` 的 BEMT 认证域为 `W∈[20,30] N`，
   超出该域的调用未做物理认证拦截（与 `optimal_profile_energy` 行为一致）。

---

## 4. 可集成 API

```python
from aero_gcs import height_profile as HP
from aero_gcs import physics as M

# 1) 构造净空剖面
prof = HP.clearance_from_oracle(oracle, p1, p2)      # 从 TangentOracle3D 提取
prof = HP.clearance_from_windows(L, [(s0, s1, H), ...])
prof = HP.clearance_from_points(L, [(s, h), ...])

# 2) 求连续高度最优剖面与能量
res = HP.continuous_height_energy(
    L, z0, z1, prof, W,
    n_segments=200,
    envelope=None,             # 可选：复用 get_psi_envelope(W)
    auto_refine=False,         # True 时自动 n,2n,4n 收敛比较
    refine_tol=1e-5,
)
E = res.energy                 # 也可 E, res = continuous_height_energy(...)
res.z, res.s, res.slopes       # 水平 grid、最优高度、分段斜率
res.full_polyline()            # 含端点垂直段的完整物理折线 [(s,z),...]
res.energy_breakdown()         # total / horizontal / vertical_start / vertical_end
res.min_clearance_margin()
res.is_feasible()

# 3) 底层部件
psi_val = HP.psi(r, W)
env = HP.get_psi_envelope(W)
psi_conv = env.psi_star(r)
HP.psi_star(r, W)
beta_up, beta_dn, vz_up, vz_dn = HP.vertical_energy_rates(W)
```

公开符号（`__all__`）：`TAN_CLIMB, TAN_DESC, R_MIN, R_MAX, R_DEAD,
HeightProfileInfeasibleError, ClearanceProfile, clearance_from_windows,
clearance_from_points, clearance_from_oracle, feasible_vh_interval, psi,
PsiEnvelope, get_psi_envelope, psi_star, vertical_energy_rates, HeightProfile,
continuous_height_energy`。

`HeightProfile` 关键字段：`L, z0, z1, W, energy, energy_horizontal,
energy_vertical_start, energy_vertical_end, s, z, h, slopes, ds,
psi_star_slopes, clearance_profile, psi_envelope, beta_up, beta_dn,
n_segments, lp_status, metadata`；元数据含 `lp_objective_energy`、
`lp_slope_violation`、`lp_clearance_margin`、`n_lines`、`n_segments_actual`、
（启用时）`converged/refine_relative_change` 等。

---

## 5. 测试结果

运行：

```bash
cd E:/project_2_uav_continuous_height
python tests/test_height_profile.py
```

结果：**7/7 通过**（约 10 s，含 2 个 W 的凸包构建与 14 条真实弧 LP）。
覆盖：
- `ψ` 死区/端点/速度包络、纯垂直能距比、`ψ**` 凸性与近似精度；
- 无遮挡与 `optimal_profile_energy` 对照（水平一致、其余更低、容差内）；
- 爬升/下降/路径长度单调性；
- 台阶/分段线性净空、端点高净空垂直机动、零长度路径与输入校验；
- 真实 60 节点 14 条抽样弧：全部满足 `E_cont ≤ overtop/direct 候选`，
  记录改进百分比（受阻平均 +16.49%，直飞平均 +2.11%）。
