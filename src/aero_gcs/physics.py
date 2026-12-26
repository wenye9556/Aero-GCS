"""
physics.py: Aero-GCS 物理动力学连续方程、外向舍入区间有理包络与 3D 几何预言机

本模块实现:
1. Gong et al. (IEEE TAES 2023) / Zeng et al. (IEEE TWC 2019) 动量叶素三维非凸功率闭式评估
   (标准名 compute_bemt_power, 别名 evaluate_gong_power)
2. 严格对齐权威认证的 20 个仿射支撑平面 (CERTIFIED_20_PLANES, IEEE 754 向下舍入锁定,
   任何浮点截距不得改动 —— TIGHTNESS-2 公理)
3. 严格基于 IEEE 754 负无穷舍入 (Downward Rounding) 的单例悬停切片下界
4. TangentOracle3D: 三维避障双分支切线预言机 (LOS / Bypass / Overtop, R5 红线:
   LB 只用水平欧氏距离 + 20 平面; 绕行/翻越几何仅进 UB)
5. B 样条光滑器与 BEMT 数值闭环积分器 (BSplineIntegrator3D, 仅 UB/仿真)
6. 势能守恒爬升下界 (compute_potential_lower_bound)

认证物理紧集: W ∈ [20,30] N, v_h ∈ [0,15] m/s, v_z ∈ [-3,-0.5] ∪ {0} ∪ [0.5,6] m/s。
"""

import math
import os
import heapq
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree
from .constants import (AERO_PARAMS, AERO_GROUND_TRUTH, ENV_CONSTANTS, SPEED_LIMITS,
                  H_SAFE_CLEARANCE, SAFETY_MARGIN_2D, MAX_CLIMB_ANGLE_DEG, MAX_DESC_ANGLE_DEG)

# ==============================================================================
# 1. 严格向下舍入浮点辅助函数 (IEEE 754 Round Down)
# ==============================================================================
def round_down_float(val: float, precision: float = 0.0) -> float:
    """IEEE-754 向下舍入（朝 -∞ 连续 nextafter 若干 ulp）。

    不再用 floor((x-1e-7)*1e7)/1e7：那会引入 1e-7 量级的系统偏置，
    且在 |x| 较大时改变有效数字。这里用 2 ulp 外向，与权威区间契约一致。
    """
    x = float(val)
    for _ in range(2):
        x = math.nextafter(x, -math.inf)
    return x

# ==============================================================================
# 2. Gong 2023 / Zeng 2019 三维瞬时电功率闭式模型 (BEMT)
# ==============================================================================
def evaluate_gong_power(vh: float, vz: float, W: float) -> float:
    """
    计算 Gong / Zeng 瞬时功率 P_ref(vh, vz, W)
    输入:
      vh: 水平空速 (m/s) >= 0
      vz: 垂直速度 (m/s)
      W: 实时全机重力 (N)
    """
    k_bl = AERO_GROUND_TRUTH["k_bl"]
    k_in = AERO_GROUND_TRUTH["k_in"]
    v0 = AERO_PARAMS["v0"]
    sfp_par = AERO_PARAMS["sfp_par"]
    sfp_perp = AERO_PARAMS["sfp_perp"]
    rho = ENV_CONSTANTS["rho"]
    n = AERO_PARAMS["N"]
    area = AERO_PARAMS["area"]

    # 1. 悬停基准项 P_mh(W) = (k_bl + k_in) * W^(3/2)
    W32 = W * math.sqrt(W)
    P_mh = (k_bl + k_in) * W32

    # 2. 水平平动阻力项 dP_par(vh, W)
    two_v0_sq = 2.0 * (v0 ** 2)
    x = (vh ** 2) / two_v0_sq
    rad = math.sqrt(1.0 + x * x)
    t2 = 1.0 / math.sqrt(rad + x) - 1.0

    k_par = (3.0 / 8.0) * math.sqrt(n) * AERO_PARAMS["delta"] * AERO_PARAMS["s"] * math.sqrt((rho * area) / AERO_PARAMS["c_t"])
    k_par3 = 0.5 * n * sfp_par * rho

    dp_par = k_par * math.sqrt(W) * (vh ** 2) + k_in * W32 * t2 + k_par3 * (vh ** 3)

    # 3. 垂直升降分部项 dP_perp(vz, W)
    # 【理论披露与连续性说明】(已裁定, 与正文 Eq.(6) 后的说明一致):
    # 动量闭式中 coef * sqrt(inner) 在 vz -> 0+ 处的极限值为 0.5 * W * sqrt(k_w2 * W) = 0.5 * W * v_0 (在 W=20N 时约为 63.25 W)。
    # 本实现取 ΔP⊥(0, W) := 0: 该 ½·W·v₀ 项是静推力诱导功率, 已由
    # (Φ_bl + Φ_in)·W^{3/2} 基线承载 (W=20 N 时约 70.21 W), 再叠加即重复计入
    # 动量-推力诱导通道; 0<|vz|<v_trans 时整个 ΔP⊥ 乘 α(ξ)=3ξ²−2ξ³ 平滑归零。
    # 实际四旋翼飞行中，垂直机动速度严格规避涡环状态 (VRS) 禁区 (-0.5, 0.5) m/s。
    if abs(vz) < 1e-6:
        return float(P_mh + dp_par)

    V = abs(vz)
    s = 1.0 if vz > 0 else -1.0
    k_s3 = 0.25 * n * sfp_perp * rho
    k_w2 = 2.0 / (n * rho * area)
    up_in = 1.0 + sfp_perp / (n * area)
    dn_in = 1.0 - sfp_perp / (n * area)

    t1 = 0.5 * W * V
    t2p = s * k_s3 * (V ** 3)
    inner = (up_in if s > 0 else dn_in) * (V ** 2) + k_w2 * W
    coef = 0.5 * W + s * k_s3 * (V ** 2)

    dp_perp_raw = t1 + t2p + coef * math.sqrt(max(0.0, inner))
    
    # [P1-1 C1 continuous transition near vz=0 to eliminate step discontinuity]
    v_trans = 0.5
    if V < v_trans:
        u = V / v_trans
        alpha = 3.0 * (u ** 2) - 2.0 * (u ** 3)
        dp_perp = alpha * dp_perp_raw
    else:
        dp_perp = dp_perp_raw
        
    return float(P_mh + dp_par + dp_perp)


def compute_bemt_power(vh: float, vz: float, W: float) -> float:
    """BEMT 闭式功率的标准名 (与 evaluate_gong_power 同一实现)。
    样条积分器与 3D 预言机统一通过本名调用。"""
    return evaluate_gong_power(vh, vz, W)

# ==============================================================================
# 3. 单例悬停切片下界 (Singleton Hover Slice)
# ==============================================================================
def hover_slice_lower_bound(W: float) -> float:
    """
    基于定理 2：纯悬停工况 (vh=0, vz=0) 下的紧致闭式下界
    P_hover_slice(W) = dn( (k_bl + k_in) * W^(1.5) )
    (vh=vz=0 处 dp_par=dp_perp=0 精确成立, 故该闭式为精确值向下舍入)
    带严格认证域守卫 (W ∈ [W_min, W_max] = [20, 30] N), 拒绝静默签发域外下界。
    """
    w_val = float(W)
    if not (ENV_CONSTANTS["W_min"] - 1e-6 <= w_val <= ENV_CONSTANTS["W_max"] + 1e-6):
        raise ValueError(
            f"hover_slice_lower_bound 超出认证域 [{ENV_CONSTANTS['W_min']}, {ENV_CONSTANTS['W_max']}] N: W={w_val} N!"
        )
    k_sum = AERO_GROUND_TRUTH["k_sum"]
    nominal = k_sum * (w_val ** 1.5)
    return round_down_float(nominal)

# ==============================================================================
# 4. 20 面仿射支撑平面 (a, c, beta_hat)
# 形式: P_ref(vh, vz, W) >= a*vh + c*vz + beta_hat  在声明物理域上点点成立
#
# 来源说明 (R5-F2):
#   - 斜率目录与权威冻结目录一致: a ∈ {0,4,8,12}, c ∈ {-60,-30,0,30,50}
#   - beta_hat 在 W∈[20,30] 上由支撑超平面截距下界给出。
#     本表数值经 verify_model_enclosure_rigor 网格 + 10 万点随机抽检
#     与独立细粒度下确界复核 (最小裕度 +0.0167 W @ (a,c)=(0,-60)) 确认无击穿。
#   - c>0 且 beta 与 c=0 行相同，表示「爬升超额 ≥ c·v_z」类平面
#     （截距可取平飞零平面同一值，因 P_climb - P_level ≥ 0 且
#      额外项随 vz 增长；若抽检发现击穿必须下调 beta）。
# ==============================================================================
CERTIFIED_20_PLANES: List[Tuple[float, float, float]] = [
    (0.0, -60.0, 67.65488272001988),
    (0.0, -30.0, 157.6548827200199),
    (0.0, 0.0, 194.77939390391913),
    (0.0, 30.0, 194.77939390391913),
    (0.0, 50.0, 188.3000),
    (4.0, -60.0, 31.779869164168204),
    (4.0, -30.0, 121.7798229325077),
    (4.0, 0.0, 158.8955561058353),
    (4.0, 30.0, 158.8955561058353),
    (4.0, 50.0, 152.4300),
    (8.0, -60.0, -13.874459761070064),
    (8.0, -30.0, 76.1223100464577),
    (8.0, 0.0, 113.2407287020563),
    (8.0, 30.0, 113.2407287020563),
    (8.0, 50.0, 106.7700),
    (12.0, -60.0, -67.91990589634662),
    (12.0, -30.0, 22.073566645732328),
    (12.0, 0.0, 59.1950453508114),
    (12.0, 30.0, 59.1950453508114),
    (12.0, 50.0, 52.7300),
]

# ==============================================================================
# 5. 全局包络逐点下界性验证断言 (Unit Self-Test)
# ==============================================================================
def verify_model_enclosure_rigor() -> None:
    """验证 20 面体仿射包络与单例悬停在全物理域网格上的 100% 下界性 (显式运行时抛错, 防 -O 剥离)"""
    # 1. 悬停切片自检
    hover_20 = hover_slice_lower_bound(20.0)
    actual_hover_20 = evaluate_gong_power(0.0, 0.0, 20.0)
    if hover_20 > actual_hover_20:
        raise RuntimeError(f"Hover slice violation: {hover_20} > {actual_hover_20}")
    if abs(hover_20 - AERO_GROUND_TRUTH["hover_slice_bound"]) >= 1e-3:
        raise RuntimeError(f"Hover slice baseline mismatch: {hover_20} != {AERO_GROUND_TRUTH['hover_slice_bound']}")

    # 2. 仿射面在全物理域网格上的点点硬保证
    test_vhs = np.linspace(SPEED_LIMITS["vh_min"], SPEED_LIMITS["vh_max"], 8)
    test_vzs = [-3.0, -1.5, -0.5, 0.0, 0.5, 2.0, 4.0, 6.0]
    test_ws = np.linspace(ENV_CONSTANTS["W_min"], ENV_CONSTANTS["W_max"], 5)

    for vh in test_vhs:
        for vz in test_vzs:
            for w in test_ws:
                p_true = evaluate_gong_power(vh, vz, w)
                for (a, c, beta_hat) in CERTIFIED_20_PLANES:
                    p_aff = a * vh + c * vz + beta_hat
                    margin = p_true - p_aff
                    # 容忍 1e-6 浮点误差，绝对不可击穿
                    if margin < -1e-6:
                        raise RuntimeError(f"Certified plane breached! P_true={p_true}, P_aff={p_aff}, margin={margin}")

    # 3. 最紧支撑点靶向安全校验 (vh=10.277955, vz=3.030135, W=20.0;
    #    离线区间分支定界认证最小裕度 >= 4.09e-3 W, 见补充材料定理 S1)
    p_razor_true = evaluate_gong_power(10.277955, 3.030135, 20.0)
    for (a, c, beta_hat) in CERTIFIED_20_PLANES:
        p_razor_aff = a * 10.277955 + c * 3.030135 + beta_hat
        if p_razor_true - p_razor_aff < 0.0035:
            raise RuntimeError(f"Tight-support margin dropped below +0.0035 W: true={p_razor_true}, aff={p_razor_aff}")

verify_model_enclosure_rigor()

# ==============================================================================
# 5.5 向量化 BEMT 闭式功率与分支自适应割平面认证器 (BranchCutCertifier)
# 形式: P_ref(vh, vz, W) >= a*vh + c*vz + beta_hat  在三分支定义域上点点成立
# ==============================================================================
BRANCH_MINUS = 0  # vz in [-3.0, -0.5]
BRANCH_ZERO = 1   # vz == 0.0
BRANCH_PLUS = 2   # vz in [0.5, 6.0]

def gong_power_vec(vh, vz, W):
    """向量化 Gong 2023 / Zeng 2019 BEMT 瞬时功率闭式计算。输入可为标量或同形状 numpy 数组。"""
    k_bl = AERO_GROUND_TRUTH["k_bl"]
    k_in = AERO_GROUND_TRUTH["k_in"]
    v0 = AERO_PARAMS["v0"]
    sfp_par = AERO_PARAMS["sfp_par"]
    sfp_perp = AERO_PARAMS["sfp_perp"]
    rho = ENV_CONSTANTS["rho"]
    n = AERO_PARAMS["N"]
    area = AERO_PARAMS["area"]

    vh = np.asarray(vh, dtype=float)
    vz = np.asarray(vz, dtype=float)
    W = np.asarray(W, dtype=float)

    W32 = W * np.sqrt(W)
    P_mh = (k_bl + k_in) * W32

    two_v0_sq = 2.0 * (v0 ** 2)
    x = (vh ** 2) / two_v0_sq
    rad = np.sqrt(1.0 + x * x)
    t2 = 1.0 / np.sqrt(rad + x) - 1.0
    k_par = (3.0 / 8.0) * np.sqrt(n) * AERO_PARAMS["delta"] * AERO_PARAMS["s"] * np.sqrt((rho * area) / AERO_PARAMS["c_t"])
    k_par3 = 0.5 * n * sfp_par * rho
    dp_par = k_par * np.sqrt(W) * (vh ** 2) + k_in * W32 * t2 + k_par3 * (vh ** 3)

    V = np.abs(vz)
    s = np.where(vz > 0, 1.0, -1.0)
    k_s3 = 0.25 * n * sfp_perp * rho
    k_w2 = 2.0 / (n * rho * area)
    up_in = 1.0 + sfp_perp / (n * area)
    dn_in = 1.0 - sfp_perp / (n * area)
    inner_coef = np.where(s > 0, up_in, dn_in)
    inner = inner_coef * (V ** 2) + k_w2 * W
    coef = 0.5 * W + s * k_s3 * (V ** 2)
    t1 = 0.5 * W * V
    t2p = s * k_s3 * (V ** 3)
    dp_perp = np.where(np.abs(vz) < 1e-6, 0.0, t1 + t2p + coef * np.sqrt(np.maximum(0.0, inner)))
    return P_mh + dp_par + dp_perp

# P(vh, vz, W) is separable: P_mh(W) + dP_par(vh, W) + dP_perp(vz, W).
# Each affine lower plane is certified by 1-D interval branch-and-bound per branch.
_K_BL = AERO_GROUND_TRUTH["k_bl"]
_K_IN = AERO_GROUND_TRUTH["k_in"]
_V0 = AERO_PARAMS["v0"]
_SFP_PAR = AERO_PARAMS["sfp_par"]
_SFP_PERP = AERO_PARAMS["sfp_perp"]
_RHO = ENV_CONSTANTS["rho"]
_NROT = AERO_PARAMS["N"]
_AREA = AERO_PARAMS["area"]
_K_PAR = ((3.0 / 8.0) * math.sqrt(_NROT) * AERO_PARAMS["delta"]
          * AERO_PARAMS["s"] * math.sqrt((_RHO * _AREA) / AERO_PARAMS["c_t"]))
_K_PAR3 = 0.5 * _NROT * _SFP_PAR * _RHO
_K_S3 = 0.25 * _NROT * _SFP_PERP * _RHO
_K_W2 = 2.0 / (_NROT * _RHO * _AREA)
_UP_IN = 1.0 + _SFP_PERP / (_NROT * _AREA)
_DN_IN = 1.0 - _SFP_PERP / (_NROT * _AREA)
_TWO_V0_SQ = 2.0 * (_V0 ** 2)

def _p_mh(W: float) -> float:
    return (_K_BL + _K_IN) * float(W) * math.sqrt(float(W))

def _dpar_scalar(vh: float, W: float) -> float:
    vh2 = vh * vh
    x = vh2 / _TWO_V0_SQ
    rad = math.sqrt(1.0 + x * x)
    t2 = 1.0 / math.sqrt(rad + x) - 1.0
    return (_K_PAR * math.sqrt(W) * vh2
            + _K_IN * W * math.sqrt(W) * t2 + _K_PAR3 * vh2 * vh)

def _dperp_scalar(vz: float, W: float) -> float:
    if abs(vz) < 1e-12:
        return 0.0
    V = abs(vz)
    sgn = 1.0 if vz > 0 else -1.0
    inner = (_UP_IN if sgn > 0 else _DN_IN) * V * V + _K_W2 * W
    coef = 0.5 * W + sgn * _K_S3 * V * V
    return 0.5 * W * V + sgn * _K_S3 * V * V * V + coef * math.sqrt(max(0.0, inner))

class _IV:
    __slots__ = ("lo", "hi")
    def __init__(self, lo: float, hi: Optional[float] = None):
        self.lo = float(lo); self.hi = float(lo if hi is None else hi)
    def __add__(self, o):
        return _IV(math.nextafter(self.lo + o.lo, -math.inf),
                   math.nextafter(self.hi + o.hi, math.inf))
    def __sub__(self, o):
        return _IV(math.nextafter(self.lo - o.hi, -math.inf),
                   math.nextafter(self.hi - o.lo, math.inf))
    def __mul__(self, o):
        vals = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return _IV(math.nextafter(min(vals), -math.inf),
                   math.nextafter(max(vals), math.inf))
    def __truediv__(self, o):
        vals = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        return _IV(math.nextafter(min(vals), -math.inf),
                   math.nextafter(max(vals), math.inf))
    def sqrt(self):
        return _IV(math.nextafter(math.sqrt(max(0.0, self.lo)), -math.inf),
                   math.nextafter(math.sqrt(max(0.0, self.hi)), math.inf))
    def sq(self):
        return self * self

def _dpar_iv(vh: _IV, W: float) -> _IV:
    W_iv = _IV(W)
    sqrtW = W_iv.sqrt()
    W32 = W_iv * sqrtW
    x = vh.sq() / _IV(_TWO_V0_SQ)
    rad = (_IV(1.0) + x.sq()).sqrt()
    t2 = (_IV(1.0) / (rad + x).sqrt()) - _IV(1.0)
    vh2 = vh.sq()
    return (_IV(_K_PAR) * sqrtW * vh2 + W32 * t2 * _IV(_K_IN)
            + _IV(_K_PAR3) * (vh2 * vh))

def _dperp_iv(V: _IV, sign: int, W: float) -> _IV:
    W_iv = _IV(W)
    inner = _IV(_UP_IN if sign > 0 else _DN_IN) * V.sq() + _IV(_K_W2) * W_iv
    coef = _IV(0.5) * W_iv + _IV(sign * _K_S3) * V.sq()
    return (_IV(0.5) * W_iv * V + _IV(sign * _K_S3) * (V.sq() * V)
            + coef * inner.sqrt())

def _min1d_interval(lo: float, hi: float, f_scalar, f_interval,
                    tol: float = 0.01, max_boxes: int = 200000) -> float:
    """Rigorous lower bound on min_{x in [lo,hi]} f(x) using interval B&B."""
    ub = min(f_scalar(lo + (hi - lo) * k / 200.0) for k in range(201))
    heap = [(f_interval(_IV(lo, hi)).lo, lo, hi)]
    boxes = 0
    while heap and boxes < max_boxes:
        lb, x0, x1 = heapq.heappop(heap)
        if lb >= ub - tol:
            return float(lb)
        xm = 0.5 * (x0 + x1)
        ub = min(ub, f_scalar(xm))
        boxes += 1
        if x1 - x0 < 1e-10:
            return float(lb)
        heapq.heappush(heap, (f_interval(_IV(x0, xm)).lo, x0, xm))
        heapq.heappush(heap, (f_interval(_IV(xm, x1)).lo, xm, x1))
    return float(heap[0][0] if heap else ub)

def _certified_beta(W: float, a: float, c: float, branch: int,
                    tol: float = 0.01) -> float:
    """Certified beta <= inf_{branch domain} [P(vh,vz,W) - a*vh - c*vz]."""
    bp = _min1d_interval(
        0.0, 15.0,
        lambda x: _dpar_scalar(x, W) - a * x,
        lambda iv: _dpar_iv(iv, W) - _IV(a) * iv, tol=tol)
    if branch == BRANCH_ZERO:
        return round_down_float(_p_mh(W) + bp)
    if branch == BRANCH_PLUS:
        zlo, zhi, sign = 0.5, 6.0, 1
    else:
        zlo, zhi, sign = 0.5, 3.0, -1
    cc = sign * c
    bz = _min1d_interval(
        zlo, zhi,
        lambda x: _dperp_scalar(sign * x, W) - cc * x,
        lambda iv: _dperp_iv(iv, sign, W) - _IV(cc) * iv, tol=tol)
    return round_down_float(_p_mh(W) + bp + bz)

_COMPACT_TAN_PTS = {
    BRANCH_ZERO: [(float(h), 0.0) for h in (0, 2, 4, 6, 8, 10, 12, 14, 15)],
    BRANCH_PLUS: ([(0.0, float(z)) for z in (0.5, 1, 2, 3, 4, 5, 6)]
                  + [(float(h), float(z)) for z in (0.5, 1.5, 3, 6)
                     for h in (2, 6, 10, 13, 15)]),
    BRANCH_MINUS: ([(0.0, float(z)) for z in (-3, -2, -1, -0.5)]
                   + [(float(h), float(z)) for z in (-3, -2, -1, -0.5)
                      for h in (2, 6, 10, 13, 15)]),
}

def _tangent_slope(W: float, vh0: float, vz0: float) -> Tuple[float, float]:
    h = 1e-4
    vhi, vlo = min(15.0, vh0 + h), max(0.0, vh0 - h)
    da = (evaluate_gong_power(vhi, vz0, W) - evaluate_gong_power(vlo, vz0, W)) / (vhi - vlo)
    zhi, zlo = vz0 + h, vz0 - h
    if vz0 <= -3.0 + h:
        zhi, zlo = vz0 + h, vz0
    elif vz0 >= 6.0 - h:
        zhi, zlo = vz0, vz0 - h
    elif vz0 <= -0.5 + h or (0.5 - h <= vz0 <= 0.5 + h):
        zhi, zlo = vz0 + h, vz0
    dc = (evaluate_gong_power(vh0, zhi, W) - evaluate_gong_power(vh0, zlo, W)) / (zhi - zlo)
    return da, dc

class CertifiedBranchEnvelope:
    """W-adaptive branch affine envelope with interval-certified intercepts.

    For W in cell [wq, wq+0.5], planes are certified at wq; since
    dP/dW > 0 on the whole domain (Lemma in the Supplementary Material),
    the same planes remain valid at every W >= wq in the cell.  Every beta
    is a rigorous downward-rounded lower bound computed by 1-D interval
    branch-and-bound on the separable power components.
    """
    W_QUANT = 0.5
    _GLOBAL_CACHE: Dict[float, Dict[int, List[Tuple[float, float, float]]]] = {}

    def quantize_down(self, W: float) -> float:
        w = float(W)
        if 20.0 - 1e-6 <= w < 20.0:
            w = 20.0
        if not (20.0 - 1e-9 <= w <= 30.0 + 1e-9):
            raise RuntimeError(f"W 量化越界: W={W}")
        wq = math.floor((w - 20.0) / self.W_QUANT + 1e-9) * self.W_QUANT + 20.0
        return round(wq, 6)

    def get_branch_planes(self, W: float) -> Dict[int, List[Tuple[float, float, float]]]:
        w_true = float(W)
        if not (20.0 - 1e-6 <= w_true <= 30.0 + 1e-6):
            raise RuntimeError(f"CertifiedBranchEnvelope: W={w_true} 超出认证域 [20,30] N")
        wq = self.quantize_down(w_true)
        if wq in self._GLOBAL_CACHE:
            return self._GLOBAL_CACHE[wq]
        out: Dict[int, List[Tuple[float, float, float]]] = {}
        for branch in (BRANCH_MINUS, BRANCH_ZERO, BRANCH_PLUS):
            planes = []
            for (vh0, vz0) in _COMPACT_TAN_PTS[branch]:
                a, c = _tangent_slope(wq, vh0, vz0)
                planes.append((a, c, _certified_beta(wq, a, c, branch)))
            planes.append((0.0, 0.0, _certified_beta(wq, 0.0, 0.0, branch)))
            out[branch] = planes
        self._GLOBAL_CACHE[wq] = out
        return out

_BRANCH_ENVELOPE = CertifiedBranchEnvelope()
_LP_CACHE: Dict[Tuple[float, float, float, float, float], float] = {}

def _branch_lp_certified(d_min: float, dz: float, W: float,
                         climb_req: float = 0.0, descent_req: float = 0.0,
                         branch_planes: Optional[Dict[int, List[Tuple[float, float, float]]]] = None
                         ) -> float:
    """Time-allocation LP lower bound over the three vertical-speed branches.

    ``d_min`` is a *lower bound* on the horizontal path length, so the LP uses
    the inequality sum_r L_r >= d_min (never an equality).  The power rows come
    from the W-adaptive interval-certified branch envelope.  Optional
    ``climb_req`` / ``descent_req`` impose mandatory total ascent/descent.
    """
    from scipy.optimize import linprog
    if not (20.0 - 1e-6 <= float(W) <= 30.0 + 1e-6):
        raise RuntimeError(f"_branch_lp_certified: W={W} out of domain")
    if not (math.isfinite(d_min) and math.isfinite(dz)) or d_min < -1e-9:
        raise ValueError(f"_branch_lp_certified: invalid d_min={d_min}, dz={dz}")
    d_min = max(0.0, float(d_min)); dz = float(dz)
    cr = max(0.0, float(climb_req)); dr = max(0.0, float(descent_req))
    key = (d_min, dz, cr, dr, float(W))
    if key in _LP_CACHE:
        return _LP_CACHE[key]
    if d_min < 1e-12 and abs(dz) < 1e-12 and cr < 1e-12 and dr < 1e-12:
        _LP_CACHE[key] = 0.0
        return 0.0
    if branch_planes is None:
        branch_planes = _BRANCH_ENVELOPE.get_branch_planes(float(W))
    nv = 11
    obj = np.zeros(nv)
    obj[8] = obj[9] = obj[10] = 1.0
    A_ub: List[np.ndarray] = []
    b_ub: List[float] = []
    def add_row(entries, rhs):
        r = np.zeros(nv)
        for idx, val in entries:
            r[idx] += val
        A_ub.append(r); b_ub.append(float(rhs))
    for ts, ls in ((0, 3), (1, 4), (2, 5)):
        add_row([(ls, 1.0), (ts, -15.0)], 0.0)
    add_row([(7, 1.0), (2, -6.0)], 0.0)
    add_row([(7, -1.0), (2, 0.5)], 0.0)
    add_row([(6, 1.0), (0, 0.5)], 0.0)
    add_row([(6, -1.0), (0, -3.0)], 0.0)
    add_row([(3, -1.0), (4, -1.0), (5, -1.0)], -d_min)
    if cr > 0.0:
        add_row([(7, -1.0)], -cr)
    if dr > 0.0:
        add_row([(6, 1.0)], -dr)
    for br in (BRANCH_MINUS, BRANCH_ZERO, BRANCH_PLUS):
        for (a, c, b) in branch_planes[br]:
            if br == BRANCH_MINUS:
                add_row([(3, a), (6, c), (0, b), (8, -1.0)], 0.0)
            elif br == BRANCH_ZERO:
                add_row([(4, a), (1, b), (9, -1.0)], 0.0)
            else:
                add_row([(5, a), (7, c), (2, b), (10, -1.0)], 0.0)
    A_eq = np.zeros((1, nv))
    A_eq[0, 7] = A_eq[0, 6] = 1.0
    b_eq = np.asarray([dz], dtype=float)
    bounds = [(0, None), (0, None), (0, None),
              (0, None), (0, None), (0, None),
              (None, 0.0), (0.0, None),
              (0.0, None), (0.0, None), (0.0, None)]
    res = linprog(obj, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                  A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        # Admissible fallback: the 20-plane path-independent envelope.
        val = float(_planes_arc_lb(d_min, dz, W))
    else:
        fun = float(res.fun)
        guard = 1e-7 * max(1.0, abs(fun)) + 1e-4
        val = max(0.0, fun - guard) if fun > guard else 0.0
    _LP_CACHE[key] = val
    return val

def arc_lb_branch_lp(d: float, dz: float, W: float,
                     branch_planes: Optional[Dict[int, List[Tuple[float, float, float]]]] = None) -> float:
    """Path-independent W-adaptive branch LP lower bound (d = horizontal lower bound)."""
    return _branch_lp_certified(d, dz, W, 0.0, 0.0, branch_planes)

def arc_lb_branch_cut(d_min: float, dz: float, W: float,
                      climb_req: float = 0.0, descent_req: float = 0.0) -> float:
    """Obstacle-aware branch LP lower bound with mandatory peak climb/descent."""
    return _branch_lp_certified(d_min, dz, W, climb_req, descent_req)

def universal_arc_lb_base(d_xy: float, dz: float, W: float) -> float:
    """Obstacle-blind W-adaptive certified affine lower bound for universal paths."""
    return _branch_lp_certified(max(0.0, float(d_xy)), float(dz), W, 0.0, 0.0)


def _best_vertical_speed(W: float, sign: int) -> float:
    zs = np.arange(0.5, 6.0 + 1e-9, 0.05) if sign > 0 else np.arange(-3.0, -0.499, 0.05)
    P = gong_power_vec(np.zeros_like(zs), zs, W)
    return float(zs[int(np.argmin(P / np.abs(zs)))])

def optimal_profile_energy(L: float, up: float, dn: float, W: float,
                           entry: float = 1.0, exit: float = 0.0) -> float:
    """能量最优常速剖面 UB: 基于极小值原理与最优能距比速度剖面求解可行真实物理上界。"""
    tan_c = math.tan(math.radians(25.0))
    tan_d = math.tan(math.radians(20.0))
    net = up - dn
    best = math.inf

    # 空间阻挡窗口感知: 若 entry < 1.0 或 exit > 0.0, 说明中间存在建筑物阻挡, 严禁采用未经净空检验的直飞斜线!
    has_blocking_window = (entry < 1.0 - 1e-6) or (exit > 1e-6)

    if L > 1e-9 and (up < 1e-12 or dn < 1e-12) and not has_blocking_window:
        for vh in np.arange(4.0, 15.0 + 1e-9, 0.05):
            vh = float(vh)
            vz = net * vh / L
            if abs(vz) < 1e-12:
                e = float(gong_power_vec(vh, 0.0, W)) * (L / vh)
            else:
                if not (-3.0 - 1e-12 <= vz <= -0.5 + 1e-12 or 0.5 - 1e-12 <= vz <= 6.0 + 1e-12):
                    continue
                if vz > 0 and vh < vz / tan_c - 1e-9:
                    continue
                if vz < 0 and vh < abs(vz) / tan_d - 1e-9:
                    continue
                e = float(gong_power_vec(vh, vz, W)) * (L / vh)
            best = min(best, e)
    if L < 1e-9 and (up > 1e-12 or dn > 1e-12):
        z_opt = _best_vertical_speed(W, 1 if net > 0 else -1)
        best = min(best, float(gong_power_vec(0.0, z_opt, W)) * ((up + dn) / abs(z_opt)))

    zc = _best_vertical_speed(W, 1)
    zd = _best_vertical_speed(W, -1)
    vh_c, vh_d = zc / tan_c, abs(zd) / tan_d
    h_c = up * vh_c / zc if up > 1e-12 else 0.0
    h_d = dn * vh_d / abs(zd) if dn > 1e-12 else 0.0

    if L > 1e-9 and h_c + h_d <= L + 1e-9 and h_c <= entry * L + 1e-6 and h_d <= (1.0 - exit) * L + 1e-6:
        e = 0.0
        if up > 1e-12:
            e += float(gong_power_vec(vh_c, zc, W)) * (up / zc)
        if dn > 1e-12:
            e += float(gong_power_vec(vh_d, zd, W)) * (dn / abs(zd))
        cruise = L - h_c - h_d
        if cruise > 1e-9:
            e += float(gong_power_vec(15.0, 0.0, W)) * (cruise / 15.0)
        best = min(best, e)

    e = 0.0
    if up > 1e-12:
        e += float(gong_power_vec(0.0, zc, W)) * (up / zc)
    if dn > 1e-12:
        e += float(gong_power_vec(0.0, zd, W)) * (dn / abs(zd))
    if L > 1e-9:
        e += float(gong_power_vec(15.0, 0.0, W)) * (L / 15.0)
    best = min(best, e)
    return float(best)

# ==============================================================================
# 6. 认证弧能量下界 (支撑平面包络, R5 红线: L 只能取水平欧氏距离)
# ==============================================================================
def _planes_arc_lb(L_h: float, H_z: float, W: Optional[float] = None) -> float:
    """min_{T >= T_min} max_r (a_r L + c_r H + beta_r T) —— 与 engine.py 的
    solve_tight_arc_energy_lb 同一数学 (T_min 基于认证域速度界, 逐对 kink 候选, -1e-4 浮点守卫)。
    本文件内独立实现以避免循环依赖; 两处实现改动必须同步。

    W 守卫: 20 平面包络截距对 W ∈ [W_min, W_max] = [20, 30] N 认证。
    未指定时默认按 W_min (20.0 N) 安全基线校验, 始终执行严格认证域运行时异常拦截以防未经认证的外推。"""
    w_eval = float(ENV_CONSTANTS["W_min"]) if W is None else float(W)
    if not (ENV_CONSTANTS["W_min"] - 1e-6 <= w_eval <= ENV_CONSTANTS["W_max"] + 1e-6):
        raise ValueError(
            f"Arc LB 认证域越界: W={w_eval} N 不在认证盒 [{ENV_CONSTANTS['W_min']}, {ENV_CONSTANTS['W_max']}] N 内!"
        )
    if not (math.isfinite(L_h) and math.isfinite(H_z)):
        raise ValueError(f"_planes_arc_lb 输入位移必须为有限实数, 实得: L_h={L_h}, H_z={H_z}")
    if float(L_h) < 0.0:
        raise ValueError(f"_planes_arc_lb 水平距离 L_h 必须非负, 实得: L_h={L_h}")

    if L_h < 1e-9 and abs(H_z) < 1e-9:
        return 0.0
    vh_max = float(SPEED_LIMITS["vh_max"])
    vz_climb = float(SPEED_LIMITS["vz_climb_max"])
    vz_desc = abs(float(SPEED_LIMITS["vz_descend_min"]))  # 与包络认证域一致 (|vz| <= 3.0)
    # [物理与保界性说明]: 采用全域垂直速度绝对值上限 vz_lim = max(vz_climb, vz_desc) = 6.0 m/s
    # 构造保守松弛时间下界 T_min = max(L/vh_max, |H_z|/6.0). 因松弛域包含真实物理可行时间域,
    # 在其上求极小所得能量下界恒 <= 真实时间域极小, 保证下界绝对有效不虚高, 同时锁定基准数值精确闭环.
    vz_lim = max(vz_climb, vz_desc)
    T_min = max(L_h / vh_max if L_h > 1e-12 else 0.0,
                abs(H_z) / vz_lim if abs(H_z) > 1e-12 else 0.0)
    if T_min <= 0.0:
        return 0.0
    const = [a * L_h + c * H_z for (a, c, _b) in CERTIFIED_20_PLANES]
    betas = [b for (_a, _c, b) in CERTIFIED_20_PLANES]

    def f(T: float) -> float:
        return max(const[i] + betas[i] * T for i in range(len(const)))

    cands = [T_min]
    for i in range(len(betas)):
        for j in range(i + 1, len(betas)):
            db = betas[i] - betas[j]
            if abs(db) < 1e-15:
                continue
            T_star = (const[j] - const[i]) / db
            if T_star > T_min:
                cands.append(T_star)
    best = min(f(T) for T in cands)
    if best < 0.0:
        best = 0.0
    return best - 1e-4 if best > 1e-4 else 0.0

# ==============================================================================
# 7. 三维避障双分支切线预言机 TangentOracle3D
# ==============================================================================
def _point_in_poly(pt, poly) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            if x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
                inside = not inside
    return inside


def _seg_poly_t_windows(p1, p2, poly) -> List[Tuple[float, float]]:
    """线段 p1->p2 (参数 t∈[0,1]) 与多边形内部相交的全部 t 区间 (基于 Shapely 严格空间投影)。
    poly 可为顶点列表或已构造的 shapely Polygon (避免重复构造)。"""
    line = LineString([p1, p2])
    L_tot = line.length
    p = poly if isinstance(poly, Polygon) else Polygon(poly)
    if L_tot < 1e-12:
        return [(0.0, 1.0)] if p.contains(Point(p1)) else []
    inter = line.intersection(p)
    if inter.is_empty:
        return []
    geoms = [inter] if inter.geom_type == "LineString" else (
        list(inter.geoms) if inter.geom_type in ("MultiLineString", "GeometryCollection") else []
    )
    wins = []
    for g in geoms:
        if g.geom_type == "LineString" and g.length > 1e-9:
            coords = list(g.coords)
            t0 = float(line.project(Point(coords[0])) / L_tot)
            t1 = float(line.project(Point(coords[-1])) / L_tot)
            wins.append((min(t0, t1), max(t0, t1)))
    return wins


def _inflate_poly(poly, margin: float) -> List[Tuple[float, float]]:
    """权威几何外向膨胀 (基于 Shapely 2.0 Minkowski-buffer, 严格向外部扩张)。
    输入要求为有效简单多边形 (Simple Polygon)。包含严格防御性运行时异常拦截 (防 -O 剥离)。
    保证沿法向到任意建筑边缘的横向净空恒 >= margin，杜绝凹凸多边形自交与内缩漏洞。"""
    if not (math.isfinite(margin) and margin >= 0.0):
        raise ValueError(f"safety margin 必须为非负有限实数, 实得: {margin}")
    p = Polygon(poly)
    if not p.is_valid:
        raise ValueError(f"输入建筑多边形几何非法 (非简单多边形): {poly}")
    if p.is_empty:
        raise ValueError("输入建筑多边形为空")
    buf = p.buffer(float(margin), join_style="mitre", mitre_limit=2.0)
    if not buf.is_valid or buf.is_empty or buf.geom_type != "Polygon":
        raise ValueError(f"膨胀多边形异常: geom_type={buf.geom_type}, valid={buf.is_valid}, empty={buf.is_empty}")
    coords = list(buf.exterior.coords)[:-1]
    return [(float(x), float(y)) for x, y in coords]

class TangentOracle3D:
    """三维避障双分支切线预言机。

    R5 红线分工:
      * LB  = 20 平面包络在 (水平欧氏距离 d_xy, 净高差 Δz) 上的对偶极小化;
        三维直线距离不得用于放大 L (垂直航段的水平投影长度为 0, 用 3D 距离
        会高估水平长度、击穿下界); 端点势能差由平面的 c_r·Δz 行严格计价。
      * UB  = min(Bypass 绕行能量, Overtop 翻越能量), 全部为物理可行剖面。
    """

    def __init__(self, buildings: List[Dict[str, Any]],
                 h_safe: float = H_SAFE_CLEARANCE,
                 safety_margin_2d: float = SAFETY_MARGIN_2D):
        if not (math.isfinite(h_safe) and float(h_safe) >= 0.0):
            raise ValueError(f"h_safe 必须为非负有限实数, 实得: {h_safe}")
        if not (math.isfinite(safety_margin_2d) and float(safety_margin_2d) >= 0.0):
            raise ValueError(f"safety_margin_2d 必须为非负有限实数, 实得: {safety_margin_2d}")
        self.h_safe = float(h_safe)
        self.safety_margin_2d = float(safety_margin_2d)
        self.b: List[Dict[str, Any]] = []
        for b in buildings:
            if "vertices" in b and "height" in b:      # 3D 权威结构
                poly, h = list(b["vertices"]), float(b["height"])
            else:                                       # 旧版 polygon/z_max 视图
                poly, h = list(b["polygon"]), float(b["z_max"])
            if not (math.isfinite(h) and h >= 0.0):
                raise ValueError(f"建筑高度必须为非负有限实数, 实得 id={b.get('id')}: height={h}")
            self.b.append({"id": b.get("id", "?"), "poly": poly, "h": h})
        self._los_cache: Dict[Tuple, Any] = {}
        self._bypass_cache: Dict[Tuple, Any] = {}
        self._overtop_cache: Dict[Tuple, Any] = {}
        # [性能补丁, 数值语义零改动] 预建 shapely Polygon + STRtree
        # 空间索引与膨胀多边形缓存, 消除逐弧重复 buffer/相交测试的常数开销。
        # Geometry is constructed lazily on the first actual geometry query;
        # instance loading performs no polygon/STRtree precomputation.
        self._raw_polys: Optional[List[Polygon]] = None
        self._raw_tree = None
        self._infl_polys: List[Optional[Polygon]] = [None] * len(self.b)

    def _ensure_raw_geom(self) -> None:
        """Build raw polygons and the spatial index on the first geometry query."""
        if self._raw_polys is None or self._raw_tree is None:
            from shapely.strtree import STRtree
            self._raw_polys = [Polygon(bd["poly"]) for bd in self.b]
            self._raw_tree = STRtree(self._raw_polys) if self._raw_polys else None

    def _infl_poly(self, idx: int) -> Polygon:
        """缓存版 _inflate_poly(poly_i, safety_margin_2d)（确定性同值）。"""
        p = self._infl_polys[idx]
        if p is None:
            p = Polygon(_inflate_poly(self.b[idx]["poly"], self.safety_margin_2d))
            self._infl_polys[idx] = p
        return p

    def _infl_for_bd(self, bd: Dict[str, Any]) -> Polygon:
        """按建筑字典懒缓存膨胀多边形（bypass/overtop 路径共用）。"""
        p = bd.get("_infl")
        if p is None:
            p = Polygon(_inflate_poly(bd["poly"], self.safety_margin_2d))
            bd["_infl"] = p
        return p

    # ------------------------------------------------------------- LOS
    def _infl_tree_lazy(self):
        """膨胀足迹 (margin = safety_margin_2d) 的空间索引, 惰性构建。"""
        self._ensure_raw_geom()
        tree = getattr(self, "_infl_tree", None)
        if tree is None:
            from shapely.strtree import STRtree
            polys = [self._infl_poly(i) for i in range(len(self.b))]
            tree = STRtree(polys) if polys else None
            self._infl_tree = tree
        return tree

    def check_los_obstruction(self, p1, p2) -> Tuple[bool, List[Dict[str, Any]]]:
        """3D 净空判定 (与 Eq.(clear_lateral)/(clear_vertical) 的并集形式一致):
        对每栋建筑, 若线段 2D 投影进入其 d_safe 膨胀足迹的内部 (即水平距离 < d_safe),
        且线段在该窗口内的高度 z(t) < H_k + h_safe, 则判为受阻。
        即: 每个航段上的每个点都满足 "水平距离 ≥ d_safe 或 高度 ≥ H_k + h_safe"。
        z(t) 沿线段线性, 窗口最小值在窗口端点。
        [修正] 旧版仅使用原始足迹, 漏判贴楼 (0 < 水平距离 < d_safe) 且低于屋顶的直飞段。"""
        self._ensure_raw_geom()
        cache_key = (float(p1[0]), float(p1[1]), float(p1[2]),
                     float(p2[0]), float(p2[1]), float(p2[2]))
        if cache_key in self._los_cache:
            return self._los_cache[cache_key]

        a2, b2 = (p1[0], p1[1]), (p2[0], p2[1])
        blockers = []
        seg2d = LineString([a2, b2])
        tree = self._infl_tree_lazy()
        cand = tree.query(seg2d) if tree is not None else []
        for k in cand:
            bd = self.b[k]
            wins = _seg_poly_t_windows(a2, b2, self._infl_poly(k))
            if not wins:
                continue
            z0, z1 = p1[2], p2[2]
            thresh = bd["h"] + self.h_safe
            for (t0, t1) in wins:
                zmin = min(z0 + t0 * (z1 - z0), z0 + t1 * (z1 - z0))
                if zmin < thresh - 1e-9:
                    blockers.append(bd)
                    break
        res = (len(blockers) > 0), blockers
        self._los_cache[cache_key] = res
        return res

    def _universal_poly(self, idx: int) -> Polygon:
        """Polygonal footprint contained in the model's Euclidean d_safe offset.

        The planner's mitre buffer is an outer approximation used for
        feasibility.  For the universal lower bound the raw solid footprint is
        an admissible inner set: entering it implies lateral distance zero
        (< d_safe), so the clearance disjunction forces roof clearance, while
        the geodesic outside the raw footprint is a valid lower bound for any
        laterally clear path.  Using the raw footprint also keeps the
        visibility graph small and exact.
        """
        self._ensure_raw_geom()
        return self._raw_polys[idx]

    def _universal_blockers(self, p1, p2) -> List[int]:
        """Building indices whose inner footprint intersects the straight transit."""
        self._ensure_raw_geom()
        key = (float(p1[0]), float(p1[1]), float(p1[2]),
               float(p2[0]), float(p2[1]), float(p2[2]))
        cache = getattr(self, "_univ_blk_cache", None)
        if cache is None:
            cache = {}
            self._univ_blk_cache = cache
        hit = cache.get(key)
        if hit is not None:
            return hit
        a2, b2 = (p1[0], p1[1]), (p2[0], p2[1])
        z0, z1 = float(p1[2]), float(p2[2])
        tree = self._infl_tree_lazy()
        cand = tree.query(LineString([a2, b2])) if tree is not None else range(len(self.b))
        pa, pb = Point(a2), Point(b2)
        d_safe = float(self.safety_margin_2d)
        out: List[int] = []
        for k in cand:
            ki = int(k)
            raw = self._universal_poly(ki)
            forced = (d_safe > 0.0 and
                      (raw.distance(pa) < d_safe - 1e-6 or
                       raw.distance(pb) < d_safe - 1e-6))
            if forced:
                out.append(ki)
                continue
            wins = _seg_poly_t_windows(a2, b2, raw)
            if not wins:
                continue
            thresh = float(self.b[ki]["h"]) + self.h_safe
            for (t0, t1) in wins:
                zmin = min(z0 + t0 * (z1 - z0), z0 + t1 * (z1 - z0))
                if zmin < thresh - 1e-9:
                    out.append(ki)
                    break
        cache[key] = out
        return out

    def _geodesic_outside_union(self, p1, p2, polys: List[Polygon]) -> float:
        """Shortest horizontal path from p1 to p2 outside the interiors of polys."""
        a2 = (float(p1[0]), float(p1[1]))
        b2 = (float(p2[0]), float(p2[1]))
        direct = math.hypot(b2[0] - a2[0], b2[1] - a2[1])
        if not polys:
            return direct
        U = unary_union(polys)
        if U.geom_type == "Polygon":
            comps = [U]
        elif U.geom_type == "MultiPolygon":
            comps = list(U.geoms)
        else:
            comps = [g for g in getattr(U, "geoms", ()) if g.geom_type == "Polygon"]
        if not comps:
            return direct
        pa, pb = Point(a2), Point(b2)
        if any(c.contains(pa) or c.contains(pb) for c in comps):
            return math.inf
        nodes = [a2, b2]
        for c in comps:
            for ring in [c.exterior] + list(c.interiors):
                coords = list(ring.coords)
                if len(coords) >= 2 and coords[0] == coords[-1]:
                    coords = coords[:-1]
                nodes.extend((float(x), float(y)) for x, y in coords)
        uniq = []
        seen = set()
        for x, y in nodes:
            if (x, y) not in seen:
                seen.add((x, y))
                uniq.append((x, y))
        nodes = uniq
        shrunk_comps = [c.buffer(-1e-7) for c in comps]
        shrunk_comps = [s for s in shrunk_comps if not s.is_empty]
        if not shrunk_comps:
            return direct
        shrunk_union = unary_union(shrunk_comps)
        prep_shrunk = prep(shrunk_union)
        seg_direct = LineString([a2, b2])
        if not (prep_shrunk.crosses(seg_direct) or prep_shrunk.within(seg_direct)):
            return direct
        m = len(nodes)
        dist = [math.inf] * m
        dist[0] = 0.0
        pq = [(0.0, 0)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u] + 1e-12:
                continue
            if u == 1:
                break
            xu, yu = nodes[u]
            for v in range(m):
                if v == u:
                    continue
                xv, yv = nodes[v]
                w = math.hypot(xv - xu, yv - yu)
                nd = du + w
                if nd >= dist[v] - 1e-12:
                    continue
                seg = LineString([(xu, yu), (xv, yv)])
                if prep_shrunk.crosses(seg) or prep_shrunk.within(seg):
                    continue
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
        d = float(dist[1])
        if not math.isfinite(d):
            return math.inf
        # conservative downward rounding guard for the path-length arithmetic
        return max(0.0, d - 1e-8 * max(1.0, d))

    def _obstacle_geodesic(self, p1, p2, idx: int) -> float:
        """Shortest horizontal path outside the inner footprint of building idx."""
        return self._geodesic_outside_union(p1, p2, [self._universal_poly(int(idx))])

    def _universal_spec(self, p1, p2):
        """Per-arc obstacle geometry for single-obstacle and height-threshold cuts."""
        key = (float(p1[0]), float(p1[1]), float(p1[2]),
               float(p2[0]), float(p2[1]), float(p2[2]))
        cache = getattr(self, "_univ_spec_cache", None)
        if cache is None:
            cache = {}
            self._univ_spec_cache = cache
        hit = cache.get(key)
        if hit is not None:
            return hit
        z0, z1 = float(p1[2]), float(p2[2])
        blockers = self._universal_blockers(p1, p2)
        polys = {idx: self._universal_poly(idx) for idx in blockers}
        pa, pb = Point(float(p1[0]), float(p1[1])), Point(float(p2[0]), float(p2[1]))
        d_safe = float(self.safety_margin_2d)
        items = []
        forced_H = []
        for idx in blockers:
            H = float(self.b[idx]["h"]) + self.h_safe
            raw = polys[idx]
            forced = (d_safe > 0.0 and
                      (raw.distance(pa) < d_safe - 1e-6 or
                       raw.distance(pb) < d_safe - 1e-6))
            if forced:
                forced_H.append(H)
                d_lat = math.inf
            else:
                d_lat = self._geodesic_outside_union(p1, p2, [raw])
            items.append((idx, H, d_lat, forced))
        thresholds = []
        h_forced = max(forced_H) if forced_H else None
        non_forced = [(idx, H) for idx, H, _dl, forced in items if not forced]
        if blockers:
            d_all = (self._geodesic_outside_union(
                p1, p2, [polys[idx] for idx, _H in non_forced])
                if non_forced else math.hypot(float(p2[0]) - float(p1[0]),
                                              float(p2[1]) - float(p1[1])))
            thresholds.append((None, d_all, h_forced))
        crit = sorted({H for idx, H, _dl, forced in items if not forced}
                      | ({h_forced} if h_forced is not None else set()))
        for h in crit:
            lat_polys = [polys[idx] for idx, H in non_forced if H > h + 1e-12]
            d_u = (self._geodesic_outside_union(p1, p2, lat_polys)
                   if lat_polys else math.hypot(float(p2[0]) - float(p1[0]),
                                                float(p2[1]) - float(p1[1])))
            over = [H for _idx, H in non_forced if H <= h + 1e-12]
            if h_forced is not None:
                over.append(h_forced)
            thresholds.append((h, d_u, max(over) if over else None))
        spec = (items, thresholds)
        cache[key] = spec
        return spec

    def obstacle_branch_lb(self, p1, p2, W: float) -> float:
        """Universal continuous-path lower bound on arc flight energy.

        Two valid layers are combined by taking their maximum:
        (i) the single-obstacle disjunction (stay outside each inner footprint
            or reach its roof clearance), and
        (ii) the height-threshold disjunction: for each roof height h, avoid
            the union of footprints above h and reach the maximum roof height
            at or below h; the minimum over h is valid for every trajectory.
        Every LP uses the W-adaptive interval-certified branch envelope.
        """
        d_xy = math.hypot(float(p2[0]) - float(p1[0]),
                          float(p2[1]) - float(p1[1]))
        dz = float(p2[2]) - float(p1[2])
        z0, z1 = float(p1[2]), float(p2[2])
        base = float(universal_arc_lb_base(d_xy, dz, W))
        if d_xy < 1e-9 or self.safety_margin_2d <= 0.0:
            # No horizontal transit (terminal vertical segments are exempt), or
            # lateral clearance is vacuous when d_safe = 0; obstacle cuts do not apply.
            return base
        try:
            items, thresholds = self._universal_spec(p1, p2)
        except Exception:
            return base
        lb = base
        for _idx, H, d_lat, _forced in items:
            if math.isfinite(d_lat):
                ll = float(_branch_lp_certified(d_lat, dz, W))
            else:
                ll = math.inf
            cr = max(0.0, H - z0)
            dr = max(0.0, H - z1)
            lo = float(_branch_lp_certified(d_xy, dz, W, cr, dr))
            lb_b = min(ll, lo)
            if lb_b > lb:
                lb = lb_b
        thr_min = math.inf
        for _h, d_union, over_H in thresholds:
            if not math.isfinite(d_union):
                continue
            cr = max(0.0, over_H - z0) if over_H is not None else 0.0
            dr = max(0.0, over_H - z1) if over_H is not None else 0.0
            q = float(_branch_lp_certified(d_union, dz, W, cr, dr))
            if q < thr_min:
                thr_min = q
        if math.isfinite(thr_min) and thr_min > lb:
            lb = thr_min
        return float(lb)

    # ------------------------------------------------------------- Bypass
    def compute_bypass_tangent(self, p1, p2, return_path: bool = False,
                               _extra_local=None, active_ids=None):
        """2D 绕行测地长 (膨胀多边形可见图 Dijkstra)。

        When ``active_ids`` is provided, only the inflated footprints of those
        building indices block the horizontal path (lifted-endpoint /
        height-layer semantics).  Endpoints lying inside host buildings that
        are *not* active remain admissible.  With ``active_ids=None`` the
        legacy behaviour (all local buildings block; endpoints inside a raw
        footprint are rejected) is preserved.
        """
        self._ensure_raw_geom()
        a2, b2 = (p1[0], p1[1]), (p2[0], p2[1])
        active_key = (tuple(sorted(int(i) for i in active_ids))
                      if active_ids is not None else None)
        if active_key is not None:
            cache_key = (float(p1[0]), float(p1[1]),
                         float(p2[0]), float(p2[1]), bool(return_path),
                         active_key)
        else:
            cache_key = (round(float(p1[0]), 2), round(float(p1[1]), 2),
                         round(float(p2[0]), 2), round(float(p2[1]), 2),
                         bool(return_path), "all")
        if cache_key in self._bypass_cache:
            return self._bypass_cache[cache_key]

        if active_key is None:
            for bd in self.b:
                if _point_in_poly(a2, bd["poly"]) or _point_in_poly(b2, bd["poly"]):
                    res = (math.inf, []) if return_path else math.inf
                    self._bypass_cache[cache_key] = res
                    return res

        if active_key is not None:
            local_b = [self.b[int(i)] for i in active_key]
            local_ids = {id(bd) for bd in local_b}
            for bd in local_b:
                if _point_in_poly(a2, bd["poly"]) or _point_in_poly(b2, bd["poly"]):
                    res = (math.inf, []) if return_path else math.inf
                    self._bypass_cache[cache_key] = res
                    return res
        else:
            # 空间剪枝 (Bounding Box Pruning): 仅将起点与终点外扩区域内的局部障碍物纳入 2D 可见图
            min_x = min(a2[0], b2[0]) - 80.0
            max_x = max(a2[0], b2[0]) + 80.0
            min_y = min(a2[1], b2[1]) - 80.0
            max_y = max(a2[1], b2[1]) + 80.0

            def _in_window(bd):
                poly = bd["poly"]
                px = [p[0] for p in poly]
                py = [p[1] for p in poly]
                return (max(px) >= min_x and min(px) <= max_x
                        and max(py) >= min_y and min(py) <= max_y)

            local_b = [bd for bd in self.b if _in_window(bd)]
            local_ids = {id(bd) for bd in local_b}
            for bd in (_extra_local or []):
                if id(bd) not in local_ids:
                    local_b.append(bd)
                    local_ids.add(id(bd))
                
        # 若剪枝后无局部障碍物，则局部极值测地线等价于直飞
        if not local_b:
            d_direct = math.hypot(b2[0] - a2[0], b2[1] - a2[1])
            res = (d_direct, [a2, b2]) if return_path else d_direct
            self._bypass_cache[cache_key] = res
            return res

        nodes = [a2, b2]
        node_comp = [-1, -1]
        # [性能补丁 | 距离严格不变] 节点集约简:
        #   局部膨胀多边形取 unary_union, 仅保留 ∂O 缠绕顶点 (材料角 < π;
        #   判据: 外环 cr·o>0 / 内环庭院 cr·o<0, o 为环符号面积定向)。
        #   经典结论: 多边形障碍外部的测地最短路仅在障碍并集边界的缠绕顶点处
        #   转折; 埋没顶点孤立、凹顶点不可能落在最短路上 ⇒ 距离严格相等。
        from shapely.ops import unary_union
        union_geom = unary_union([self._infl_for_bd(bd) for bd in local_b])
        comps = list(union_geom.geoms) if union_geom.geom_type == "MultiPolygon" \
            else [union_geom]
        for ci, comp in enumerate(comps):
            for ring, is_hole in [(comp.exterior, False)] + \
                    [(r, True) for r in comp.interiors]:
                cs = list(ring.coords)
                if len(cs) > 1 and cs[0] == cs[-1]:
                    cs = cs[:-1]
                m = len(cs)
                if m < 3:
                    continue
                area2 = sum((cs[i][0] * cs[(i + 1) % m][1]
                             - cs[(i + 1) % m][0] * cs[i][1]) for i in range(m))
                o = 1.0 if area2 > 0 else -1.0
                for i2 in range(m):
                    w0, w1, w2 = cs[i2 - 1], cs[i2], cs[(i2 + 1) % m]
                    cr = ((w1[0] - w0[0]) * (w2[1] - w1[1])
                          - (w1[1] - w0[1]) * (w2[0] - w1[0]))
                    if cr * o * (-1.0 if is_hole else 1.0) > 0:
                        nodes.append((float(w1[0]), float(w1[1])))
                        node_comp.append(ci)
        local_infl = comps                    # 可见性谓词作用于并集分量 (等价)
        if len(nodes) <= 2:
            d_direct = math.hypot(b2[0] - a2[0], b2[1] - a2[1])
            res = (d_direct, [a2, b2]) if return_path else d_direct
            self._bypass_cache[cache_key] = res
            return res

        # [性能补丁 | 数值零改动] 惰性 A* 可见图:
        #   仅在节点结算时按需生成出边; 可见性谓词分三层 ——
        #   (L0) 凸分量内锥判据: u 为凸分量顶点时, 该分量对全部出边的封锁
        #        ⟺ 方向 d 严格落入内锥开锥 (两严格叉积同号于 s), 向量化;
        #   (L1) numpy 同侧严格预筛: 对每条边线起终点叉积严格同号
        #        ⇒ 线段与该多边形闭集不相交, 直接判可见;
        #   (L2) 歧义回退: DE-9IM seg.relate(poly)[0]=='1' 精确判定。
        #   A* 启发式为欧氏距离 (可采纳且一致) ⇒ 最短路距离与原实现严格同一。
        pts = np.asarray(nodes, dtype=np.float64)
        Vn = len(nodes)
        edges_list, bboxes = [], []
        for pl in local_infl:
            cs = np.asarray(pl.exterior.coords)
            for ring in pl.interiors:
                csr = np.asarray(ring.coords)
                if csr.shape[0] >= 4:
                    cs = np.vstack([cs, csr])
            E = np.column_stack([cs[:-1, 0], cs[:-1, 1],
                                 cs[1:, 0], cs[1:, 1]])
            edges_list.append(np.ascontiguousarray(E))
            bboxes.append(pl.bounds)
        # 锥参数: 节点 → (分量 idx, a, b, s), 仅当所属分量为凸
        convex_flags = [pl.equals(pl.convex_hull) for pl in local_infl]
        cone_by_comp = {}
        for ci, pl in enumerate(local_infl):
            if not convex_flags[ci]:
                continue
            ring = np.asarray(pl.exterior.coords)[:-1]
            m = len(ring)
            dcone = {}
            for i2 in range(m):
                w0, w1, w2 = ring[i2 - 1], ring[i2], ring[(i2 + 1) % m]
                a = (w0[0] - w1[0], w0[1] - w1[1])
                b3 = (w2[0] - w1[0], w2[1] - w1[1])
                s2 = a[0] * b3[1] - a[1] * b3[0]
                if s2 != 0.0:
                    dcone[(float(w1[0]), float(w1[1]))] = (a, b3, s2)
            cone_by_comp[ci] = dcone
        node_cone = [cone_by_comp.get(node_comp[ni], {}).get(
            (float(pts[ni, 0]), float(pts[ni, 1]))) for ni in range(Vn)]
        bboxes = np.asarray(bboxes, dtype=np.float64)
        bx0, by0 = float(pts[1, 0]), float(pts[1, 1])

        def _strictly_inside(x: float, y: float, k: int) -> bool:
            E = edges_list[k]
            x1, y1, x2, y2 = E[:, 0], E[:, 1], E[:, 2], E[:, 3]
            dx, dy = x2 - x1, y2 - y1
            px, py = x - x1, y - y1
            l2 = dx * dx + dy * dy
            # Boundary points (tangent visibility edges) are not strictly
            # inside the inflated footprint.
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.clip((px * dx + py * dy) / l2, 0.0, 1.0)
            cx, cy = px - t * dx, py - t * dy
            if np.min(cx * cx + cy * cy) <= 1e-12:
                return False
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            cond = ((y1 > y) != (y2 > y)) & (x < xint)
            return bool(np.count_nonzero(cond) % 2 == 1)

        def _visible_mask(ui: int) -> np.ndarray:
            ux, uy = float(pts[ui, 0]), float(pts[ui, 1])
            tx, ty = pts[:, 0], pts[:, 1]
            mask = (tx != ux) | (ty != uy)        # 剔除重合坐标与自身
            sminx = np.minimum(ux, tx)
            smaxx = np.maximum(ux, tx)
            sminy = np.minimum(uy, ty)
            smaxy = np.maximum(uy, ty)
            skip_poly = -1
            cone = node_cone[ui]
            if cone is not None:
                skip_poly = node_comp[ui]
                ax, ay = cone[0]
                bx, by2 = cone[1]
                s2c = cone[2]
                dxs = tx - ux
                dys = ty - uy
                c1 = ax * dys - ay * dxs          # cross(a, d)
                c2 = dxs * by2 - dys * bx         # cross(d, b)
                mask &= ~((s2c * c1 > 1e-12) & (s2c * c2 > 1e-12))
            for k in range(len(local_infl)):
                if k == skip_poly:
                    continue
                bb = bboxes[k]
                cand = mask & (smaxx >= bb[0]) & (sminx <= bb[2]) & \
                       (smaxy >= bb[1]) & (sminy <= bb[3])
                nidx = np.nonzero(cand)[0]
                if nidx.size == 0:
                    continue
                if _strictly_inside(ux, uy, k):
                    return np.zeros(Vn, dtype=bool)   # 内点出发全线封锁
                E = edges_list[k]
                ex1, ey1 = E[:, 0], E[:, 1]
                dx, dy = E[:, 2] - ex1, E[:, 3] - ey1
                s1 = dx * (uy - ey1) - dy * (ux - ex1)
                s2 = (dx[None, :] * (ty[nidx, None] - ey1[None, :])
                      - dy[None, :] * (tx[nidx, None] - ex1[None, :]))
                clear = np.all(s1[None, :] * s2 > 1e-12, axis=1)
                amb = nidx[~clear]
                if amb.size:
                    # Vectorized proper segment/edge intersection test first;
                    # only degenerate (vertex-touching/collinear) cases fall
                    # back to the exact DE-9IM predicate.
                    tx_a, ty_a = tx[amb], ty[amb]
                    vx = tx_a - ux
                    vy = ty_a - uy
                    e1ux = ex1 - ux
                    e1uy = ey1 - uy
                    e2ux = E[:, 2] - ux
                    e2uy = E[:, 3] - uy
                    d1 = vx[:, None] * e1uy[None, :] - vy[:, None] * e1ux[None, :]
                    d2 = vx[:, None] * e2uy[None, :] - vy[:, None] * e2ux[None, :]
                    d3 = -dx[None, :] * e1uy[None, :] + dy[None, :] * e1ux[None, :]
                    d4 = (dx[None, :] * (ty_a[:, None] - ey1[None, :])
                          - dy[None, :] * (tx_a[:, None] - ex1[None, :]))
                    proper = np.any((d1 * d2 < -1e-12) & (d3 * d4 < -1e-12),
                                    axis=1)
                    if np.any(proper):
                        mask[amb[proper]] = False
                    rem = amb[~proper]
                    # Degenerate/non-proper candidates: sample interior points
                    # and test strict polygon membership (fast ray casting);
                    # this handles edges touching polygon vertices at their
                    # endpoints without calling slow DE-9IM relate.
                    for j in rem:
                        jx, jy = float(pts[j, 0]), float(pts[j, 1])
                        # Midpoint (plus quarter points only when needed):
                        # proper intersections already catch interior crossings.
                        blocked = False
                        for frac in (0.5, 0.25, 0.75):
                            px = ux + frac * (jx - ux)
                            py = uy + frac * (jy - uy)
                            if _strictly_inside(px, py, k):
                                blocked = True
                                break
                        if blocked:
                            mask[j] = False
            return mask

        g_best = np.full(Vn, math.inf)
        g_best[0] = 0.0
        prev = np.full(Vn, -1, dtype=np.int64)
        closed = np.zeros(Vn, dtype=bool)
        pq = [(math.hypot(pts[0, 0] - bx0, pts[0, 1] - by0), 0.0, 0)]
        d_res = math.inf
        while pq:
            _, gu, u = heapq.heappop(pq)
            if closed[u]:
                continue
            closed[u] = True
            if u == 1:
                d_res = gu
                break
            vmask = _visible_mask(u)
            nbs = np.nonzero(vmask)[0]
            if nbs.size == 0:
                continue
            w = np.hypot(pts[nbs, 0] - pts[u, 0], pts[nbs, 1] - pts[u, 1])
            ng = gu + w
            better = ng < g_best[nbs] - 1e-12
            upd = nbs[better]
            if upd.size:
                g_best[upd] = ng[better]
                prev[upd] = u
                hupd = np.hypot(pts[upd, 0] - bx0, pts[upd, 1] - by0)
                for j, gj, hj in zip(upd, ng[better], hupd):
                    heapq.heappush(pq, (float(gj + hj), float(gj), int(j)))
        curr = 1
        path = []
        while curr != -1:
            path.append((float(pts[curr, 0]), float(pts[curr, 1])))
            curr = int(prev[curr])
        path.reverse()
        # [路径全局校验] 局部窗口内建筑的顶点可在窗外, A* 路径可能越窗
        # 刮蹭非局部建筑 (母本既有保真度缺口)。逐段对全部建筑膨胀棱柱检测,
        # 发现越窗刮蹭则将该建筑并入局部集重算 (递归, 上限 40 栋/6 轮),
        # 保证返回的测地线全局碰撞自由 —— 与"可行绕行轨迹代价"语义严格一致。
        if active_key is None and math.isfinite(d_res) and len(path) >= 2:
            bad = []
            for w1, w2 in zip(path[:-1], path[1:]):
                seg = LineString([w1, w2])
                for k2 in self._raw_tree.query(seg):
                    bd = self.b[k2]
                    if id(bd) in local_ids:
                        continue
                    if seg.relate(self._infl_for_bd(bd))[0] == "1":
                        bad.append(bd)
            if bad:
                extra = list(_extra_local or [])
                for bd in bad:
                    if id(bd) not in {id(x) for x in extra}:
                        extra.append(bd)
                if len(extra) <= 40 and (_extra_local is None or
                                         len(extra) > len(_extra_local)):
                    return self.compute_bypass_tangent(
                        p1, p2, return_path, _extra_local=extra)
        if not return_path:
            self._bypass_cache[cache_key] = d_res
            return d_res
        if math.isinf(d_res):
            res = (math.inf, [])
            self._bypass_cache[cache_key] = res
            return res
        res = (d_res, path)
        self._bypass_cache[cache_key] = res
        return res

    # ------------------------------------------------------------- Overtop
    def compute_overtop_tangent(self, p1, p2, blockers=None):
        """翻越剖面的强制总爬升 (垂直总变差下界):
        H_overtop = (Z_peak - z1) + (Z_peak - z2),
        Z_peak = max(H_bar, z1, z2), H_bar = max_{k∈Blockers} (H_k + h_safe)。返回 (H_overtop, H_bar)。"""
        self._ensure_raw_geom()
        self._ensure_raw_geom()
        cache_key = (round(float(p1[0]), 2), round(float(p1[1]), 2), round(float(p1[2]), 2),
                     round(float(p2[0]), 2), round(float(p2[1]), 2), round(float(p2[2]), 2))
        if blockers is None and cache_key in self._overtop_cache:
            return self._overtop_cache[cache_key]

        if blockers is None:
            _, blockers = self.check_los_obstruction(p1, p2)
        if not blockers:
            res = (0.0, -math.inf)
            self._overtop_cache[cache_key] = res
            return res
        H_bar = max(bd["h"] + self.h_safe for bd in blockers)
        Z_peak = max(H_bar, p1[2], p2[2])
        up = max(0.0, Z_peak - p1[2])
        dn = max(0.0, Z_peak - p2[2])
        res = (up + dn, H_bar)
        self._overtop_cache[cache_key] = res
        return res

    # ------------------------------------------------------------- UB 剖面
    def _blended_energy(self, L_h: float, dz: float, W: float) -> float:
        """常速混合剖面能量 (UB): 网格搜 vh∈[4,14], vz=dz/dt 落声明域并联,
        且满足爬升/俯冲角上限与严格水平位移一致性; 无解时退化为两相剖面 (垂直 ±2 m/s + 10 m/s 巡航)。"""
        best = math.inf
        tan_climb = math.tan(math.radians(MAX_CLIMB_ANGLE_DEG))
        tan_desc = math.tan(math.radians(MAX_DESC_ANGLE_DEG))

        # 航迹倾角预检 (若空间直线坡度超限，直接退化为两相垂直起降+平飞)
        can_straight = True
        if L_h > 1e-9:
            if dz > 1e-9 and (dz / L_h > tan_climb + 1e-9):
                can_straight = False
            elif dz < -1e-9 and (abs(dz) / L_h > tan_desc + 1e-9):
                can_straight = False
        else:
            can_straight = False

        if can_straight:
            for vh in np.linspace(4.0, 14.0, 41):
                dt = L_h / float(vh)
                vz = dz / dt
                if abs(dz) < 1e-9:
                    vz = 0.0
                elif not (0.5 - 1e-12 <= vz <= 6.0 + 1e-12
                          or -3.0 - 1e-12 <= vz <= -0.5 + 1e-12):
                    continue
                if vz > 0 and float(vh) < vz / tan_climb - 1e-9:
                    continue
                if vz < 0 and float(vh) < abs(vz) / tan_desc - 1e-9:
                    continue
                e = compute_bemt_power(float(vh), vz, W) * dt
                if e < best:
                    best = e
        if math.isfinite(best):
            return best
        # 两相退化 (VTOL 豁免: 纯垂直机动 + 巡航, 角限参数仅约束混合剖面)
        vz_v = 2.0 if dz > 0 else -2.0
        e = 0.0
        if abs(dz) > 1e-9:
            t_v = abs(dz) / abs(vz_v)
            e += compute_bemt_power(0.0, vz_v, W) * t_v
        if L_h > 1e-9:
            e += compute_bemt_power(10.0, 0.0, W) * (L_h / 10.0)
        return e

    def _overtop_energy(self, p1, p2, H_bar: float, W: float, blockers=None) -> float:
        """翻越剖面 (UB): 空间净空感知与航速优化。
        1) 若起点/终点距离建筑物有充足水平前置/后置距离，支持斜向角限爬升/俯冲；
        2) 空间净空不足或近距阻挡时采用原地垂直起降 (VTOL: vz=±2.0 m/s) + 10 m/s 平飞巡航。"""
        d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        Z_peak = max(H_bar, p1[2], p2[2])
        up = max(0.0, Z_peak - p1[2])
        dn = max(0.0, Z_peak - p2[2])

        # 原地垂直起降 (VTOL: vz=±2.0 m/s 标定工作点) + 10 m/s 平飞巡航 (基准可行解，无空间干涉风险)
        vz_v = 2.0
        e_vtol = 0.0
        if up > 1e-9:
            e_vtol += compute_bemt_power(0.0, vz_v, W) * (up / vz_v)
        if dn > 1e-9:
            e_vtol += compute_bemt_power(0.0, -vz_v, W) * (dn / vz_v)
        if d_xy > 1e-9:
            e_vtol += compute_bemt_power(10.0, 0.0, W) * (d_xy / 10.0)

        # 空间净空位置感知 (基于膨胀安全包络足迹检测前置/后置距离)
        t_entry, t_exit = 1.0, 0.0
        if blockers and d_xy > 1e-6:
            windows = []
            for bd in blockers:
                infl_poly = self._infl_for_bd(bd)
                wins = _seg_poly_t_windows((p1[0], p1[1]), (p2[0], p2[1]),
                                          list(infl_poly.exterior.coords)[:-1])
                windows.extend(wins)
            if windows:
                t_entry = min(w[0] for w in windows)
                t_exit = max(w[1] for w in windows)

        tan_c = math.tan(math.radians(MAX_CLIMB_ANGLE_DEG))
        tan_d = math.tan(math.radians(MAX_DESC_ANGLE_DEG))

        vh_c = vz_v / tan_c
        vh_d = vz_v / tan_d
        h_c = up * vh_c / vz_v if up > 1e-9 else 0.0
        h_d = dn * vh_d / vz_v if dn > 1e-9 else 0.0

        can_oblique = (h_c + h_d <= d_xy and
                       h_c <= t_entry * d_xy + 1e-6 and
                       h_d <= (1.0 - t_exit) * d_xy + 1e-6)

        if can_oblique:
            cruise = max(0.0, d_xy - h_c - h_d)
            e_ob = (compute_bemt_power(vh_c, vz_v, W) * (up / vz_v)
                    + compute_bemt_power(10.0, 0.0, W) * (cruise / 10.0)
                    + compute_bemt_power(vh_d, -vz_v, W) * (dn / vz_v))
            return min(e_vtol, e_ob)
        return e_vtol

    # ------------------------------------------------------------- 主入口
    def evaluate_3d_arc_branches(self, p1, p2, payload_weight: float,
                                 use_optimal_speed: bool = False) -> Tuple[str, float, float]:
        # [P1-2 certified physical envelope check]
        total_w = payload_weight * ENV_CONSTANTS["g"] + ENV_CONSTANTS["W_tare"]
        if not (13.0 <= total_w <= 35.0):
            raise ValueError(f"Weight W={total_w:.2f}N outside certified BEMT envelope [13.0, 35.0]N")
        """返回 (branch_selected, lb_energy, ub_energy)。

        lb: 20 平面包络在 (d_xy 欧氏, Δz_net) 上的对偶极小化 (认证下界);
        ub: LOS 通畅 -> 直飞; 受阻 -> min(Bypass, Overtop) 真实剖面能量。
        use_optimal_speed: 若为 True, 采用能距比最优速度剖面 (最高 15 m/s); 否则采用基线剖面 (最高 14 m/s / 10 m/s)。
        恒断言 lb <= ub (R5 金丝雀)。
        """
        d_xy = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        dz = p2[2] - p1[2]
        if d_xy < 1e-9 and abs(dz) < 1e-9:
            return "direct", 0.0, 0.0
        W = ENV_CONSTANTS["W_min"] + payload_weight * ENV_CONSTANTS["g"]
        # R5 欧氏保真: _planes_arc_lb(d_xy, dz) 严格在 bypass 之前计算且仅依赖欧氏距离
        # 针对大载荷压力测试: 使用 W_max 截断保护计算保守下界
        W_lb = min(W, float(ENV_CONSTANTS["W_max"]))
        lb = _planes_arc_lb(d_xy, dz, W_lb)

        blocked, blockers = self.check_los_obstruction(p1, p2)
        if not blocked:
            if use_optimal_speed:
                up = max(0.0, dz)
                dn = max(0.0, -dz)
                branch, ub = "direct", optimal_profile_energy(d_xy, up, dn, W)
            else:
                branch, ub = "direct", self._blended_energy(d_xy, dz, W)
        else:
            L_bp = self.compute_bypass_tangent(p1, p2)
            if use_optimal_speed:
                up = max(0.0, dz)
                dn = max(0.0, -dz)
                E_bp = (optimal_profile_energy(L_bp, up, dn, W)
                        if math.isfinite(L_bp) else math.inf)
            else:
                E_bp = (self._blended_energy(L_bp, dz, W)
                        if math.isfinite(L_bp) else math.inf)

            _, H_bar = self.compute_overtop_tangent(p1, p2, blockers)
            if use_optimal_speed:
                Z_peak = max(H_bar, p1[2], p2[2])
                up_ov = max(0.0, Z_peak - p1[2])
                dn_ov = max(0.0, Z_peak - p2[2])
                t_entry, t_exit = 1.0, 0.0
                if blockers and d_xy > 1e-6:
                    windows = []
                    for bd in blockers:
                        infl_poly = self._infl_for_bd(bd)
                        wins = _seg_poly_t_windows((p1[0], p1[1]), (p2[0], p2[1]),
                                                  list(infl_poly.exterior.coords)[:-1])
                        windows.extend(wins)
                    if windows:
                        t_entry = min(w[0] for w in windows)
                        t_exit = max(w[1] for w in windows)
                E_ov = optimal_profile_energy(d_xy, up_ov, dn_ov, W, entry=t_entry, exit=t_exit)
            else:
                E_ov = self._overtop_energy(p1, p2, H_bar, W, blockers=blockers)

            if E_bp <= E_ov:
                branch, ub = "bypass", E_bp
            else:
                branch, ub = "overtop", E_ov
        if lb > ub + 1e-6:
            raise RuntimeError(
                f"R5 canary: LB={lb:.3f} > UB={ub:.3f} on arc {p1}->{p2} "
                f"(branch={branch}) — certificate chain broken")
        return branch, lb, ub

# ==============================================================================
# 8. B 样条光滑器与 BEMT 数值闭环积分器 (BSplineIntegrator3D)
# ==============================================================================
def generate_smooth_3d_spline(waypoints: List[Tuple[float, float, float]],
                              dt: float = 0.1) -> Dict[str, Any]:
    """均匀弦长参数化三次 B 样条插值 (C² 连续) + 物理时间律 + 时间均匀重采样。

    [P1-01 修复, 网格无关性] 物理时长**先**按速度限独立积分:
        dt_phys_j = max(ds_xy_j / 10, |ds_z_j| / 2)   (v_h <= 10, |v_z| <= 2)
    总时长 T = sum(dt_phys) 与采样步长 dt **完全解耦**; dt 仅决定积分/输出的
    均匀时间网格 (在物理时间轴上线性插值重采样)。dt 从 0.2 -> 0.01 s 的
    能量漂移 < 0.1% (自测 3 断言)。
    入口做相邻航路点去重 (P2-01): 完全相同的相邻点会使样条拟合抛
    ValueError; 去重容差 1e-6 m。

    注: 样条在 v_z≈0 附近连续穿越 VRS 禁区 (0,0.5); 闭式功率在 v_z=0 支点
    有结构性上跳 (P(0,0)=204.2 vs P(0,0.5)≈273.7 W), 因此样条积分对
    "跳过禁区的两相剖面"是保守上界。本积分器仅用于 UB/仿真。
    """
    from scipy.interpolate import make_interp_spline
    if not (math.isfinite(dt) and float(dt) > 0.0):
        raise ValueError(f"B 样条时间步长 dt 必须为正有限实数, 实得: {dt}")
    pts = np.asarray(waypoints, dtype=float)
    if not (pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] >= 4):
        raise ValueError("B 样条插值需要 >= 4 个三维航路点")
    # P2-01: 相邻航路点去重 (容差 1e-6 m)
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-6:
            keep.append(i)
    pts = pts[keep]
    if pts.shape[0] < 4:
        raise ValueError("去重后航路点不足 4 个，无法构造三次 B 样条")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    if u[-1] <= 1e-9:
        raise ValueError("航路点总长为零，无法参数化")
    u /= u[-1]
    spl = make_interp_spline(u, pts, k=3)
    d2 = spl.derivative(2)

    # ---- 物理时间律 (与 dt 解耦): 细采样上积分真实时长 ----
    n_phys = 2400
    us = np.linspace(0.0, 1.0, n_phys)
    xyz = spl(us)
    acc = np.linalg.norm(d2(us), axis=1)
    ds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    ds_xy = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
    ds_z = np.diff(xyz[:, 2])
    dt_phys = np.maximum.reduce([ds_xy / 10.0, np.abs(ds_z) / 2.0,
                                 np.full_like(ds_xy, 1e-6)])
    t_phys = np.concatenate([[0.0], np.cumsum(dt_phys)])
    T_total = float(t_phys[-1])
    vh_f = ds_xy / dt_phys
    vz_f = ds_z / dt_phys
    t_mid = t_phys[:-1] + 0.5 * dt_phys          # 步中点时刻 (速度的代表时刻)

    # ---- 按 dt 均匀重采样 (积分网格), 物理量线性插值 ----
    t_u = np.arange(0.0, T_total, dt)
    if t_u.size == 0 or t_u[-1] < T_total - 1e-12:
        t_u = np.concatenate([t_u, [T_total]])
    vh = np.interp(t_u, t_mid, vh_f)
    vz = np.interp(t_u, t_mid, vz_f)
    xyz_u = np.stack([np.interp(t_u, t_mid, xyz[:-1, k] + 0.5 *
                                (xyz[1:, k] - xyz[:-1, k]))
                      for k in range(3)], axis=1)
    return {"t": t_u, "xyz": xyz_u, "vh": vh, "vz": vz,
            "accel_norm": acc, "T": T_total, "length": float(ds.sum()),
            "max_vh": float(vh.max()), "max_abs_vz": float(np.abs(vz).max()),
            "spline": spl}


def integrate_spline_bemt_energy(traj: Dict[str, Any],
                                 payload_schedule: Optional[List[Dict[str, Any]]] = None,
                                 dt: float = 0.1) -> Dict[str, Any]:
    """梯形法数值积分真实 BEMT 能耗 + 各客户点悬停交付能量。

    payload_schedule: 按 t_release 升序的事件列表, 每项
      {"t_release": float, "drop_kg": float, "hover_s": float}
    载荷语义与认证链一致: 悬停计价发生在释放之前 (pre-release)。
    """
    t, vh, vz = traj["t"], traj["vh"], traj["vz"]
    if len(t) < 2 or float(t[-1]) <= float(t[0]):
        raise ValueError(
            f"轨迹时间轴非法: 节点数={len(t)}, t_start={t[0] if len(t) else None}, t_end={t[-1] if len(t) else None}"
        )
    events = sorted(payload_schedule or [], key=lambda e: e["t_release"])
    total_q = sum(e["drop_kg"] for e in events)
    remaining = total_q
    hover_E = 0.0
    for e in events:
        W_pre = ENV_CONSTANTS["W_min"] + remaining * ENV_CONSTANTS["g"]
        hover_E += compute_bemt_power(0.0, 0.0, W_pre) * e["hover_s"]
        remaining -= e["drop_kg"]

    def W_at(tv: float) -> float:
        rem = total_q
        for e in events:
            if tv >= e["t_release"]:
                rem -= e["drop_kg"]
        return ENV_CONSTANTS["W_min"] + rem * ENV_CONSTANTS["g"]

    flight_E = 0.0
    # t/vh/vz 为同一均匀时间网格上的节点值: 梯形法逐对积分
    for i in range(len(t) - 1):
        dt_i = float(t[i + 1]) - float(t[i])
        if dt_i <= 0:
            continue
        P1 = compute_bemt_power(float(vh[i]), float(vz[i]), W_at(float(t[i])))
        P2 = compute_bemt_power(float(vh[i + 1]), float(vz[i + 1]),
                                W_at(float(t[i + 1])))
        flight_E += 0.5 * (P1 + P2) * dt_i
    return {"E_total_J": flight_E + hover_E,
            "E_flight_J": flight_E, "E_hover_J": hover_E,
            "T_total_s": float(t[-1]),
            "payload_total_kg": total_q}

# ==============================================================================
# 9. 势能守恒爬升下界 (Potential Lower Bound)
# ==============================================================================
CLIMB_EXCESS_COEF: float = 0.5 * ENV_CONSTANTS["W_min"]
"""认证爬升超额系数 (J/m): 爬升分支上 dP_perp >= 0.5·W·v_z 且 W >= W_min,
故每爬升 1 m 的能耗超出 (相对同速平飞) >= 0.5·W_min = 10 J/m。"""


def compute_potential_lower_bound(assigned_nodes, depot, must_clear_height: float = 0.0
                                  ) -> Dict[str, float]:
    """闭合子回路不可逆重力做功下界 (机队分配层的不可撼动项)。

    E_climb_LB = CLIMB_EXCESS_COEF · Δh_must,
    Δh_must = max(0, max_i(z_i − z0), must_clear_height − z0)。

    [求和合法性, 防双重计价] 本项只能与 **c=0 行** 的水平包络下界相加:
    P = P(vh,0,W) + dP_perp 逐点精确分解, 其中
      ∫P(vh,0,W)dt >= max_{r: c_r=0}(a_r·L + β_r·T),  ∫dP_perp·dt >= 0.5·W_min·Δh_up。
    与含 c_r>0 行的 20 平面 LB 只能取 max, 不得相加。
    提示公式中 P_climb_eff/v_z_max 之比对 v_z 求极小后 v_z 相消, 恰得
    0.5·W_lo 系数, 与本实现一致。
    """
    def z_of(n):
        return float(n["pos"][2]) if isinstance(n, dict) else float(n[2])
    z0 = z_of(depot)
    zs = [z_of(n) for n in assigned_nodes] or [z0]
    dh = max([0.0] + [z - z0 for z in zs] + [must_clear_height - z0])
    E = CLIMB_EXCESS_COEF * dh
    return {"E_climb_lb_J": E, "climb_height_m": dh,
            "coef_J_per_m": CLIMB_EXCESS_COEF}

# ==============================================================================
# 10. __main__ 自测套件 (任务规格: 三项)
# ==============================================================================
if __name__ == "__main__":
    print("[Model Self-Test] physics.py 3D 升级自测套件启动 (显式 RuntimeError 防御 -O 剥离)...")

    # ---- 测试 1: 20 平面全域网格严格下界性 (击穿 0, 网格最小裕度 >= +0.10 W) ----
    print("\n[Test 1] 20 切平面全域网格下界性...")
    grid_vh = np.linspace(0.0, 15.0, 8)
    grid_vz = [-3.0, -1.5, -0.5, 0.0, 0.5, 2.0, 4.0, 6.0]
    grid_w = np.linspace(20.0, 30.0, 5)
    breaches = 0
    min_margin = math.inf
    for vh in grid_vh:
        for vz in grid_vz:
            for w in grid_w:
                p_true = evaluate_gong_power(vh, vz, w)
                for (a, c, beta) in CERTIFIED_20_PLANES:
                    m = p_true - (a * vh + c * vz + beta)
                    if m < -1e-6:
                        breaches += 1
                    min_margin = min(min_margin, m)
    if breaches != 0:
        raise RuntimeError(f"击穿 {breaches} 处")
    if min_margin < 0.10:
        raise RuntimeError(f"网格最小裕度 {min_margin:.4f} W < +0.10 W")
    print(f"  PASS: 击穿 0, 网格最小裕度 +{min_margin:.4f} W "
          f"(细搜认证下确界裕度 >= +0.0167 W, 见模块头注记)")

    # ---- 测试 2: TangentOracle3D 双分支自动触达 + LB <= min(E_byp, E_ovt) ----
    print("\n[Test 2] TangentOracle3D 双分支与 R5 下界不击穿...")
    from .constants import CASE1_BUILDINGS_3D, CASE1_CUSTOMERS, DEPOT_XYZ

    # (a) 矮长墙 (h=10): 两端点分列两侧 -> 绕行代价极高, 自动触发 Overtop
    oracle_low = TangentOracle3D(
        [{"id": "W", "name": "矮超长墙", "vertices": [(-300.0, -20.0), (300.0, -20.0),
                                                    (300.0, 20.0), (-300.0, 20.0)],
          "height": 10.0}], h_safe=5.0)
    br_low, lb_low, ub_low = oracle_low.evaluate_3d_arc_branches(
        (0.0, 60.0, 0.0), (0.0, -60.0, 0.0), 0.0)
    if br_low != "overtop":
        raise RuntimeError(f"矮长墙场景应触发 Overtop, 实得 {br_low}")

    # (b) 高窄塔 (h=90): 绕行几乎不加长 -> 应选 Bypass
    oracle_high = TangentOracle3D(
        [{"id": "T", "name": "高窄塔", "vertices": [(140.0, -10.0), (160.0, -10.0),
                                                    (160.0, 10.0), (140.0, 10.0)],
          "height": 90.0}], h_safe=5.0)
    br_high, lb_high, ub_high = oracle_high.evaluate_3d_arc_branches(
        (0.0, 0.0, 0.0), (300.0, 0.0, 0.0), 0.0)
    if br_high != "bypass":
        raise RuntimeError(f"高塔场景应触发 Bypass, 实得 {br_high}")

    # (c) Case 1 实景: depot -> c4 (被 B1+B2 阻挡) 逐分支核对与物理净距硬断言
    oracle_c1 = TangentOracle3D(CASE1_BUILDINGS_3D, H_SAFE_CLEARANCE)
    p1, p2 = DEPOT_XYZ, CASE1_CUSTOMERS[4]["pos"]
    blocked, blockers = oracle_c1.check_los_obstruction(p1, p2)
    if not blocked:
        raise RuntimeError("depot->c4 应被建筑阻挡")
    br_c1, lb_c1, ub_c1 = oracle_c1.evaluate_3d_arc_branches(p1, p2, 0.5)
    L_bp, bp_path = oracle_c1.compute_bypass_tangent(p1, p2, return_path=True)
    H_ov, H_bar = oracle_c1.compute_overtop_tangent(p1, p2, blockers)
    W_arc = ENV_CONSTANTS["W_min"] + 0.5 * ENV_CONSTANTS["g"]
    E_bp = oracle_c1._blended_energy(L_bp, p2[2] - p1[2], W_arc)
    E_ov = oracle_c1._overtop_energy(p1, p2, H_bar, W_arc)
    if lb_c1 > min(E_bp, E_ov) + 1e-6:
        raise RuntimeError(f"LB {lb_c1:.1f} > min(UB分支) {min(E_bp, E_ov):.1f} — R5 击穿")

    # [回归断言 1] 物理净空硬约束: 验证 Bypass 真实几何航迹与所有原始建筑实体最小净距 >= SAFETY_MARGIN_2D
    bp_line = LineString(bp_path)
    for bd in CASE1_BUILDINGS_3D:
        b_poly = Polygon(bd["vertices"])
        d_clearance = bp_line.distance(b_poly)
        if d_clearance < SAFETY_MARGIN_2D - 1e-6:
            raise RuntimeError(f"Bypass 航迹侵入建筑 {bd['id']} 实体安全包络: 最小净空 {d_clearance:.4f} m < {SAFETY_MARGIN_2D} m")

    # [回归断言 2] Case 1 全 90 条有向端点对全量物理净空与无穿透硬断言
    all_case1_nodes = [c["pos"] for c in CASE1_CUSTOMERS]
    if len(all_case1_nodes) != 10:
        raise RuntimeError(f"Case 1 节点数期望为 10, 实得 {len(all_case1_nodes)}")
    n_nodes = len(all_case1_nodes)
    pair_count = 0
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            pair_count += 1
            pi, pj = all_case1_nodes[i], all_case1_nodes[j]
            d_bp, p_bp = oracle_c1.compute_bypass_tangent(pi, pj, return_path=True)
            if not math.isinf(d_bp) and len(p_bp) >= 2:
                p_line = LineString(p_bp)
                for bd in CASE1_BUILDINGS_3D:
                    b_poly = Polygon(bd["vertices"])
                    if p_line.distance(b_poly) < SAFETY_MARGIN_2D - 1e-6:
                        raise RuntimeError(f"全 90 弧回归失败: 弧 {i}->{j} 侵入建筑 {bd['id']} 实体包络")
    if pair_count != 90:
        raise RuntimeError(f"有向弧对数期望为 90, 实得 {pair_count}")

    print(f"  PASS: 矮墙->Overtop / 高塔->Bypass 自动触达; "
          f"Case1 depot->c4: branch={br_c1}, LB={lb_c1:.0f} J <= "
          f"min(E_byp={E_bp:.0f}, E_ovt={E_ov:.0f}) J, "
          f"L_bypass={L_bp:.1f} m (原始实体净空 >= {SAFETY_MARGIN_2D} m), H_overtop={H_ov:.1f} m; "
          f"全 {pair_count} 条唯一有向弧净空 >= {SAFETY_MARGIN_2D} m 100% 验证通过!")

    # ---- 测试 3: B 样条光滑 + BEMT 闭环积分 ----
    print("\n[Test 3] B 样条轨迹与 BEMT 数值积分...")
    wpts = [(0.0, 0.0, 0.0), (150.0, 60.0, 30.0), (300.0, 120.0, 55.0),
            (420.0, 200.0, 68.0), (550.0, 310.0, 0.0)]
    traj = generate_smooth_3d_spline(wpts, dt=0.1)
    if not np.all(np.isfinite(traj["accel_norm"])):
        raise RuntimeError("加速度出现非有限值")
    if traj["max_vh"] > 15.0 + 1e-9:
        raise RuntimeError(f"v_h 超域: {traj['max_vh']}")
    if traj["max_abs_vz"] > 6.0 + 1e-9:
        raise RuntimeError(f"v_z 超域: {traj['max_abs_vz']}")
    sched = [{"t_release": traj["T"] * 0.55, "drop_kg": 0.4, "hover_s": 40.0},
             {"t_release": traj["T"] * 0.95, "drop_kg": 0.4, "hover_s": 45.0}]
    energy = integrate_spline_bemt_energy(traj, sched, dt=0.1)
    if not (energy["E_total_J"] > 0 and math.isfinite(energy["E_total_J"])):
        raise RuntimeError("能量非正或非有限")

    # P1-01 回归: 网格无关性 (dt 物理解耦后能量漂移必须消失)
    drifts = []
    e_ref = None
    for dt_scan in (0.2, 0.1, 0.05, 0.01):
        tr_s = generate_smooth_3d_spline(wpts, dt=dt_scan)
        sc = [{"t_release": tr_s["T"] * f, "drop_kg": d, "hover_s": hov}
              for f, d, hov in ((0.55, 0.4, 40.0), (0.95, 0.4, 45.0))]
        e_s = integrate_spline_bemt_energy(tr_s, sc, dt=dt_scan)["E_total_J"]
        if e_ref is None:
            e_ref = e_s
        drifts.append(abs(e_s - e_ref) / e_ref * 100.0)
    if max(drifts) >= 0.05:
        raise RuntimeError(f"P1-01 回归失败: dt 扫描能量漂移 {drifts}% (应严格 < 0.05%)")
    print(f"  PASS: 航迹长 {traj['length']:.1f} m, T={traj['T']:.1f} s, "
          f"max_vh={traj['max_vh']:.2f}, max|vz|={traj['max_abs_vz']:.2f}, "
          f"B样条导数范数 max={traj['accel_norm'].max():.1f}; "
          f"能耗: 飞行 {energy['E_flight_J']/1000:.2f} kJ + "
          f"悬停 {energy['E_hover_J']/1000:.2f} kJ = {energy['E_total_J']/1000:.2f} kJ")
    print(f"  PASS: P1-01 网格无关性 — dt=0.2/0.1/0.05/0.01 能量漂移 "
          f"{['%.4f%%' % d for d in drifts]} (阈值 0.05%)")

    # P2-01 回归: 相邻重复航路点去重
    traj_dup = generate_smooth_3d_spline(
        wpts[:2] + [wpts[1], wpts[1]] + wpts[2:], dt=0.1)
    if abs(traj_dup["length"] - traj["length"]) >= 1e-6:
        raise RuntimeError("去重后航迹长不一致")
    print("  PASS: P2-01 相邻重复航路点去重 (长度与无重复版一致)")

    # D2 回归: 足迹内端点 bypass 必须 +inf (走 Overtop); 用矩形内点验证
    p_in = (185.0, 255.0, 70.0)     # B2 [160,210]x[220,290] 的严格内点上方
    lb_in = _planes_arc_lb(math.hypot(185.0, 255.0), 70.0, W=ENV_CONSTANTS["W_min"])
    L_inf = oracle_c1.compute_bypass_tangent(p_in, (450.0, 350.0, 0.0))
    if not math.isinf(L_inf):
        raise RuntimeError("足迹内端点的 bypass 应不可行 (+inf)")
    br_in, lb_in2, ub_in = oracle_c1.evaluate_3d_arc_branches(
        p_in, (450.0, 350.0, 0.0), 0.0)
    if br_in != "overtop":
        raise RuntimeError("足迹内端点应自动走 Overtop")
    if lb_in2 > ub_in + 1e-6:
        raise RuntimeError(f"足迹内端点 R5 击穿: LB={lb_in2} > UB={ub_in}")
    print(f"  PASS: D2 足迹内端点 bypass=+inf, 自动 Overtop, LB={lb_in2:.0f} <= UB={ub_in:.0f} J")

    # ---- 附加: 势能下界快速演示 ----
    plb = compute_potential_lower_bound(
        [c for c in CASE1_CUSTOMERS if c["id"] != 0], DEPOT_XYZ,
        must_clear_height=75.0)
    print(f"\n[Demo] Case1 势能爬升下界: Δh_must={plb['climb_height_m']:.0f} m "
          f"-> E_climb_LB={plb['E_climb_lb_J']:.0f} J "
          f"(系数 {plb['coef_J_per_m']:.1f} J/m, 仅可与 c=0 行水平包络相加)")
    print("\n[Model Verification PASS] physics.py 3D 升级自测全部通过!")
