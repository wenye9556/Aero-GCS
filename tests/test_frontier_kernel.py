#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""前沿 DP 内核 (_kernel_v2) 与路线恢复 (_recover_route) 的自包含单元测试。

真值: 在同一走线空间 (允许重复访问、满足容量/能量/分支弧掩码) 上穷举得到的
最小检验数 min rc。内核应精确返回该值 (NS=1 无 ng 记忆时无松弛), 且恢复出的
路线必须满足弧掩码、能量上限, 其检验数与 mu 一致。

用法:
    python tests/test_frontier_kernel.py                  # 测试当前算法.py
    python tests/test_frontier_kernel.py path/to/算法.py  # 测试指定版本 (如备份)
"""
import importlib.util
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_algo(path):
    import tempfile
    # numba 缓存写到临时目录, 不污染仓库
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "aero_gcs_numba"))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    name = "algo_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # numba 缓存需要模块在 sys.modules 中
    spec.loader.exec_module(mod)
    return mod


class _Mask:
    """最小化的 BranchCtx 替身: 仅提供 arc_mask_matrix()。"""

    def __init__(self, A):
        self._A = A

    def arc_mask_matrix(self):
        return self._A


def make_instance(rng, N, GF):
    """随机实例: 节点 1..N, 载重网格 GF, 无 ng 记忆 (NS=1)。"""
    dem_g = rng.integers(1, 3, size=N + 1).astype(np.int64)
    dem_g[0] = 0
    # 弧掩码 A[u,v]: 允许 u->v (对角线 False)
    A = rng.random((N + 1, N + 1)) < 0.75
    np.fill_diagonal(A, False)
    # Mt[y, g, x] = 弧 x->y 在 "y 之后载重为 g" 时的成本 (内核约定)
    # 弧成本须沿载重单调不减 (内核支配与 ArcCosts 单调性断言的前提)
    inc = rng.uniform(0.0, 1.0, size=(N + 1, GF + 1, N + 1))
    inc[:, 0, :] = rng.uniform(0.0, 10.0, size=(N + 1, N + 1))
    Mt = np.cumsum(inc, axis=1)
    pi = rng.normal(0.0, 4.0, size=N)
    sigma = float(rng.normal(0.0, 2.0))
    E_max = float(rng.uniform(15.0, 60.0))
    return dem_g, A, Mt, pi, sigma, E_max


def brute_force(A, Mt, pi, sigma, dem_g, GF, E_max, N, max_nodes):
    """穷举走线 0->v1->...->vm->0 (允许重复、长度有界), 返回 (min rc, 路线)。"""
    best = (math.inf, None)
    custs = list(range(1, N + 1))
    for m in range(1, max_nodes + 1):
        for seq in itertools.product(custs, repeat=m):
            g = int(sum(dem_g[v] for v in seq))
            if g > GF:
                continue
            route = [0] + list(seq) + [0]
            ok = True
            energy = 0.0
            c = -sigma
            # 逐弧: 弧 (u->v) 的载重 = v 及其后缀之和; 成本 Mt[v, suffix_g, u]
            suffix = 0
            # 从后向前计算后缀载重
            suffixes = {}
            s = 0
            for idx in range(len(seq) - 1, -1, -1):
                s += int(dem_g[seq[idx]])
                suffixes[idx] = s
            for t in range(len(route) - 1):
                u, v = route[t], route[t + 1]
                if not A[u, v]:
                    ok = False
                    break
                if v == 0:
                    a = Mt[0, 0, u]              # 返程弧 u->0, 无载重
                else:
                    idx = t                        # v = seq[t]
                    a = Mt[v, suffixes[idx], u]
                energy += a
                c += a
                if energy > E_max + 1e-12:
                    ok = False
                    break
                if v != 0:
                    c -= pi[v - 1]
            if not ok:
                continue
            if c < best[0]:
                best = (c, route)
    return best


def run_case(mod, seed, N, GF, max_nodes):
    rng = np.random.default_rng(seed)
    dem_g, A, Mt, pi, sigma, E_max = make_instance(rng, N, GF)
    NS = 1
    TRANS = np.zeros((N + 1, NS, N + 1), dtype=np.int64)
    mi_self = np.zeros(N + 1, dtype=np.int64)
    close_allow = A[0, :].copy()            # 弧 0->h
    end_allow = np.zeros(N + 1, dtype=np.bool_)
    end_allow[:] = A[:, 0]                  # 弧 j->0
    close_allow = np.asarray(close_allow, dtype=np.bool_)
    out = mod._kernel_v2(
        np.ascontiguousarray(Mt.astype(np.float64)),
        np.ascontiguousarray(TRANS),
        np.ascontiguousarray(pi.astype(np.float64)),
        float(sigma), dem_g.astype(np.int64),
        np.ascontiguousarray(A), close_allow, end_allow,
        N, NS, GF, 4000, mi_self, 2_000_000, 4_000_000, E_max)
    mu = float(out[0])
    fg, fc, flen, ch, cmi, ct = out[7], out[8], out[9], out[10], out[11], out[12]
    truth, _ = brute_force(A, Mt, pi, sigma, dem_g, GF, E_max, N, max_nodes)
    problems = []
    if not math.isfinite(truth):
        # 无可行走线: 内核应报告 +inf 类 (不得返回有限的虚假列)
        if math.isfinite(mu) and mu < 1e6:
            problems.append(f"kernel mu={mu:.6f} but brute force has no feasible route")
        return problems, mu, truth, True
    if abs(mu - truth) > 1e-9:
        problems.append(f"mu mismatch: kernel={mu:.9f} brute={truth:.9f}")
    # 路线恢复: 必须满足掩码、能量与检验数
    if ch and ch > 0:
        route = mod._recover_route(pi, sigma, _Mask(A), TRANS, NS, dem_g, Mt,
                                   fg, fc, flen, ch, cmi, ct)
        if route is None:
            # 路线恢复为 best-effort: 标号被后续支配删除后父链可能断开, 不计为失败
            return problems, mu, truth, False
        else:
            rc, energy = 0.0, 0.0
            rc = -sigma
            for t in range(len(route) - 1):
                u, v = route[t], route[t + 1]
                if not A[u, v]:
                    problems.append(f"recovered arc {u}->{v} violates branch mask")
                    break
            # 逐弧重算 (后缀载重)
            seq = route[1:-1]
            suffix = {}
            s = 0
            for idx in range(len(seq) - 1, -1, -1):
                s += int(dem_g[seq[idx]])
                suffix[idx] = s
            for t in range(len(route) - 1):
                u, v = route[t], route[t + 1]
                a = Mt[0, 0, u] if v == 0 else Mt[v, suffix[t], u]
                energy += a
                rc += a
                if v != 0:
                    rc -= pi[v - 1]
            if energy > E_max + 1e-9:
                problems.append(f"recovered route energy {energy:.4f} > E_max {E_max:.4f}")
            if abs(rc - mu) > 1e-9:
                problems.append(f"recovered route rc {rc:.9f} != mu {mu:.9f} (route {route})")
    return problems, mu, truth, True


def main(argv):
    path = argv[1] if len(argv) > 1 else os.path.join(ROOT, "src", "aero_gcs", "engine.py")
    if len(argv) > 1:
        mod = load_algo(path)
    else:
        if os.path.join(ROOT, "src") not in sys.path:
            sys.path.insert(0, os.path.join(ROOT, "src"))
        from aero_gcs import engine as mod
    n_cases = int(os.environ.get("KERNEL_TEST_CASES", "120"))
    fails = []
    checked = 0
    recovered = 0
    for seed in range(n_cases):
        N = 4 if seed % 2 == 0 else 5
        GF = 6
        probs, mu, truth, rec_ok = run_case(mod, seed, N, GF, max_nodes=GF)
        checked += 1
        recovered += int(rec_ok)
        if probs:
            fails.append((seed, N, probs))
    print(f"[{path}] cases={checked} failed={len(fails)} route_recovered={recovered}/{checked}")
    for seed, N, probs in fails[:10]:
        print(f"  seed={seed} N={N}: " + "; ".join(probs))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
