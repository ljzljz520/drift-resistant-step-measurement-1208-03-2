"""台阶高度量测引擎。

以启停位置 i 为界，取左右各 w 点的均值之差作为相对基线的台阶高度：

    height(i) = mean(x[i : i+w]) - mean(x[i-w : i])

全场刷新采用分块重叠前缀和，不构造全长 cumsum，输出缓冲可跨窗宽复用，
因此引擎自身的峰值工作区约为一个输出数组加若干分块临时量。
"""

from __future__ import annotations

import contextlib
import os
import time

import numpy as np

DEFAULT_WIDTHS = (1000, 4000, 16000)

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, "1")

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - 兜底：环境变量已限制线程数
    threadpool_limits = None


@contextlib.contextmanager
def single_thread():
    """将 BLAS/OpenMP 等后端限制为单线程，模拟单个 CPU 核。"""
    if threadpool_limits is not None:
        with threadpool_limits(limits=1):
            yield
    else:  # pragma: no cover
        yield


def edge_ranges(n: int, width: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """返回左右边缘（不足一窗）的半开区间。"""
    width = int(width)
    if not 0 < width < n:
        raise ValueError("width 必须满足 0 < width < n")
    return (0, width), (n - width, n)


def is_edge(index: int, n: int, width: int) -> bool:
    width = int(width)
    return index < width or index >= n - width


def _as_signal(signal: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("signal 必须是一维数组")
    if arr.size < 2:
        raise ValueError("signal 至少需要两个采样点")
    return arr


def measure_window(
    signal: np.ndarray,
    width: int,
    out: np.ndarray | None = None,
    block: int = 1 << 17,
) -> np.ndarray:
    """对全场每个位置计算台阶高度，边缘位置填 NaN。

    参数
    ----
    signal: 一维波形（内部转 float64 连续数组，不修改入参）。
    width: 单侧窗宽 w（采样点）。
    out: 可选的长度 n、float64 输出缓冲，跨窗宽复用以压低工作区。
    block: 中心位置分块大小。

    返回长度 n 的数组；索引 i 的有效范围为 [w, n-w)。
    """
    x = _as_signal(signal)
    n = x.size
    w = int(width)
    if not 0 < w < n:
        raise ValueError("width 必须满足 0 < width < n")

    if out is None:
        out = np.full(n, np.nan, dtype=np.float64)
    else:
        if out.shape != (n,) or out.dtype != np.float64:
            raise ValueError("out 必须是与 signal 等长的 float64 一维数组")
        out.fill(np.nan)

    block = max(int(block), 2 * w + 1)
    center_lo, center_hi = w, n - w

    for c0 in range(center_lo, center_hi, block):
        c1 = min(c0 + block, center_hi)
        m = c1 - c0
        seg = x[c0 - w : c1 + w]
        prefix = np.cumsum(seg, dtype=np.float64)

        k = np.arange(m)
        last_left = prefix[k + w - 1]
        last_right = prefix[k + 2 * w - 1]
        prev = np.empty(m, dtype=np.float64)
        prev[0] = 0.0
        prev[1:] = prefix[: m - 1]
        np.subtract(last_right, 2.0 * last_left, out=out[c0:c1])
        np.add(out[c0:c1], prev, out=out[c0:c1])
        np.divide(out[c0:c1], w, out=out[c0:c1])

    return out


def measure_height(
    signal: np.ndarray, index: int, width: int
) -> tuple[float, bool]:
    """读取单个位置的台阶高度；落在边缘时返回 (nan, True)。"""
    x = _as_signal(signal)
    n = x.size
    w = int(width)
    if not 0 <= index < n:
        raise IndexError("index 越界")
    if is_edge(index, n, w):
        return float("nan"), True
    left = x[index - w : index].sum(dtype=np.float64)
    right = x[index : index + w].sum(dtype=np.float64)
    return float((right - left) / w), False


def detect_steps(
    heights: np.ndarray, width: int, threshold: float
) -> np.ndarray:
    """根据高度场圈选启停位置：连续超阈值区段取 |h| 最大处。"""
    n = heights.size
    mask = np.abs(np.nan_to_num(heights, nan=0.0)) > threshold
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return hits
    breaks = np.flatnonzero(np.diff(hits) > 1)
    groups = np.split(hits, breaks + 1)
    picks = np.empty(len(groups), dtype=np.int64)
    for g, idx in enumerate(groups):
        picks[g] = idx[np.argmax(np.abs(heights[idx]))]
    return picks


def refresh_all(
    signal: np.ndarray,
    widths=DEFAULT_WIDTHS,
    calibration: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> dict:
    """按三种窗宽依次全场刷新，复用同一输出缓冲。

    calibration 为与 signal 等长的标定台阶高度数组（无台阶处为 0，
    边缘可为 NaN）；提供时返回各窗宽在标定非零位置的误差统计。
    """
    x = _as_signal(signal)
    n = x.size
    if calibration is not None:
        cal = np.ascontiguousarray(calibration, dtype=np.float64)
        if cal.shape != (n,):
            raise ValueError("calibration 长度必须与 signal 相同")
        truth_idx = np.flatnonzero(~np.isnan(cal) & (cal != 0.0))
    else:
        cal = None
        truth_idx = np.empty(0, dtype=np.int64)

    results: dict[int, dict] = {}
    t_start = time.perf_counter()
    for w in widths:
        w = int(w)
        t0 = time.perf_counter()
        out = measure_window(x, w, out=out)
        dt = time.perf_counter() - t0
        (l0, l1), (r0, r1) = edge_ranges(n, w)
        item = {
            "time_s": dt,
            "edge_ranges": ((l0, l1), (r0, r1)),
            "n_edge": 2 * w,
            "n_center": n - 2 * w,
        }
        if truth_idx.size:
            interior = truth_idx[(truth_idx >= w) & (truth_idx < n - w)]
            err = out[interior] - cal[interior]
            item["n_checked"] = int(interior.size)
            item["max_abs_err"] = float(np.max(np.abs(err)))
            item["rms_err"] = float(np.sqrt(np.mean(err * err)))
        results[w] = item
    results["total_s"] = time.perf_counter() - t_start
    results["buffer"] = out
    return results
