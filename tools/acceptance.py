"""全场验收：精度、静段、单线程性能、工作区、边缘标注。

运行：
    PYTHONPATH=/workspace python3 tools/acceptance.py
"""

from __future__ import annotations

import sys
import time
import tracemalloc

sys.path.insert(0, "/workspace/.pylibs")

import numpy as np
import psutil

from pump_step.engine import (
    DEFAULT_WIDTHS,
    detect_steps,
    edge_ranges,
    measure_window,
    refresh_all,
    single_thread,
)
from pump_step.generator import (
    FIXED_OFFSET,
    N_POINTS,
    N_STEPS,
    make_demo_signal,
)

TOLERANCE = 2e-5
QUIET_TOLERANCE = 5e-5
TIME_BUDGET_S = 1.8
WORKSPACE_RATIO = 2.0


def section(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def _engine_only_rss_mb() -> tuple[float, float]:
    """单输入信号下，测量引擎刷新相对“仅持有输入”基线的 RSS 增量。

    返回 (基线 RSS, 刷新带来的 RSS 增量)，单位 MB。基线包含 Python/numpy
    解释器与单条 64MB 输入，不属于算法工作区。
    """
    import subprocess

    code = (
        "import sys, time\n"
        "sys.path.insert(0, '/workspace/.pylibs')\n"
        "sys.path.insert(0, '/workspace')\n"
        "import psutil, numpy as np\n"
        "from pump_step.engine import refresh_all, single_thread, DEFAULT_WIDTHS\n"
        f"x = np.zeros({N_POINTS}, dtype=np.float64)\n"
        "x[::1000] = 0.001\n"
        "proc = psutil.Process()\n"
        "time.sleep(0.2)\n"
        "base = proc.memory_info().rss\n"
        "out = np.full(x.size, np.nan)\n"
        "with single_thread():\n"
        "    refresh_all(x, DEFAULT_WIDTHS, out=out)\n"
        "peak = proc.memory_info().rss\n"
        "print(base, peak)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
    )
    base_b, peak_b = (float(v) for v in proc.stdout.strip().splitlines()[-1].split())
    return base_b / 1e6, (peak_b - base_b) / 1e6


def main() -> int:
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / 1e6
    section(f"生成示例波形：{N_POINTS:,} 点 / {N_STEPS} 处台阶")
    t0 = time.perf_counter()
    demo = make_demo_signal()
    print(f"生成耗时          : {time.perf_counter() - t0:.2f} s")
    print(f"固定偏置          : {FIXED_OFFSET} 格")
    print(f"噪声 sigma        : {demo.noise_sigma:g} 格")
    print(f"台阶间距          : 120000 点，首段静段 {demo.positions[0]} 点，"
          f"尾段静段 {N_POINTS - demo.positions[-1]} 点")
    input_mb = demo.signal.nbytes / 1e6
    rss_after_gen_mb = proc.memory_info().rss / 1e6
    print(f"单输入体积        : {input_mb:.1f} MB（float64）")
    print(f"生成后进程 RSS    : {rss_after_gen_mb:.1f} MB")

    failures: list[str] = []

    # ---------- 1. 三种窗宽全场刷新 + 标定精度 ----------
    section("1. 三种窗宽全场刷新（单 CPU 核）")
    try:
        import threadpoolctl

        with single_thread():
            pools = threadpoolctl.threadpool_info()
        n_threads = max((p["num_threads"] for p in pools), default=1)
        print(f"线程池上下文内线程数: {n_threads}（要求 1）")
        if n_threads != 1:
            failures.append("single_thread 未能把 BLAS 线程数限制为 1")
    except ImportError:
        print("threadpoolctl 缺失，依赖环境变量限制单线程")

    # 引擎自身工作区：输出缓冲 + 分块临时量（输入本身不计入工作区）
    out = np.full(N_POINTS, np.nan, dtype=np.float64)
    calibration = demo.calibration_array()  # 仅在精度核对期间临时存在
    with single_thread():
        report = refresh_all(demo.signal, DEFAULT_WIDTHS,
                             calibration=calibration, out=out)
    del calibration
    print(f"总刷新时间        : {report['total_s']:.3f} s "
          f"（预算 {TIME_BUDGET_S} s）")
    for w in DEFAULT_WIDTHS:
        item = report[w]
        print(
            f"  w={w:>5}: {item['time_s']:.3f} s | "
            f"核对 {item['n_checked']} 处 | "
            f"最大偏差 {item['max_abs_err']:.3e} 格 | "
            f"RMS {item['rms_err']:.3e} | 边缘 {item['n_edge']} 点"
        )
        if item["max_abs_err"] > TOLERANCE:
            failures.append(
                f"w={w} 最大偏差 {item['max_abs_err']:.2e} 超过 {TOLERANCE}"
            )
    if report["total_s"] > TIME_BUDGET_S:
        failures.append(f"刷新耗时 {report['total_s']:.3f}s 超过预算")

    repeats = []
    with single_thread():
        for _ in range(3):
            t = refresh_all(demo.signal, DEFAULT_WIDTHS, out=out)["total_s"]
            repeats.append(t)
    print(f"三次重复刷新      : {['%.3f' % t for t in repeats]} s，"
          f"最差 {max(repeats):.3f} s")
    if max(repeats) > TIME_BUDGET_S:
        failures.append("重复刷新存在超预算轮次")

    # ---------- 2. fsum 高精度独立参考 ----------
    section("2. 与 math.fsum 高精度标定逐点比对")
    max_fsum_err = 0.0
    for w in DEFAULT_WIDTHS:
        with single_thread():
            h = measure_window(demo.signal, w, out=out)
        for p in demo.positions:
            ref = demo.fsum_reference(p, w)
            max_fsum_err = max(max_fsum_err, abs(h[p] - ref))
    print(f"对 fsum 参考最大差: {max_fsum_err:.3e} 格（容差 {TOLERANCE}）")
    if max_fsum_err > TOLERANCE:
        failures.append("fsum 参考比对超差")

    # ---------- 3. 偏置相消 ----------
    section("3. 固定偏置相消检验")
    max_offset_gap = 0.0
    for w in DEFAULT_WIDTHS:
        with single_thread():
            h_off = measure_window(demo.signal, w, out=out)
            h_base = measure_window(demo.baseline, w)
        gap = np.nanmax(np.abs(h_off - h_base))
        max_offset_gap = max(max_offset_gap, gap)
        del h_base
    print(f"偏置前后高度场最大差: {max_offset_gap:.3e} 格")
    if max_offset_gap > TOLERANCE:
        failures.append("偏置未完全相消")

    # ---------- 4. 长静段不得出现阶跃 ----------
    section("4. 长静段阶跃检验")
    w = DEFAULT_WIDTHS[0]
    with single_thread():
        h = measure_window(demo.signal, w, out=out)
    quiet = np.ones(N_POINTS, dtype=bool)
    for p in demo.positions:
        quiet[max(0, p - 40_000):p + 40_000] = False
    quiet[:w] = quiet[N_POINTS - w:] = False
    quiet_h = h[quiet]
    print(f"静段候选位置      : {quiet.sum():,} 点")
    print(f"静段 |h| 最大值   : {np.max(np.abs(quiet_h)):.3e} 格 "
          f"（阈值 {QUIET_TOLERANCE}）")
    print(f"静段 |h| RMS      : {np.sqrt(np.mean(quiet_h ** 2)):.3e} 格")
    if np.max(np.abs(quiet_h)) > QUIET_TOLERANCE:
        failures.append("静段检出虚假阶跃")
    picks = detect_steps(h, w, threshold=3e-4)
    print(f"自动圈选          : {picks.size} 处（期望 {N_STEPS}）")
    if picks.size != N_STEPS:
        failures.append(f"圈选数量 {picks.size} != {N_STEPS}")
    else:
        match = np.array_equal(np.sort(picks), np.sort(demo.positions))
        print(f"与标定位置完全一致: {match}")
        if not match:
            failures.append("圈选位置与标定不一致")

    # ---------- 5. 工作区 ----------
    section("5. 峰值工作区")
    print(f"输入体积          : {input_mb:.1f} MB")
    tracemalloc.start()
    base0, _ = tracemalloc.get_traced_memory()
    probe = np.full(N_POINTS, np.nan, dtype=np.float64)
    with single_thread():
        refresh_all(demo.signal, DEFAULT_WIDTHS, out=probe)
    _, engine_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del probe
    engine_peak_mb = (engine_peak - base0) / 1e6
    print(f"引擎工作区（输出+临时量，tracemalloc）: {engine_peak_mb:.1f} MB "
          f"= {engine_peak_mb / input_mb:.2f} 倍输入")
    rss_base_mb, rss_delta_mb = _engine_only_rss_mb()
    print(f"单输入进程基线 RSS: {rss_base_mb:.1f} MB（解释器+单条输入，非工作区）")
    print(f"刷新带来的 RSS 增量: {rss_delta_mb:.1f} MB "
          f"= {rss_delta_mb / input_mb:.2f} 倍输入")
    rss_peak_mb = proc.memory_info().rss / 1e6
    print(f"演示进程当前 RSS  : {rss_peak_mb:.1f} MB"
          f"（含偏置前后两条波形，属界面叠放数据）")
    if engine_peak_mb > WORKSPACE_RATIO * input_mb:
        failures.append(
            f"引擎工作区 {engine_peak_mb:.1f}MB 超过 2 倍输入"
        )
    if rss_delta_mb > WORKSPACE_RATIO * input_mb:
        failures.append(
            f"刷新 RSS 增量 {rss_delta_mb:.1f}MB 超过 2 倍输入"
        )

    # ---------- 6. 边缘单独标出 ----------
    section("6. 边缘不足一窗位置")
    for w in DEFAULT_WIDTHS:
        (l0, l1), (r0, r1) = edge_ranges(N_POINTS, w)
        with single_thread():
            h = measure_window(demo.signal, w, out=out)
        nan_count = int(np.isnan(h).sum())
        center_ok = not np.isnan(h[w:N_POINTS - w]).any()
        print(f"  w={w:>5}: 左[{l0},{l1}) 右[{r0},{r1}) | "
              f"NaN {nan_count} 点（期望 {2 * w}）| 中心全有效: {center_ok}")
        if nan_count != 2 * w or not center_ok:
            failures.append(f"w={w} 边缘标注错误")

    # ---------- 汇总 ----------
    section("验收结论")
    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}")
        print(f"\n共 {len(failures)} 项未通过")
        return 1
    print("[PASS] 全部指标满足：")
    print(f"  - 64 处台阶对高精度标定偏差 <= {TOLERANCE:g} 格")
    print(f"  - 静段无虚假阶跃，圈选 {N_STEPS}/{N_STEPS} 命中")
    print(f"  - 三种窗宽全场刷新 {report['total_s']:.3f}s <= {TIME_BUDGET_S}s（单核）")
    print(f"  - 引擎峰值工作区 {engine_peak_mb:.1f}MB <= "
          f"{WORKSPACE_RATIO} x {input_mb:.1f}MB")
    print("  - 边缘位置全部 NaN 单独标出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
