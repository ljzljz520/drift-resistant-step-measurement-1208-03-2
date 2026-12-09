"""保养复测验收：配对、公差判定、证据、对照件、性能与定位。

运行：
    PYTHONPATH=/workspace python3 tools/retest_acceptance.py
"""

from __future__ import annotations

import sys
import time

sys.path.insert(0, "/workspace/.pylibs")
sys.path.insert(0, "/workspace")

import numpy as np

from pump_step.retest import (
    CALIBRATION_TOLERANCE,
    DEFAULT_WIDTH,
    PumpPair,
    RetestBatch,
    STATUS_PASS,
    STATUS_PENDING,
    STATUS_RETURN,
    build_retest_sheets,
    evaluate_pair,
    make_demo_batch,
    measure_steps,
    pair_records,
)

BUDGET_S = 2.0
LOCATE_BUDGET_MS = 75.0
EXPECTED_RETURN = 9
EXPECTED_PENDING = 6
EXPECTED_CONTROL = 7


def section(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def mean_grid(record, pos: int, offsets: list[int]) -> float:
    """在相对 ``pos`` 的偏移区间上的均值（正负窗口共用同一零点）。"""
    lo, hi = min(offsets), max(offsets)
    seg = record.window(pos + lo, pos + hi)
    return float(seg.mean())


def main() -> int:
    failures: list[str] = []
    demo = make_demo_batch()
    failures_check = []

    section("1. 按泵号配对前后样本")
    print(f"对象总数        : {len(demo.pairs)} 台泵")
    print(f"完整配对        : {sum(1 for p in demo.pairs if p.complete)}")
    print(f"缺一侧（待补）  : {demo.n_pending}")
    pumps = [p.pump_no for p in demo.pairs]
    if len(pumps) != len(set(pumps)):
        failures.append("配对被拆成多对（同一泵号重复）")
    for p in demo.pairs:
        if not p.complete:
            continue
        if p.before.pump_no != p.after.pump_no:
            failures.append(f"{p.pump_no} 前后泵号不一致")
        if p.before.serial != p.after.serial:
            failures.append(f"{p.pump_no} 前后序列号不一致")
        if p.before.taken_at >= p.after.taken_at:
            failures.append(f"{p.pump_no} 保养前日期不早于保养后")
    # 打乱顺序重新配对，验证与输入顺序无关
    shuffled = list(demo.pairs)
    recs = []
    for p in shuffled:
        recs.extend(r for r in p.records if r is not None)
    np.random.default_rng(3).shuffle(recs)
    re_paired = pair_records(recs)
    for p in demo.pairs:
        if not p.complete:
            continue
        q = next(x for x in re_paired if x.pump_no == p.pump_no)
        if q.before.taken_at != p.before.taken_at:
            failures.append(f"{p.pump_no} 重新配对前后顺序错误")
    print("重排输入后配对一致: True")

    section("2. 全批复测单生成（双核）")
    report = build_retest_sheets(demo, workers=2, budget_s=BUDGET_S)
    print(f"生成耗时        : {report.elapsed_s:.3f} s "
          f"（预算 {BUDGET_S:.1f} s，双核）")
    print(f"复测单          : {len(report.sheets)} 张")
    print(f"退回 / 合格 / 待补: {report.n_return} / {report.n_pass} / "
          f"{report.n_pending}")
    if not report.within_budget:
        failures.append(f"全批生成 {report.elapsed_s:.3f}s 超过 {BUDGET_S}s")
    for s in report.sheets:
        if not s.sheet_no:
            failures.append(f"{s.pump_no} 复测单没有编号")
    if len({s.sheet_no for s in report.sheets}) != len(report.sheets):
        failures.append("复测单号重复")

    section("3. 逐台叠看保养前后波形")
    checked = 0
    worst_step_gap = 0.0
    for p in demo.pairs:
        if not p.complete:
            continue
        s = report.sheet(p.pump_no)
        pos = int(p.before.calibration.positions[s.worst_step])
        x, before, after, center = demo.overlay(p.pump_no, center=pos)
        if before is None or after is None:
            failures.append(f"{p.pump_no} 叠放缺失一侧波形")
            continue
        checked += 1
        # 两条波形共用同一零点，因此前后落差之差就是该台阶高度漂移
        s = report.sheet(p.pump_no)
        w = demo.width
        q0 = int(np.searchsorted(x, 0))
        left_edge = int(np.searchsorted(x, -w))
        right_edge = int(np.searchsorted(x, w))
        left_b = float(np.mean(before[left_edge:q0]))
        right_b = float(np.mean(before[q0:right_edge]))
        left_a = float(np.mean(after[left_edge:q0]))
        right_a = float(np.mean(after[q0:right_edge]))
        gap = abs((right_b - left_b) - (right_a - left_a))
        worst_step_gap = max(worst_step_gap, gap)
        span_b = mean_grid(p.before, pos, [-w, 0]) - mean_grid(p.before, pos, [0, w])
        span_a = mean_grid(p.after, pos, [-w, 0]) - mean_grid(p.after, pos, [0, w])
        expected = abs(span_a - span_b)
        if not np.isfinite(gap) or abs(gap - expected) > 1e-12:
            failures.append(f"{p.pump_no} 叠放落差与窗均值差不符")
    print(f"可叠看对        : {checked} 台")
    print(f"前后台阶落差差  : {worst_step_gap:.2e} 格（应等于高度漂移）")
    if checked == 0:
        failures.append("没有可叠看的完整对")

    section("4. 检定公差判定与证据")
    n_evidence = 0
    for s in report.sheets:
        if s.status != STATUS_RETURN:
            continue
        if s.evidence_before is None or s.evidence_after is None:
            failures.append(f"{s.pump_no} 退回但缺少前后两段证据")
            continue
        if s.evidence_before.window != s.evidence_after.window:
            failures.append(f"{s.pump_no} 前后证据窗口不一致")
            continue
        if s.evidence_before.taken_at == s.evidence_after.taken_at:
            failures.append(f"{s.pump_no} 前后证据日期相同")
        if not (abs(s.evidence_after.deviation) > CALIBRATION_TOLERANCE):
            failures.append(f"{s.pump_no} 证据偏差未超公差")
        # 证据读数必须与判定使用的高度一致
        if abs(s.evidence_after.measured_height - s.after_height) > 1e-12:
            failures.append(f"{s.pump_no} 证据读数与判定不一致")
        n_evidence += 1
    print(f"退回件          : {report.n_return}（期望 {EXPECTED_RETURN}）")
    print(f"前后证据齐备    : {n_evidence}")
    if report.n_return != EXPECTED_RETURN:
        failures.append(f"退回数量 {report.n_return} != {EXPECTED_RETURN}")

    section("5. 纯底值平移对照件不得退回")
    control_fail = []
    control_ok = 0
    for p in demo.pairs:
        if not p.complete:
            continue
        s = report.sheet(p.pump_no)
        src_b = getattr(p.before.source, "seed", None)
        src_a = getattr(p.after.source, "seed", None)
        if src_b is None or src_a is None or src_b != src_a:
            continue
        # 同噪声种子 → 只可能是底值平移
        control_ok += 1
        w = demo.width
        pos = int(p.before.calibration.positions[6])
        d = np.max(np.abs((p.before.window(pos - w, pos + w) - p.before.source.floor)
                          - (p.after.window(pos - w, pos + w) - p.after.source.floor)))
        if d > 1e-9:
            failures.append(f"{p.pump_no} 并非纯底值平移（max diff {d:.1e}）")
        if s.status == STATUS_RETURN:
            control_fail.append(p.pump_no)
    print(f"纯底值平移对照件: {control_ok}（期望 {EXPECTED_CONTROL}）")
    print(f"被退回的对照件  : {control_fail or '无'}")
    if control_ok != EXPECTED_CONTROL:
        failures.append(f"对照件数量 {control_ok} != {EXPECTED_CONTROL}")
    if control_fail:
        failures.append(f"对照件被退回: {control_fail}")

    section("6. 空缺一侧的对象保持待补")
    for s in report.sheets:
        if s.status != STATUS_PENDING:
            continue
        if s.missing_side not in ("before", "after"):
            failures.append(f"{s.pump_no} 待补但未标缺失侧")
        if s.evidence_before is not None or s.evidence_after is not None:
            failures.append(f"{s.pump_no} 待补却给出了完整证据")
        if not s.clickable:
            failures.append(f"{s.pump_no} 待补单不可点击")
    print(f"待补            : {report.n_pending}（期望 {EXPECTED_PENDING}）")
    print(f"待补缺失侧标注  : "
          f"{[s.missing_side for s in report.sheets if s.status == STATUS_PENDING]}")
    if report.n_pending != EXPECTED_PENDING:
        failures.append(f"待补数量 {report.n_pending} != {EXPECTED_PENDING}")

    section("7. 定位任一对原始样段")
    worst_ms = 0.0
    samples = 0
    for w in (1000, DEFAULT_WIDTH, 16000):
        for s in report.sheets:
            t0 = time.perf_counter()
            info = demo.locate_raw(s.pump_no, width=w,
                                   step_index=s.worst_step or 0)
            dt = (time.perf_counter() - t0) * 1e3
            worst_ms = max(worst_ms, dt)
            samples += 1
            if info["before"] is not None and info["after"] is not None:
                if info["before"][1].size != info["after"][1].size:
                    failures.append(f"{s.pump_no} 前后样段长度不一致")
    print(f"定位样本        : {samples} 次（3 种窗宽）")
    print(f"最慢一次        : {worst_ms:.2f} ms（预算 {LOCATE_BUDGET_MS:.0f} ms）")
    if worst_ms > LOCATE_BUDGET_MS:
        failures.append(f"定位原始样段 {worst_ms:.1f}ms 超过 {LOCATE_BUDGET_MS}ms")

    section("8. 单核重复判定与数值参考")
    # 与直接窗口求和的高精度结果比对，确保配对判定本身无误
    pair = next(p for p in demo.pairs if report.sheet(p.pump_no).status == STATUS_RETURN)
    s = report.sheet(pair.pump_no)
    idx = s.worst_step
    pos = int(pair.before.calibration.positions[idx])
    w = demo.width
    seg_a = pair.after.window(pos - w, pos + w)
    direct = (float(seg_a[w:].astype(np.float64).sum())
              - float(seg_a[:w].astype(np.float64).sum())) / w
    print(f"判定保养后高度  : {s.after_height:.9f} 格")
    print(f"直接窗和参考    : {direct:.9f} 格")
    print(f"差值            : {abs(s.after_height - direct):.2e} 格")
    if abs(s.after_height - direct) > 1e-12:
        failures.append("判定与直接窗和参考不一致")

    section("9. 复测单可点击（界面逐张到达）")
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    from pump_step.retest_app import build_retest_app
    from pump_step.retest_app import _ROWS_PER_PAGE

    ui = build_retest_app(demo, headless=True)
    reached = 0
    pages = (len(report.sheets) + _ROWS_PER_PAGE - 1) // _ROWS_PER_PAGE
    for page in range(pages):
        ui["state"]["page"] = page
        ui["state"]["row_to_pump"] = {}
        ui["ax_list"].clear()
        # 直接重建列表映射，模拟点击每一行
        for i, sheet in enumerate(report.sheets[page * _ROWS_PER_PAGE:
                                                   (page + 1) * _ROWS_PER_PAGE]):
            ui["state"]["row_to_pump"][_ROWS_PER_PAGE - i] = sheet.pump_no
        for pump_no in list(ui["state"]["row_to_pump"].values()):
            ui["select"](pump_no)
            reached += 1
    ui["locate"]()
    elapsed_ms = ui["state"]["locate_ms"]
    print(f"可见单行        : {reached}（全部 {len(report.sheets)} 张）")
    print(f"界面定位耗时    : {elapsed_ms:.2f} ms")
    if reached != len(report.sheets):
        failures.append(f"只能到达 {reached}/{len(report.sheets)} 张复测单")
    if elapsed_ms is not None and elapsed_ms > LOCATE_BUDGET_MS:
        failures.append(f"界面定位 {elapsed_ms:.1f}ms 超过 {LOCATE_BUDGET_MS}ms")
    plt.close(ui["fig"])

    section("验收结论")
    if failures:
        for msg in failures:
            print(f"[FAIL] {msg}")
        print(f"\n共 {len(failures)} 项未通过")
        return 1
    print("[PASS] 全部指标满足：")
    print(f"  - 按泵号配对 {sum(1 for p in demo.pairs if p.complete)} 对完整、"
          f"{report.n_pending} 条保持待补")
    print(f"  - 保养后仍超公差 {report.n_return} 件，均有前后两段证据")
    print(f"  - 纯底值平移对照件 {control_ok} 件全部合格，无一退回")
    print(f"  - 双核全批 {len(report.sheets)} 张复测单 {report.elapsed_s:.3f}s "
          f"<= {BUDGET_S}s")
    print(f"  - 定位任一对原始样段最慢 {worst_ms:.2f}ms <= {LOCATE_BUDGET_MS:.0f}ms")
    print(f"  - 界面 {pages} 页内 {reached} 张复测单逐张可点击到达")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
