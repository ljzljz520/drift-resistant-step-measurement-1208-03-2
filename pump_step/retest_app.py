"""保养复测单交互入口（matplotlib）。

左侧为全批复测单列表（分页、逐行可点击），右侧逐台叠看保养前后波形；
退回件列出前后两段原始样段证据，缺失一侧的复测单标记为待补并保持
可点击查看已有样本。
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, "/workspace/.pylibs")
import matplotlib

from .plotting import configure_fonts


def _has_display() -> bool:
    if os.environ.get("MPLBACKEND", "").lower() == "agg":
        return False
    display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if sys.platform != "darwin" and not display:
        return False
    return True


_STATUS_COLOR = {
    "PASS": "#2ca02c",
    "RETURN": "#d62728",
    "PENDING": "#7f7f7f",
}

_ROWS_PER_PAGE = 14


def build_retest_app(batch, *, headless: bool | None = None,
                     workers: int = 2, issue_date=None):
    if headless is None:
        headless = not _has_display()
    if headless:
        matplotlib.use("Agg", force=True)
    configure_fonts()
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button

    from .retest import build_retest_sheets, STATUS_RETURN, STATUS_PENDING

    report = build_retest_sheets(batch, workers=workers, issue_date=issue_date)

    fig = plt.figure(figsize=(14.0, 8.4))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[2.05, 4.8, 1.5], height_ratios=[3.2, 1.0],
        hspace=0.28, wspace=0.18,
    )
    ax_list = fig.add_subplot(gs[:, 0])
    ax_overlay = fig.add_subplot(gs[0, 1])
    ax_evidence = fig.add_subplot(gs[1, 1])
    ax_info = fig.add_subplot(gs[:, 2])
    ax_info.axis("off")

    state = {
        "page": 0,
        "selected": report.sheets[0].pump_no if report.sheets else None,
        "row_to_pump": {},
        "overlay_center": None,
        "locate_ms": None,
        "locate_window": None,
    }

    ax_overlay.set_xlabel("相对台阶位置（采样点）")
    ax_overlay.set_ylabel("幅度（格，以保养前台阶前窗均值为零点）")
    ax_overlay.grid(True, alpha=0.3)
    line_before, = ax_overlay.plot([], [], lw=0.8, color="#1f77b4",
                                   label="保养前")
    line_after, = ax_overlay.plot([], [], lw=0.8, color="#ff7f0e",
                                  alpha=0.9, label="保养后")
    step_v = ax_overlay.axvline(0, color="#444", lw=0.9, ls="--")
    ax_overlay.legend(loc="upper left", fontsize=8)

    ax_evidence.set_xlabel("原始样段窗口（采样点）")
    ax_evidence.set_ylabel("幅度（格）")
    ax_evidence.grid(True, alpha=0.3)
    ev_before, = ax_evidence.plot([], [], lw=0.7, color="#1f77b4")
    ev_after, = ax_evidence.plot([], [], lw=0.7, color="#ff7f0e", alpha=0.9)
    ev_mean_l, = ax_evidence.plot([], [], color="#1f77b4", lw=1.0, ls=":")
    ev_mean_r, = ax_evidence.plot([], [], color="#1f77b4", lw=1.0, ls=":")
    ev_mean_l2, = ax_evidence.plot([], [], color="#ff7f0e", lw=1.0, ls=":")
    ev_mean_r2, = ax_evidence.plot([], [], color="#ff7f0e", lw=1.0, ls=":")

    def _draw_list():
        ax_list.clear()
        ax_list.set_title("复测单（按泵号，逐行点击）", fontsize=10)
        ax_list.set_xticks([])
        ax_list.set_yticks([])
        sheets = report.sheets
        pages = max(1, (len(sheets) + _ROWS_PER_PAGE - 1) // _ROWS_PER_PAGE)
        state["page"] = min(state["page"], pages - 1)
        start = state["page"] * _ROWS_PER_PAGE
        visible = sheets[start:start + _ROWS_PER_PAGE]
        state["row_to_pump"].clear()
        for i, sheet in enumerate(visible):
            y = len(visible) - i
            color = _STATUS_COLOR.get(sheet.status, "#333")
            selected = sheet.pump_no == state["selected"]
            marker = "▶" if selected else " "
            label = (f"{marker} {sheet.sheet_no or '（待编号）':<15} "
                     f"{sheet.pump_no}  {sheet.status_label}")
            ax_list.text(0.02, y, label, va="center", ha="left",
                         fontsize=8.4, color=color,
                         transform=ax_list.get_yaxis_transform())
            state["row_to_pump"][round(y)] = sheet.pump_no
        ax_list.set_ylim(0, _ROWS_PER_PAGE + 2)
        ax_list.set_xlim(0, 1)
        ax_list.text(0.02, 0.35,
                     f"第 {state['page'] + 1}/{pages} 页   退回 {report.n_return}"
                     f" · 合格 {report.n_pass} · 待补 {report.n_pending}",
                     fontsize=8, color="#555", va="center",
                     transform=ax_list.get_xaxis_transform())

    def _select(pump_no: str):
        state["selected"] = pump_no
        sheet = report.sheet(pump_no)
        step_idx = sheet.worst_step if sheet.worst_step is not None else 0
        center = int(sheet.before.calibration.positions[step_idx]) if sheet.before \
            else int(sheet.after.calibration.positions[step_idx])
        state["overlay_center"] = center
        x, before, after, _ = batch.overlay(pump_no, center=center)
        if before is not None:
            line_before.set_data(x, before)
        else:
            line_before.set_data([], [])
        if after is not None:
            line_after.set_data(x, after)
        else:
            line_after.set_data([], [])
        ax_overlay.relim()
        ax_overlay.autoscale_view()
        step_v.set_xdata([0, 0])
        _draw_evidence(sheet, step_idx)
        _draw_info(sheet)
        _draw_list()
        fig.canvas.draw_idle()

    def _draw_evidence(sheet, step_idx):
        for ln in (ev_before, ev_after, ev_mean_l, ev_mean_r,
                   ev_mean_l2, ev_mean_r2):
            ln.set_data([], [])
        evs = [e for e in (sheet.evidence_before, sheet.evidence_after) if e]
        if not evs:
            ax_evidence.set_title("证据样段：无（合格或待补）", fontsize=8.5)
            return
        for ev, color, raw_line, mean_l, mean_r in (
            (sheet.evidence_before, "#1f77b4", ev_before, ev_mean_l, ev_mean_r),
            (sheet.evidence_after, "#ff7f0e", ev_after, ev_mean_l2, ev_mean_r2),
        ):
            if ev is None:
                continue
            a, b = ev.window
            xs = np.arange(a, b)
            mid = int(ev.step_position)
            raw_line.set_data(xs, ev.raw)
            raw_line.set_color(color)
            left_mean = float(ev.raw[:mid - a].mean())
            right_mean = float(ev.raw[mid - a:].mean())
            mean_l.set_data([a, mid], [left_mean, left_mean])
            mean_r.set_data([mid, b], [right_mean, right_mean])
            mean_l.set_color(color)
            mean_r.set_color(color)
        ax_evidence.set_title(
            f"退回证据：台阶 {evs[0].step_index} @ {evs[0].step_position}，"
            f"窗 [{evs[0].window[0]}, {evs[0].window[1]})",
            fontsize=8.5)
        ax_evidence.relim()
        ax_evidence.autoscale_view()

    def _draw_info(sheet):
        ax_info.clear()
        ax_info.axis("off")
        lines = [
            "复测单",
            "=" * 24,
            f"单号   : {sheet.sheet_no or '待编号'}",
            f"泵号   : {sheet.pump_no}",
            f"序列号 : {sheet.serial}",
            f"状态   : {sheet.status_label}",
            f"保养前 : {sheet.before.taken_at if sheet.before else '缺'}",
            f"保养后 : {sheet.after.taken_at if sheet.after else '缺'}",
        ]
        if sheet.status == STATUS_PENDING:
            missing = {"after": "保养后", "before": "保养前",
                       "unknown": "另一侧"}[sheet.missing_side or "unknown"]
            lines += ["", f"缺{missing}样本，保持待补。", sheet.note]
        else:
            lines += [
                "",
                f"重点台阶: {sheet.worst_step}",
                f"标称    : {sheet.nominal_height:+.6f} 格",
                f"保养前  : {sheet.before_height:+.6f} 格",
                f"保养后  : {sheet.after_height:+.6f} 格",
                f"前偏差  : {sheet.before_deviation:+.2e} 格",
                f"后偏差  : {sheet.after_deviation:+.2e} 格",
                f"检定公差: {report.tolerance:.1e} 格",
                "",
                sheet.note,
            ]
            if sheet.status == STATUS_RETURN:
                lines += ["", "证据样段：前后两段齐备"]
            else:
                lines += ["", "纯底值平移不影响台阶高度，结论合格。"]
        if state["locate_ms"] is not None:
            lines += ["", f"定位原始样段: {state['locate_ms']:.2f} ms",
                      f"窗口: [{state['locate_window'][0]}, "
                      f"{state['locate_window'][1]})"]
        ax_info.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
                     fontsize=8.6, transform=ax_info.transAxes)

    def _locate(_event=None):
        pump_no = state["selected"]
        if pump_no is None:
            return
        import time
        t0 = time.perf_counter()
        info = batch.locate_raw(pump_no, step_index=report.sheet(pump_no).worst_step)
        state["locate_ms"] = (time.perf_counter() - t0) * 1e3
        state["locate_window"] = info["window"]
        _draw_info(report.sheet(pump_no))
        fig.canvas.draw_idle()

    def _on_click(event):
        if event.inaxes is not ax_list or event.ydata is None:
            return
        pump_no = state["row_to_pump"].get(round(event.ydata))
        if pump_no is not None:
            _select(pump_no)

    def _page(delta):
        def fn(_event=None):
            state["page"] += delta
            _draw_list()
            fig.canvas.draw_idle()
        return fn

    fig.canvas.mpl_connect("button_press_event", _on_click)

    ax_prev = fig.add_axes([0.055, 0.02, 0.05, 0.035])
    ax_next = fig.add_axes([0.115, 0.02, 0.05, 0.035])
    ax_locate = fig.add_axes([0.36, 0.02, 0.12, 0.045])
    Button(ax_prev, "上一页").on_clicked(_page(-1))
    Button(ax_next, "下一页").on_clicked(_page(1))
    Button(ax_locate, "定位原始样段").on_clicked(_locate)

    _draw_list()
    if report.sheets:
        _select(report.sheets[0].pump_no)
    else:
        fig.canvas.draw_idle()

    return {
        "fig": fig,
        "ax_list": ax_list,
        "ax_overlay": ax_overlay,
        "ax_evidence": ax_evidence,
        "ax_info": ax_info,
        "batch": batch,
        "report": report,
        "state": state,
        "select": _select,
        "locate": _locate,
        "next_page": _page(1),
        "prev_page": _page(-1),
    }


def main():
    from .retest import make_demo_batch
    import matplotlib.pyplot as plt

    app = build_retest_app(make_demo_batch(), headless=False)
    plt.show()


if __name__ == "__main__":
    main()
