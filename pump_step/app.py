"""泵启停波形局部台阶量测窗（matplotlib 交互界面）。

功能：
- 同一信号加固定偏置前后两条波形叠放；
- 圈选（SpanSelector）或点击启停位置，读取相对基线的台阶高度；
- 三种单侧窗宽切换，边缘不足一窗的位置单独阴影标出且拒绝量测；
- 顶部总览条显示当前局部视口在全场的位置。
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


def _decimate(x: np.ndarray, y: np.ndarray, max_points: int):
    """min/max 抽稀，保证静段与微台阶在缩放下仍可见。"""
    n = y.size
    if n <= max_points:
        return x, y
    usable = (n // max_points) * max_points
    bins = y[:usable].reshape(max_points, -1)
    lo_idx = bins.argmin(axis=1)
    hi_idx = bins.argmax(axis=1)
    base = np.arange(max_points) * bins.shape[1]
    order = np.empty(2 * max_points, dtype=np.int64)
    order[0::2] = base + lo_idx
    order[1::2] = base + hi_idx
    order.sort(kind="stable")
    return x[order], y[order]


def build_app(demo=None, *, headless: bool | None = None):
    if headless is None:
        headless = not _has_display()
    if headless:
        matplotlib.use("Agg", force=True)
    configure_fonts()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.widgets import Button, RadioButtons, SpanSelector

    from .engine import (
        DEFAULT_WIDTHS,
        detect_steps,
        edge_ranges,
        is_edge,
        measure_height,
        measure_window,
        single_thread,
    )
    from .generator import make_demo_signal

    if demo is None:
        demo = make_demo_signal()
    n = demo.n

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[0.9, 4.2, 1.0], width_ratios=[5, 1.4],
        hspace=0.32, wspace=0.12,
    )
    ax_overview = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.axis("off")

    idx = np.arange(n)
    xov, yov = _decimate(idx, demo.signal, 4000)
    ax_overview.plot(xov, yov, lw=0.4, color="#444")
    ax_overview.set_title("全场总览（抽稀显示）", fontsize=10)
    ax_overview.set_yticks([])
    view_rect = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)],
                        transform=ax_overview.get_xaxis_transform(),
                        color="#d62728", alpha=0.18)
    ax_overview.add_patch(view_rect)

    line_off, = ax_main.plot([], [], lw=0.8, color="#1f77b4",
                             label="加偏置波形")
    line_base, = ax_main.plot([], [], lw=0.8, color="#ff7f0e", alpha=0.85,
                              label="偏置前波形（叠放）")
    edge_poly = Polygon([(0, 0), (0, 1), (0, 1), (0, 0)],
                        transform=ax_main.get_xaxis_transform(),
                        color="#7f7f7f", alpha=0.18,
                        label="边缘（不足一窗）")
    ax_main.add_patch(edge_poly)
    step_markers, = ax_main.plot([], [], "k^", ms=7,
                                 label="圈选启停位置")
    cursor_v = ax_main.axvline(0, color="#d62728", lw=1.1, ls="--")
    level_l = ax_main.axhline(0, color="#2ca02c", lw=1.0, ls=":")
    level_r = ax_main.axhline(0, color="#9467bd", lw=1.0, ls=":")
    ax_main.set_xlabel("采样点")
    ax_main.set_ylabel("幅度（格）")
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(loc="upper right", fontsize=8, ncol=2)

    state = {
        "width": DEFAULT_WIDTHS[0],
        "picked": [],
        "out": np.full(n, np.nan, dtype=np.float64),
        "show_baseline": True,
        "threshold": 3e-4,
    }

    def refresh_heights():
        with single_thread():
            state["out"] = measure_window(
                demo.signal, state["width"], out=state["out"]
            )

    def paint_edges():
        (l0, l1), (r0, r1) = edge_ranges(n, state["width"])
        xlim = ax_main.get_xlim()
        verts = []
        for a, b in ((l0, l1), (r0, r1)):
            if a < xlim[1] and b > xlim[0]:
                verts += [(a, 0), (a, 1), (b, 1), (b, 0)]
        if verts:
            edge_poly.set_xy(np.array(verts, dtype=float))
            edge_poly.set_visible(True)
        else:
            edge_poly.set_visible(False)

    def update_view():
        x0, x1 = (int(round(v)) for v in ax_main.get_xlim())
        x0 = max(0, min(x0, n - 2))
        x1 = max(x0 + 2, min(x1, n))
        sx = idx[x0:x1]
        px, py = _decimate(sx, demo.signal[x0:x1], 4000)
        line_off.set_data(px, py)
        bx, by = _decimate(sx, demo.baseline[x0:x1], 4000)
        line_base.set_data(bx, by)
        line_base.set_visible(state["show_baseline"])
        view_rect.set_xy(np.array([[x0, 0], [x0, 1], [x1, 1], [x1, 0]],
                                  dtype=float))
        paint_edges()
        ax_main.relim()
        ax_main.autoscale_view(scalex=False, scaley=True)
        fig.canvas.draw_idle()

    def _info_text(body: str):
        ax_info.clear()
        ax_info.axis("off")
        ax_info.text(0.02, 0.98, body, va="top", ha="left",
                     fontsize=9.5,
                     transform=ax_info.transAxes)

    def place_marker(i: int):
        i = int(i)
        state["picked"].append(i)
        step_markers.set_data(
            state["picked"], [demo.signal[k] for k in state["picked"]]
        )
        cursor_v.set_xdata([i, i])
        if is_edge(i, n, state["width"]):
            w = state["width"]
            _info_text(
                "局部台阶量测\n"
                "==============\n"
                f"位置 i       : {i}\n"
                f"单侧窗宽 w   : {w} 点\n\n"
                "该位置不足一窗，\n属于边缘区域，\n不进行台阶量测。\n\n"
                f"左边缘: [0, {w})\n右边缘: [{n-w}, {n})"
            )
            return
        h, _ = measure_height(demo.signal, i, state["width"])
        w = state["width"]
        left_mean = demo.signal[i - w:i].mean()
        right_mean = demo.signal[i:i + w].mean()
        level_l.set_ydata([left_mean, left_mean])
        level_r.set_ydata([right_mean, right_mean])
        cal = demo.height_at(i)
        cal_txt = f"{cal:+.6f}" if cal != 0 else "（无标定台阶）"
        err_txt = f"{h - cal:+.2e}" if cal != 0 else "—"
        _info_text(
            "局部台阶量测\n"
            "==============\n"
            f"位置 i       : {i}\n"
            f"单侧窗宽 w   : {w} 点\n"
            f"左窗均值     : {left_mean:+.6f} 格\n"
            f"右窗均值     : {right_mean:+.6f} 格\n"
            f"台阶高度 h   : {h:+.6f} 格\n"
            f"标定高度     : {cal_txt}\n"
            f"与标定之差   : {err_txt}\n"
            f"左窗范围     : [{i-w}, {i})\n"
            f"右窗范围     : [{i}, {i+w})\n"
            f"固定偏置     : {demo.offset:+.3f} 格（相消）"
        )

    def on_pick(event):
        if event.inaxes is not ax_main or event.button != 1:
            return
        i = int(round(event.xdata))
        if 0 <= i < n:
            place_marker(i)

    def on_span(xmin, xmax):
        i = max(0, min(n - 1, int(round((xmin + xmax) / 2.0))))
        place_marker(i)

    def on_xlim(_ax):
        update_view()

    def auto_detect(_event=None):
        picks = detect_steps(state["out"], state["width"], state["threshold"])
        state["picked"] = picks.tolist()
        step_markers.set_data(
            state["picked"], [demo.signal[k] for k in state["picked"]]
        )
        lines = [f"自动圈选 {picks.size} 处（阈值 {state['threshold']:.0e}）"]
        errs = [abs(state["out"][k] - demo.height_at(k))
                for k in picks if demo.height_at(k) != 0]
        if errs:
            lines.append(f"最大标定偏差: {max(errs):.2e} 格")
            lines.append(f"命中标定台阶: {len(errs)}/64")
        _info_text("圈选结果\n======\n" + "\n".join(lines))

    def clear_markers(_event=None):
        state["picked"].clear()
        step_markers.set_data([], [])

    def reset_view(_event=None):
        ax_main.set_xlim(0, min(600_000, n - 1))

    def toggle_baseline(_event=None):
        state["show_baseline"] = not state["show_baseline"]
        line_base.set_visible(state["show_baseline"])
        update_view()

    def on_radio(label):
        state["width"] = int(label)
        clear_markers()
        refresh_heights()
        update_view()

    SpanSelector(
        ax_main, on_span, "horizontal", useblit=True,
        props=dict(alpha=0.25, facecolor="#2ca02c", edgecolor="#2ca02c"),
        interactive=False, drag_from_anywhere=True,
    )
    fig.canvas.mpl_connect("button_press_event", on_pick)
    ax_main.callbacks.connect("xlim_changed", on_xlim)

    ax_radio = fig.add_axes([0.30, 0.03, 0.12, 0.10])
    radio = RadioButtons(ax_radio, [str(w) for w in DEFAULT_WIDTHS],
                         active=0)
    radio.on_clicked(on_radio)

    def _button(x, w, text, fn):
        axb = fig.add_axes([x, 0.045, w, 0.055])
        b = Button(axb, text)
        b.on_clicked(fn)
        return b

    _button(0.45, 0.10, "自动圈选启停", auto_detect)
    _button(0.56, 0.08, "清除标记", clear_markers)
    _button(0.65, 0.08, "复位视口", reset_view)
    _button(0.74, 0.10, "切换叠放", toggle_baseline)

    ax_main.set_xlim(0, min(600_000, n - 1))
    refresh_heights()
    update_view()

    return {
        "fig": fig,
        "ax_main": ax_main,
        "ax_overview": ax_overview,
        "demo": demo,
        "state": state,
        "place_marker": place_marker,
        "auto_detect": auto_detect,
        "set_width": lambda w: on_radio(str(w)),
        "set_view": lambda a, b: ax_main.set_xlim(a, b),
    }


def main():
    app = build_app()
    import matplotlib.pyplot as plt

    plt.show()


if __name__ == "__main__":
    main()
