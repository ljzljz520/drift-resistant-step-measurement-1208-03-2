"""无头演示：构建量测窗并导出截图，验证界面逻辑。

运行：
    PYTHONPATH=/workspace python3 tools/demo_headless.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/workspace/.pylibs")

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from pump_step.app import build_app


def main() -> int:
    out_dir = "/workspace/output"
    os.makedirs(out_dir, exist_ok=True)
    app = build_app(headless=True)
    demo = app["demo"]
    p = int(demo.positions[3])

    # 视图 1：局部台阶，圈选启停位置并读取高度
    app["set_view"](p - 6000, p + 6000)
    app["place_marker"](p)
    ax = app["ax_main"]
    ax.set_ylim(demo.signal[p - 6000:p + 6000].min() - 2e-4,
                demo.signal[p - 6000:p + 6000].max() + 2e-4)
    fig = app["fig"]
    fig.savefig(f"{out_dir}/step_measure.png", dpi=140,
                bbox_inches="tight")
    print(f"saved {out_dir}/step_measure.png （位置 {p}，"
          f"窗宽 {app['state']['width']}）")

    # 视图 2：切换到最宽窗宽，展示边缘不足一窗标注
    app["set_width"](16000)
    app["set_view"](0, 30000)
    app["place_marker"](5000)
    fig.savefig(f"{out_dir}/edge_flag.png", dpi=140, bbox_inches="tight")
    print(f"saved {out_dir}/edge_flag.png （边缘位置 5000 单独标出）")

    # 视图 3：自动圈选 64 处启停
    app["set_width"](1000)
    app["set_view"](0, demo.n - 1)
    app["auto_detect"]()
    fig.savefig(f"{out_dir}/auto_detect.png", dpi=140, bbox_inches="tight")
    print(f"saved {out_dir}/auto_detect.png （全场自动圈选）")

    # 视图 4：长静段特写，确认不显示阶跃
    q0, q1 = 20_000, 60_000
    app["set_view"](q0, q1)
    ax.set_ylim(demo.signal[q0:q1].min() - 1e-4,
                demo.signal[q0:q1].max() + 1e-4)
    fig.savefig(f"{out_dir}/quiet_section.png", dpi=140,
                bbox_inches="tight")
    print(f"saved {out_dir}/quiet_section.png （头部长静段特写）")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
