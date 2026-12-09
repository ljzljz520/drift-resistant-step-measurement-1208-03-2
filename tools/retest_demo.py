"""保养复测界面无头演示：导出复测单、证据与对照件截图。

运行：
    PYTHONPATH=/workspace python3 tools/retest_demo.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "/workspace/.pylibs")
sys.path.insert(0, "/workspace")

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from pump_step.retest import make_demo_batch
from pump_step.retest_app import build_retest_app


def main() -> int:
    out_dir = "/workspace/output"
    os.makedirs(out_dir, exist_ok=True)
    batch = make_demo_batch()
    app = build_retest_app(batch, headless=True)
    report = app["report"]
    fig = app["fig"]

    returns = report.return_pumps
    pendings = report.pending_pumps
    # 对照件：同序列号噪声、仅底值平移，取第一对
    control = next(p.pump_no for p in batch.pairs
                   if p.complete and getattr(p.before.source, "seed", None)
                   == getattr(p.after.source, "seed", None))

    app["select"](returns[0])
    app["locate"]()
    fig.savefig(f"{out_dir}/retest_sheet.png", dpi=130, bbox_inches="tight")
    print(f"saved {out_dir}/retest_sheet.png （退回件 {returns[0]}，"
          f"前后两段证据）")

    app["select"](pendings[0])
    fig.savefig(f"{out_dir}/retest_pending.png", dpi=130, bbox_inches="tight")
    print(f"saved {out_dir}/retest_pending.png （待补件 {pendings[0]}）")

    app["select"](control)
    fig.savefig(f"{out_dir}/retest_control.png", dpi=130, bbox_inches="tight")
    print(f"saved {out_dir}/retest_control.png （纯底值平移对照件 {control}）")

    print(f"复测单 {len(report.sheets)} 张："
          f"退回 {report.n_return} / 合格 {report.n_pass} / 待补 {report.n_pending}，"
          f"{report.elapsed_s:.3f} s")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
