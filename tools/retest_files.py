"""把演示批次落盘为真实记录文件，再从文件接入复测。

每条记录在磁盘上是一维 float32 文件（千万点约 40MB），复测只读取
台阶附近的窗口，不整条映射进内存。用途：

    python3 tools/retest_files.py --out /tmp/pump_records --workers 2

会写出 96 条记录、重新读取并生成复测单，最后打印性能摘要。
"""

from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, "/workspace/.pylibs")
sys.path.insert(0, "/workspace")

import numpy as np

from pump_step.retest import (
    FileSource,
    PumpPair,
    RetestBatch,
    SampleRecord,
    make_demo_batch,
    build_retest_sheets,
)


def materialize(batch: RetestBatch, out_dir: str) -> RetestBatch:
    """把演示批次的合成记录写成 float32 文件，并换回 FileSource。"""
    import os

    os.makedirs(out_dir, exist_ok=True)
    pairs = []
    for pair in batch.pairs:
        recs = []
        for tag, rec in (("before", pair.before), ("after", pair.after)):
            if rec is None:
                recs.append(None)
                continue
            path = os.path.join(out_dir, f"{pair.pump_no}_{tag}.f32")
            if not os.path.exists(path):
                src = rec.source
                mm = np.memmap(path, dtype=np.float32, mode="w+",
                               shape=(src.n,))
                block = 1 << 20
                for a in range(0, src.n, block):
                    b = min(src.n, a + block)
                    mm[a:b] = src.window(a, b).astype(np.float32)
                mm.flush()
                del mm
            recs.append(SampleRecord(rec.pump_no, rec.serial, rec.taken_at,
                                     FileSource(path, "float32"),
                                     rec.calibration, rec.phase))
        pairs.append(PumpPair(pair.pump_no, pair.serial, recs[0], recs[1],
                              pair.missing_side))
    return RetestBatch(pairs, batch.calibration, batch.width,
                       batch.tolerance, batch.n_points)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/tmp/pump_records")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--budget", type=float, default=2.0)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    demo = make_demo_batch()
    files = materialize(demo, args.out)
    print(f"落盘 {sum(1 for _ in files.pairs)} 台泵的前后记录，"
          f"耗时 {time.perf_counter() - t0:.1f} s")

    report = build_retest_sheets(files, workers=args.workers,
                                 budget_s=args.budget)
    print(f"全批复测单 {len(report.sheets)} 张，"
          f"耗时 {report.elapsed_s:.3f} s（预算 {report.budget_s:.1f} s）")
    print(f"退回 {report.n_return} / 合格 {report.n_pass} / "
          f"待补 {report.n_pending}")
    for s in report.sheets:
        if s.status == "RETURN":
            assert s.evidence_before and s.evidence_after, s.pump_no
            print(f"  退回 {s.pump_no}/{s.serial}: 台阶 {s.worst_step} "
                  f"前 {s.before_deviation:+.2e} → 后 {s.after_deviation:+.2e} 格，"
                  f"证据窗 {s.evidence_before.window}")
    return 0 if report.within_budget else 1


if __name__ == "__main__":
    raise SystemExit(main())
