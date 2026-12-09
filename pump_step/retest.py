"""保养复测：按泵号配对前后记录、对照检定公差并签发复测单。

每台泵拥有一份保养前与一份保养后的千万点记录，两份记录序列号相同、
采集日期不同。记录按块确定性生成：任一采样窗口都可以在不物化整条
记录的前提下精确重建，因此全批复测只需读取各台阶附近的窗口，单对
原始样段的定位也只有两个窗口的合成开销。

检定只看台阶高度相对标称值的偏差：

    deviation = measured_step_height - nominal_step_height

台阶高度由左右两窗均值之差得到，固底值（整条记录上的常数偏置）自然
相消，所以“纯底值平移”的对照件不会被退回。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterable

import numpy as np

__all__ = [
    "ArraySource",
    "CALIBRATION_TOLERANCE",
    "EvidenceSegment",
    "FileSource",
    "PumpPair",
    "RetestBatch",
    "RetestReport",
    "RetestSheet",
    "SampleRecord",
    "StepCalibration",
    "SyntheticSource",
    "STATUS_LABELS",
    "STATUS_PASS",
    "STATUS_PENDING",
    "STATUS_RETURN",
    "build_retest_sheets",
    "default_calibration",
    "evaluate_pair",
    "issue_sheet_json",
    "make_demo_batch",
    "measure_steps",
    "pair_records",
]

N_POINTS = 10_000_000
STEP_FIRST = 200_000
STEP_SPACING = 120_000
N_STEPS = 64
NOMINAL_STEP = 0.001
NOISE_SIGMA = 1.2e-4
FIXED_OFFSET = 0.375
DEFAULT_WIDTH = 4000
CALIBRATION_TOLERANCE = 2e-5
NOISE_BLOCK = 2048

STATUS_PASS = "PASS"
STATUS_RETURN = "RETURN"
STATUS_PENDING = "PENDING"
STATUS_LABELS = {
    STATUS_PASS: "合格",
    STATUS_RETURN: "退回",
    STATUS_PENDING: "待补",
}


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value[:10])
    raise TypeError(f"无法识别的日期: {value!r}")


@dataclass(frozen=True)
class StepCalibration:
    """一台泵的台阶几何与标称高度（有符号，格）。"""

    positions: np.ndarray
    nominal: np.ndarray

    def __post_init__(self) -> None:
        pos = np.ascontiguousarray(self.positions, dtype=np.int64)
        nom = np.ascontiguousarray(self.nominal, dtype=np.float64)
        if pos.ndim != 1 or nom.shape != pos.shape:
            raise ValueError("positions 与 nominal 必须是等长一维数组")
        if pos.size == 0:
            raise ValueError("至少需要一个标定台阶")
        if np.any(np.diff(pos) <= 0):
            raise ValueError("台阶位置必须严格递增")
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "nominal", nom)

    def step(self, index: int) -> int:
        return int(self.positions[int(index)])


def default_calibration(n_steps: int = N_STEPS) -> StepCalibration:
    """与示例波形一致的 64 处交替正负台阶。"""
    positions = STEP_FIRST + np.arange(n_steps, dtype=np.int64) * STEP_SPACING
    signs = np.where(np.arange(n_steps) % 2 == 0, 1.0, -1.0)
    return StepCalibration(positions, signs * NOMINAL_STEP)


@dataclass
class SyntheticSource:
    """一条千万点记录的可复现定义。

    白噪声按固定块（``block`` 点）由 ``(seed, 块号)`` 派生，因此任意
    ``[a, b)`` 窗口都能独立重建，且与窗口边界无关。
    """

    seed: int
    floor: float
    n_points: int
    heights: np.ndarray
    positions: np.ndarray
    noise_sigma: float = NOISE_SIGMA
    block: int = NOISE_BLOCK
    _cum: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.heights = np.ascontiguousarray(self.heights, dtype=np.float64)
        self.positions = np.ascontiguousarray(self.positions, dtype=np.int64)
        if self.heights.shape != self.positions.shape:
            raise ValueError("heights 与 positions 必须等长")
        cum = np.empty(self.heights.size + 1, dtype=np.float64)
        cum[0] = 0.0
        np.cumsum(self.heights, out=cum[1:])
        self._cum = cum
        self.block = int(self.block)
        if self.block < 1:
            raise ValueError("block 必须为正")

    @property
    def n(self) -> int:
        return int(self.n_points)

    def window(self, a: int, b: int) -> np.ndarray:
        """返回 ``[a, b)`` 原始样段（float64）。"""
        n = self.n
        a = int(max(0, a))
        b = int(min(n, b))
        if a >= b:
            return np.empty(0, dtype=np.float64)

        out = np.empty(b - a, dtype=np.float64)
        first = a // self.block
        last = (b - 1) // self.block
        for bi in range(first, last + 1):
            s = bi * self.block
            e = min(s + self.block, n)
            rng = np.random.default_rng((int(self.seed), int(bi)))
            noise = rng.standard_normal(e - s)
            lo = max(a, s)
            hi = min(b, e)
            out[lo - a:hi - a] = noise[lo - s:hi - s]

        out *= self.noise_sigma
        out += self.floor

        k = int(np.searchsorted(self.positions, a, side="left"))
        if k and self._cum[k] != 0.0:
            out += float(self._cum[k])
        j = k
        m = self.positions.size
        while j < m and self.positions[j] < b:
            out[int(self.positions[j]) - a:] += float(self.heights[j])
            j += 1
        return out


@dataclass
class ArraySource:
    """已加载的一维记录（测试或外部数据接入用）。"""

    signal: np.ndarray

    def __post_init__(self) -> None:
        self.signal = np.ascontiguousarray(self.signal, dtype=np.float64)
        if self.signal.ndim != 1:
            raise ValueError("signal 必须是一维数组")

    @property
    def n(self) -> int:
        return int(self.signal.size)

    def window(self, a: int, b: int) -> np.ndarray:
        return np.asarray(self.signal[int(max(0, a)):int(min(self.n, b))],
                          dtype=np.float64)


@dataclass
class FileSource:
    """已落盘的一维记录；按窗口用 ``pread`` 读取，不整条映射。"""

    path: str
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.dtype = np.dtype(self.dtype)
        nbytes = os.path.getsize(self.path)
        if nbytes % self.dtype.itemsize:
            raise ValueError(f"{self.path} 大小不是 {self.dtype} 的整数倍")

    @property
    def n(self) -> int:
        return os.path.getsize(self.path) // self.dtype.itemsize

    def window(self, a: int, b: int) -> np.ndarray:
        n = self.n
        a = int(max(0, a))
        b = int(min(n, b))
        if a >= b:
            return np.empty(0, dtype=np.float64)
        with open(self.path, "rb") as f:
            f.seek(a * self.dtype.itemsize)
            raw = f.read((b - a) * self.dtype.itemsize)
        return np.frombuffer(raw, dtype=self.dtype, count=b - a).astype(np.float64)


@dataclass(frozen=True)
class SampleRecord:
    """一份样本：泵号、序列号、采集日期、原始样段来源与标定台阶。

    ``pump_no`` 用于配对；``serial`` 是同一台泵前后两份记录共有的序列号，
    配对后两边的序列号必须相同。
    """

    pump_no: str
    serial: str
    taken_at: date
    source: SyntheticSource | ArraySource | FileSource
    calibration: StepCalibration
    phase: str | None = None  # "before" / "after" / None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pump_no", str(self.pump_no))
        object.__setattr__(self, "serial", str(self.serial))
        object.__setattr__(self, "taken_at", _as_date(self.taken_at))

    @property
    def n_points(self) -> int:
        return self.source.n

    def window(self, a: int, b: int) -> np.ndarray:
        return self.source.window(a, b)


@dataclass(frozen=True)
class PumpPair:
    """按泵号配好的一对前后样本；缺一侧时对应字段为 None。"""

    pump_no: str
    serial: str
    before: SampleRecord | None
    after: SampleRecord | None
    missing_side: str | None = None

    @property
    def records(self) -> tuple[SampleRecord | None, SampleRecord | None]:
        return self.before, self.after

    @property
    def complete(self) -> bool:
        return self.before is not None and self.after is not None

    def calibration(self) -> StepCalibration:
        rec = self.before if self.before is not None else self.after
        if rec is None:
            raise ValueError("空对没有标定信息")
        return rec.calibration


def pair_records(records: Iterable[SampleRecord]) -> list[PumpPair]:
    """按泵号配对：较早日期为保养前，较晚日期为保养后。

    同一泵号下序列号必须一致；只有一个记录的对象保留为待补（缺一侧），
    不会丢弃。
    """
    grouped: dict[str, list[SampleRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.pump_no, []).append(rec)

    pairs: list[PumpPair] = []
    for pump_no, recs in grouped.items():
        if len(recs) >= 2:
            serials = {r.serial for r in recs}
            if len(serials) != 1:
                raise ValueError(
                    f"{pump_no} 前后记录序列号不一致: {sorted(serials)}")
            # 先按采集日期，再按显式 phase（同一天时的兜底）。
            ordered = sorted(
                recs,
                key=lambda r: (r.taken_at,
                               0 if r.phase == "before" else
                               2 if r.phase == "after" else 1),
            )
            before, after = ordered[0], ordered[-1]
            pairs.append(PumpPair(pump_no, recs[0].serial, before, after, None))
        else:
            rec = recs[0]
            missing = {"before": "after", "after": "before"}.get(
                rec.phase, "unknown")
            before = rec if rec.phase == "before" else None
            after = rec if rec.phase == "after" else None
            pairs.append(PumpPair(pump_no, rec.serial, before, after, missing))
    pairs.sort(key=lambda p: p.pump_no)
    return pairs


def measure_steps(record: SampleRecord, width: int) -> np.ndarray:
    """对每个标定台阶取左右各 ``width`` 点的均值差。"""
    cal = record.calibration
    n = record.n_points
    w = int(width)
    if not 0 < w < n:
        raise ValueError("width 必须满足 0 < width < n")
    out = np.empty(cal.positions.size, dtype=np.float64)
    for j, pos in enumerate(cal.positions):
        p = int(pos)
        if p - w < 0 or p + w > n:
            out[j] = np.nan
            continue
        seg = record.window(p - w, p + w)
        out[j] = (float(seg[w:].sum(dtype=np.float64))
                  - float(seg[:w].sum(dtype=np.float64))) / w
    return out


def _segments(record: SampleRecord, pos: int, width: int) -> tuple[int, int, np.ndarray]:
    n = record.n_points
    a = max(0, int(pos) - width)
    b = min(n, int(pos) + width)
    return a, b, record.window(a, b)


@dataclass
class EvidenceSegment:
    """一段可复核的原始样段证据。"""

    pump_no: str
    serial: str
    taken_at: date
    step_index: int
    step_position: int
    window: tuple[int, int]
    nominal_height: float
    measured_height: float
    deviation: float
    raw: np.ndarray = field(repr=False)

    def as_dict(self) -> dict:
        return {
            "pump_no": self.pump_no,
            "serial": self.serial,
            "date": self.taken_at.isoformat(),
            "step_index": self.step_index,
            "step_position": self.step_position,
            "window": list(self.window),
            "nominal_height": self.nominal_height,
            "measured_height": self.measured_height,
            "deviation": self.deviation,
            "n_points": int(self.raw.size),
        }


@dataclass
class RetestSheet:
    """一张已签发（或待补）的复测单。"""

    sheet_no: str
    pump_no: str
    serial: str
    status: str
    before: SampleRecord | None
    after: SampleRecord | None
    worst_step: int | None
    nominal_height: float | None
    before_height: float | None
    after_height: float | None
    before_deviation: float | None
    after_deviation: float | None
    evidence_before: EvidenceSegment | None
    evidence_after: EvidenceSegment | None
    missing_side: str | None
    note: str = ""

    @property
    def status_label(self) -> str:
        return STATUS_LABELS.get(self.status, self.status)

    @property
    def clickable(self) -> bool:
        return True

    def as_dict(self) -> dict:
        data = {
            "sheet_no": self.sheet_no,
            "pump_no": self.pump_no,
            "serial": self.serial,
            "status": self.status,
            "status_label": self.status_label,
            "worst_step": self.worst_step,
            "nominal_height": self.nominal_height,
            "before_height": self.before_height,
            "after_height": self.after_height,
            "before_deviation": self.before_deviation,
            "after_deviation": self.after_deviation,
            "missing_side": self.missing_side,
            "note": self.note,
            "before_date": self.before.taken_at.isoformat() if self.before else None,
            "after_date": self.after.taken_at.isoformat() if self.after else None,
            "evidence_before": self.evidence_before.as_dict() if self.evidence_before else None,
            "evidence_after": self.evidence_after.as_dict() if self.evidence_after else None,
        }
        return data


def evaluate_pair(
    pair: PumpPair,
    width: int = DEFAULT_WIDTH,
    tolerance: float = CALIBRATION_TOLERANCE,
) -> RetestSheet:
    """判定一对样本；这里只返回未编号的判定结果。"""
    missing = pair.missing_side
    if not pair.complete:
        available = pair.before if pair.before is not None else pair.after
        step_idx = 0
        nominal = float(pair.calibration().nominal[step_idx]) if available else None
        height = None
        if available is not None:
            heights = measure_steps(available, width)
            height = float(heights[step_idx])
        date_tag = {"before": "保养后", "after": "保养前", "unknown": "另一侧"}[missing or "unknown"]
        note = f"缺{date_tag}样本，待补"
        return RetestSheet(
            sheet_no="", pump_no=pair.pump_no, serial=pair.serial,
            status=STATUS_PENDING,
            before=pair.before, after=pair.after,
            worst_step=step_idx, nominal_height=nominal,
            before_height=height if pair.before is not None else None,
            after_height=height if pair.after is not None else None,
            before_deviation=None, after_deviation=None,
            evidence_before=None, evidence_after=None,
            missing_side=missing, note=note,
        )

    cal = pair.before.calibration
    if not np.array_equal(cal.positions, pair.after.calibration.positions):
        raise ValueError(f"{pair.pump_no} 前后标定台阶位置不一致")
    nominal = cal.nominal
    before_h = measure_steps(pair.before, width)
    after_h = measure_steps(pair.after, width)

    after_dev = after_h - nominal
    worst = int(np.argmax(np.abs(after_dev)))
    status = STATUS_RETURN if abs(float(after_dev[worst])) > float(tolerance) else STATUS_PASS

    evidence_before = evidence_after = None
    if status == STATUS_RETURN:
        pos = int(cal.positions[worst])
        a, b, raw_before = _segments(pair.before, pos, width)
        _, _, raw_after = _segments(pair.after, pos, width)
        evidence_before = EvidenceSegment(
            pump_no=pair.pump_no, serial=pair.serial,
            taken_at=pair.before.taken_at,
            step_index=worst, step_position=pos, window=(a, b),
            nominal_height=float(nominal[worst]),
            measured_height=float(before_h[worst]),
            deviation=float(before_h[worst] - nominal[worst]), raw=raw_before,
        )
        evidence_after = EvidenceSegment(
            pump_no=pair.pump_no, serial=pair.serial,
            taken_at=pair.after.taken_at,
            step_index=worst, step_position=pos, window=(a, b),
            nominal_height=float(nominal[worst]),
            measured_height=float(after_h[worst]),
            deviation=float(after_h[worst] - nominal[worst]), raw=raw_after,
        )
        note = (f"保养后台阶 {worst} 偏差 {after_dev[worst]:+.2e} 格，"
                f"超出检定公差 {tolerance:.1e} 格")
    else:
        note = "保养后各台阶均在检定公差内"

    return RetestSheet(
        sheet_no="", pump_no=pair.pump_no, serial=pair.serial, status=status,
        before=pair.before, after=pair.after,
        worst_step=worst, nominal_height=float(nominal[worst]),
        before_height=float(before_h[worst]), after_height=float(after_h[worst]),
        before_deviation=float(before_h[worst] - nominal[worst]),
        after_deviation=float(after_dev[worst]),
        evidence_before=evidence_before, evidence_after=evidence_after,
        missing_side=None, note=note,
    )


@dataclass
class RetestBatch:
    """一批按泵号配对后的复测对象。"""

    pairs: list[PumpPair]
    calibration: StepCalibration | None = None
    width: int = DEFAULT_WIDTH
    tolerance: float = CALIBRATION_TOLERANCE
    n_points: int = N_POINTS

    def __post_init__(self) -> None:
        self.pairs = list(self.pairs)
        self.width = int(self.width)
        self.tolerance = float(self.tolerance)
        if self.calibration is None and self.pairs:
            self.calibration = self.pairs[0].calibration()

    def pair(self, pump_no: str) -> PumpPair:
        for p in self.pairs:
            if p.pump_no == pump_no:
                return p
        raise KeyError(f"未知泵号: {pump_no}")

    @property
    def pump_nos(self) -> list[str]:
        return [p.pump_no for p in self.pairs]

    @property
    def n_pending(self) -> int:
        return sum(1 for p in self.pairs if not p.complete)

    def overlay(self, pump_no: str, *, center: int | None = None,
                half_span: int | None = None, max_points: int = 0):
        """返回用于逐台叠看的对齐后前后波形。

        两条波形都减去保养前记录在台阶左侧窗的均值（同一零点），固底值
        平移因此在图上如实显示；两窗均值差即台阶高度，平移不影响读数。
        """
        pair = self.pair(pump_no)
        rec = pair.before if pair.before is not None else pair.after
        if rec is None:
            raise ValueError(f"{pump_no} 没有可用样本")
        cal = rec.calibration
        if center is None:
            center = int(cal.positions[0])
        center = int(center)
        span = int(half_span if half_span is not None else max(4 * self.width, 8000))
        n = rec.n_points
        a = max(0, center - span)
        b = min(n, center + span)
        x = np.arange(a, b, dtype=np.int64) - center
        ref = pair.before if pair.before is not None else pair.after
        left = ref.window(center - self.width, center)
        zero = float(left.mean()) if left.size else 0.0
        traces = [side.window(a, b) - zero if side is not None else None
                  for side in (pair.before, pair.after)]
        before, after = traces
        if max_points and b - a > max_points:
            order = _decimate_indices(before, max_points)
            x = x[order]
            before = before[order]
            if after is not None:
                after = after[order]
        return x, before, after, center

    def locate_raw(self, pump_no: str, *, width: int | None = None,
                   step_index: int | None = None) -> dict:
        """快速定位一对原始样段；用于复测单点击复核。"""
        pair = self.pair(pump_no)
        w = int(width if width is not None else self.width)
        cal = pair.calibration()
        if step_index is None:
            step_index = 0
        idx = int(step_index)
        pos = int(cal.positions[idx])
        a = max(0, pos - w)
        b = min(pair.before.n_points if pair.before else pair.after.n_points, pos + w)
        out = {"pump_no": pump_no, "serial": pair.serial,
               "step_index": idx, "step_position": pos,
               "window": (a, b), "before": None, "after": None}
        if pair.before is not None:
            seg = pair.before.window(a, b)
            out["before"] = (float((seg[w:].sum(dtype=np.float64)
                                   - seg[:w].sum(dtype=np.float64)) / w), seg)
        if pair.after is not None:
            seg = pair.after.window(a, b)
            out["after"] = (float((seg[w:].sum(dtype=np.float64)
                                  - seg[:w].sum(dtype=np.float64)) / w), seg)
        return out


def _decimate_indices(y: np.ndarray, max_points: int) -> np.ndarray:
    """min/max 抽稀的索引序列，保持前后波形使用同一组索引。"""
    n = y.size
    if n <= max_points:
        return np.arange(n, dtype=np.int64)
    usable = (n // max_points) * max_points
    bins = y[:usable].reshape(max_points, -1)
    lo = bins.argmin(axis=1)
    hi = bins.argmax(axis=1)
    base = np.arange(max_points) * bins.shape[1]
    order = np.empty(2 * max_points, dtype=np.int64)
    order[0::2] = base + lo
    order[1::2] = base + hi
    order.sort(kind="stable")
    return order


@dataclass
class RetestReport:
    sheets: list[RetestSheet]
    elapsed_s: float
    budget_s: float
    width: int
    tolerance: float

    @property
    def within_budget(self) -> bool:
        return self.elapsed_s <= self.budget_s

    @property
    def n_return(self) -> int:
        return sum(1 for s in self.sheets if s.status == STATUS_RETURN)

    @property
    def n_pass(self) -> int:
        return sum(1 for s in self.sheets if s.status == STATUS_PASS)

    @property
    def n_pending(self) -> int:
        return sum(1 for s in self.sheets if s.status == STATUS_PENDING)

    @property
    def return_pumps(self) -> list[str]:
        return [s.pump_no for s in self.sheets if s.status == STATUS_RETURN]

    @property
    def pending_pumps(self) -> list[str]:
        return [s.pump_no for s in self.sheets if s.status == STATUS_PENDING]

    def sheet(self, pump_no: str) -> RetestSheet:
        for s in self.sheets:
            if s.pump_no == pump_no:
                return s
        raise KeyError(f"未知泵号: {pump_no}")


def _eval_task(args):
    pair, width, tolerance = args
    return evaluate_pair(pair, width, tolerance)


def build_retest_sheets(
    batch: RetestBatch,
    *,
    width: int | None = None,
    tolerance: float | None = None,
    workers: int = 2,
    budget_s: float = 2.0,
    issue_date: date | None = None,
) -> RetestReport:
    """全批生成可点击的复测单，并在双核预算内完成。

    ``workers`` > 1 时用 fork 进程池并行判定；每张单只保存判定值与
    退回复核所需的原始样段，生成阶段不物化千万点整条记录。
    """
    w = int(width if width is not None else batch.width)
    tol = float(tolerance if tolerance is not None else batch.tolerance)
    t0 = time.perf_counter()

    tasks = [(p, w, tol) for p in batch.pairs]
    if workers and workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=int(workers)) as pool:
            sheets = pool.map(_eval_task, tasks, chunksize=4)
    else:
        sheets = [_eval_task(t) for t in tasks]

    issued = issue_date or date.today()
    sheets.sort(key=lambda s: s.pump_no)
    for i, sheet in enumerate(sheets, 1):
        sheet.sheet_no = f"RS-{issued:%Y%m%d}-{i:04d}"
    elapsed = time.perf_counter() - t0
    return RetestReport(sheets, elapsed, float(budget_s), w, tol)


def make_demo_batch(
    *,
    n_points: int = N_POINTS,
    width: int = DEFAULT_WIDTH,
    tolerance: float = CALIBRATION_TOLERANCE,
) -> RetestBatch:
    """构造演示批次：48 对完整样本 + 6 件缺一侧样本。

    每台泵的两份记录序列号相同（``SN-xxxx``）、采集日期不同；泵号
    ``PB-xxxx`` 用于配对。其中 9 件保养后仍超差（RETURN，前后两段
    证据齐备），7 件为纯底值平移对照（前后记录仅在常数偏置上不同，
    不得退回）。
    """
    cal = default_calibration()
    n_fail = 9
    n_control = 7
    pairs: list[PumpPair] = []

    def heights_for(pump: int) -> np.ndarray:
        rng = np.random.default_rng(7000 + pump)
        dev = rng.uniform(-4e-6, 4e-6, N_STEPS)
        return np.where(np.arange(N_STEPS) % 2 == 0, 1.0, -1.0) * (
            NOMINAL_STEP + dev)

    fail_steps = [3, 8, 13, 19, 25, 31, 37, 44, 52]
    before_day = date(2026, 9, 1)
    after_day = date(2026, 11, 10)

    complete = n_fail + n_control + 32
    for i in range(complete):
        pump_no = f"PB-{101 + i:04d}"
        serial = f"SN-{38000 + i:05d}"
        before_h = heights_for(i)
        after_h = before_h.copy()
        control = n_fail <= i < n_fail + n_control
        if i < n_fail:
            step = fail_steps[i]
            sign = np.sign(before_h[step])
            extra_before = tolerance * (2.0 + 0.4 * i)
            extra_after = tolerance * (2.5 + 0.5 * i)
            before_h[step] = sign * (NOMINAL_STEP + extra_before)
            after_h[step] = sign * (NOMINAL_STEP + extra_after)
            after_seed = 90_000 + 11 * i
            floor_before = FIXED_OFFSET
            floor_after = FIXED_OFFSET
        elif control:
            after_seed = 90_000 + 11 * i  # 与保养前同噪声，仅底值平移
            floor_before = FIXED_OFFSET
            floor_after = FIXED_OFFSET + 0.002 + 0.0003 * (i - n_fail)
        else:
            after_seed = 93_000 + 11 * i
            floor_before = FIXED_OFFSET
            floor_after = FIXED_OFFSET
        before_seed = 90_000 + 11 * i if control else 87_000 + 11 * i
        before = SampleRecord(
            pump_no, serial, before_day, SyntheticSource(
                before_seed, floor_before, n_points, before_h, cal.positions),
            cal, phase="before")
        after = SampleRecord(
            pump_no, serial, after_day, SyntheticSource(
                after_seed, floor_after, n_points, after_h, cal.positions),
            cal, phase="after")
        pairs.append(PumpPair(pump_no, serial, before, after, None))

    missing_count = 6
    for i in range(missing_count):
        pump_no = f"PB-{101 + complete + i:04d}"
        serial = f"SN-{38000 + complete + i:05d}"
        h = heights_for(complete + i)
        seed = 96_000 + 11 * i
        missing_after = i < 3
        if missing_after:
            rec = SampleRecord(pump_no, serial, before_day, SyntheticSource(
                seed, FIXED_OFFSET, n_points, h, cal.positions),
                cal, phase="before")
            pairs.append(PumpPair(pump_no, serial, rec, None, "after"))
        else:
            rec = SampleRecord(pump_no, serial, after_day, SyntheticSource(
                seed, FIXED_OFFSET, n_points, h, cal.positions),
                cal, phase="after")
            pairs.append(PumpPair(pump_no, serial, None, rec, "before"))

    pairs.sort(key=lambda p: p.pump_no)
    return RetestBatch(pairs, cal, width, tolerance, n_points)


def issue_sheet_json(sheet: RetestSheet, out_dir: str) -> str:
    """把一张复测单落盘为可点击复核的 JSON（含证据元数据）。"""
    import json
    import os

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{sheet.sheet_no}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sheet.as_dict(), f, ensure_ascii=False, indent=2)
    return path
