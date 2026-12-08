"""示例泵启停波形生成。

布局（单位：采样点）：
- 全长 8,000,000，含 64 处台阶，起始 200,000，间距 120,000；
- 标称台阶 0.001 格，每处带不超过 4e-6 格的确定性偏差，启停交替正负；
- 全程叠加 sigma=1.2e-4 格的白噪声，台阶之间及首尾为长静段；
- 固定偏置 0.375 格加在整段信号上，台阶高度理论上与偏置无关。

标定信息只稀疏保存 64 个位置与高度，不常驻全长数组，以压低工作区。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

N_POINTS = 8_000_000
N_STEPS = 64
FIRST_STEP = 200_000
STEP_SPACING = 120_000
NOMINAL_STEP = 0.001
MAX_DEVIATION = 4e-6
NOISE_SIGMA = 0.00012
FIXED_OFFSET = 0.375
SEED = 20261208
HEAD_GUARD = FIRST_STEP
TAIL_GUARD = 200_000


@dataclass(frozen=True)
class DemoSignal:
    signal: np.ndarray          # 加偏置后的波形（主输入）
    baseline: np.ndarray        # 偏置前的同一信号，用于叠放对比
    positions: np.ndarray       # 64 个台阶索引
    heights: np.ndarray         # 64 个有符号标定台阶高度（格）
    offset: float
    noise_sigma: float

    @property
    def n(self) -> int:
        return self.signal.size

    def height_at(self, index: int) -> float:
        """返回该位置的标定台阶高度；非台阶位置为 0.0。"""
        idx = np.searchsorted(self.positions, index)
        if idx < self.positions.size and self.positions[idx] == index:
            return float(self.heights[idx])
        return 0.0

    def calibration_array(self) -> np.ndarray:
        """按需构造全长标定数组（调用方负责释放，不常驻本对象）。"""
        cal = np.zeros(self.n, dtype=np.float64)
        cal[self.positions] = self.heights
        return cal

    def fsum_reference(self, index: int, width: int) -> float:
        """以 math.fsum 高精度重算单个位置的台阶高度，作为独立参考。"""
        w = int(width)
        x = self.signal
        left = math.fsum(x[index - w : index].tolist())
        right = math.fsum(x[index : index + w].tolist())
        return (right - left) / w


def make_demo_signal(
    n: int = N_POINTS,
    n_steps: int = N_STEPS,
    *,
    nominal: float = NOMINAL_STEP,
    max_deviation: float = MAX_DEVIATION,
    noise_sigma: float = NOISE_SIGMA,
    offset: float = FIXED_OFFSET,
    seed: int = SEED,
) -> DemoSignal:
    rng = np.random.default_rng(seed)

    positions = np.arange(n_steps) * STEP_SPACING + FIRST_STEP
    if positions[0] < HEAD_GUARD or positions[-1] >= n - TAIL_GUARD:
        raise ValueError("首尾静段不足，请增大 n 或减少台阶数")
    if n_steps > 1 and np.diff(positions).min() < 2 * STEP_SPACING // 3:
        raise ValueError("台阶间距过密")

    deviations = rng.uniform(-max_deviation, max_deviation, n_steps)
    signs = np.where(np.arange(n_steps) % 2 == 0, 1.0, -1.0)
    heights = signs * (nominal + deviations)

    jumps = np.zeros(n, dtype=np.float64)
    jumps[positions] = heights
    np.cumsum(jumps, out=jumps)  # 复用 jumps 存放无噪声台阶基线

    baseline = rng.standard_normal(n, dtype=np.float64)
    baseline *= noise_sigma
    baseline += jumps
    del jumps

    signal = baseline + offset

    return DemoSignal(
        signal=signal,
        baseline=baseline,
        positions=positions,
        heights=heights,
        offset=float(offset),
        noise_sigma=float(noise_sigma),
    )
