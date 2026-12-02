"""Time-of-day fixed-time controller: one constant split per period.

Conventional pre-timed control with a time-of-day plan (e.g. off-peak, peak,
off-peak). The split never responds to traffic within a period. Revision
benchmark for Reviewer 1 (Q4b).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..parameters import SignalParams, SimParams, TimeOfDayFixedTimeControllerSpec
from .interface import BaseController, project_to_constraint


class TimeOfDayFixedTimeController(BaseController):
    name = "tod_fixed_time"

    def __init__(
        self,
        spec: TimeOfDayFixedTimeControllerSpec,
        signal: SignalParams,
        sim: SimParams,
    ):
        if len(spec.phi2) != len(spec.boundaries_min) + 1:
            raise ValueError("need one split per period: len(phi2) == len(boundaries)+1")
        self.spec = spec
        self.signal = signal
        self.sim = sim
        self._plans = [
            project_to_constraint(float(p), signal.phi_sat, signal.phi_min)
            for p in spec.phi2
        ]

    def period_of_step(self, k: int) -> int:
        minute = float(k) * self.sim.dt_min
        return int(np.searchsorted(np.asarray(self.spec.boundaries_min), minute, side="right"))

    def decide(self, queue_obs: Mapping[int, float], k: int) -> tuple[float, float]:
        return self._plans[self.period_of_step(k)]

    def snapshot(self) -> dict:
        return {"name": self.name, "phi2_plan": tuple(p for p, _ in self._plans)}
