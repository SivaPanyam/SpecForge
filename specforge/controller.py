"""Request-local adaptive policy and hardware admission."""
from collections import deque
from dataclasses import asdict, dataclass, field, replace
import json
from math import isfinite
from pathlib import Path
from typing import Literal

import psutil
import torch

from .kv_cache import kv_bytes
from .sampling import SamplingConfig
from .speculative import DRAFT_LENGTHS

Strategy = Literal["cached", "neural", "retrieval"]
Arm = tuple[Strategy, int]
CACHED: Arm = ("cached", 0)


def context_bucket(length: int) -> int:
    return 64 if length <= 64 else 512 if length <= 512 else 2048 if length <= 2048 else 2**31


@dataclass(frozen=True)
class HardwareSnapshot:
    rss: int
    host_available: int
    total: int | None = None
    free: int | None = None
    allocated: int | None = None
    reserved: int | None = None
    peak_allocated: int | None = None


def hardware(device: torch.device) -> HardwareSnapshot:
    rss, available = psutil.Process().memory_info().rss, psutil.virtual_memory().available
    if device.type == "cpu":
        return HardwareSnapshot(rss, available)
    free, total = torch.cuda.mem_get_info(device)
    return HardwareSnapshot(rss, available, total, free, torch.cuda.memory_allocated(device),
                            torch.cuda.memory_reserved(device), torch.cuda.max_memory_allocated(device))


@dataclass(frozen=True)
class MemoryProjection:
    device_bytes: int
    host_bytes: int


def projection(target, draft, end, slots, arm, *, target_resident=0, draft_resident=0):
    width = target.metadata.vocabulary_size
    # Include one live cache copy during concatenation and the post-forward capacity.
    device = 2 * kv_bytes(target.model, end) - kv_bytes(target.model, target_resident)
    device += slots * width * target.model.dtype.itemsize + width * 24
    host = 0
    if arm[0] == "neural":
        device += 2 * kv_bytes(draft.model, end) - kv_bytes(draft.model, draft_resident)
        device += max(slots, end if not draft_resident else 1) * width * draft.model.dtype.itemsize
        device += arm[1] * width * 8
    if arm[0] == "retrieval":
        # The index is already resident. Budget bounded candidate tuples and occurrence metadata.
        host = 256 * (128 + arm[1] * 40)
    return MemoryProjection(device, host)


@dataclass(frozen=True)
class PolicyConfig:
    lookaheads: tuple[int, ...] = DRAFT_LENGTHS
    reserve_bytes: int = 256 << 20
    exploration: bool = False
    min_observations: int = 3
    improvement: float = .10
    min_rounds: int = 2
    cooldown_tokens: int = 4
    transition_seconds: float = 0.
    telemetry_rounds: int = 128
    poll_rounds: int = 4
    conservative_bytes: int = 0
    memory_gating: bool = True

    def __post_init__(self):
        if (not self.lookaheads or any(type(i) is not int or i not in DRAFT_LENGTHS for i in self.lookaheads)
                or self.reserve_bytes < 0 or self.min_observations < 2
                or not 0 <= self.improvement < 1 or min(self.min_rounds, self.cooldown_tokens) < 0
                or not isfinite(self.transition_seconds) or self.transition_seconds < 0
                or not 1 <= self.telemetry_rounds <= 4096 or not 1 <= self.poll_rounds <= 128
                or self.conservative_bytes < 0):
            raise ValueError("invalid adaptive policy settings")


@dataclass(frozen=True)
class Estimate:
    count: int
    seconds: float
    committed: float
    draft: float = 0.
    lookup: float = 0.
    verify: float = 0.
    sync: float = 0.
    transition: float = 0.

    def __post_init__(self):
        if (type(self.count) is not int or self.count < 1 or self.committed <= 0 or
                any(not isfinite(value) or value < 0 for value in tuple(asdict(self).values())[1:])):
            raise ValueError("invalid calibration estimate")


@dataclass(frozen=True)
class Calibration:
    identity: str
    entries: tuple[tuple[int, Arm, Estimate], ...]

    def save(self, path: Path):
        with path.open("x", encoding="utf-8") as file:
            json.dump({"version": 1, "identity": self.identity, "estimates": [
                {"bucket": bucket, "strategy": arm[0], "length": arm[1], **asdict(estimate)}
                for bucket, arm, estimate in self.entries
            ]}, file, indent=2)

    @classmethod
    def load(cls, path: Path):
        if path.stat().st_size > 1 << 20:
            raise ValueError("calibration snapshot exceeds size limit")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1 or not isinstance(data["identity"], str):
            raise ValueError("unsupported calibration snapshot")
        entries = []
        for row in data["estimates"]:
            bucket, name, length = (row.pop(key) for key in ("bucket", "strategy", "length"))
            arm = (name, length)
            if (bucket not in (64, 512, 2048, 2**31) or
                    (arm != CACHED and (name not in ("neural", "retrieval") or length not in DRAFT_LENGTHS))):
                raise ValueError("invalid calibration arm or context bucket")
            entries.append((bucket, arm, Estimate(**row)))
        if len({(bucket, arm) for bucket, arm, _ in entries}) != len(entries):
            raise ValueError("duplicate calibration entries")
        return cls(data["identity"], tuple(entries))


@dataclass(frozen=True)
class StrategyChoice:
    arm: Arm
    reason: str
    predicted_seconds: float | None
    predicted_committed: float | None
    seconds_per_token: float | None
    memory: MemoryProjection
    evidence: int


@dataclass(frozen=True)
class RoundObservation:
    arm: Arm
    context: int
    requested: int
    committed: int
    accepted: int
    proposed: int
    draft: float
    lookup: float
    verify: float
    sync: float
    transition: float
    controller: float
    seconds: float
    hit: bool | None
    termination: str | None


@dataclass(frozen=True)
class Decision:
    id: int
    context: int
    remaining: int
    previous: Arm
    considered: tuple[StrategyChoice, ...]
    selected: StrategyChoice
    executed: Arm
    hardware: HardwareSnapshot | None
    fallback: str | None
    observed: RoundObservation
    prediction_error: float | None


@dataclass
class ControllerState:
    policy: PolicyConfig
    estimates: dict[tuple[int, Arm], Estimate]
    current: Arm = CACHED
    rounds: int = 0
    since_switch: int = 0
    last_switch: int = 0
    context: int = 0
    remaining: int = 0
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    recent: deque = field(init=False)
    switches: int = 0
    fallbacks: int = 0

    def __post_init__(self):
        self.recent = deque(maxlen=self.policy.telemetry_rounds)

    def choose(self, context, remaining, candidates, snapshot, device, *, training_arm=None):
        self.context, self.remaining = context, remaining
        p = self.policy
        bucket = context_bucket(context)
        host = snapshot.host_available if snapshot else p.conservative_bytes
        free = (snapshot.free if snapshot and device.type == "cuda" else host)
        choices = []
        for arm, memory in candidates.items():
            estimate = self.estimates.get((bucket, arm))
            change = arm != self.current
            use_soft_cap = arm != CACHED and snapshot and snapshot.total and p.memory_gating
            device_budget = min(free, snapshot.total // 2) if use_soft_cap else free
            working = memory.device_bytes + p.reserve_bytes
            if device.type == "cpu":
                working += memory.host_bytes
            fits = working <= device_budget and memory.host_bytes <= host
            confidence = estimate.count if estimate else 0
            tokens = min(remaining, estimate.committed) if estimate else None
            seconds = (estimate.seconds + (max(p.transition_seconds, estimate.transition)
                                          if change else 0.)) if estimate else None
            cost = seconds / tokens if tokens else None
            reason = "memory" if not fits else "measured" if confidence >= p.min_observations else "insufficient_evidence"
            choices.append(StrategyChoice(arm, reason, seconds, tokens, cost, memory, confidence))
        available = {choice.arm: choice for choice in choices if choice.reason != "memory"}
        if CACHED not in available:
            raise RuntimeError("adaptive cached fallback exceeds the measured memory budget")
        base = available[CACHED]
        current = available.get(self.current, base)
        if training_arm is not None:
            choice = available.get(training_arm, base)
            reason = "calibration" if choice.arm == training_arm else "calibration_fallback"
            return replace(choice, reason=reason), tuple(choices)
        if self.rounds == 0:
            return replace(base, reason="cold_start"), tuple(choices)
        if self.current not in available:
            return replace(base, reason="current_infeasible"), tuple(choices)
        gated = self.since_switch < p.min_rounds or context - self.last_switch < p.cooldown_tokens
        if gated:
            return replace(current, reason="hysteresis"), tuple(choices)
        if p.exploration:
            for choice in available.values():
                if choice.arm != CACHED and choice.evidence < p.min_observations:
                    return replace(choice, reason="explore"), tuple(choices)
        measured = [choice for choice in available.values() if choice.reason == "measured"]
        if base.reason != "measured":
            return replace(base, reason="insufficient_baseline_evidence"), tuple(choices)
        best = min(measured, key=lambda choice: (choice.seconds_per_token, choice.arm))
        if current.reason != "measured":
            return replace(base, reason="insufficient_current_evidence"), tuple(choices)
        if best.seconds_per_token < current.seconds_per_token * (1 - p.improvement):
            return replace(best, reason="predicted_improvement"), tuple(choices)
        return replace(current, reason="keep_current"), tuple(choices)

    def update(self, observation):
        key = (context_bucket(observation.context), observation.arm)
        old = self.estimates.get(key)
        weights = min(old.count, 7) if old else 0
        values = (max(0., observation.seconds - observation.transition), float(observation.committed),
                  observation.draft, observation.lookup, observation.verify, observation.sync,
                  observation.transition)
        if observation.committed:
            if old:
                previous = tuple(asdict(old).values())[1:]
                values = tuple((a * weights + b) / (weights + 1) for a, b in zip(previous, values))
            self.estimates[key] = Estimate((old.count if old else 0) + 1, *values)
        self.rounds += 1

    def switched(self, planned, context):
        if self.current[0] != planned[0]:
            self.last_switch, self.since_switch = context, 0
            self.switches += 1
        self.current = planned
        self.since_switch += 1
