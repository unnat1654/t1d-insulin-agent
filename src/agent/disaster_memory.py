"""
Disaster Memory — Phase 4.

Records near-miss and adverse glucose events (hypo/hyper) with their
context fingerprints so the RL agent can learn situation-specific
risk from past episodes.

Observation contribution: 6 features appended to the 22-dim Phase 1–3 vector,
yielding a 28-dim observation in Phase 4.

Context fingerprint (5 dims):
    [time_sin, time_cos, iob_norm, cob_norm, bg_trend_val]

Disaster outcomes:
    "severe_hypo"  — BG < 54 mg/dL
    "hypo"         — BG < 70 mg/dL
    "hyper"        — BG > 180 mg/dL
    "severe_hyper" — BG > 300 mg/dL
    "crash"        — episode terminated by simulator (BG extremes)

JSON persistence: one file per patient_id under a configurable directory.
"""

from __future__ import annotations

import json
import os
import numpy as np
from dataclasses import dataclass, asdict


# ── Constants ──────────────────────────────────────────────────────────────

FINGERPRINT_DIM: int = 5
DISASTER_OBS_DIM: int = 6


# ── Outcome classification helpers ────────────────────────────────────────

HYPO_OUTCOMES: frozenset[str] = frozenset({"severe_hypo", "hypo", "crash"})
HYPER_OUTCOMES: frozenset[str] = frozenset({"severe_hyper", "hyper"})
ALL_OUTCOMES: frozenset[str] = HYPO_OUTCOMES | HYPER_OUTCOMES


def classify_outcome(bg: float, crashed: bool = False) -> str | None:
    """
    Return outcome category string for a given BG, or None if no disaster.

    Args:
        bg:      Blood glucose (mg/dL).
        crashed: True if the simulator terminated the episode.

    Returns:
        Outcome string, or None if BG is within safe range (70–180).
    """
    if crashed:
        return "crash"
    if bg < 54.0:
        return "severe_hypo"
    if bg < 70.0:
        return "hypo"
    if bg > 300.0:
        return "severe_hyper"
    if bg > 180.0:
        return "hyper"
    return None


# ── DisasterEvent dataclass ────────────────────────────────────────────────

@dataclass
class DisasterEvent:
    """
    A single recorded adverse glucose event.

    Attributes:
        patient_id:      SimGlucose patient identifier.
        sim_time_min:    Simulation time when event was recorded (minutes).
        bg_at_disaster:  Blood glucose at event time (mg/dL).
        outcome:         Event category (see classify_outcome).
        context_fp:      5-dim context fingerprint as a plain list for JSON compat.
        episode_idx:     Integer index of the episode (incremented each reset).
    """

    patient_id: str
    sim_time_min: float
    bg_at_disaster: float
    outcome: str
    context_fp: list          # list[float], length FINGERPRINT_DIM
    episode_idx: int


# ── DisasterMemory class ───────────────────────────────────────────────────

class DisasterMemory:
    """
    Per-patient rolling memory of adverse glucose events.

    Usage::

        dm = DisasterMemory(patient_id="adolescent#001")
        fp = dm.make_context_fingerprint(sim_time_min, iob, cob, bg_trend)
        outcome = classify_outcome(bg, crashed=terminated)
        if outcome:
            dm.record(DisasterEvent(
                patient_id=..., sim_time_min=..., bg_at_disaster=bg,
                outcome=outcome, context_fp=fp.tolist(), episode_idx=ep,
            ))
        obs_feats = dm.get_obs_features(fp, current_episode_idx=ep)
    """

    DEFAULT_MAX_EVENTS: int = 500

    def __init__(self, patient_id: str, max_events: int = DEFAULT_MAX_EVENTS) -> None:
        self.patient_id = patient_id
        self.max_events = max_events
        self._events: list[DisasterEvent] = []

    # ── Recording ─────────────────────────────────────────────────────────

    def record(self, event: DisasterEvent) -> None:
        """Append event; trim to max_events (keep newest)."""
        self._events.append(event)
        if len(self._events) > self.max_events:
            self._events = self._events[-self.max_events:]

    def __len__(self) -> int:
        return len(self._events)

    # ── Query ─────────────────────────────────────────────────────────────

    @staticmethod
    def _similarity(fp: np.ndarray, event_fp: list) -> float:
        """L2-based similarity: 1 / (1 + ‖fp − event_fp‖). Range (0, 1]."""
        dist = float(np.linalg.norm(fp - np.asarray(event_fp, dtype=np.float32)))
        return 1.0 / (1.0 + dist)

    def query_nearest(
        self,
        fp: np.ndarray,
        outcome_filter: frozenset[str] | None = None,
        top_k: int = 3,
    ) -> list[DisasterEvent]:
        """
        Return the top_k most context-similar events.

        Args:
            fp:             5-dim query fingerprint.
            outcome_filter: If provided, restrict to events with matching outcome.
            top_k:          Maximum events to return.

        Returns:
            List of DisasterEvents sorted by descending similarity (may be empty).
        """
        pool = self._events
        if outcome_filter is not None:
            pool = [e for e in pool if e.outcome in outcome_filter]
        if not pool:
            return []
        ranked = sorted(pool, key=lambda e: -self._similarity(fp, e.context_fp))
        return ranked[:top_k]

    # ── Observation features ───────────────────────────────────────────────

    def get_obs_features(
        self,
        context_fp: np.ndarray,
        current_episode_idx: int = 0,
    ) -> np.ndarray:
        """
        Build 6 disaster-context features for the RL observation vector.

        Feature layout:
            0. max_sim_any       — max similarity to any recorded disaster ∈ [0, 1]
            1. max_sim_hypo      — max similarity to hypo-type disasters ∈ [0, 1]
            2. max_sim_hyper     — max similarity to hyper-type disasters ∈ [0, 1]
            3. recent_flag       — 1.0 if a disaster occurred in the previous episode
            4. hypo_fraction     — fraction of all disasters that are hypo-type ∈ [0, 1]
            5. total_events_norm — min(total_events / max_events, 1.0) ∈ [0, 1]

        All features are in [0, 1], so no additional normalisation needed.

        Args:
            context_fp:          5-dim current context fingerprint.
            current_episode_idx: Current episode index (0-based).

        Returns:
            Float32 array of shape (6,).
        """
        fp = np.asarray(context_fp, dtype=np.float32)
        features = np.zeros(DISASTER_OBS_DIM, dtype=np.float32)

        if not self._events:
            return features

        n_total = len(self._events)

        # 0. Max similarity to any disaster
        features[0] = float(
            max(self._similarity(fp, e.context_fp) for e in self._events)
        )

        # 1. Max similarity to hypo-type
        hypo_events = [e for e in self._events if e.outcome in HYPO_OUTCOMES]
        if hypo_events:
            features[1] = float(
                max(self._similarity(fp, e.context_fp) for e in hypo_events)
            )

        # 2. Max similarity to hyper-type
        hyper_events = [e for e in self._events if e.outcome in HYPER_OUTCOMES]
        if hyper_events:
            features[2] = float(
                max(self._similarity(fp, e.context_fp) for e in hyper_events)
            )

        # 3. Recent disaster flag — any event in the immediately preceding episode
        prev_ep_events = [
            e for e in self._events if e.episode_idx == current_episode_idx - 1
        ]
        features[3] = 1.0 if prev_ep_events else 0.0

        # 4. Hypo fraction
        features[4] = len(hypo_events) / n_total

        # 5. Memory fullness
        features[5] = min(n_total / self.max_events, 1.0)

        return features

    # ── Context fingerprint builder ────────────────────────────────────────

    @staticmethod
    def make_context_fingerprint(
        sim_time_min: float,
        iob: float,
        cob: float,
        bg_trend_val: float,
    ) -> np.ndarray:
        """
        Build a 5-dim context fingerprint from the current simulation state.

        Args:
            sim_time_min:  Current simulation time in minutes.
            iob:           Insulin on board (U).
            cob:           Carbs on board (g).
            bg_trend_val:  BG trend: -1.0 = falling, 0.0 = stable, +1.0 = rising.

        Returns:
            Float32 array of shape (5,).
        """
        hour = (sim_time_min / 60.0) % 24.0
        return np.array(
            [
                float(np.sin(2.0 * np.pi * hour / 24.0)),
                float(np.cos(2.0 * np.pi * hour / 24.0)),
                float(np.clip(iob / 10.0, 0.0, 2.0)),
                float(np.clip(cob / 100.0, 0.0, 1.0)),
                float(np.clip(bg_trend_val, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """
        Serialize memory to JSON.

        Args:
            path: Full file path (parent directories created automatically).
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        data = {
            "patient_id": self.patient_id,
            "max_events": self.max_events,
            "events": [asdict(e) for e in self._events],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "DisasterMemory":
        """
        Deserialize memory from JSON.

        Args:
            path: Full file path to the JSON file.

        Returns:
            Populated DisasterMemory instance.
        """
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        dm = cls(
            patient_id=data["patient_id"],
            max_events=data.get("max_events", cls.DEFAULT_MAX_EVENTS),
        )
        for ev in data.get("events", []):
            dm._events.append(DisasterEvent(**ev))
        return dm

    @classmethod
    def load_or_create(cls, path: str, patient_id: str, max_events: int = DEFAULT_MAX_EVENTS) -> "DisasterMemory":
        """
        Load from path if it exists, otherwise create a fresh instance.

        Args:
            path:       File path for persistence.
            patient_id: Patient identifier (used when creating fresh).
            max_events: Max events cap (used when creating fresh).

        Returns:
            DisasterMemory instance.
        """
        if os.path.isfile(path):
            return cls.load(path)
        return cls(patient_id=patient_id, max_events=max_events)
