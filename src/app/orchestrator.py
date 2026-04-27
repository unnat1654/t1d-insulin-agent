"""Phase 4 orchestrator for coordinating RL and LLM control loops."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable

from src.shared.context import SharedContext
from src.shared.types import BGTrend


@dataclass
class OrchestratorStep:
    time_min: float
    bg: float
    cgm: float
    iob: float
    reward: float
    terminated: bool
    truncated: bool


class HybridClosedLoopOrchestrator:
    """
    Coordinate high-frequency RL loop and low-frequency LLM loop.

    RL loop runs each environment step.
    LLM loop can be triggered by scheduled user messages and optional periodic
    prompts.
    """

    def __init__(
        self,
        env,
        rl_model,
        llm_agent=None,
        shared_context: SharedContext | None = None,
        llm_interval_min: float = 60.0,
    ):
        self.env = env
        self.model = rl_model
        self.llm_agent = llm_agent
        self.context = shared_context or SharedContext()

        self._sample_time = getattr(env, "_sample_time", 5)
        self._llm_interval_steps = max(1, int(round(llm_interval_min / max(self._sample_time, 1))))
        self._step_count = 0
        self._event_idx = 0

        self._history_window_len = int(max(1, 24 * 60 / max(self._sample_time, 1)))
        self._bg_window = deque(maxlen=self._history_window_len)
        self._ltm_cgm_window = deque(maxlen=self._history_window_len)
        self._ltm_basal_window = deque(maxlen=self._history_window_len)
        self._prev_bg = None

    def _update_context_from_env_info(self, info: dict):
        bg = float(info.get("bg", self.context.current_bg))
        iob = float(info.get("iob", self.context.iob))
        self.context.current_bg = bg
        self.context.iob = iob

        if self._prev_bg is not None:
            delta = bg - self._prev_bg
            if delta > 3.0:
                self.context.bg_trend = BGTrend.RISING
            elif delta < -3.0:
                self.context.bg_trend = BGTrend.FALLING
            else:
                self.context.bg_trend = BGTrend.STABLE
        self._prev_bg = bg

        self._bg_window.append(bg)
        self._ltm_cgm_window.append(float(info.get("cgm", bg)))
        self._ltm_basal_window.append(float(info.get("basal_delivered_units", 0.0)))
        if self._bg_window:
            arr = list(self._bg_window)
            self.context.time_in_range_24h = sum(70 <= x <= 180 for x in arr) / len(arr)
            self.context.recent_hypo_events = int(sum(x < 70 for x in arr))
            self.context.recent_hyper_events = int(sum(x > 180 for x in arr))

    def _process_user_events(self, time_min: float, user_events: list[dict]):
        if not self.llm_agent or not user_events:
            return
        while self._event_idx < len(user_events):
            event = user_events[self._event_idx]
            event_time = float(event.get("time_min", 0.0))
            if event_time > time_min:
                break
            user_text = str(event.get("text", "")).strip()
            if user_text:
                self.llm_agent.process_user_input(user_text, self.context)
            self._event_idx += 1

    def reset(self, seed: int | None = None):
        obs, info = self.env.reset(seed=seed)
        self._step_count = 0
        self._event_idx = 0
        self._prev_bg = None

        if (
            self._ltm_cgm_window
            and hasattr(self.env, "set_long_term_history")
        ):
            self.env.set_long_term_history(
                list(self._ltm_cgm_window),
                list(self._ltm_basal_window),
            )
            if hasattr(self.env, "feature_engineer"):
                obs = self.env.feature_engineer.build_observation(
                    simulation_time_min=float(getattr(self.env, "_sim_time_min", 0.0)),
                    episode_length_min=float(getattr(self.env, "episode_length_min", 2880.0)),
                )
        self._update_context_from_env_info(info)
        return obs, info

    def run_episode(
        self,
        max_steps: int | None = None,
        deterministic: bool = True,
        user_events: list[dict] | None = None,
        periodic_prompt_fn: Callable[[SharedContext, float], str | None] | None = None,
        realtime_event_fn: Callable[[SharedContext, float], list[dict] | None] | None = None,
        step_callback: Callable[[OrchestratorStep, SharedContext], None] | None = None,
        stop_condition_fn: Callable[[SharedContext, float], bool] | None = None,
    ) -> dict:
        obs, info = self.reset()
        done = False
        user_events = sorted(user_events or [], key=lambda x: float(x.get("time_min", 0.0)))

        trajectory: list[OrchestratorStep] = []
        llm_messages_processed = 0

        while not done:
            current_time = float(getattr(self.env, "_sim_time_min", self._step_count * self._sample_time))

            if realtime_event_fn is not None:
                incoming = realtime_event_fn(self.context, current_time) or []
                if incoming:
                    for event in incoming:
                        try:
                            event_time = float(event.get("time_min", current_time))
                            text = str(event.get("text", "")).strip()
                        except Exception:
                            continue
                        if text:
                            user_events.append({"time_min": event_time, "text": text})
                    user_events.sort(key=lambda x: float(x.get("time_min", 0.0)))

            # Event-driven LLM updates
            prev_idx = self._event_idx
            self._process_user_events(current_time, user_events)
            llm_messages_processed += self._event_idx - prev_idx

            # Optional periodic LLM updates
            if (
                self.llm_agent is not None
                and periodic_prompt_fn is not None
                and self._step_count % self._llm_interval_steps == 0
            ):
                periodic_text = periodic_prompt_fn(self.context, current_time)
                if periodic_text:
                    self.llm_agent.process_user_input(periodic_text, self.context)
                    llm_messages_processed += 1

            # Apply latest LLM-derived context to RL environment
            if hasattr(self.env, "apply_shared_context"):
                self.env.apply_shared_context(self.context)

            action, _ = self.model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = self.env.step(action)
            self._step_count += 1

            self._update_context_from_env_info(info)
            trajectory.append(
                OrchestratorStep(
                    time_min=float(getattr(self.env, "_sim_time_min", self._step_count * self._sample_time)),
                    bg=float(info.get("bg", 0.0)),
                    cgm=float(info.get("cgm", 0.0)),
                    iob=float(info.get("iob", 0.0)),
                    reward=float(reward),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
            )
            if step_callback is not None:
                step_callback(trajectory[-1], self.context)

            done = bool(terminated or truncated)
            if stop_condition_fn is not None and stop_condition_fn(self.context, current_time):
                done = True
            if max_steps is not None and self._step_count >= max_steps:
                done = True

        return {
            "steps": trajectory,
            "final_context": self.context,
            "llm_messages_processed": llm_messages_processed,
        }
