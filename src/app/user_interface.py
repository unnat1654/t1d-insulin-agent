"""CLI for running the integrated Phase 4 closed-loop simulation."""

from __future__ import annotations

import argparse
import time
from queue import Empty, Queue
from threading import Event, Thread

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None

from stable_baselines3 import SAC

from src.app.orchestrator import HybridClosedLoopOrchestrator
from src.llm.lifestyle_agent import LLMLifestyleAgent
from src.training.train import load_config, create_raw_env


def _parse_event(raw: str) -> dict:
    # Format: "time_min|message"
    if "|" not in raw:
        raise ValueError(f"Invalid event format: {raw}. Use time_min|message")
    left, right = raw.split("|", 1)
    return {"time_min": float(left.strip()), "text": right.strip()}


def _parse_live_command(raw: str, current_time: float) -> dict | None:
    """
    Parse runtime event command.

    Supported formats:
      in <delta_min>|<message>    e.g., "in 20|I will eat pizza"
      at <time_min>|<message>     e.g., "at 180|I finished a run"
      <delta_min>|<message>       shorthand for "in"
      quit / exit                 stop simulation
    """
    text = raw.strip()
    if not text:
        return None
    lower = text.lower()
    if lower in {"quit", "exit"}:
        return {"cmd": "quit"}
    if "|" not in text:
        return {"cmd": "invalid"}

    left, message = text.split("|", 1)
    left = left.strip()
    message = message.strip()
    if not message:
        return {"cmd": "invalid"}

    try:
        if left.lower().startswith("in "):
            delta_min = float(left[3:].strip())
            event_time = current_time + max(delta_min, 0.0)
        elif left.lower().startswith("at "):
            event_time = max(float(left[3:].strip()), current_time)
        else:
            delta_min = float(left)
            event_time = current_time + max(delta_min, 0.0)
    except ValueError:
        return {"cmd": "invalid"}

    return {"cmd": "event", "time_min": event_time, "text": message}


def main():
    parser = argparse.ArgumentParser(description="Integrated RL + LLM simulation")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--patient", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--llm-interval-min", type=float, default=60.0)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable runtime user input for upcoming meal/exercise events.",
    )
    parser.add_argument(
        "--step-sleep-sec",
        type=float,
        default=0.15,
        help="Wall-clock delay per simulation step (useful in --interactive mode).",
    )
    parser.add_argument(
        "--event",
        action="append",
        default=[],
        help="Scheduled user message, format: time_min|message",
    )
    args = parser.parse_args()

    if load_dotenv is not None:
        load_dotenv()

    config = load_config(args.config)
    if args.patient:
        config["patients"]["default"] = args.patient

    env = create_raw_env(config, patient_name=config["patients"]["default"])
    model = SAC.load(args.model_path)
    llm_agent = LLMLifestyleAgent()

    orchestrator = HybridClosedLoopOrchestrator(
        env=env,
        rl_model=model,
        llm_agent=llm_agent,
        llm_interval_min=args.llm_interval_min,
    )
    events = [_parse_event(raw) for raw in args.event]

    realtime_queue: Queue[str] = Queue()
    stop_flag = Event()
    step_counter = {"n": 0}

    def _input_worker():
        while not stop_flag.is_set():
            try:
                line = input("> ").strip()
            except EOFError:
                stop_flag.set()
                break
            realtime_queue.put(line)

    def _realtime_event_fn(context, current_time: float):
        _ = context
        produced = []
        while True:
            try:
                line = realtime_queue.get_nowait()
            except Empty:
                break
            parsed = _parse_live_command(line, current_time=current_time)
            if parsed is None:
                continue
            if parsed["cmd"] == "quit":
                stop_flag.set()
                break
            if parsed["cmd"] == "invalid":
                print("Invalid command. Use: in <min>|<message>, at <min>|<message>, or quit")
                continue
            produced.append({"time_min": parsed["time_min"], "text": parsed["text"]})
            print(f"Scheduled event at t={parsed['time_min']:.1f} min: {parsed['text']}")
        return produced

    def _step_callback(step, context):
        _ = context
        step_counter["n"] += 1
        print(
            f"[step {step_counter['n']:04d}] "
            f"t={step.time_min:7.1f}m "
            f"CGM={step.cgm:7.1f} "
            f"BG={step.bg:7.1f} "
            f"IOB={step.iob:5.2f} "
            f"R={step.reward:7.3f}"
        )
        if args.interactive and args.step_sleep_sec > 0:
            time.sleep(args.step_sleep_sec)

    input_thread = None
    if args.interactive:
        print("Interactive mode enabled.")
        print("Type commands while simulation runs:")
        print("  in <min>|<message>   e.g. in 20|I will eat rice")
        print("  at <min>|<message>   e.g. at 180|I finished a 30-min run")
        print("  quit")
        input_thread = Thread(target=_input_worker, daemon=True)
        input_thread.start()

    try:
        result = orchestrator.run_episode(
            max_steps=args.max_steps,
            deterministic=True,
            user_events=events,
            realtime_event_fn=_realtime_event_fn if args.interactive else None,
            step_callback=_step_callback,
            stop_condition_fn=(lambda _ctx, _t: stop_flag.is_set()) if args.interactive else None,
        )
    finally:
        stop_flag.set()

    steps = result["steps"]
    final_context = result["final_context"]
    avg_bg = sum(s.bg for s in steps) / max(len(steps), 1)
    print(f"Episode steps: {len(steps)}")
    print(f"Average BG: {avg_bg:.1f} mg/dL")
    print(f"LLM messages processed: {result['llm_messages_processed']}")
    print(
        "Final context: "
        f"meal_cho={final_context.planned_meal_cho:.1f}, "
        f"meal_gi={final_context.planned_meal_gi:.2f}, "
        f"exercise={final_context.exercise_type.value}, "
        f"exercise_intensity={final_context.exercise_intensity:.2f}"
    )
    env.close()


if __name__ == "__main__":
    main()
