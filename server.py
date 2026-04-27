import asyncio
import json
import logging
import threading
import sys
import os
from datetime import timedelta
from typing import Dict, Any, List

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None:
    # Try to load .env from current directory and parent directories
    load_dotenv()
    # Also try to load from the project root
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        load_dotenv(env_path)

# Debug: Print if API key is loaded
api_key = os.getenv('GEMINI_API_KEY')
if api_key:
    print(f"--- GEMINI_API_KEY loaded: {api_key[:10]}... ---")
else:
    print("--- WARNING: GEMINI_API_KEY not found ---")

# Add proper paths
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_SIMGLUCOSE_ROOT = os.path.join(_PROJECT_ROOT, "simglucose")
if _SIMGLUCOSE_ROOT not in sys.path:
    sys.path.insert(0, _SIMGLUCOSE_ROOT)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from stable_baselines3 import SAC
from simglucose.envs.rl_insulin_env import RLInsulinEnv
from src.app.orchestrator import HybridClosedLoopOrchestrator
from src.llm.lifestyle_agent import LLMLifestyleAgent
from src.llm.trend_analyzer import compute_glucose_trends
from src.shared.context import SharedContext
from src.shared.types import MealContext, ALL_PATIENTS
import yaml

app = FastAPI(title="Insulin RL Simulation API")

# Setup CORS
ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()

# Global State
sim_thread = None
sim_running = False
sim_metrics = []
sim_episode_data = {}
env = None
model = None
orchestrator = None
llm_agent = None
shared_context = None

SPEED_MULTIPLIER = 12  # 1 step (5 mins) = 1 sec (5 mins / 5 sec = 12x)
if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def load_model_and_env(patient_name: str):
    global env, model, orchestrator, llm_agent, shared_context
    config_path = "configs/training_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Recreate the Environment
    from src.training.train import create_raw_env

    env = create_raw_env(config, patient_name=patient_name)

    # Load Model (using the cohort checkpoint we just generated)
    best_model_path = "checkpoints/best/best_model.zip"
    if os.path.exists(best_model_path):
        model = SAC.load(best_model_path, env=env)
    else:
        # Fallback to random weights if not found
        model = SAC("MlpPolicy", env, verbose=0)

    # Initialize the Gemini-backed lifestyle agent and context
    llm_agent = LLMLifestyleAgent()
    shared_context = SharedContext()


def run_simulation_loop():
    global sim_running, env, model, sim_metrics, shared_context
    obs, info = env.reset()
    sim_running = True

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    while sim_running:
        if hasattr(env, "apply_shared_context") and shared_context is not None:
            env.apply_shared_context(shared_context)

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        # Build Data point
        data_point = {
            "time": info["time"],
            "step": info["step"],
            "cgm": float(info["cgm"]),
            "basal": float(info["basal_delivered"]),
            "meal": float(info["meal"]) if info["meal"] > 0 else 0.0,
            "iob": float(info["iob"]),
            "bg": float(info["bg"]),
            "risk": float(info["risk"]),
        }

        # Keep rolling history for the charts
        sim_metrics.append(data_point)
        if len(sim_metrics) > 100:
            sim_metrics.pop(0)

        # Broadcast real-time step
        try:
            loop.run_until_complete(
                manager.broadcast({"type": "SIM_STEP", "data": data_point})
            )
        except Exception as e:
            pass

        if terminated or truncated:
            try:
                loop.run_until_complete(
                    manager.broadcast({"type": "SIM_RESET"})
                )
            except Exception:
                pass
            obs, info = env.reset()
            sim_metrics = []

        # Wait 1 real-life second (representing 5 simulated minutes)
        import time

        time.sleep(1.0)

    loop.close()


# --- API ENDPOINTS ---


class StartSimRequest(BaseModel):
    patient_name: str


@app.post("/api/start")
def start_simulation(req: StartSimRequest):
    global sim_thread, sim_running
    if sim_running:
        return {"status": "already running"}

    load_model_and_env(req.patient_name)
    sim_thread = threading.Thread(target=run_simulation_loop, daemon=True)
    sim_thread.start()
    return {"status": "started", "patient": req.patient_name}


@app.post("/api/stop")
def stop_simulation():
    global sim_running
    sim_running = False
    return {"status": "stopped"}


@app.get("/api/patients")
def get_patients():
    return {"patients": ALL_PATIENTS}


class MealRequest(BaseModel):
    cho_grams: float
    gi_score: float = 0.6


def _inject_meal_into_scenario(sim_env, cho_grams: float) -> bool:
    """
    Insert a meal event into the underlying sim scenario for the next step.
    Supports both RandomScenario (dict) and CustomScenario (list of tuples).
    """
    scenario_obj = getattr(sim_env, "scenario", None)
    if scenario_obj is None:
        return False

    scenario_data = getattr(scenario_obj, "scenario", None)
    if scenario_data is None:
        return False

    patient = getattr(sim_env, "patient", None)
    current_min = int(getattr(patient, "t", 0))
    inject_min = (current_min + 1) % (24 * 60)

    # RandomScenario format: {"meal": {"time": [...], "amount": [...]}}
    if isinstance(scenario_data, dict):
        meal = scenario_data.setdefault("meal", {})
        times = meal.setdefault("time", [])
        amounts = meal.setdefault("amount", [])
        if isinstance(times, list) and isinstance(amounts, list):
            times.append(inject_min)
            amounts.append(float(cho_grams))
            return True
        return False

    # CustomScenario format: [(time, amount), ...]
    if isinstance(scenario_data, list):
        scenario_data.append((timedelta(minutes=current_min + 1), float(cho_grams)))
        return True

    return False


@app.post("/api/inject_meal")
async def inject_meal(req: MealRequest):
    global env
    if env:
        # Directly force the environment scenario to hit a meal next step
        env.set_meal_context(req.cho_grams, req.gi_score)
        injected = _inject_meal_into_scenario(env._sim_env, req.cho_grams)
        if injected:
            return {"status": "meal injected", "cho": req.cho_grams}
        return {
            "status": "warning",
            "message": "Context set, but scenario injection format was unsupported",
            "cho": req.cho_grams,
        }
    return {"status": "error", "message": "Simulation not running"}


@app.post("/api/daily_meal_suggestion")
async def get_daily_meal_suggestion():
    """
    Generate daily meal suggestion based on recent glucose trends.
    
    Computes trends from the last 288 data points (24 hours at 5-min intervals)
    and generates personalized meal suggestions via the LLM.
    """
    global llm_agent, shared_context, sim_metrics, manager
    
    if llm_agent is None or shared_context is None:
        return {"status": "error", "message": "LLM agent or context not initialized"}
    
    # Compute trends from recent history (last 288 points = 24 hours)
    history = sim_metrics[-288:] if sim_metrics else []
    
    if not history:
        return {"status": "error", "message": "No glucose history available"}
    
    trends = compute_glucose_trends(history)
    
    # Generate suggestion via LLM
    suggestion = llm_agent.generate_daily_meal_suggestion(trends, shared_context)
    
    # Broadcast to UI
    await manager.broadcast({
        "type": "DAILY_MEAL_SUGGESTION",
        "message": suggestion,
        "trends": trends
    })
    
    return {"status": "success", "suggestion": suggestion, "trends": trends}


async def trigger_daily_suggestion():
    """
    Trigger daily meal suggestion and broadcast to connected clients.
    """
    global llm_agent, shared_context, sim_metrics, manager
    
    if llm_agent is None or shared_context is None:
        logger = logging.getLogger(__name__)
        logger.warning("Cannot trigger daily suggestion: LLM agent or context not initialized")
        return
    
    history = sim_metrics[-288:] if sim_metrics else []
    
    if not history:
        return
    
    trends = compute_glucose_trends(history)
    suggestion = llm_agent.generate_daily_meal_suggestion(trends, shared_context)
    
    await manager.broadcast({
        "type": "DAILY_MEAL_SUGGESTION",
        "message": suggestion,
        "trends": trends
    })


async def daily_suggestion_scheduler():
    """
    Background task to trigger daily meal suggestions at 7 AM.
    """
    from datetime import datetime, timedelta
    
    while True:
        now = datetime.now()
        target_time = now.replace(hour=7, minute=0, second=0, microsecond=0)
        
        # If it's already past 7 AM today, schedule for tomorrow
        if now >= target_time:
            target_time += timedelta(days=1)
        
        # Calculate seconds until target time
        wait_seconds = (target_time - now).total_seconds()
        
        # Wait until the target time
        await asyncio.sleep(wait_seconds)
        
        # Trigger the daily suggestion
        await trigger_daily_suggestion()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global llm_agent, shared_context
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            print(f"--- WEBSOCKET RECEIVED RAW DATA: {data} ---")
            
            # Extract text safely
            text = data
            try:
                payload = json.loads(data)
                if isinstance(payload, dict):
                    text = payload.get("text", payload.get("message", data))
            except Exception:
                pass

            # Handle incoming chat messages from the UI 
            await manager.broadcast({"type": "CHAT_ECHO", "message": text})
            
            # Check if user is requesting meal suggestions
            meal_suggestion_keywords = ["meal suggestion", "meal plan", "what should i eat", "daily meal", "give me meal", "food suggestion", "eat tomorrow"]
            is_meal_request = any(kw in text.lower() for kw in meal_suggestion_keywords)
            
            if is_meal_request and llm_agent is not None and shared_context is not None:
                # Generate meal suggestion
                history = sim_metrics[-288:] if sim_metrics else []
                if history:
                    trends = compute_glucose_trends(history)
                    suggestion = llm_agent.generate_daily_meal_suggestion(trends, shared_context)
                    await manager.broadcast({
                        "type": "DAILY_MEAL_SUGGESTION",
                        "message": suggestion,
                        "trends": trends
                    })
                else:
                    # No history available, notify the user
                    await manager.broadcast({
                        "type": "DAILY_MEAL_SUGGESTION",
                        "message": "No glucose history available. Please start the simulation first to generate meal suggestions.",
                        "trends": {}
                    })
                continue
            
            if llm_agent is not None and shared_context is not None:
                loop = asyncio.get_running_loop()
                # Run the LLM parsing without blocking the asyncio loop
                response = await loop.run_in_executor(None, llm_agent.process_user_input, text, shared_context)
                
                # Broadcast the LLM recommendation back to the UI
                await manager.broadcast({
                    "type": "LLM_RECOMMENDATION", 
                    "message": response.recommendation,
                })
            else:
                pass

    except WebSocketDisconnect:
        manager.disconnect(websocket)
