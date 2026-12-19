from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, threading, webbrowser, time, traceback, sys
import numpy as np
import gymnasium as gym
import torch

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "interactive_studio.html"
MODEL_CANDIDATES = [
    ROOT / "models" / "cartpole_dqn.pth",
    ROOT / "architecture_backup" / "cartpole_dqn.pth",
]
LOCK = threading.RLock()
env = gym.make("CartPole-v1")
base = env.unwrapped
running = False
mode = "manual"
last_action = 0
episode_reward = 0.0
episode_steps = 0
status = "Ready"
config = {"speed": 1, "gravity": 9.8, "force": 10.0}
model = None
model_status = "Model not loaded"

def load_model():
    global model, model_status
    try:
        sys.path.insert(0, str(ROOT))
        from dqn_model import DQN
        model = DQN(hidden_dim=128)
        path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
        if path is None:
            raise FileNotFoundError("لم يتم العثور على models/cartpole_dqn.pth")
        try:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            weights = torch.load(path, map_location="cpu")
        if isinstance(weights, dict) and "state_dict" in weights:
            weights = weights["state_dict"]
        model.load_state_dict(weights)
        model.eval()
        model_status = f"Loaded: {path.relative_to(ROOT)}"
    except Exception as e:
        model = None
        model_status = f"Model unavailable: {e}"

def get_state():
    s = base.state
    if s is None: s = np.zeros(4)
    return [float(x) for x in s]

def reset_episode(initial=None):
    global episode_reward, episode_steps, running, status
    base.gravity = float(config["gravity"])
    base.force_mag = float(config["force"])
    env.reset()
    if initial:
        base.state = np.array([
            float(initial.get("x", 0)),
            float(initial.get("xv", 0)),
            float(initial.get("angle", 0)),
            float(initial.get("av", 0))
        ], dtype=np.float64)
    episode_reward = 0.0
    episode_steps = 0
    running = False
    status = "Ready"
    return snapshot()

def snapshot():
    s = get_state()
    q = [0.0, 0.0]
    if model is not None:
        with torch.no_grad():
            q = model(torch.tensor(s, dtype=torch.float32).unsqueeze(0))[0].tolist()
    return {
        "state": s, "reward": round(episode_reward, 2), "steps": episode_steps,
        "running": running, "mode": mode, "action": last_action,
        "status": status, "q_values": [round(float(v), 4) for v in q],
        "model_status": model_status, "config": config,
        "angle_degrees": round(float(np.degrees(s[2])), 2),
        "position": round(float(s[0]), 3)
    }

def do_step(action=None):
    global episode_reward, episode_steps, running, last_action, status
    if action is None:
        if mode == "ai" and model is not None:
            with torch.no_grad():
                t = torch.tensor(get_state(), dtype=torch.float32).unsqueeze(0)
                action = int(torch.argmax(model(t), dim=1).item())
        else:
            action = last_action
    last_action = int(action)
    _, reward, terminated, truncated, _ = env.step(last_action)
    episode_reward += float(reward)
    episode_steps += 1
    if terminated or truncated:
        running = False
        status = "Pole fell — episode ended" if terminated else "Time limit reached"
    return snapshot()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = HTML.read_bytes()
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        elif self.path == "/api/state":
            with LOCK: self.send_json(snapshot())
        else: self.send_json({"error":"Not found"},404)
    def do_POST(self):
        global running, mode, last_action, config, status
        try:
            length = int(self.headers.get("Content-Length",0))
            data = json.loads(self.rfile.read(length) or b"{}")
            with LOCK:
                if self.path == "/api/reset":
                    result = reset_episode(data.get("initial"))
                elif self.path == "/api/step":
                    result = do_step(data.get("action"))
                elif self.path in ("/api/run", "/api/start"):
                    should_run = bool(data.get("running", True))
                    if should_run:
                        if base.state is None or episode_steps >= 500 or status.startswith("Pole fell") or status.startswith("Time limit"):
                            reset_episode()
                        running = True
                        status = "Running"
                    else:
                        running = False
                        status = "Paused"
                    result = snapshot()
                elif self.path == "/api/mode":
                    mode = data.get("mode","manual")
                    result = snapshot()
                elif self.path == "/api/config":
                    config.update({k: float(v) for k,v in data.items() if k in ("gravity","force")})
                    result = reset_episode()
                elif self.path == "/api/drag":
                    s = get_state()
                    s[0] = float(data.get("x", s[0]))
                    s[2] = float(data.get("angle", s[2]))
                    base.state = np.array(s, dtype=np.float64)
                    result = snapshot()
                else:
                    return self.send_json({"error":"Unknown endpoint"},404)
            self.send_json(result)
        except Exception as e:
            self.send_json({"error":str(e)},500)

def ticker():
    global running
    while True:
        time.sleep(0.035)
        with LOCK:
            if running:
                try:
                    do_step()
                except Exception as e:
                    running = False
                    print("SIMULATION TICK ERROR:", repr(e), flush=True)
                    try:
                        env.reset()
                    except Exception:
                        pass

if __name__ == "__main__":
    load_model()
    threading.Thread(target=ticker, daemon=True).start()
    host, port = "127.0.0.1", 8765
    print("CartPole Interactive Studio: http://127.0.0.1:8765")
    print(model_status)
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    try:
        ThreadingHTTPServer((host,port), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nStudio stopped.")
