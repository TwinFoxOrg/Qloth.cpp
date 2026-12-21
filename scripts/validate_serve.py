"""Launch scripts/serve.sh [args] on port 8097, send a short + optional long /completion,
record timings + peak VRAM to stdout (and optional JSONL log via VALIDATE_OUT)."""
from pathlib import Path
import json, subprocess, sys, time, urllib.request, threading, os

ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[1:]
env = dict(os.environ, PORT="8097")
log_path = Path(os.environ.get("VALIDATE_LOG", str(ROOT / "server_validate.log")))
log = open(log_path, "a")
peak = [0]; stop = [False]
def mon():
    while not stop[0]:
        v = int(subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split()[0])
        peak[0] = max(peak[0], v); time.sleep(0.25)
base = int(subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split()[0])
threading.Thread(target=mon, daemon=True).start()
p = subprocess.Popen(["bash", str(ROOT / "scripts/serve.sh"), *args], stdout=log, stderr=subprocess.STDOUT, env=env)
ok = False
for _ in range(300):
    if p.poll() is not None: break
    try:
        with urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=3) as r:
            if json.loads(r.read()).get("status") == "ok": ok = True; break
    except Exception: pass
    time.sleep(2)
res = {"args": args, "healthy": ok, "desktop_base_MiB": base}
if ok:
    tests = [("short", None, 256)]
    if os.environ.get("VPROMPT"):
        tests.append(("long", os.environ["VPROMPT"], 256))
    for name, pf, n in tests:
        prompt = open(pf).read() if pf else "<|turn>user\nWrite a Python function that merges two sorted lists, with tests.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        req = urllib.request.Request("http://127.0.0.1:8097/completion", data=json.dumps({"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            t = json.loads(r.read())["timings"]
        res[name] = {k: t.get(k) for k in ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")}
p.terminate(); p.wait(60); stop[0] = True
res["vram_peak_MiB"] = peak[0]
print(json.dumps(res))
if os.environ.get("VALIDATE_OUT"):
    with open(os.environ["VALIDATE_OUT"], "a") as f: f.write(json.dumps(res) + "\n")
