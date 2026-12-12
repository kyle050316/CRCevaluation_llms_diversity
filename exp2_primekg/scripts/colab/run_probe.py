# Starts the chain once (pid lock) and then streams a heartbeat every 20 s, so the client connection stays active.
# Re-running it while the chain is alive only resumes the heartbeat.
import os
import subprocess
import time

D = "/content/exp3"
lock = f"{D}/probe.pid"


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except OSError:
        return False


pid = int(open(lock).read()) if os.path.exists(lock) else None
if pid is None or not alive(pid):
    if os.path.exists(f"{D}/done_probe_all"):
        print("chain already finished", flush=True)
        raise SystemExit
    p = subprocess.Popen(["bash", f"{D}/probe_chain.sh"], cwd=D, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    open(lock, "w").write(str(p.pid))
    pid = p.pid
    print("chain started", pid, flush=True)
while alive(pid) and not os.path.exists(f"{D}/done_probe_all"):
    n = {f: sum(1 for _ in open(f"{D}/{f}")) for f in os.listdir(D) if f.startswith("probe_q") or f.startswith("probe_l") and f.endswith(".jsonl")}
    print(time.strftime("%H:%M:%S"), "alive", n, flush=True)
    time.sleep(20)
print("chain finished", flush=True)
