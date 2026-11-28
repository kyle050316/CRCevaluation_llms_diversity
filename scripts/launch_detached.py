"""Start a long job in its own process session so it survives the agent session ending.
Usage: launch_detached.py LOGFILE CMD... ; prints the PID. caffeinate keeps the Mac from idle-sleeping
until that PID exits. Stop with: kill <PID> (and its child python process)."""
import subprocess, sys
log = open(sys.argv[1], "a")
p = subprocess.Popen(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
subprocess.Popen(["caffeinate", "-i", "-w", str(p.pid)], start_new_session=True,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(p.pid)
