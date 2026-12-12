import subprocess
subprocess.Popen(["bash", "-c", "nohup bash /content/exp3/kge_run.sh > /content/exp3/kge_run.log 2>&1"], cwd="/content/exp3",
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print("launched kge_run")
