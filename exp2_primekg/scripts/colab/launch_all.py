import subprocess
subprocess.Popen(["bash", "-c", "nohup bash /content/exp3/all_one_gpu.sh > /content/exp3/all.log 2>&1"], cwd="/content/exp3",
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print("launched all_one_gpu")
