import subprocess
subprocess.Popen(["bash", "-c", "nohup bash /content/exp3/llm_all.sh > /content/exp3/llm_all.log 2>&1"], cwd="/content/exp3",
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print("launched llm_all")
