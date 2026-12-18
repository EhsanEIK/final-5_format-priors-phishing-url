import glob, os, subprocess, sys, time
for _ in range(30):
    f = glob.glob("/kaggle/input/**/EXT_perturb3.csv", recursive=True)
    if f: break
    time.sleep(10)
V = os.path.dirname(f[0]); OUT = "/kaggle/working"
CK = os.path.dirname(glob.glob("/kaggle/input/**/ckpt/distilbert-base-uncased_L64_E4_s0/config.json", recursive=True)[0]).rsplit("/", 1)[0]
print("views", V, "ckpt", CK, flush=True)
subprocess.run([sys.executable, f"{V}/score_ckpt.py", V, CK, OUT], check=True)
subprocess.run([sys.executable, f"{V}/kaggle_train.py", "--data", V, "--out", OUT, "--models", "distilbert-base-uncased:64",
                "--views", "E4norm,E4host", "--ext_views", "E4norm,E4host", "--save_ckpt", "none"], check=True)
