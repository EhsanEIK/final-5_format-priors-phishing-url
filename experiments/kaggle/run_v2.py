import glob, os, subprocess, sys, time
for _ in range(30):
    f = glob.glob("/kaggle/input/**/EXT_perturb2.csv", recursive=True)
    if f: break
    time.sleep(10)
V = os.path.dirname(f[0]); OUT = "/kaggle/working"; print("views:", V, flush=True)
subprocess.run([sys.executable, f"{V}/kaggle_train.py", "--data", V, "--out", OUT, "--models", "distilbert-base-uncased:64",
                "--views", "E0,E3,E4,P,E2host", "--ext_views", "E0,E3,E4,P", "--save_ckpt", "E0,E3,E4"], check=True)
subprocess.run([sys.executable, f"{V}/xai_v2.py", V, OUT], check=True)
