# Kaggle GPU grid: models x views x seeds. Saves per-URL probabilities for test + external sets.
# Usage on Kaggle: !python kaggle_train.py --data /kaggle/input/<your-dataset>/views --out /kaggle/working
import argparse, os, time, json, numpy as np, pandas as pd, torch, glob
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--models", default="distilbert-base-uncased:64,distilbert-base-cased:128,bert-base-uncased:64")
ap.add_argument("--views", default="E0,E1,E2raw,E3"); ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--save_ckpt", default="E0,E1")
ap.add_argument("--ext_views", default="E0,E3")
a = ap.parse_args(); dev = "cuda"
os.makedirs(f"{a.out}/preds", exist_ok=True)
ext = {os.path.basename(f)[4:-4]: pd.read_csv(f) for f in glob.glob(f"{a.data}/EXT_*.csv")}
log = open(f"{a.out}/log.jsonl", "a")

def batches(tok, urls, L, bs, labels=None, shuffle=False):
    idx = np.random.permutation(len(urls)) if shuffle else np.arange(len(urls))
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]; enc = tok([str(urls[k]) for k in j], padding=True, truncation=True, max_length=L, return_tensors="pt")
        if labels is not None: enc["labels"] = torch.tensor(labels[j])
        yield {k: v.to(dev) for k, v in enc.items()}

@torch.no_grad()
def predict(m, tok, urls, L):
    m.eval(); out = []
    for b in batches(tok, urls, L, 256):
        with torch.autocast("cuda", dtype=torch.float16): out.append(torch.softmax(m(**b).logits.float(), -1)[:, 1].cpu())
    return torch.cat(out).numpy()

for spec in a.models.split(","):
    name, L = spec.rsplit(":", 1); L = int(L); tok = AutoTokenizer.from_pretrained(name)
    for v in a.views.split(","):
        tr, va, te = [pd.read_csv(f"{a.data}/{v}_{k}.csv") for k in ("train", "val", "test")]
        for seed in map(int, a.seeds.split(",")):
            tag = f"{name.split('/')[-1]}_L{L}_{v}_s{seed}"
            if os.path.exists(f"{a.out}/preds/{tag}_test.csv"): continue  # resume
            torch.manual_seed(seed); np.random.seed(seed)
            m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
            steps = a.epochs * (len(tr) // a.bs + 1); sch = get_linear_schedule_with_warmup(opt, int(.06 * steps), steps)
            scaler = torch.amp.GradScaler(); best, best_state, t0 = -1, None, time.time()
            for ep in range(a.epochs):
                m.train()
                for b in batches(tok, tr.url.values, L, a.bs, tr.label.values, True):
                    with torch.autocast("cuda", dtype=torch.float16): loss = m(**b).loss
                    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                auc = roc_auc_score(va.label, predict(m, tok, va.url.values, L))  # model selection on VAL only
                if auc > best: best, best_state = auc, {k: x.detach().clone() for k, x in m.state_dict().items()}
            m.load_state_dict(best_state); train_min = (time.time() - t0) / 60
            pd.DataFrame({"url": te.url, "label": te.label, "p": predict(m, tok, te.url.values, L)}).to_csv(f"{a.out}/preds/{tag}_test.csv", index=False)
            if v in a.ext_views.split(","):
                for k, d in ext.items():
                    pd.DataFrame({"url": d.url, "label": d.label, "p": predict(m, tok, d.url.values, L)}).to_csv(f"{a.out}/preds/{tag}_{k}.csv", index=False)
            if seed == 0 and v in a.save_ckpt.split(",") and "distilbert-base-uncased" in name:
                m.save_pretrained(f"{a.out}/ckpt/{tag}"); tok.save_pretrained(f"{a.out}/ckpt/{tag}")
            log.write(json.dumps(dict(tag=tag, val_auc=best, train_min=train_min)) + "\n"); log.flush()
            print(tag, f"val_auc={best:.4f}", f"{train_min:.1f} min", flush=True)
            del m, opt; torch.cuda.empty_cache()
