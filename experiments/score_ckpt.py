# Score saved checkpoints on new external sets (no training).
import sys, glob, os, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
V, CK, OUT = sys.argv[1:4]; dev = "cuda"; os.makedirs(f"{OUT}/preds", exist_ok=True)
sets = {k: pd.read_csv(f"{V}/EXT_{k}.csv") for k in ["perturb3", "host_phresh", "host_homepairs"]}
for d in sorted(glob.glob(f"{CK}/distilbert-base-uncased_L64_*_s0")):
    tag = os.path.basename(d); tok = AutoTokenizer.from_pretrained(d); m = AutoModelForSequenceClassification.from_pretrained(d).to(dev).eval()
    for k, x in sets.items():
        ps = []
        with torch.no_grad():
            for i in range(0, len(x), 256):
                e = tok(list(x.url[i:i+256].astype(str)), truncation=True, max_length=64, padding=True, return_tensors="pt").to(dev)
                with torch.autocast("cuda", dtype=torch.float16): ps.append(torch.softmax(m(**e).logits.float(), -1)[:, 1].cpu())
        pd.DataFrame({"url": x.url, "label": x.label, "p": torch.cat(ps).numpy()}).to_csv(f"{OUT}/preds/{tag}_{k}.csv", index=False)
    print(tag, "scored", flush=True)
