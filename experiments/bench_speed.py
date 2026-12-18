# Measures fine-tuning and inference speed for candidate models on this GPU.
import time, torch, sys
from transformers import AutoTokenizer, AutoModelForSequenceClassification
dev = "cuda"
urls = ["http://www.saiconsard.co.jp.mfouei.top/ai/sign.php?id=12345"] * 512
for name, L, bs in [("distilbert-base-uncased", 64, 32), ("distilbert-base-cased", 128, 32), ("bert-base-uncased", 64, 32), ("google/canine-s", 256, 16)]:
    try:
        tok = AutoTokenizer.from_pretrained(name)
        m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-5); scaler = torch.amp.GradScaler()
        enc = tok(urls[:bs], padding="max_length", truncation=True, max_length=L, return_tensors="pt").to(dev)
        y = torch.zeros(bs, dtype=torch.long, device=dev)
        m.train()
        for i in range(25):
            if i == 5: torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = m(**enc, labels=y).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); train_sps = 20 * bs / (time.time() - t)
        m.eval(); enc2 = tok(urls, padding="max_length", truncation=True, max_length=L, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            m(**enc2); torch.cuda.synchronize(); t = time.time()
            for _ in range(5): m(**enc2)
            torch.cuda.synchronize(); inf_sps = 5 * len(urls) / (time.time() - t)
        print(f"{name:28s} L={L:3d} train {train_sps:7.0f} samples/s -> 40k/epoch {40000/train_sps/60:5.1f} min | infer {inf_sps:7.0f} samples/s | peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
        del m, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    except Exception as e:
        print(name, "FAILED:", repr(e)[:200], flush=True)
