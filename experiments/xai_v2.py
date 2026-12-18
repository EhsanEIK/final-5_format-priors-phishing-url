# XAI v2 (after review): position-based, [MASK] replacement instead of deletion, AOPC comprehensiveness/sufficiency,
# attribution toward the predicted class, LIME on token positions. Plus end-to-end latency on realistic URLs.
import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lime", "captum"])
import os, glob, time, json, numpy as np, pandas as pd, torch
from collections import Counter
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients
from lime.lime_text import LimeTextExplainer
V, OUT = sys.argv[1], sys.argv[2]; dev = "cuda"; L = 64; N = 60; K = 5
rng = np.random.default_rng(0)
groups = {
  "phi_phish": pd.read_csv(f"{V}/E0_test.csv").query("label==1").sample(N, random_state=0),
  "phi_legit": pd.read_csv(f"{V}/EXT_phi_legit.csv").sample(N, random_state=0),
  "pp_phish":  pd.read_csv(f"{V}/EXT_phresh_test.csv").query("label==1").sample(N, random_state=0),
  "deeplink":  pd.read_csv(f"{V}/EXT_legit_deep2.csv").sample(N, random_state=0),
}
res, top = [], Counter()
for v in ["E0", "E3", "E4"]:
    p = f"{OUT}/ckpt/distilbert-base-uncased_L64_{v}_s0"
    tok = AutoTokenizer.from_pretrained(p); m = AutoModelForSequenceClassification.from_pretrained(p).to(dev).eval()
    MASK = tok.mask_token_id
    @torch.no_grad()
    def probs(id_lists):
        out = []
        for i in range(0, len(id_lists), 512):
            b = id_lists[i:i + 512]; n = max(map(len, b))
            ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x in b], device=dev)
            am = (ids != tok.pad_token_id).long()
            with torch.autocast("cuda", dtype=torch.float16): out.append(torch.softmax(m(input_ids=ids, attention_mask=am).logits.float(), -1).cpu().numpy())
        return np.concatenate(out)
    f_ig = lambda ids, am, c: torch.softmax(m(input_ids=ids, attention_mask=am).logits, -1)[:, c]
    lig = LayerIntegratedGradients(lambda ids, am: torch.softmax(m(input_ids=ids, attention_mask=am).logits, -1)[:, 1], m.distilbert.embeddings)
    for g, df in groups.items():
        for url, y in zip(df.url, df.label):
            ids = tok(url, truncation=True, max_length=L)["input_ids"]; n = len(ids) - 2; pos = np.arange(1, n + 1)
            p0 = probs([ids])[0]; c = int(p0.argmax()); sgn = 1 if c == 1 else -1
            t = torch.tensor([ids], device=dev); am = torch.ones_like(t)
            base = torch.full_like(t, tok.pad_token_id); base[0, 0], base[0, -1] = tok.cls_token_id, tok.sep_token_id
            ig = sgn * lig.attribute(t, base, additional_forward_args=(am,), n_steps=32).sum(-1)[0, 1:-1].detach().cpu().numpy()
            # LIME over token positions; removed positions become [MASK]
            def clf(texts):
                rows = []
                for s in texts:
                    w = s.split(" "); rows.append([ids[0]] + [MASK if x == "MASKED" else ids[int(x)] for x in w] + [ids[-1]])
                return probs(rows)
            text = " ".join(str(i) for i in pos)
            lime_w = []
            for seed in (0, 1):
                e = LimeTextExplainer(split_expression=" ", bow=False, mask_string="MASKED", random_state=seed)
                ex = e.explain_instance(text, clf, labels=(c,), num_features=min(10, n), num_samples=500)
                w = np.zeros(n); [w.__setitem__(i, x) for i, x in ex.as_map()[c]]; lime_w.append(w)
            def masked(order, k, keep=False):
                sel = set(order[:k]); return [ids[0]] + [(ids[i + 1] if ((i in sel) == keep) else MASK) for i in range(n)] + [ids[-1]]
            def aopc(order):
                ks = range(1, min(K, n) + 1)
                comp = np.mean([p0[c] - probs([masked(order, k)])[0][c] for k in ks])
                suff = np.mean([p0[c] - probs([masked(order, k, keep=True)])[0][c] for k in ks])
                return comp, suff
            o_ig, o_lime = list(np.argsort(-ig)), list(np.argsort(-lime_w[0]))
            rnd = [aopc(list(rng.permutation(n))) for _ in range(5)]
            top5 = lambda w: set(np.argsort(-np.abs(w))[:5])
            r = dict(view=v, group=g, label=y, p_phish=p0[1], n_tokens=n, truncated=len(tok(url)["input_ids"]) > L)
            r["comp_ig"], r["suff_ig"] = aopc(o_ig); r["comp_lime"], r["suff_lime"] = aopc(o_lime)
            r["comp_rand"], r["suff_rand"] = np.mean([x[0] for x in rnd]), np.mean([x[1] for x in rnd])
            a, b = top5(lime_w[0]), top5(lime_w[1]); r["lime_stab"] = len(a & b) / len(a | b)
            a2 = top5(ig); r["lime_ig_agree"] = len(a & a2) / len(a | a2)
            res.append(r)
            toks = tok.convert_ids_to_tokens(ids)[1:-1]
            for tk in {toks[i] for i in np.argsort(-ig)[:3]}: top[(v, g, tk)] += 1   # unique tokens per URL, toward predicted class
    print(v, "xai done", flush=True)
    del m; torch.cuda.empty_cache()
R = pd.DataFrame(res); R.to_csv(f"{OUT}/xai2_per_url.csv", index=False)
print(R.groupby(["view", "group"]).mean(numeric_only=True).round(3).to_string())
pd.DataFrame([dict(view=a, group=b, token=c, n=k) for (a, b, c), k in top.most_common()]).to_csv(f"{OUT}/xai2_top_tokens.csv", index=False)

# End-to-end latency (tokenization included), realistic URLs from PhreshPhish test
urls = pd.read_csv(f"{V}/EXT_phresh_test.csv").url.sample(512, random_state=0).tolist()
lat = []
for name, p in [("DistilBERT", f"{OUT}/ckpt/distilbert-base-uncased_L64_E4_s0"), ("BERT-base", "bert-base-uncased")]:
    tok = AutoTokenizer.from_pretrained(p); m = AutoModelForSequenceClassification.from_pretrained(p, num_labels=2).eval()
    for d in ["cuda", "cpu"]:
        m = m.to(d); torch.set_num_threads(2)
        for bs in [1, 256]:
            n = 64 if (d == "cpu" and bs == 1) else 512 if d == "cuda" else 256
            def run(xs):
                with torch.no_grad(), torch.autocast(d, dtype=torch.float16, enabled=d == "cuda"):
                    m(**tok(xs, truncation=True, max_length=L, padding=True, return_tensors="pt").to(d))
            for _ in range(3): run(urls[:bs])
            if d == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            for i in range(0, n, bs): run(urls[i:i + bs])
            if d == "cuda": torch.cuda.synchronize()
            lat.append(dict(model=name, device=d, batch=bs, ms_per_url=1000 * (time.perf_counter() - t) / n))
pd.DataFrame(lat).to_csv(f"{OUT}/latency2.csv", index=False); print(pd.DataFrame(lat).round(3).to_string())
