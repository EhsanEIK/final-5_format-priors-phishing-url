# v2 baselines: rule, char n-gram LR, and a "format/source" LR that only sees coarse URL format features.
# Saves per-URL predictions (same layout as the Kaggle preds) to results/v2/preds_base/ and Char-LR CPU latency.
import pandas as pd, numpy as np, os, glob, time, re
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
D = "data/views"; O = "results/v2/preds_base"; os.makedirs(O, exist_ok=True)
def rule(u):
    p = urlparse(u); return 0. if u.startswith("https://www.") and p.path in ("", "/") and not p.query else 1.
def fmt(u):
    p = urlparse(u if "://" in u else "http://" + u); h = p.hostname or ""
    return {"https": u.startswith("https://"), "www": h.startswith("www."), "path": len(p.path.strip("/")) > 0, "query": bool(p.query),
            "len": min(len(u), 200) / 200, "dots": h.count("."), "digits": sum(c.isdigit() for c in u) / 50, "tld=" + ext(u).suffix: 1}
EXT = ["phresh_test", "phi_legit", "legit_deep2", "legit_home", "perturb2"]
ext_sets = {k: pd.read_csv(f"{D}/EXT_{k}.csv") for k in EXT}
for v in ["E0", "E3", "E4", "P", "E2host"]:
    tr, te = pd.read_csv(f"{D}/{v}_train.csv"), pd.read_csv(f"{D}/{v}_test.csv")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    clr = LogisticRegression(max_iter=2000, C=10).fit(vec.fit_transform(tr.url), tr.label)
    dv = DictVectorizer(); flr = LogisticRegression(max_iter=2000).fit(dv.fit_transform(tr.url.map(fmt)), tr.label)
    sets = {"test": te} | ({} if v == "E2host" else ext_sets)
    for k, d in sets.items():
        u = d.url.astype(str)
        for name, p in [("rule", u.map(rule).values), ("charLR", clr.predict_proba(vec.transform(u))[:, 1]),
                        ("formatLR", flr.predict_proba(dv.transform(u.map(fmt)))[:, 1])]:
            pd.DataFrame({"url": d.url, "label": d.label, "p": p}).to_csv(f"{O}/{name}_{v}_s0_{k}.csv", index=False)
    if v == "E4":
        urls = ext_sets["phresh_test"].url.sample(2000, random_state=0).tolist()
        t = time.perf_counter(); [clr.predict_proba(vec.transform([x])) for x in urls[:500]]; b1 = (time.perf_counter() - t) / 500 * 1000
        t = time.perf_counter(); clr.predict_proba(vec.transform(urls)); b = (time.perf_counter() - t) / 2000 * 1000
        pd.DataFrame([dict(model="Char-LR", device="cpu", batch=1, ms_per_url=b1), dict(model="Char-LR", device="cpu", batch=256, ms_per_url=b)]).to_csv("results/v2/latency_charlr.csv", index=False)
    print(v, "done", flush=True)
