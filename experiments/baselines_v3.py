# Rule / Char-LR / Format-LR for v3: views E0,E3,E4,P,E4norm,E4host on perturb3 and host-only sets; E4norm/E4host also on all v2 sets.
import pandas as pd, os
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
D = "data/views"; O = "results/v2/preds_base"
def rule(u):
    p = urlparse(u); return 0. if u.startswith("https://www.") and p.path in ("", "/") and not p.query else 1.
def fmt(u):
    try: p = urlparse(u if "://" in u else "http://" + u); h = p.hostname or ""
    except Exception: p, h = urlparse(""), ""
    return {"https": u.startswith("https://"), "www": h.startswith("www."), "path": len(p.path.strip("/")) > 0, "query": bool(p.query),
            "len": min(len(u), 200) / 200, "dots": h.count("."), "digits": sum(c.isdigit() for c in u) / 50, "tld=" + ext(u).suffix: 1}
new = ["perturb3", "host_phresh", "host_homepairs"]; old = ["phresh_test", "phi_legit", "legit_deep2", "legit_home", "perturb2"]
for v in ["E0", "E3", "E4", "P", "E4norm", "E4host"]:
    tr, te = pd.read_csv(f"{D}/{v}_train.csv"), pd.read_csv(f"{D}/{v}_test.csv")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    clr = LogisticRegression(max_iter=2000, C=10).fit(vec.fit_transform(tr.url.astype(str)), tr.label)
    dv = DictVectorizer(); flr = LogisticRegression(max_iter=2000).fit(dv.fit_transform(tr.url.astype(str).map(fmt)), tr.label)
    sets = {k: pd.read_csv(f"{D}/EXT_{k}.csv") for k in new + (old if v in ("E4norm", "E4host") else [])}
    if v in ("E4norm", "E4host"): sets["test"] = te
    for k, d in sets.items():
        u = d.url.astype(str)
        for name, p in [("rule", u.map(rule).values), ("charLR", clr.predict_proba(vec.transform(u))[:, 1]), ("formatLR", flr.predict_proba(dv.transform(u.map(fmt)))[:, 1])]:
            pd.DataFrame({"url": d.url, "label": d.label, "p": p}).to_csv(f"{O}/{name}_{v}_s0_{k}.csv", index=False)
    print(v, "done", flush=True)
