# Builds all evaluation views. Label convention: 1 = phishing, 0 = legitimate.
import pandas as pd, numpy as np, re, os
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split, GroupShuffleSplit
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
D = "data/views"; os.makedirs(D, exist_ok=True)

def host(u):
    try: h = urlparse(u if "://" in u else "http://" + u).hostname or ""
    except Exception: h = ""
    return h[4:] if h.startswith("www.") else h
def rd(u): e = ext(u); return f"{e.domain}.{e.suffix}" if e.suffix else e.domain

ph = pd.read_csv("data/phiusiil.csv", encoding="utf-8-sig", usecols=["URL", "label"]).dropna()
ph = ph.drop_duplicates("URL").rename(columns={"URL": "url"})
ph["label"] = 1 - ph["label"]  # PhiUSIIL: 1=legit -> flip so 1=phishing
s = ph.sample(50000, random_state=42).reset_index(drop=True)
s["host"] = s.url.map(host); s["rd"] = s.url.map(rd)

def save(name, tr, va, te):
    for k, d in [("train", tr), ("val", va), ("test", te)]:
        d[["url", "label"]].to_csv(f"{D}/{name}_{k}.csv", index=False)

# E0 raw random 70/10/20, E1 host-only (format removed)
tr, te = train_test_split(s, test_size=0.2, stratify=s.label, random_state=42)
tr, va = train_test_split(tr, test_size=0.125, stratify=tr.label, random_state=42)
save("E0", tr, va, te)
save("E1", *[d.assign(url=d.host) for d in (tr, va, te)])
# E2 registered-domain disjoint (raw + host-only)
g = GroupShuffleSplit(1, test_size=0.2, random_state=42); a, b = next(g.split(s, groups=s.rd))
tr2, te2 = s.iloc[a], s.iloc[b]
a, b = next(GroupShuffleSplit(1, test_size=0.125, random_state=42).split(tr2, groups=tr2.rd))
tr2, va2 = tr2.iloc[a], tr2.iloc[b]
save("E2raw", tr2, va2, te2); save("E2host", *[d.assign(url=d.host) for d in (tr2, va2, te2)])

# PhreshPhish: E3 = PhiUSIIL phishing + PhreshPhish benign (with paths); E4 = zero-shot external test
pp = pd.read_parquet("data/phreshphish_urls.parquet")
pp["label"] = (pp.label == "phish").astype(int)
pp = pp.drop_duplicates("url")
ben = pp[(pp.split == "train") & (pp.label == 0)].sample(len(s[s.label == 0]), random_state=42)
e3 = pd.concat([s[s.label == 1][["url", "label"]], ben[["url", "label"]]]).sample(frac=1, random_state=42)
tr, te = train_test_split(e3, test_size=0.2, stratify=e3.label, random_state=42)
tr, va = train_test_split(tr, test_size=0.125, stratify=tr.label, random_state=42)
save("E3", tr, va, te)
ext_test = pd.concat([d.sample(min(len(d), 10000), random_state=42) for _, d in pp[pp.split == "test"].groupby("label")])
ext_test[["url", "label", "sha256"]].to_csv(f"{D}/EXT_phresh_test.csv", index=False)

# E6 perturbations on phishing test URLs of E0 (label-preserving, problem-space)
rng = np.random.default_rng(0); p = te[te.label == 1].url.head(2000) if False else s.loc[s.label == 1].url.sample(2000, random_state=1)
def add_www_https(u): h = host(u); return "https://www." + h
pert = {
  "strip_to_https_www_home": p.map(add_www_https),               # phishing host disguised as homepage format
  "brand_subdomain": p.map(lambda u: "https://www.paypal.com." + host(u)),
  "free_hosting": pd.Series([f"https://www.{re.sub('[^a-z0-9]','',host(u))[:20]}.web.app" for u in p]),
}
pd.concat([pd.DataFrame({"url": v.values, "label": 1, "attack": k}) for k, v in pert.items()]).to_csv(f"{D}/EXT_perturb.csv", index=False)
legit_deep = pp[(pp.split == "test") & (pp.label == 0)].sample(2000, random_state=2)
legit_deep[["url", "label"]].to_csv(f"{D}/EXT_legit_deeplinks.csv", index=False)
for f in sorted(os.listdir(D)): print(f, sum(1 for _ in open(f"{D}/{f}")) - 1)
