# v2 views after review. Label 1 = phishing. Re-creates the E0 split deterministically (same code as prep_data.py).
#  E4  : source-balanced mix. Both classes come from both PhiUSIIL and PhreshPhish, so source cannot predict label.
#  P   : PhreshPhish-only (train split) baseline.
#  New external/stress sets, all built from URLs no model was trained on:
#   EXT_phi_legit     PhiUSIIL legitimate test URLs (detects the reverse shortcut "no path => phishing")
#   EXT_legit_deep2   PhreshPhish test legitimate URLs with a real path, disjoint from EXT_phresh_test
#   EXT_legit_home    PhreshPhish test legitimate hosts rewritten to https://www.<host> (legit home pages, other source)
#   EXT_perturb2      phishing never used in training (PhiUSIIL outside the 50k sample, PhreshPhish test outside EXT),
#                     registered domains disjoint from all training data, 4 attacks
import pandas as pd, numpy as np, re, os
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
D = "data/views"

def host(u):
    try: h = urlparse(u if "://" in u else "http://" + u).hostname or ""
    except Exception: h = ""
    return h[4:] if h.startswith("www.") else h
def rd(u): e = ext(u); return f"{e.domain}.{e.suffix}" if e.suffix else e.domain
def has_path(u):
    p = urlparse(u); return len(p.path.strip("/")) > 0 or bool(p.query)
def save(name, tr, va, te=None):
    for k, d in [("train", tr), ("val", va), ("test", te)]:
        if d is not None: d[["url", "label"]].sample(frac=1, random_state=0).to_csv(f"{D}/{name}_{k}.csv", index=False)

ph = pd.read_csv("data/phiusiil.csv", encoding="utf-8-sig", usecols=["URL", "label"]).dropna()
ph = ph.drop_duplicates("URL").rename(columns={"URL": "url"}); ph["label"] = 1 - ph["label"]
s = ph.sample(50000, random_state=42).reset_index(drop=True)
tr0, te0 = train_test_split(s, test_size=0.2, stratify=s.label, random_state=42)
tr0, va0 = train_test_split(tr0, test_size=0.125, stratify=tr0.label, random_state=42)
assert pd.read_csv(f"{D}/E0_test.csv").url.tolist() == te0.url.tolist(), "E0 split mismatch"

pp = pd.read_parquet("data/phreshphish_urls.parquet"); pp["label"] = (pp.label == "phish").astype(int); pp = pp.drop_duplicates("url")
ext_test = pd.read_csv(f"{D}/EXT_phresh_test.csv")
pptr = pp[pp.split == "train"]
# PhreshPhish train portion: 20k per class -> 17.5k train / 2.5k val per class
ppb = pd.concat([d.sample(20000, random_state=7) for _, d in pptr.groupby("label")])
ptr, pva = train_test_split(ppb, test_size=0.125, stratify=ppb.label, random_state=7)
save("P", ptr, pva, ext_test)
save("E4", pd.concat([tr0, ptr]), pd.concat([va0, pva]), pd.concat([te0, ext_test]))

# Registered domains seen by ANY training view (PhiUSIIL 50k sample + all PhreshPhish train URLs used anywhere)
seen = set(s.url.map(rd)) | set(pptr.url.map(rd))
seen_urls = set(s.url) | set(ext_test.url)

te0[te0.label == 0][["url", "label"]].to_csv(f"{D}/EXT_phi_legit.csv", index=False)

pte = pp[(pp.split == "test") & (~pp.url.isin(seen_urls))].copy()
leg = pte[pte.label == 0]
leg[leg.url.map(has_path)].sample(2000, random_state=3)[["url", "label"]].to_csv(f"{D}/EXT_legit_deep2.csv", index=False)
lh = leg.assign(h=leg.url.map(host)).drop_duplicates("h"); lh = lh[lh.h.str.contains(r"\.")].sample(2000, random_state=4)
pd.DataFrame({"url": "https://www." + lh.h, "label": 0}).to_csv(f"{D}/EXT_legit_home.csv", index=False)

# Unseen phishing sources, registered-domain disjoint from all training data, one URL per host
a = ph[(ph.label == 1) & (~ph.url.isin(s.url))].copy(); a["src"] = "PhiUSIIL"
b = pte[pte.label == 1].copy(); b["src"] = "PhreshPhish"
ph_src = []
for d in (a, b):
    d = d.assign(h=d.url.map(host), r=d.url.map(rd)); d = d[(~d.r.isin(seen)) & d.h.str.contains(r"\.")].drop_duplicates("h")
    ph_src.append(d.sample(1000, random_state=5))
src = pd.concat(ph_src).reset_index(drop=True)
def name(h): return re.sub("[^a-z0-9]", "", h.split(".")[0])[:20] or "site"
att = {
  "home_rewrite":    src.h.map(lambda h: "https://www." + h),                 # phishing written in the legit home-page format
  "brand_subdomain": src.h.map(lambda h: "https://www.paypal.com." + h),      # brand placed in a subdomain
  "free_hosting":    src.h.map(lambda h: f"https://{name(h)}.web.app/"),       # Firebase hosting, common in real phishing
  "path_append":     src.apply(lambda r: f"https://{urlparse(r.url).hostname}/account/login/verify.php", axis=1),  # deep login path
}
out = pd.concat([pd.DataFrame({"url": v.values, "label": 1, "attack": k, "src": src.src.values}) for k, v in att.items()], ignore_index=True)
out.to_csv(f"{D}/EXT_perturb2.csv", index=False)
for f in ["P_train", "P_val", "E4_train", "E4_val", "E4_test", "EXT_phi_legit", "EXT_legit_deep2", "EXT_legit_home", "EXT_perturb2"]:
    d = pd.read_csv(f"{D}/{f}.csv"); print(f, len(d), d.label.mean().round(3))
