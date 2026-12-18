# Rule + char n-gram LR on every view; also scores the external sets. Writes results/baselines.csv
import pandas as pd, numpy as np, os, glob
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve
D = "data/views"; os.makedirs("results", exist_ok=True)
def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return float(np.interp(f, fpr, tpr))
def rule(u):  # 1 = phishing unless bare https://www.<host>
    p = urlparse(u); return 0 if u.startswith("https://www.") and p.path in ("", "/") and not p.query else 1
def metrics(y, p):
    r = dict(acc=accuracy_score(y, p > .5), mcc=matthews_corrcoef(y, p > .5), f1=f1_score(y, p > .5, zero_division=0))
    if len(set(y)) > 1: r.update(auc=roc_auc_score(y, p), tpr_fpr1=tpr_at(y, p, .01), tpr_fpr01=tpr_at(y, p, .001))
    return r
ext = {os.path.basename(f)[4:-4]: pd.read_csv(f) for f in glob.glob(f"{D}/EXT_*.csv")}
rows = []
for v in ["E0", "E1", "E2raw", "E2host", "E3"]:
    tr, te = pd.read_csv(f"{D}/{v}_train.csv"), pd.read_csv(f"{D}/{v}_test.csv")
    rows.append(dict(model="rule", view=v, set="test", **metrics(te.label, te.url.map(rule).astype(float))))
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300000)
    m = LogisticRegression(max_iter=2000, C=10).fit(vec.fit_transform(tr.url), tr.label)
    rows.append(dict(model="charLR", view=v, set="test", **metrics(te.label, m.predict_proba(vec.transform(te.url))[:, 1])))
    if v in ("E0", "E3"):
        for k, d in ext.items():
            rows.append(dict(model="charLR", view=v, set=k, **metrics(d.label, m.predict_proba(vec.transform(d.url.astype(str)))[:, 1])))
            rows.append(dict(model="rule", view=v, set=k, **metrics(d.label, d.url.astype(str).map(rule).astype(float))))
r = pd.DataFrame(rows); r.to_csv("results/baselines.csv", index=False)
print(r.round(4).to_string(index=False))
