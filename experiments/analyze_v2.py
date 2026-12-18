# All v2 numbers come from here -> results/v2/summary.csv, results/v2/ci.csv, paper/numbers.tex (LaTeX macros)
import pandas as pd, numpy as np, glob, os, re
from sklearn.metrics import roc_auc_score, matthews_corrcoef
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
def rd(u): e = ext(u); return f"{e.domain}.{e.suffix}" if e.suffix else e.domain
D = "data/views"; R = "results/v2"
files = glob.glob(f"{R}/preds/distilbert-base-uncased_L64_*.csv") + glob.glob("results/v3/preds/distilbert-base-uncased_L64_*.csv") + glob.glob(f"{R}/preds_base/*.csv")
pat = re.compile(r"(?:distilbert-base-uncased_L64|(rule|charLR|formatLR))_(E0|E3|E4norm|E4host|E4|P|E2host)_s(\d)_(.+)\.csv")
train_rd = {v: set(pd.read_csv(f"{D}/{v}_train.csv").url.map(rd)) for v in ["E0", "E3", "E4", "P"]}
train_rd["E4norm"] = train_rd["E4host"] = train_rd["E4"]
legit = {k: pd.read_csv(f"{D}/EXT_{k}.csv").assign(rd=lambda d: d.url.map(rd), host=lambda d: d.url.str.replace(r"^https?://(www\.)?", "", regex=True).str.split("/").str[0]) for k in ["legit_home", "legit_deep2"]}
pert3 = pd.read_csv(f"{D}/EXT_perturb3.csv")
pp = pd.read_csv(f"{D}/EXT_phresh_test.csv"); pp["rd"] = pp.url.map(rd)
pert = pd.read_csv(f"{D}/EXT_perturb2.csv")
def m(y, p):
    y, p = np.asarray(y), np.asarray(p); r = dict(acc=((p >= .5) == y).mean())
    if len(set(y)) > 1:
        r.update(auc=roc_auc_score(y, p), mcc=matthews_corrcoef(y, p >= .5), tpr=(p[y == 1] >= .5).mean(), fpr=(p[y == 0] >= .5).mean())
        neg = np.sort(p[y == 0])
        for f in (.01, .001): r[f"tpr@{f}"] = (p[y == 1] > neg[min(len(neg) - 1, int(np.ceil((1 - f) * len(neg))) - 1)]).mean()
        for pi in (.01, .001): r[f"prec{pi}"] = r["tpr"] * pi / (r["tpr"] * pi + r["fpr"] * (1 - pi) + 1e-12)
    return r
rows, cache = [], {}
for f in files:
    g = pat.search(os.path.basename(f))
    if not g: continue
    model = g.group(1) or "DistilBERT"; v, seed, split = g.group(2), int(g.group(3)), g.group(4)
    if split not in ("test", "phresh_test", "phi_legit", "legit_deep2", "legit_home", "perturb2", "perturb3", "host_phresh", "host_homepairs"): continue
    d = pd.read_csv(f); cache[(model, v, seed, split)] = d
    base = dict(model=model, view=v, seed=seed)
    if split in ("perturb2", "perturb3"):
        pr = pert if split == "perturb2" else pert3
        d = d.assign(attack=pr.attack.values, src=pr.src.values)
        for (a, s), x in d.groupby(["attack", "src"]): rows.append(base | dict(set=f"{split}:{a}:{s}", acc=(x.p >= .5).mean()))
        for a, x in d.groupby("attack"): rows.append(base | dict(set=f"{split}:{a}", acc=(x.p >= .5).mean()))
        continue
    rows.append(base | dict(set=split, **m(d.label, d.p)))
    if split in legit and v in train_rd:
        L = legit[split]; keep = ~L.rd.isin(train_rd[v]).values
        rows.append(base | dict(set=split + "_dj", n=int(keep.sum()), acc=(d.p[keep] < .5).mean()))
        if split == "legit_home":
            b = keep & (L.host == L.rd).values
            rows.append(base | dict(set="legit_home_bare_dj", n=int(b.sum()), acc=(d.p[b] < .5).mean()))
    if split == "phresh_test" and v in train_rd:
        keep = ~pp.rd.isin(train_rd[v]).values
        rows.append(base | dict(set="phresh_disjoint", n=int(keep.sum()), **m(d.label[keep], d.p[keep])))
S = pd.DataFrame(rows); S.to_csv(f"{R}/all_runs.csv", index=False)
A = S.groupby(["model", "view", "set"]).agg(["mean", "std"]).drop(columns="seed")
A.columns = [f"{a}_{b}" for a, b in A.columns]; A = A.reset_index(); A.to_csv(f"{R}/summary.csv", index=False)

# Paired bootstrap over URLs, averaging AUC over all available seeds of DistilBERT (baselines deterministic)
rng = np.random.default_rng(0)
def boot(ys, ps, qs, B=1000):
    y = np.asarray(ys); n = len(y); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2: continue
        out.append(np.mean([roc_auc_score(y[i], p[i]) for p in ps]) - roc_auc_score(y[i], qs[i]))
    return np.percentile(out, [2.5, 97.5])
ci = []
for v, split in [("E2host", "test"), ("E4", "phresh_test"), ("E3", "phresh_test"), ("P", "phresh_test"), ("E4norm", "phresh_test"), ("E4", "phresh_dj"), ("E3", "phresh_dj"), ("P", "phresh_dj"), ("E4norm", "phresh_dj")]:
    sp = "phresh_test" if split == "phresh_dj" else split
    seeds = [cache[k] for k in cache if k[0] == "DistilBERT" and k[1] == v and k[3] == sp]
    if not seeds or ("charLR", v, 0, sp) not in cache: continue
    b = cache[("charLR", v, 0, sp)]; keep = np.ones(len(b), bool)
    if split == "phresh_dj": keep = ~pp.rd.isin(train_rd[v]).values
    y = b.label.values[keep]; ps = [d.p.values[keep] for d in seeds]; q = b.p.values[keep]
    lo, hi = boot(y, ps, q)
    ci.append(dict(view=v, set=split, n_seeds=len(seeds), auc=np.mean([roc_auc_score(y, p) for p in ps]), diff=np.mean([roc_auc_score(y, p) for p in ps]) - roc_auc_score(y, q), dlo=lo, dhi=hi))
pd.DataFrame(ci).to_csv(f"{R}/ci.csv", index=False)
# AOPC bootstrap CIs (IG and LIME comprehensiveness minus random)
X = pd.read_csv(f"{R}/xai2_per_url.csv"); xr = []
for v, g in X.groupby("view"):
    for meth in ["ig", "lime"]:
        d = (g[f"comp_{meth}"] - g["comp_rand"]).values; bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        xr.append(dict(view=v, method=meth, comp_minus_rand=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                       comp_k1=None))
pd.DataFrame(xr).to_csv(f"{R}/xai_ci.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
key = A[A.set.isin(["test", "phresh_test", "phresh_disjoint", "phi_legit", "legit_deep2", "legit_home", "perturb2:home_rewrite", "perturb2:path_append", "perturb2:brand_subdomain", "perturb2:free_hosting"])]
print(key.pivot_table(index=["view", "model"], columns="set", values="acc_mean").round(3).to_string())
print(A[A.set.isin(["test", "phresh_test", "phresh_disjoint"])][["model", "view", "set", "auc_mean", "auc_std", "fpr_mean", "tpr_mean", "prec0.01_mean", "prec0.001_mean"]].round(4).to_string(index=False))
print(pd.DataFrame(ci).round(4).to_string(index=False)); print(pd.DataFrame(xr).round(3).to_string(index=False))
