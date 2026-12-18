# Regenerates every table and figure used by paper/main.tex from result files (no hand-typed numbers).
import pandas as pd, numpy as np, matplotlib, json; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
P = "paper"; R = "results/v2"
C = {"E0": "#b2182b", "E3": "#ef8a62", "P": "#67a9cf", "E4": "#2166ac"}
VN = {"E0": "E0 (PhiUSIIL)", "E3": "E3 (cross-source)", "P": "P (PhreshPhish)", "E4": "E4 (source-balanced)"}
S = pd.read_csv(f"{R}/summary.csv"); old = pd.read_csv("results/kaggle_summary.csv"); ob = pd.read_csv("results/baselines.csv")
def g(model, view, s, col="acc_mean"):
    x = S[(S.model == model) & (S.view == view) & (S.set == s)]; return float(x[col].iloc[0]) if len(x) else np.nan
f3 = lambda x: "--" if pd.isna(x) else f"{x:.3f}"
pct = lambda x: "--" if pd.isna(x) else f"{100*x:.1f}"

# ---- Table: in-distribution (3 transformers, old grid) + host-only domain-grouped (v2) ----
M = {"distilbert-base-uncased": "DistilBERT", "distilbert-base-cased": "DistilBERT-cased", "bert-base-uncased": "BERT-base"}
L = []
for mo, nm in M.items():
    cells = []
    for v in ["E0", "E2raw", "E1"]:
        x = old[(old.split == "test") & (old.view == v) & (old.model == mo)].iloc[0]; cells += [f"{x.auc_mean:.4f}", f"{x.mcc_mean:.3f}"]
    cells += ([f"{g('DistilBERT','E2host','test','auc_mean'):.4f}", f"{g('DistilBERT','E2host','test','mcc_mean'):.3f}"] if nm == "DistilBERT" else ["--", "--"])
    L.append(f"{nm} & " + " & ".join(cells) + r" \\")
for b, nm in [("rule", "Rule"), ("charLR", "Char-LR")]:
    cells = []
    for v in ["E0", "E2raw", "E1", "E2host"]:
        x = ob[(ob.model == b) & (ob.view == v) & (ob.set == "test")].iloc[0]; cells += [f"{x.auc:.4f}", f"{x.mcc:.3f}"]
    L.append(f"{nm} & " + " & ".join(cells) + r" \\")
open(f"{P}/tab_main.tex", "w").write("\\begin{tabular}{lcccccccc}\\toprule\n & \\multicolumn{2}{c}{E0 raw} & \\multicolumn{2}{c}{E2 grouped} & \\multicolumn{2}{c}{E1 host-only} & \\multicolumn{2}{c}{E2-host}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nModel & AUC & MCC & AUC & MCC & AUC & MCC & AUC & MCC\\\\\\midrule\n" + "\n".join(L[:3]) + "\n\\midrule\n" + "\n".join(L[3:]) + "\n\\bottomrule\\end{tabular}\n")

# ---- Table: cross-source (centerpiece) ----
def p3(mo, v):
    xs = [g(mo, v, f"perturb3:{a}") for a in ["brand_subdomain_var", "brand_subdomain_path", "login_path_var", "free_hosting_var"]]
    return np.nan if any(pd.isna(x) for x in xs) else float(np.mean(xs))
L = []
for v in ["E0", "E3", "P", "E4", "E4norm"]:
    for mo, nm in [("DistilBERT", "DistilBERT"), ("charLR", "Char-LR"), ("formatLR", "Format-LR")]:
        a = g(mo, v, "phresh_disjoint", "auc_mean"); sd = g(mo, v, "phresh_disjoint", "auc_std")
        auc = f"{a:.3f}" + (f"$\\pm${sd:.3f}" if not pd.isna(sd) else "")
        cells = [auc, pct(g(mo, v, "phresh_disjoint", "tpr@0.01_mean")), f3(g(mo, v, "phresh_disjoint", "prec0.01_mean")),
                 pct(g(mo, v, "phi_legit")), pct(g(mo, v, "legit_home_dj")), pct(g(mo, v, "legit_deep2_dj")),
                 pct(g(mo, v, "perturb2:home_rewrite")), pct(g(mo, v, "perturb2:brand_subdomain")), pct(g(mo, v, "perturb2:path_append")), pct(p3(mo, v))]
        vn = {"E4norm": "E4-norm"}.get(v, v)
        L.append(f"{vn if nm=='DistilBERT' else ''} & {nm} & " + " & ".join(cells) + r" \\")
    L.append("\\midrule")
open(f"{P}/tab_cross.tex", "w").write(
 "\\begin{tabular}{llcccccccccc}\\toprule\n & & \\multicolumn{3}{c}{PhreshPhish test, unseen domains} & \\multicolumn{3}{c}{Legitimate, \\% correct} & \\multicolumn{4}{c}{Rewritten phishing, \\% detected}\\\\\n"
 "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-12}\nTrain & Model & AUC & TPR@1\\%FPR & Prec.@1\\% & PhiUSIIL & Home pages & Deep links & Home & Brand sub. & Login path & Varied\\\\\\midrule\n"
 + "\n".join(L[:-1]) + "\n\\bottomrule\\end{tabular}\n")

# ---- Figure: format priors (DistilBERT) ----
cats = [("legit_deep2_dj", "Legit\ndeep links"), ("legit_home_dj", "Legit\nhome pages"), ("phi_legit", "PhiUSIIL\nlegit"),
        ("perturb2:home_rewrite", "Phish as\nhome page"), ("perturb2:path_append", "Phish with\nlogin path")]
C["E4norm"] = "#542788"; VN["E4norm"] = "E4-norm (format-normalised)"
fig, ax = plt.subplots(figsize=(3.5, 2.0)); w = .16
for j, v in enumerate(["E0", "E3", "P", "E4", "E4norm"]):
    ys = [g("DistilBERT", v, c) for c, _ in cats]; es = [g("DistilBERT", v, c, "acc_std") for c, _ in cats]
    ax.bar(np.arange(5) + (j - 2) * w, ys, w, yerr=es, color=C[v], label=VN[v], error_kw=dict(lw=.6))
ax.axvline(2.5, c="grey", lw=.5, ls=":"); ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l in cats], fontsize=6)
ax.set_ylabel("Correctly classified"); ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.38))
fig.savefig(f"{P}/fig_priors.pdf"); fig.savefig("figures/fig_priors.png")

# ---- Figure: IG tokens (unique tokens per URL, toward predicted class), E0 vs E4 ----
T = pd.read_csv(f"{R}/xai2_top_tokens.csv")
grp = [("phi_legit", "PhiUSIIL legit"), ("phi_phish", "PhiUSIIL phish"), ("deeplink", "Legit deep links"), ("pp_phish", "PhreshPhish phish")]
fig, axs = plt.subplots(2, 4, figsize=(7, 2.6))
for i, v in enumerate(["E0", "E4"]):
    for j, (s, t) in enumerate(grp):
        x = T[(T.view == v) & (T.group == s)].head(5)[::-1]; ax = axs[i, j]
        ax.barh(x.token, x.n / 60, color=C[v]); ax.set_xlim(0, 1); ax.set_title(f"{v}: {t}", fontsize=6.5); ax.tick_params(labelsize=6)
        if i == 1: ax.set_xlabel("Share of URLs with token in top-3", fontsize=6)
fig.tight_layout(); fig.savefig(f"{P}/fig_ig_tokens.pdf"); fig.savefig("figures/fig_ig_tokens.png")

# ---- Table: XAI faithfulness / stability ----
X = pd.read_csv(f"{R}/xai2_per_url.csv"); X = X.groupby("view").mean(numeric_only=True)
L = [f"{v} & {X.loc[v,'comp_ig']:.3f} & {X.loc[v,'comp_lime']:.3f} & {X.loc[v,'comp_rand']:.3f} & {X.loc[v,'suff_ig']:.3f} & {X.loc[v,'suff_lime']:.3f} & {X.loc[v,'suff_rand']:.3f} & {X.loc[v,'lime_stab']:.2f} & {X.loc[v,'lime_ig_agree']:.2f}\\\\" for v in ["E0", "E3", "E4"]]
open(f"{P}/tab_xai.tex", "w").write("\\begin{tabular}{lcccccccc}\\toprule\n & \\multicolumn{3}{c}{Compr.\\ $\\uparrow$} & \\multicolumn{3}{c}{Suff.\\ $\\downarrow$} & \\multicolumn{2}{c}{Top-5 Jaccard}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\nModel & IG & LIME & Rand. & IG & LIME & Rand. & LIME seeds & LIME--IG\\\\\\midrule\n" + "\n".join(L) + "\n\\bottomrule\\end{tabular}\n")

# ---- Table: latency (end-to-end incl. tokenization, PhreshPhish URLs) ----
lat = pd.concat([pd.read_csv(f"{R}/latency2.csv"), pd.read_csv(f"{R}/latency_charlr.csv")])
L = []
for (mo, d), x in lat.groupby(["model", "device"], sort=False):
    L.append(f"{mo} & {'T4 GPU' if d=='cuda' else 'CPU, 2 threads' if mo!='Char-LR' else 'CPU, 1 thread'} & {x[x.batch==1].ms_per_url.iloc[0]:.2f} & {x[x.batch==256].ms_per_url.iloc[0]:.2f}\\\\")
open(f"{P}/tab_latency.tex", "w").write("\\begin{tabular}{llrr}\\toprule\nModel & Device & Batch 1 & Batch 256\\\\\\midrule\n" + "\n".join(L) + "\n\\bottomrule\\end{tabular}\n")

# ---- Table: examples (seed 0 predictions) ----
def pred(v, s):
    return pd.read_csv(f"{R}/preds/distilbert-base-uncased_L64_{v}_s0_{s}.csv").set_index("url").p
ex = [("legit_deep2", "https://www.britannica.com"), ("legit_home", None), ("phi_legit", None), ("perturb2", "paypal.com")]
rows = []
for s, hint in [("legit_deep2", None), ("legit_home", None), ("phi_legit", None), ("perturb2", "home"), ("perturb2", "path")]:
    d = pd.read_csv(f"data/views/EXT_{s}.csv")
    if s == "perturb2": d = d[d.attack == ("home_rewrite" if hint == "home" else "path_append")]
    d = d[d.url.str.len().between(24, 44) & ~d.url.str.contains(r"\d+\.\d+\.\d+\.\d+")]
    ps = {v: pred(v, s) for v in ["E0", "E3", "E4"]}
    for u in d.url.sample(30, random_state=1):
        q = [float(ps[v].loc[u].iloc[0] if hasattr(ps[v].loc[u], "iloc") else ps[v].loc[u]) for v in ["E0", "E3", "E4"]]
        rows.append((s, u, int(d[d.url == u].label.iloc[0]), *q))
E = pd.DataFrame(rows, columns=["set", "url", "label", "E0", "E3", "E4"])
pick = []
for s in ["legit_deep2", "legit_home", "phi_legit"]:
    x = E[E.set == s]; pick.append(x.loc[(x.E0 > .5) | (x.E3 > .5)].head(1) if ((x.E0 > .5) | (x.E3 > .5)).any() else x.head(1))
x = E[E.set == "perturb2"]; pick.append(x.head(2))
E = pd.concat(pick); E.to_csv(f"{R}/examples.csv", index=False)
esc = lambda u: u.replace("_", "\\_")
L = [f"\\texttt{{{esc(u)}}} & {'L' if y==0 else 'P'} & {a:.2f} & {b:.2f} & {c:.2f}\\\\" for u, y, a, b, c in zip(E.url, E.label, E.E0, E.E3, E.E4)]
open(f"{P}/tab_examples.tex", "w").write("\\begin{tabular}{lcccc}\\toprule\nURL & True & E0 & E3 & E4\\\\\\midrule\n" + "\n".join(L) + "\n\\bottomrule\\end{tabular}\n")

# ---- Figure: score distributions on PhreshPhish legit / phish (E0, E3, E4 DistilBERT s0) ----
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.6), sharey=True)
for ax, lab, t in zip(axs, [0, 1], ["PhreshPhish legitimate", "PhreshPhish phishing"]):
    for v in ["E0", "E3", "E4"]:
        d = pd.read_csv(f"{R}/preds/distilbert-base-uncased_L64_{v}_s0_phresh_test.csv"); p = d.p[d.label == lab]
        ax.hist(p, bins=np.linspace(0, 1, 21), histtype="step", lw=1.1, color=C[v], label=v, weights=np.ones(len(p)) / len(p))
    ax.set_title(t)
fig.supxlabel("Predicted phishing probability", fontsize=7, y=-0.06); axs[0].set_ylabel("Fraction of URLs"); axs[0].legend(frameon=False, loc="center", fontsize=6)
fig.savefig(f"{P}/fig_scores.pdf"); fig.savefig("figures/fig_scores.png")
print(E.to_string()); print(open(f"{P}/tab_cross.tex").read()); print(open(f"{P}/tab_xai.tex").read()); print(open(f"{P}/tab_latency.tex").read())
