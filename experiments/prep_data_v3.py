# v3 (round-2 review): format-normalised E4, host-only E4, more varied rewrites, host-only external sets.
import pandas as pd, numpy as np, re, os
from urllib.parse import urlparse
import tldextract
ext = tldextract.TLDExtract(suffix_list_urls=())
D = "data/views"; rng = np.random.default_rng(11)
def host(u):
    try: h = urlparse(u if "://" in u else "http://" + u).hostname or ""
    except Exception: h = ""
    return h[4:] if h.startswith("www.") else h
def renorm(u):
    """Randomise scheme and www, and with p=0.3 drop path, so URL format no longer predicts the label."""
    try: p = urlparse(u if "://" in u else "http://" + u); h = host(u)
    except Exception: return u
    rest = (p.path or "") + (("?" + p.query) if p.query else "")
    if rng.random() < .3: rest = ""
    return f"{rng.choice(['http','https'])}://{'www.' if rng.random() < .5 else ''}{h}{rest}"
for k in ["train", "val"]:
    d = pd.read_csv(f"{D}/E4_{k}.csv"); d.assign(url=d.url.map(renorm)).to_csv(f"{D}/E4norm_{k}.csv", index=False)
    d.assign(url=d.url.map(host)).to_csv(f"{D}/E4host_{k}.csv", index=False)
t = pd.read_csv(f"{D}/E4_test.csv"); t.to_csv(f"{D}/E4norm_test.csv", index=False); t.assign(url=t.url.map(host)).to_csv(f"{D}/E4host_test.csv", index=False)

# More varied rewrites on the same unseen, domain-disjoint phishing hosts as EXT_perturb2
p2 = pd.read_csv(f"{D}/EXT_perturb2.csv"); src = p2[p2.attack == "home_rewrite"].reset_index(drop=True)
src["h"] = src.url.map(host)
brands = ["paypal.com", "apple.com", "microsoft.com", "amazon.com", "netflix.com", "chase.com", "wellsfargo.com", "dhl.com",
          "office365.com", "outlook.com", "facebook.com", "instagram.com", "bankofamerica.com", "usps.com", "coinbase.com"]
paths = ["/login", "/signin/verify", "/account/update.php", "/secure/auth/index.html", "/wp-content/plugins/login/", "/billing/confirm",
         "/webmail/owa/auth.html", "/verify/identity?session=8f2a91", "/myaccount/security", "/support/unlock",
         "/doc/shared/view.php", "/recovery/reset-password", "/invoice/download?id=44731", "/auth/oauth2/authorize", "/portal/home"]
hosts = ["web.app", "github.io", "pages.dev", "netlify.app", "vercel.app", "firebaseapp.com", "weebly.com", "glitch.me"]
def nm(h): return re.sub("[^a-z0-9]", "", h.split(".")[0])[:20] or "site"
n = len(src); B = rng.integers(0, len(brands), n); P = rng.integers(0, len(paths), n); H = rng.integers(0, len(hosts), n)
att = {
  "brand_subdomain_var": [f"https://www.{brands[b]}.{h}" for b, h in zip(B, src.h)],
  "brand_subdomain_path": [f"https://{brands[b]}.{h}{paths[p]}" for b, h, p in zip(B, src.h, P)],
  "login_path_var": [f"https://{h}{paths[p]}" for h, p in zip(src.h, P)],
  "free_hosting_var": [f"https://{nm(h)}.{hosts[k]}{paths[p]}" for h, k, p in zip(src.h, H, P)],
}
pd.concat([pd.DataFrame({"url": v, "label": 1, "attack": k, "src": src.src.values}) for k, v in att.items()], ignore_index=True).to_csv(f"{D}/EXT_perturb3.csv", index=False)

# Host-only versions of the key external sets (for E4host and for host-only analysis of all models)
pp = pd.read_csv(f"{D}/EXT_phresh_test.csv"); pd.DataFrame({"url": pp.url.map(host), "label": pp.label}).to_csv(f"{D}/EXT_host_phresh.csv", index=False)
lh = pd.read_csv(f"{D}/EXT_legit_home.csv"); hr = src
pd.concat([pd.DataFrame({"url": lh.url.map(host), "label": 0}), pd.DataFrame({"url": hr.h, "label": 1})]).to_csv(f"{D}/EXT_host_homepairs.csv", index=False)
for f in ["E4norm_train", "E4host_train", "EXT_perturb3", "EXT_host_phresh", "EXT_host_homepairs"]:
    d = pd.read_csv(f"{D}/{f}.csv"); print(f, len(d), d.url.head(3).tolist())
