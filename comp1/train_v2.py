"""Feature engineering + stacking: OOF linear text models -> LightGBM + CatBoost. Writes submission.csv.

Usage: python train.py [--dump]
"""
import os
import re

import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

CACHE = os.path.expanduser("~/.cache/nthu_dl")
OUT = os.path.dirname(os.path.abspath(__file__))
SEED = 42
NFOLD = 5

f = pd.read_pickle(os.path.join(CACHE, "parsed.pkl"))
is_tr = f["Popularity"].notna().values
y = (f.loc[is_tr, "Popularity"].values > 0).astype(int)
ntr = is_tr.sum()
skf = StratifiedKFold(NFOLD, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(ntr), y))


def clean_author(a):
    a = re.sub(r"\d{4}-\d{2}-\d{2}.*$", "", a)
    a = re.sub(r"^by\s+", "", a.strip())
    return a.strip()


f["author"] = f["author"].map(clean_author)


def oof_linear(X, name, C=1.0):
    """Out-of-fold logistic regression score for sparse text features."""
    X = X.tocsr()
    Xtr, Xte = X[:ntr], X[ntr:]
    oof = np.zeros(ntr)
    pred = np.zeros(X.shape[0] - ntr)
    for tr_i, va_i in folds:
        m = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
        m.fit(Xtr[tr_i], y[tr_i])
        oof[va_i] = m.decision_function(Xtr[va_i])
        pred += m.decision_function(Xte) / NFOLD
    print(f"  [{name}] OOF AUC = {roc_auc_score(y, oof):.4f}")
    return np.concatenate([oof, pred])


# ---------- text-based OOF meta features ----------
META = os.path.join(CACHE, "meta_text.npz")
meta = dict(np.load(META)) if os.path.exists(META) else {}
print("text models" + (" (cached)" if meta else ""))
cv_topic = CountVectorizer(tokenizer=lambda s: [t for t in s.split("|") if t], lowercase=False,
                           min_df=2, binary=True, token_pattern=None).fit(f["topics"])
if not meta:
    tf_body = TfidfVectorizer(max_features=200000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                              stop_words="english")
    meta["lr_body"] = oof_linear(tf_body.fit_transform(f["text"]), "body", C=0.5)
    tf_title = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    meta["lr_title"] = oof_linear(tf_title.fit_transform(f["title"]), "title", C=1.0)
    meta["lr_topics"] = oof_linear(cv_topic.fit_transform(f["topics"]), "topics", C=0.3)
    tf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                              max_features=200000)
    meta["lr_title_char"] = oof_linear(tf_char.fit_transform(f["title"]), "title_char", C=0.5)
    cat_text = ("au_" + f["author"].str.replace(" ", "_") + " ch_" + f["channel"] + " pub_"
                + f["publisher"].str.replace(" ", "_"))
    meta["lr_cat"] = oof_linear(CountVectorizer(min_df=2, token_pattern=r"\S+", binary=True)
                                .fit_transform(cat_text), "author/channel", C=0.3)
    X_all = sp.hstack([tf_body.transform(f["text"]), tf_title.transform(f["title"]),
                       cv_topic.transform(f["topics"])]).tocsr()
    meta["lr_all"] = oof_linear(X_all, "all_sparse", C=0.3)
    np.savez(META, **meta)

# ---------- tabular ----------
num_cols = [c for c in f.columns if c not in
            ("Id", "Popularity", "author", "publisher", "datetime", "title", "channel", "topics", "text")]
X = f[num_cols].copy()
for c in ["author", "channel", "publisher"]:
    X[c + "_cnt"] = f[c].map(f[c].value_counts()).values
for c in ["channel", "publisher"]:
    vc = f[c].value_counts()
    X[c] = pd.Categorical(f[c].where(f[c].isin(vc[vc >= 20].index), "__rare__"))
# publishing density: how crowded was the day / hour / channel-day
dt = pd.to_datetime(f["datetime"], errors="coerce", utc=True)
day = dt.dt.floor("D").astype(str)
hr = dt.dt.floor("h").astype(str)
X["n_same_day"] = day.map(day.value_counts()).values
X["n_same_hour"] = hr.map(hr.value_counts()).values
chday = f["channel"] + day
X["n_same_ch_day"] = chday.map(chday.value_counts()).values
X["doy"] = dt.dt.dayofyear
X["minute_of_week"] = X["dow"] * 24 + X["hour"]
# author tenure: position of this article in the author's timeline
X["author_rank"] = f.assign(_t=X["ts"]).groupby("author")["_t"].rank(pct=True).values
tv = cv_topic.transform(f["topics"])
tfreq = np.asarray(tv[:ntr].sum(0)).ravel()
denom = np.maximum(tv.sum(1).A.ravel(), 1)
X["topic_freq_mean"] = (tv @ tfreq) / denom
X["topic_freq_max"] = tv.multiply(tfreq).max(1).toarray().ravel()
for k, v in meta.items():
    X[k] = v


# OOF time-neighbourhood target encoding: popularity of nearby-in-time training articles
def window_mean(ts_ref, y_ref, ts_q, half):
    o = np.argsort(ts_ref)
    t, cs = ts_ref[o], np.concatenate([[0], np.cumsum(y_ref[o])])
    lo = np.searchsorted(t, ts_q - half)
    hi = np.searchsorted(t, ts_q + half)
    n = hi - lo
    return (cs[hi] - cs[lo] + 0.5 * 20) / (n + 20)  # shrink to 0.5


ts_all = X["ts"].fillna(X["ts"].median()).values
grp_all = f["channel"].values
for half in [0.25, 1.0, 3.0, 10.0]:
    for by_ch in [False, True]:
        col = np.zeros(len(X))
        tr_ts = ts_all[:ntr]
        for tr_i, va_i in folds:
            if by_ch:
                for g in np.unique(grp_all[:ntr][va_i]):
                    r = tr_i[grp_all[:ntr][tr_i] == g]
                    q = va_i[grp_all[:ntr][va_i] == g]
                    col[q] = window_mean(tr_ts[r], y[r], tr_ts[q], half)
            else:
                col[va_i] = window_mean(tr_ts[tr_i], y[tr_i], tr_ts[va_i], half)
        te_idx = np.arange(ntr, len(X))
        if by_ch:
            for g in np.unique(grp_all[te_idx]):
                r = np.where(grp_all[:ntr] == g)[0]
                q = te_idx[grp_all[te_idx] == g]
                col[q] = window_mean(tr_ts[r], y[r], ts_all[q], half)
        else:
            col[te_idx] = window_mean(tr_ts, y, ts_all[te_idx], half)
        name = f"te_time_{half}" + ("_ch" if by_ch else "")
        X[name] = col
        print(f"  [{name}] OOF AUC = {roc_auc_score(y, col[:ntr]):.4f}")

# ---------- in-dataset link graph: which articles link to which other articles in the data ----------
LINKS = os.path.join(CACHE, "links.npz")
lk = dict(np.load(LINKS)) if os.path.exists(LINKS) else {}
print("link graph" + (" (cached)" if lk else ""))
if not lk:
    DATA = os.path.expanduser(
        "~/.cache/kagglehub/competitions/2026-data-lab-cup-1-predicting-news-popularity-private")
    html = pd.concat([pd.read_csv(os.path.join(DATA, n), usecols=["Page content"])
                      for n in ("train.csv", "test.csv")], ignore_index=True)["Page content"].values
    title_toks = [set(w for w in re.split(r"[^a-z0-9]+", t.lower().replace("'", "").replace("’", "")) if w)
                  for t in f["title"]]
    by_day = {}
    for i, d in enumerate(dt.dt.normalize()):
        if pd.notna(d):
            by_day.setdefault(d, []).append(i)
    url_re = re.compile(r'href="https?://(?:www\.)?(mashable\.com/\d{4}/\d{2}/\d{2}/[^"#?]+)"')
    slug_re = re.compile(r"mashable\.com/(\d{4})/(\d{2})/(\d{2})/([^/]+)")
    seen = {}

    def resolve(u):
        # article URL -> row: published on the URL's UTC date +-1 day, >= 75% of slug words in the title, unique best
        if u not in seen:
            m = slug_re.match(u)
            best = []
            if m:
                d0 = pd.Timestamp(f"{m[1]}-{m[2]}-{m[3]}", tz="UTC")
                st = set(w for w in m[4].split("-") if w)
                for dd in (d0, d0 + pd.Timedelta(days=1), d0 - pd.Timedelta(days=1)):
                    best += [(len(st & title_toks[i]) / max(len(st), 1), i) for i in by_day.get(dd, [])]
                best.sort(reverse=True)
            ok = best and best[0][0] >= 0.75 and (len(best) == 1 or best[1][0] < best[0][0])
            seen[u] = best[0][1] if ok else None
        return seen[u]

    lk = {"indeg": np.zeros(len(f)), "out_in_data": np.zeros(len(f)), "n_mash_links": np.zeros(len(f))}
    for i, h in enumerate(html):
        us = {u.lower().rstrip("/") for u in url_re.findall(h)}
        hits = {resolve(u) for u in us} - {None, i}
        lk["n_mash_links"][i] = len(us)
        lk["out_in_data"][i] = len(hits)
        for j in hits:
            lk["indeg"][j] += 1
    del html
    np.savez(LINKS, **lk)
for k in ["indeg", "out_in_data", "n_mash_links"]:
    X[k] = lk[k]

# ---------- publishing schedule around each article (publish times of train + test, no labels) ----------
o = np.argsort(ts_all, kind="stable")
t_sorted = ts_all[o]
for w, name in [(1 / 24, "1h"), (3 / 24, "3h"), (12 / 24, "12h"), (1.0, "24h")]:
    X[f"n_before_{name}"] = (np.searchsorted(t_sorted, ts_all, "left")
                             - np.searchsorted(t_sorted, ts_all - w, "left"))
    X[f"n_after_{name}"] = (np.searchsorted(t_sorted, ts_all + w, "right")
                            - np.searchsorted(t_sorted, ts_all, "right"))
pos = np.empty(len(ts_all), int)
pos[o] = np.arange(len(ts_all))
X["gap_prev_h"] = (ts_all - np.r_[np.nan, t_sorted[:-1]][pos]) * 24
X["gap_next_h"] = (np.r_[t_sorted[1:], np.nan][pos] - ts_all) * 24
s = pd.DataFrame({"ts": ts_all, "ch": grp_all}).sort_values("ts")
X["gap_prev_ch_h"] = (s.groupby("ch")["ts"].diff() * 24).reindex(X.index).values
X["gap_next_ch_h"] = (-s.groupby("ch")["ts"].diff(-1) * 24).reindex(X.index).values
X["day_rank"] = pd.Series(ts_all).groupby(day.values).rank(pct=True).values
n_after_ch = np.zeros(len(X))
for g in np.unique(grp_all):
    idx = np.where(grp_all == g)[0]
    tg = np.sort(ts_all[idx])
    n_after_ch[idx] = np.searchsorted(tg, ts_all[idx] + 1.0, "right") - np.searchsorted(tg, ts_all[idx], "right")
X["n_after_ch_24h"] = n_after_ch


# Gaussian-kernel version of the time target encoding (OOF on the same folds)
def kernel_mean(ts_ref, y_ref, ts_q, bw, chunk=1000):
    out = np.empty(len(ts_q))
    for a in range(0, len(ts_q), chunk):
        d = (ts_q[a:a + chunk, None] - ts_ref[None, :]) / bw
        w = np.exp(-0.5 * d * d)
        out[a:a + chunk] = (w @ y_ref + 0.5 * 20) / (w.sum(1) + 20)  # shrink to 0.5
    return out


tr_ts = ts_all[:ntr]
for bw in [0.5, 2.0]:
    col = np.zeros(len(X))
    for tr_i, va_i in folds:
        col[va_i] = kernel_mean(tr_ts[tr_i], y[tr_i].astype(float), tr_ts[va_i], bw)
    col[ntr:] = kernel_mean(tr_ts, y.astype(float), ts_all[ntr:], bw)
    X[f"te_kern_{bw}"] = col
    print(f"  [te_kern_{bw}] OOF AUC = {roc_auc_score(y, col[:ntr]):.4f}")
Xtr, Xte = X.iloc[:ntr], X.iloc[ntr:]
X.to_pickle(os.path.join(CACHE, "X_full.pkl"))

params = dict(objective="binary", metric="auc", learning_rate=0.005, num_leaves=15,
              min_child_samples=100, feature_fraction=0.4, bagging_fraction=0.7, bagging_freq=1,
              lambda_l2=10.0, cat_smooth=50, cat_l2=10, max_cat_to_onehot=64, verbose=-1, seed=SEED)
import sys
if "--dump" in sys.argv:
    sys.exit(0)
SEEDS = [42, 7, 2026]
oof = np.zeros(ntr)
pred = np.zeros(len(Xte))
imp = pd.Series(0.0, index=X.columns)
for sd in SEEDS:
    p = dict(params, seed=sd)
    for i, (tr_i, va_i) in enumerate(folds):
        dtr = lgb.Dataset(Xtr.iloc[tr_i], y[tr_i])
        dva = lgb.Dataset(Xtr.iloc[va_i], y[va_i])
        m = lgb.train(p, dtr, 6000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(400, verbose=False)])
        oof[va_i] += m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration) / len(SEEDS)
        pred += m.predict(Xte, num_iteration=m.best_iteration) / (NFOLD * len(SEEDS))
        imp += pd.Series(m.feature_importance("gain"), index=X.columns)
        print(f"  seed {sd} fold {i}: AUC={roc_auc_score(y[va_i], m.predict(Xtr.iloc[va_i], num_iteration=m.best_iteration)):.4f} iters={m.best_iteration}")
print(f"LightGBM OOF AUC = {roc_auc_score(y, oof):.4f}")
print(imp.sort_values(ascending=False).head(25).round(0).to_string())

# ---------- CatBoost (GPU) ----------
cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
Xc = X.copy()
for c in cat_cols:
    Xc[c] = Xc[c].astype(str)
Xc_tr, Xc_te = Xc.iloc[:ntr], Xc.iloc[ntr:]
oof_cb = np.zeros(ntr)
pred_cb = np.zeros(len(Xte))
for sd in SEEDS:
    for i, (tr_i, va_i) in enumerate(folds):
        m = CatBoostClassifier(iterations=5000, learning_rate=0.03, depth=6, l2_leaf_reg=10,
                               eval_metric="AUC", task_type="GPU", od_type="Iter", od_wait=400,
                               gpu_ram_part=0.2,  # default 0.95 reserves ~14 GB VRAM, charged to Windows commit under WSL
                               verbose=0, random_seed=sd)
        m.fit(Xc_tr.iloc[tr_i], y[tr_i], cat_features=cat_cols, eval_set=(Xc_tr.iloc[va_i], y[va_i]))
        oof_cb[va_i] += m.predict_proba(Xc_tr.iloc[va_i])[:, 1] / len(SEEDS)
        pred_cb += m.predict_proba(Xc_te)[:, 1] / (NFOLD * len(SEEDS))
print(f"CatBoost OOF AUC = {roc_auc_score(y, oof_cb):.4f}")


# ---------- rank-average blend ----------
def rank01(a):
    return rankdata(a) / len(a)


oof_bl = np.zeros(ntr)
for _, va_i in folds:
    oof_bl[va_i] = rank01(oof[va_i]) + rank01(oof_cb[va_i])
print(f"Blend mean-fold AUC = {np.mean([roc_auc_score(y[v], oof_bl[v]) for _, v in folds]):.4f}")
final = (rank01(pred) + rank01(pred_cb)) / 2

sub = pd.DataFrame({"Id": f.loc[~is_tr, "Id"].values, "Popularity": final})
sub.to_csv(os.path.join(OUT, "submission.csv"), index=False)
print("wrote submission.csv", sub.shape)
