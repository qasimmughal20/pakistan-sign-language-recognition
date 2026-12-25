import argparse
import csv
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import psl_features as PF
import psl_model as PM

BASE = Path(__file__).resolve().parent
DATA, RES = BASE / "data", BASE / "results"
USER_FILE = DATA / "user_samples.npz"

SEED, TEST_SIZE = 42, 0.2
SVM_C, SVM_GAMMA = 100, 5e-5        # gamma picked from a sweep (see README: 0.00003-0.00013 all within 1 point)
FEATURES = "v2"
AUG_COPIES = 2                      # augmented copies of every dataset sample
USER_REPEAT, USER_AUG = 3, 6        # your own samples: 3 plain copies + 6 augmented copies each (they matter most)
EXCLUDE, MAX_EMPTY, MIN_PER_CLASS = {"test_word"}, 0.8, 10    # same cleaning rules as psl_code.py


def say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- data
def load_clean():
    """Raw dataset -> cleaned arrays. Same rules, same order as psl_code.py, so the train/test split is identical."""
    for n in ("X", "y", "source", "ids"):
        if not (DATA / f"{n}.npy").exists():
            raise FileNotFoundError(f"data/{n}.npy not found. Run  python psl_code.py PakistanSignLanguageDataset.zip "
                                    "once (it creates data/), or copy your data/ folder here.")
    X, y = np.load(DATA / "X.npy"), np.array([s.strip() for s in np.load(DATA / "y.npy")])
    src, ids = np.load(DATA / "source.npy"), np.load(DATA / "ids.npy")
    k = ~np.isin(y, list(EXCLUDE))
    X, y, src, ids = X[k], y[k], src[k], ids[k]
    bad = ~np.isfinite(X).all(axis=(1, 2))
    empty = (np.abs(X).sum(axis=2) == 0).mean(axis=1)
    seen, dup = {}, np.zeros(len(X), bool)
    for i, x in enumerate(X):
        if empty[i] == 1.0:
            continue
        h = hashlib.md5(x.tobytes()).hexdigest()
        if h in seen:
            dup[i] = True
        else:
            seen[h] = i
    k = ~(bad | (empty > MAX_EMPTY) | dup)
    X, y, src, ids = X[k], y[k], src[k], ids[k]
    cnt = Counter(y.tolist())
    k = np.array([cnt[c] >= MIN_PER_CLASS for c in y])
    return X[k], y[k], src[k], ids[k]


class Base:
    """Cleaned dataset, live-style (trimmed + resampled), integer labels, and the fixed train/test split."""

    def __init__(self):
        X, y, self.src, self.ids = load_clean()
        self.names = sorted(set(y.tolist()))
        self.y = np.searchsorted(self.names, y)
        self.LS = np.stack([PF.live_style(x) for x in X]).astype(np.float32)
        self.train, self.test = train_test_split(np.arange(len(self.y)), test_size=TEST_SIZE,
                                                 stratify=self.y, random_state=SEED)


def load_user(names):
    """Own recordings -> (X (n,60,126), y int) or None. Words not in the vocabulary are ignored."""
    if not USER_FILE.exists():
        return None
    d = np.load(USER_FILE, allow_pickle=False)
    keep = np.array([w in names for w in d["y"]])
    if not keep.any():
        return None
    return d["X"][keep].astype(np.float32), np.searchsorted(names, d["y"][keep])


# ---------------------------------------------------------------- training
def train_model(base, idx, user=None, progress=say, seed=SEED):
    rng = np.random.default_rng(seed)
    Fs, ys = [], []

    def add(Xraw, y, label):
        progress(label)
        Fs.append(PF.features(Xraw, FEATURES))
        ys.append(y)

    add(base.LS[idx], base.y[idx], f"features: dataset samples ({len(idx)})")
    for k in range(AUG_COPIES):
        add(np.stack([PF.augment(x, rng) for x in base.LS[idx]]), base.y[idx], f"features: augmented copy {k + 1}/{AUG_COPIES}")
    if user is not None:
        Xu, yu = user
        for _ in range(USER_REPEAT):
            add(Xu, yu, f"features: your {len(Xu)} recordings")
        for k in range(USER_AUG):
            add(np.stack([PF.augment(x, rng) for x in Xu]), yu, f"features: your recordings, augmented {k + 1}/{USER_AUG}")
    F, y = np.concatenate(Fs), np.concatenate(ys)
    progress(f"training SVM on {len(y)} samples x {F.shape[1]} features (about a minute) ...")
    model = Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(kernel="rbf", C=SVM_C, gamma=SVM_GAMMA, random_state=SEED))])
    return model.fit(F, y)


def conf_table(pred, X, y_true, names):
    """Predict held-out live-style samples with the real Predictor; return arrays (correct, raw margin)."""
    ok, raw = [], []
    for x, t in zip(X, y_true):
        r = pred.predict(x)
        ok.append(r["word"] == names[t])
        raw.append(r["raw"])
    return np.array(ok), np.array(raw)


def pick_threshold(ok, raw, scale, target=0.95):
    """Smallest confidence threshold at which the ACCEPTED predictions are >= target accurate."""
    conf = np.clip(raw / scale, 0, 1)
    for t in np.arange(0.10, 0.95, 0.05):
        acc = conf >= t
        if acc.sum() and ok[acc].mean() >= target:
            return float(round(t, 2)), float(acc.mean()), float(ok[acc].mean())
    t = 0.5
    return t, float((conf >= t).mean()), float(ok[conf >= t].mean()) if (conf >= t).any() else 0.0


def finish_threshold(model, base, names, progress=say):
    """Confidence scale from held-out same-camera data; threshold from the HARDER new-camera setting
    (train on webcam, test on mobile) - same-camera data is too easy to tell you where wrong words start."""
    pred = PM.Predictor(model, names, FEATURES)
    ok, raw = conf_table(pred, base.LS[base.test], base.y[base.test], names)
    scale = float(np.percentile(raw[ok], 90))
    progress(f"held-out (same cameras): accuracy {ok.mean() * 100:.1f}% | confidence scale {scale:.2f}")
    web, mob = np.where(base.src == "MP_Data")[0], np.where(base.src == "MP_Data_mobile")[0]
    t = 0.30
    if len(web) and len(mob):
        progress("calibrating the confidence threshold on a new-camera experiment ...")
        m2 = train_model(base, web, progress=lambda s: None)
        ok2, raw2 = conf_table(PM.Predictor(m2, names, FEATURES), base.LS[mob], base.y[mob], names)
        t, accept, acc = pick_threshold(ok2, raw2, scale)
        progress(f"new camera: accuracy {ok2.mean() * 100:.1f}% | threshold {t:.2f} -> accepts {accept * 100:.1f}% "
                 f"of signs, {acc * 100:.1f}% of those correct")
    return scale, t, ok.mean()


# ---------------------------------------------------------------- commands
def cmd_holdout():
    base = Base()
    model = train_model(base, base.train)
    scale, t, acc = finish_threshold(model, base, base.names)
    PM.save_bundle(PM.FACTORY_MODEL, model, base.names, FEATURES, t, scale,
                   trained_on=f"factory model (80% train split, held-out acc {acc * 100:.1f}%)")
    say(f"Saved {PM.FACTORY_MODEL}")


def cmd_final(progress=say):
    """All dataset data + your recordings -> personal model. Also used by the app (U key)."""
    base = Base()
    user = load_user(base.names)
    n_user = 0 if user is None else len(user[0])
    progress(f"dataset: {len(base.y)} samples | your recordings: {n_user}")
    model = train_model(base, np.arange(len(base.y)), user, progress)
    # threshold / scale: reuse the factory model's (they were measured on held-out data), else safe defaults
    scale, t = 0.9, 0.35
    if PM.FACTORY_MODEL.exists():
        import joblib
        b = joblib.load(PM.FACTORY_MODEL)
        scale, t = b.get("conf_scale", scale), b.get("threshold", t)
    PM.save_bundle(PM.USER_MODEL, model, base.names, FEATURES, t, scale,
                   trained_on="personal model (all data" + (")" if not n_user else " + your recordings)"), n_user=n_user)
    progress(f"Saved {PM.USER_MODEL}")


def cmd_evaluate():
    base = Base()
    rows = []

    def fit_eval(tr, te, user=None):
        m = train_model(base, tr, user, progress=lambda s: None)
        p = m.predict(PF.features(base.LS[te], FEATURES))
        return accuracy_score(base.y[te], p), f1_score(base.y[te], p, average="macro")

    t0 = time.time()
    a, f = fit_eval(base.train, base.test)
    rows.append(("random 80/20 split (same cameras)", a, f)); say(f"random split: acc {a * 100:.1f}%  F1 {f:.3f}")
    web, mob = np.where(base.src == "MP_Data")[0], np.where(base.src == "MP_Data_mobile")[0]
    a, f = fit_eval(web, mob)
    rows.append(("train webcam -> test mobile (new camera)", a, f)); say(f"cross-camera: acc {a * 100:.1f}%  F1 {f:.3f}")
    rs = np.random.default_rng(1)
    for k in (1, 3, 5):
        cal = np.concatenate([rs.choice(mob[base.y[mob] == c], size=k, replace=False) for c in range(len(base.names))])
        rest = np.setdiff1d(mob, cal)
        a, f = fit_eval(web, rest, (base.LS[cal], base.y[cal]))
        rows.append((f"new camera + {k} own recordings per word", a, f))
        say(f"calibration with {k}/word ({k * len(base.names)} recordings): acc {a * 100:.1f}%  F1 {f:.3f}")
    RES.mkdir(exist_ok=True)
    with open(RES / "live_eval.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["experiment", "accuracy", "macro_f1"])
        for r in rows:
            w.writerow([r[0], round(r[1], 4), round(r[2], 4)])
    say(f"saved results/live_eval.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--holdout", action="store_true", help="factory model on the 80%% train split only")
    g.add_argument("--evaluate", action="store_true", help="honest held-out evaluation")
    a = ap.parse_args()
    try:
        cmd_holdout() if a.holdout else cmd_evaluate() if a.evaluate else cmd_final()
    except FileNotFoundError as e:
        sys.exit(str(e))
