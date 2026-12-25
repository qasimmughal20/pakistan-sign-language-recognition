import hashlib
import io
import json
import sys
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ============================================================== CONFIG
SEED = 42
SOURCES = ["MP_Data", "MP_Data_mobile"]
N_FRAMES = 60
MAX_EMPTY_RATIO = 0.8          # drop samples with >80% empty frames
MIN_SAMPLES_PER_CLASS = 10
TEST_SIZE = 0.2
EXCLUDE_LABELS = {"test_word"}   # junk/test folder inside the dataset, not a real sign

DATA, FIG, RES, MOD = Path("data"), Path("figures"), Path("results"), Path("models")
FAST = "--fast" in sys.argv
RELOAD = "--reload" in sys.argv
INSPECT_ONLY = "--inspect" in sys.argv
np.random.seed(SEED)


# ============================================================== 1. LOADING
def frame_key(p: Path):
    return int(p.stem) if p.stem.isdigit() else p.stem


def inspect_zip(zpath: Path):
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        print(f"Zip: {zpath}\nFiles inside: {len(names)}")
        print("First 8 entries:")
        for n in names[:8]:
            print("  ", n)
        npy = [n for n in names if n.lower().endswith(".npy")]
        print(f".npy files: {len(npy)}")
        if npy:
            a = np.load(io.BytesIO(zf.read(npy[0])))
            print(f"One frame: shape={a.shape}, dtype={a.dtype}, nonzero={np.count_nonzero(a)}")


def inspect_folder(root: Path):
    if root.suffix.lower() == ".zip":
        return inspect_zip(root)
    print(f"Root: {root}\n")
    for src in SOURCES:
        d = root / src
        if not d.exists():
            print(f"[!] {src} not found under root")
            continue
        signs = sorted(x for x in d.iterdir() if x.is_dir())
        print(f"== {src}: {len(signs)} sign folders; first 5: {[s.name for s in signs[:5]]}")
        if not signs:
            continue
        samples = sorted(x for x in signs[0].iterdir() if x.is_dir())
        print(f"   samples in '{signs[0].name}': {len(samples)}")
        if samples:
            frames = sorted(samples[0].glob("*.npy"), key=frame_key)
            print(f"   frames in first sample: {len(frames)}")
            if frames:
                a = np.load(frames[0])
                print(f"   one frame: shape={a.shape}, dtype={a.dtype}, "
                      f"min={a.min():.3f}, max={a.max():.3f}, nonzero={np.count_nonzero(a)}")
        print()


def load_from_zip(zpath: Path):
    """Read samples straight from the zip (no extraction -> no 2.5 lakh files on disk)."""
    groups = {}
    zf = zipfile.ZipFile(zpath)
    for name in zf.namelist():
        if not name.lower().endswith(".npy"):
            continue
        parts = name.replace("\\", "/").split("/")
        for i, part in enumerate(parts):
            if part in SOURCES and len(parts) >= i + 4:
                key = (part, parts[i + 1], parts[i + 2])      # source, sign, sample
                groups.setdefault(key, []).append((parts[i + 3], name))
                break
    if not groups:
        sys.exit("No MP_Data/MP_Data_mobile .npy files found in the zip. Run with --inspect.")

    X, y, src, ids, problems = [], [], [], [], []
    keys = sorted(groups)
    print(f"Found {len(keys)} samples in zip. Reading ...")
    for n, key in enumerate(keys, 1):
        frames = sorted(groups[key], key=lambda t: frame_key(Path(t[0])))
        if len(frames) != N_FRAMES:
            problems.append((str(key), f"{len(frames)} frames"))
            continue
        try:
            X.append(np.stack([np.load(io.BytesIO(zf.read(nm))) for _, nm in frames]))
        except Exception as e:
            problems.append((str(key), repr(e)))
            continue
        y.append(key[1]); src.append(key[0]); ids.append("/".join(key))
        if n % 500 == 0:
            print(f"  {n}/{len(keys)}")
    zf.close()
    X = np.array(X, dtype=np.float32)
    y, src, ids = np.array(y), np.array(src), np.array(ids)
    print(f"Loaded {X.shape}; skipped {len(problems)} problem samples")
    for p in problems[:10]:
        print("   skipped:", p)
    for name, arr in [("X", X), ("y", y), ("source", src), ("ids", ids)]:
        np.save(DATA / f"{name}.npy", arr)
    return X, y, src, ids


def load_raw(root: Path):
    """Read every .npy frame into X (N, 60, F). Cached in data/ after first run."""
    DATA.mkdir(exist_ok=True)
    if (DATA / "X.npy").exists() and not RELOAD:
        print("Using cached raw arrays in data/ (use --reload to rebuild)")
        return (np.load(DATA / "X.npy"), np.load(DATA / "y.npy"),
                np.load(DATA / "source.npy"), np.load(DATA / "ids.npy"))

    if root.suffix.lower() == ".zip":
        return load_from_zip(root)

    X, y, src, ids, problems = [], [], [], [], []
    for s in SOURCES:
        d = root / s
        if not d.exists():
            continue
        print(f"Loading {s} ...")
        for sign_dir in sorted(x for x in d.iterdir() if x.is_dir()):
            for sample_dir in sorted(x for x in sign_dir.iterdir() if x.is_dir()):
                frames = sorted(sample_dir.glob("*.npy"), key=frame_key)
                if len(frames) != N_FRAMES:
                    problems.append((str(sample_dir), f"{len(frames)} frames"))
                    continue
                try:
                    X.append(np.stack([np.load(f) for f in frames]))
                except Exception as e:
                    problems.append((str(sample_dir), repr(e)))
                    continue
                y.append(sign_dir.name)
                src.append(s)
                ids.append(f"{s}/{sign_dir.name}/{sample_dir.name}")
    if not X:
        sys.exit("No samples loaded. Run with --inspect and check the folder structure.")
    X = np.array(X, dtype=np.float32)
    y, src, ids = np.array(y), np.array(src), np.array(ids)
    print(f"Loaded {X.shape}; skipped {len(problems)} problem samples")
    for p in problems[:10]:
        print("   skipped:", p)
    for name, arr in [("X", X), ("y", y), ("source", src), ("ids", ids)]:
        np.save(DATA / f"{name}.npy", arr)
    return X, y, src, ids


# ============================================================== 2. FEATURES
def _nan_stat(fn, arr, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nan_to_num(fn(arr, axis=axis))


def extract_features(X):
    """(N, T, F) -> (N, 9F+3). Empty frames (all zeros) are ignored in statistics.

    Per column: mean, std, min, max, mean |velocity|, end-start, 3 segment means.
    Plus 3 presence ratios (all / first half of columns / second half).
    The half-split = hand A / hand B only if frame vector is [hand1 | hand2].
    """
    N, T, F = X.shape
    empty = (np.abs(X).sum(axis=2) == 0)
    Xn = np.where(empty[:, :, None], np.nan, X)

    mean = _nan_stat(np.nanmean, Xn, 1)
    std = _nan_stat(np.nanstd, Xn, 1)
    mn = _nan_stat(np.nanmin, Xn, 1)
    mx = _nan_stat(np.nanmax, Xn, 1)
    vel = _nan_stat(np.nanmean, np.abs(np.diff(Xn, axis=1)), 1)

    k = max(1, T // 6)
    delta = _nan_stat(np.nanmean, Xn[:, -k:], 1) - _nan_stat(np.nanmean, Xn[:, :k], 1)
    segs = [_nan_stat(np.nanmean, Xn[:, s], 1) for s in np.array_split(np.arange(T), 3)]

    half = F // 2
    pres_all = (~empty).mean(axis=1, keepdims=True)
    pres_a = (np.abs(X[:, :, :half]).sum(axis=2) > 0).mean(axis=1, keepdims=True)
    pres_b = (np.abs(X[:, :, half:]).sum(axis=2) > 0).mean(axis=1, keepdims=True)

    feats = np.concatenate([mean, std, mn, mx, vel, delta, *segs, pres_all, pres_a, pres_b],
                           axis=1).astype(np.float32)
    names = [f"{t}_f{j}" for t in ["mean", "std", "min", "max", "vel", "delta", "seg1", "seg2", "seg3"]
             for j in range(F)] + ["presence_all", "presence_colsA", "presence_colsB"]
    return feats, names


# ============================================================== 3. CLEAN + EDA
def clean_and_eda(X, y, src, ids):
    report = []

    def log(m=""):
        print(m)
        report.append(m)

    y = np.array([s.strip() for s in y])
    log("=== VALIDATION ===")
    log(f"Raw shape: {X.shape} (samples, frames, features); classes: {len(set(y))}")
    excl = np.isin(y, list(EXCLUDE_LABELS))
    if excl.any():
        log(f"Removing {excl.sum()} samples of non-sign labels {sorted(EXCLUDE_LABELS)}")
        X, y, src, ids = X[~excl], y[~excl], src[~excl], ids[~excl]

    bad_num = ~np.isfinite(X).all(axis=(1, 2))
    empty_ratio = (np.abs(X).sum(axis=2) == 0).mean(axis=1)
    too_empty = empty_ratio > MAX_EMPTY_RATIO
    log(f"NaN/inf samples: {bad_num.sum()}")
    log(f"Completely empty samples: {(empty_ratio == 1).sum()}")
    log(f"Samples with >{int(MAX_EMPTY_RATIO * 100)}% empty frames: {too_empty.sum()}")

    hashes = [hashlib.md5(x.tobytes()).hexdigest() for x in X]
    seen, dup, conflicts = {}, np.zeros(len(X), bool), 0
    for i, h in enumerate(hashes):
        if empty_ratio[i] == 1.0:      # all-zero samples are identical by nature; handled as "empty"
            continue
        if h in seen:
            dup[i] = True
            conflicts += y[seen[h]] != y[i]
        else:
            seen[h] = i
    log(f"Exact duplicates among non-empty samples: {dup.sum()} (with different label = label error: {conflicts})")

    keep = ~(bad_num | too_empty | dup)
    log(f"\n=== CLEANING ===\nRemoving {(~keep).sum()} samples, keeping {keep.sum()}")
    X, y, src, ids, empty_ratio = X[keep], y[keep], src[keep], ids[keep], empty_ratio[keep]

    cnt = Counter(y.tolist())
    keep2 = np.array([cnt[c] >= MIN_SAMPLES_PER_CLASS for c in y])
    if (~keep2).any():
        log(f"Removing {(~keep2).sum()} samples from classes with < {MIN_SAMPLES_PER_CLASS} samples")
        X, y, src, ids, empty_ratio = X[keep2], y[keep2], src[keep2], ids[keep2], empty_ratio[keep2]
    log(f"Clean shape: {X.shape}, classes: {len(set(y))}")

    # ------------------------------------------------ EDA
    log("\n=== EDA ===")
    FIG.mkdir(exist_ok=True)
    cnt = Counter(y.tolist())
    names, vals = zip(*sorted(cnt.items(), key=lambda kv: -kv[1]))

    plt.figure(figsize=(max(8, len(names) * 0.25), 5))
    plt.bar(range(len(names)), vals)
    plt.xticks(range(len(names)), names, rotation=90, fontsize=7)
    plt.ylabel("Samples"); plt.title("Class distribution")
    plt.tight_layout(); plt.savefig(FIG / "eda_1_class_distribution.png", dpi=150); plt.close()
    log(f"Class sizes: min={min(vals)}, max={max(vals)}, imbalance={max(vals) / min(vals):.2f}")
    majority_acc = max(vals) / sum(vals)
    log(f"  -> majority-class baseline accuracy ~ {majority_acc:.3f}. "
        + ("Classes are imbalanced: rely on macro-F1, not accuracy alone." if max(vals) / min(vals) > 1.5
           else "Classes are fairly balanced."))

    sc = Counter(src.tolist())
    plt.figure(figsize=(4, 4))
    plt.bar(list(sc.keys()), list(sc.values()), color=["tab:blue", "tab:orange"][:len(sc)])
    plt.title("Samples per camera source")
    plt.tight_layout(); plt.savefig(FIG / "eda_2_source_distribution.png", dpi=150); plt.close()
    log(f"Samples per source: {dict(sc)}")

    plt.figure(figsize=(6, 4))
    plt.hist(empty_ratio, bins=30)
    plt.xlabel("Fraction of frames with no landmarks"); plt.ylabel("Samples")
    plt.title("Missing-landmark frames per sample")
    plt.tight_layout(); plt.savefig(FIG / "eda_3_empty_frames.png", dpi=150); plt.close()
    log(f"Samples with any empty frame: {(empty_ratio > 0).mean() * 100:.1f}%")
    for s in sorted(sc):
        log(f"  mean empty ratio [{s}]: {empty_ratio[src == s].mean():.3f}")

    nz = X[X != 0].ravel()
    plt.figure(figsize=(6, 4))
    plt.hist(nz, bins=80); plt.title("Distribution of non-zero landmark values")
    plt.tight_layout(); plt.savefig(FIG / "eda_4_value_distribution.png", dpi=150); plt.close()
    log(f"Non-zero values: range {nz.min():.3f}..{nz.max():.3f}, mean {nz.mean():.3f}, std {nz.std():.3f}")

    rng = np.random.default_rng(SEED)
    pick = rng.choice(sorted(set(y)), size=min(3, len(set(y))), replace=False)
    col = int(np.argmax(X.reshape(-1, X.shape[2]).std(axis=0)))
    fig, axes = plt.subplots(1, len(pick), figsize=(5 * len(pick), 3.5), sharey=True)
    for ax, cls in zip(np.atleast_1d(axes), pick):
        for i in np.where(y == cls)[0][:5]:
            ax.plot(X[i][:, col], alpha=0.7)
        ax.set_title(f"'{cls}' - column {col}"); ax.set_xlabel("frame")
    plt.tight_layout(); plt.savefig(FIG / "eda_5_trajectories.png", dpi=150); plt.close()
    log("Fig 5: same sign repeated -> similar curves; different signs -> different shapes.")

    i0 = np.where(y == pick[0])[0][0]
    plt.figure(figsize=(9, 4))
    plt.imshow(X[i0].T, aspect="auto", cmap="viridis")
    plt.xlabel("frame"); plt.ylabel("feature index"); plt.colorbar()
    plt.title(f"Landmark sequence of one '{pick[0]}' sample")
    plt.tight_layout(); plt.savefig(FIG / "eda_6_sample_heatmap.png", dpi=150); plt.close()

    Fe, _ = extract_features(X)
    Z = PCA(n_components=2, random_state=SEED).fit_transform((Fe - Fe.mean(0)) / (Fe.std(0) + 1e-8))
    codes = {c: i for i, c in enumerate(sorted(set(y)))}
    plt.figure(figsize=(7, 6))
    plt.scatter(Z[:, 0], Z[:, 1], c=[codes[c] for c in y], cmap="nipy_spectral", s=8)
    plt.title("PCA (2D) of engineered features, coloured by sign")
    plt.tight_layout(); plt.savefig(FIG / "eda_7_pca.png", dpi=150); plt.close()
    log("Fig 7: clear clusters -> separable classes; heavy overlap -> harder problem.")

    RES.mkdir(exist_ok=True)
    (RES / "cleaning_report.txt").write_text("\n".join(report), encoding="utf-8")
    return X, y, src, ids, empty_ratio


# ============================================================== 4. TRAIN + EVALUATE
def metrics(yt, yp):
    return dict(
        accuracy=accuracy_score(yt, yp),
        macro_precision=precision_score(yt, yp, average="macro", zero_division=0),
        macro_recall=recall_score(yt, yp, average="macro", zero_division=0),
        macro_f1=f1_score(yt, yp, average="macro", zero_division=0),
    )


def tf_available():
    """True only if TensorFlow imports AND works (it fails on e.g. Python 3.14)."""
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow  # noqa: F401
        from tensorflow import keras  # noqa: F401
        return True
    except Exception as e:
        print(f"  TensorFlow unusable ({type(e).__name__}) -> using scikit-learn MLPClassifier instead")
        return False


def train_mlp(Xa, ya, n_classes, seed=SEED):
    """MLP on engineered features (Keras if available, else sklearn MLPClassifier).
    Validation slice is taken from the TRAIN data only.
    Returns dict(name, predict, val_f1, obj, scaler, kind)."""
    a, v = train_test_split(np.arange(len(ya)), test_size=0.15, stratify=ya, random_state=seed)

    if tf_available():
        import tensorflow as tf
        from tensorflow import keras
        tf.keras.utils.set_random_seed(seed)
        scaler = StandardScaler().fit(Xa[a])
        A, V = scaler.transform(Xa[a]), scaler.transform(Xa[v])
        model = keras.Sequential([
            keras.layers.Input(shape=(A.shape[1],)),
            keras.layers.Dense(256, activation="relu"), keras.layers.Dropout(0.4),
            keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.3),
            keras.layers.Dense(n_classes, activation="softmax"),
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        model.fit(A, ya[a], validation_data=(V, ya[v]), epochs=5 if FAST else 150,
                  batch_size=64, callbacks=[es], verbose=0)
        val_f1 = f1_score(ya[v], model.predict(V, verbose=0).argmax(1), average="macro", zero_division=0)
        return dict(name="MLP (Keras)", kind="keras", obj=model, scaler=scaler, val_f1=val_f1,
                    predict=lambda Xn: model.predict(scaler.transform(Xn), verbose=0).argmax(1))

    from sklearn.neural_network import MLPClassifier
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                           early_stopping=True, n_iter_no_change=10,
                                           max_iter=30 if FAST else 300, random_state=seed))])
    pipe.fit(Xa[a], ya[a])
    val_f1 = f1_score(ya[v], pipe.predict(Xa[v]), average="macro", zero_division=0)
    return dict(name="MLP (sklearn)", kind="sklearn", obj=pipe, scaler=None, val_f1=val_f1,
                predict=pipe.predict)


def train_and_evaluate(X, y_str, src, ids, empty_ratio):
    for d in (RES, FIG, MOD):
        d.mkdir(exist_ok=True)

    le = LabelEncoder().fit(y_str)
    y = le.transform(y_str)
    n_classes = len(le.classes_)
    F, feat_names = extract_features(X)
    print(f"\nSamples: {len(y)}, classes: {n_classes}, feature matrix: {F.shape}")

    # split FIRST; test set is never used for tuning
    tr, te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=SEED)
    Xtr, Xte, ytr, yte = F[tr], F[te], y[tr], y[te]
    print(f"Train {len(tr)} / Test {len(te)}")

    results, preds, fitted = [], {}, {}

    base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    p = base.predict(Xte)
    results.append(dict(model="Baseline (majority)", cv_macro_f1=np.nan, **metrics(yte, p)))
    preds["Baseline (majority)"] = p

    cv = StratifiedKFold(n_splits=3 if FAST else 5, shuffle=True, random_state=SEED)
    sk_models = {
        "Decision Tree": (
            Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
            {"clf__max_depth": [None, 15] if FAST else [None, 10, 20],
             "clf__min_samples_leaf": [1, 3] if FAST else [1, 3, 5]}),
        "SVM": (
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", random_state=SEED))]),
            {"clf__C": [1, 10] if FAST else [1, 10, 100],
             "clf__gamma": ["scale"] if FAST else ["scale", 0.0005, 0.005]}),
    }
    best_params = {}
    for name, (pipe, grid) in sk_models.items():
        print(f"\nTuning {name} (CV on train only) ...")
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1).fit(Xtr, ytr)
        best_params[name] = gs.best_params_
        print(f"  best: {gs.best_params_}  cv macro-F1={gs.best_score_:.4f}")
        p = gs.predict(Xte)
        results.append(dict(model=name, cv_macro_f1=gs.best_score_, **metrics(yte, p)))
        preds[name], fitted[name] = p, gs.best_estimator_

    print("\nTraining MLP ...")
    mlp = train_mlp(Xtr, ytr, n_classes)
    mlp_name = mlp["name"]
    p = mlp["predict"](Xte)
    results.append(dict(model=mlp_name, cv_macro_f1=mlp["val_f1"], **metrics(yte, p)))
    preds[mlp_name] = p
    if mlp["kind"] == "sklearn":
        fitted[mlp_name] = mlp["obj"]
    print(f"  {mlp_name}: validation macro-F1={mlp['val_f1']:.4f}")

    res = pd.DataFrame(results).round(4)
    res.to_csv(RES / "metrics_summary.csv", index=False)
    print("\n=== TEST RESULTS ===\n" + res.to_string(index=False))

    cand = res[res.model != "Baseline (majority)"].dropna(subset=["cv_macro_f1"])
    best = cand.sort_values("cv_macro_f1", ascending=False).iloc[0].model
    print(f"\nSelected model (by CV/validation macro-F1, not test): {best}")

    for name, p in preds.items():
        rep = classification_report(yte, p, labels=range(n_classes), target_names=le.classes_,
                                    output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.round(3).to_csv(RES / f"report_{name.split()[0].lower()}.csv")

    # confusion matrix + per-class F1
    pb = preds[best]
    cm = confusion_matrix(yte, pb, labels=range(n_classes), normalize="true")
    side = max(8, n_classes * 0.28)
    plt.figure(figsize=(side, side))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(n_classes), le.classes_, rotation=90, fontsize=6)
    plt.yticks(range(n_classes), le.classes_, fontsize=6)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.colorbar(fraction=0.03)
    plt.title(f"Normalised confusion matrix - {best}")
    plt.tight_layout(); plt.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close()

    f1s = f1_score(yte, pb, labels=range(n_classes), average=None, zero_division=0)
    order = np.argsort(f1s)
    plt.figure(figsize=(max(8, n_classes * 0.25), 4.5))
    plt.bar(range(n_classes), f1s[order])
    plt.xticks(range(n_classes), le.classes_[order], rotation=90, fontsize=7)
    plt.ylabel("F1"); plt.title(f"Per-class F1 (worst to best) - {best}")
    plt.tight_layout(); plt.savefig(FIG / "per_class_f1.png", dpi=150); plt.close()

    # error analysis
    wrong = np.where(pb != yte)[0]
    print(f"\nMisclassified: {len(wrong)} / {len(yte)}")
    rows = [dict(sample_id=ids[te[j]], source=src[te[j]], true=le.classes_[yte[j]],
                 predicted=le.classes_[pb[j]], empty_frame_ratio=round(float(empty_ratio[te[j]]), 3))
            for j in wrong]
    err = pd.DataFrame(rows)
    err.to_csv(RES / "error_analysis_all.csv", index=False)
    err.head(10).to_csv(RES / "error_analysis_10_samples.csv", index=False)
    if len(err):
        print("First 10 errors (write likely causes in your report):")
        print(err.head(10).to_string(index=False))
        print("\nMost confused pairs (true -> predicted):")
        for (a, b), n in Counter(zip(err.true, err.predicted)).most_common(10):
            print(f"  {a} -> {b}: {n}")
        print(f"Mean empty-frame ratio: errors={err.empty_frame_ratio.mean():.3f} "
              f"vs all test={empty_ratio[te].mean():.3f}")

    # decision-tree feature importance
    if "Decision Tree" in fitted:
        imp = fitted["Decision Tree"].named_steps["clf"].feature_importances_
        top = np.argsort(imp)[-20:]
        plt.figure(figsize=(7, 6))
        plt.barh([feat_names[i] for i in top], imp[top])
        plt.title("Decision Tree - top 20 features")
        plt.tight_layout(); plt.savefig(FIG / "dt_feature_importance.png", dpi=150); plt.close()

    # cross-camera: train webcam -> test mobile
    web, mob = np.where(src == "MP_Data")[0], np.where(src == "MP_Data_mobile")[0]
    if len(web) and len(mob):
        print("\n=== Cross-camera: train webcam -> test mobile ===")
        cross = []
        for name, (pipe, _) in sk_models.items():
            m = clone(pipe).set_params(**best_params[name]).fit(F[web], y[web])
            cross.append(dict(model=name, **metrics(y[mob], m.predict(F[mob]))))
        mlp_x = train_mlp(F[web], y[web], n_classes)
        cross.append(dict(model=mlp_x["name"], **metrics(y[mob], mlp_x["predict"](F[mob]))))
        mb = DummyClassifier(strategy="most_frequent").fit(F[web], y[web])
        cross.append(dict(model="Baseline (majority)", **metrics(y[mob], mb.predict(F[mob]))))
        cdf = pd.DataFrame(cross).round(4)
        cdf.to_csv(RES / "cross_camera.csv", index=False)
        print(cdf.to_string(index=False))
    else:
        print("\n(Cross-camera skipped: needs both MP_Data and MP_Data_mobile)")

    # save final model
    joblib.dump(le, MOD / "label_encoder.joblib")
    if best in fitted:
        joblib.dump(fitted[best], MOD / "best_model.joblib")
        kind = "sklearn"
    else:
        mlp["obj"].save(MOD / "best_model.keras")
        joblib.dump(mlp["scaler"], MOD / "mlp_scaler.joblib")
        kind = "keras"
    json.dump({"best_model": best, "kind": kind, "n_features": int(F.shape[1]),
               "report_file": f"report_{best.split()[0].lower()}.csv"},
              open(MOD / "model_info.json", "w"))
    # unseen test samples for the Streamlit demo (the model never trained on these)
    np.savez_compressed(MOD / "demo_test_samples.npz",
                        X=X[te].astype(np.float32), y=np.array(y_str)[te],
                        src=np.array(src)[te], ids=np.array(ids)[te])
    print(f"\nSaved final model ({best}) to models/. Figures in figures/, tables in results/.")


# ============================================================== MAIN
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        sys.exit(1)
    root = Path(args[0])
    if INSPECT_ONLY:
        inspect_folder(root)
        sys.exit(0)
    X, y, src, ids = load_raw(root)
    X, y, src, ids, empty_ratio = clean_and_eda(X, y, src, ids)
    train_and_evaluate(X, y, src, ids, empty_ratio)
