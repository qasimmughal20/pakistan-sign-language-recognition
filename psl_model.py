import itertools
import time
from pathlib import Path

import joblib
import numpy as np

import psl_features as PF

BASE = Path(__file__).resolve().parent
MOD = BASE / "models"
USER_MODEL, FACTORY_MODEL, LEGACY_MODEL = (MOD / "live_model_user.joblib", MOD / "live_model.joblib",
                                           MOD / "best_model.joblib")


class Predictor:
    """Wraps a trained sklearn Pipeline. For an SVM (no probabilities) confidence is the margin of the
    winning word in its weakest one-vs-one duel; for other models it is the class probability."""

    def __init__(self, model, names, features="v2", threshold=None, conf_scale=0.9, info=None):
        from sklearn.svm import SVC
        self.model, self.features, self.info = model, features, info or {}
        self.clf = model.steps[-1][1]
        self.pre = model[:-1] if len(model.steps) > 1 else None
        self.classes = np.asarray(self.clf.classes_)
        self.names = [names[int(c)] for c in self.classes]
        self.conf_scale = conf_scale
        if hasattr(self.clf, "predict_proba"):                 # Decision Tree, MLP, SVC(probability=True)
            self.mode = "proba"
        elif isinstance(self.clf, SVC):                         # plain SVM: no probabilities -> duel margins
            self.mode = "margin"
            K = len(self.classes)
            pairs = list(itertools.combinations(range(K), 2))
            self.M = np.zeros((K, len(pairs)), np.float32)      # +1 / -1 if class is first / second of a duel
            for col, (a, b) in enumerate(pairs):
                self.M[a, col], self.M[b, col] = 1.0, -1.0
            self.clf.decision_function_shape = "ovo"             # one raw margin per pair of words (fast)
        else:
            raise RuntimeError("Unsupported model type for live prediction.")
        self.default_threshold = threshold if threshold is not None else (0.35 if self.mode == "margin" else 0.60)

    def display_conf(self, raw):
        return float(np.clip(raw / self.conf_scale, 0, 1)) if self.mode == "margin" else float(raw)

    def predict(self, seg):
        """seg: (n, 126) active part of a sign. Returns dict(word, raw, conf, top3)."""
        x = PF.resample(np.asarray(seg, np.float32))[None]
        F = PF.features(x, self.features)
        Z = self.pre.transform(F) if self.pre is not None else F
        if self.mode == "proba":
            p = self.clf.predict_proba(Z)[0]
            order = np.argsort(p)[::-1][:3]
            top3 = [(self.names[i], float(p[i])) for i in order]
            return dict(word=top3[0][0], raw=top3[0][1], conf=top3[0][1], top3=top3)
        ovo = self.clf.decision_function(Z)[0]
        sm = self.M * ovo                                        # signed margin of each class in each duel
        votes = ((sm > 0) & (self.M != 0)).sum(1)                # duels won (same rule as SVC.predict)
        mean_m = sm.sum(1) / (len(self.classes) - 1)
        top = int(np.argmax(votes))
        rest = [c for c in np.argsort(mean_m)[::-1] if c != top][:2]
        min_margin = float(sm[top][self.M[top] != 0].min())      # weakest duel of the winner
        conf = self.display_conf(min_margin)
        top3 = [(self.names[top], conf)] + [(self.names[c], None) for c in rest]
        return dict(word=self.names[top], raw=min_margin, conf=conf, top3=top3)

    @property
    def description(self):
        i = self.info
        if i.get("legacy"):
            return "original model (v1 features)"
        extra = f" + {i['n_user']} own samples" if i.get("n_user") else ""
        return f"{i.get('trained_on', 'model')}{extra}"


def save_bundle(path, model, names, features="v2", threshold=0.35, conf_scale=0.9, trained_on="", n_user=0):
    import sklearn
    path.parent.mkdir(exist_ok=True)
    joblib.dump(dict(model=model, names=list(names), features=features, threshold=float(threshold),
                     conf_scale=float(conf_scale), trained_on=trained_on, n_user=int(n_user),
                     sklearn=sklearn.__version__, created=time.strftime("%Y-%m-%d %H:%M")), path, compress=3)


def predictor_from_bundle(b):
    info = {k: b.get(k) for k in ("trained_on", "n_user", "created", "sklearn")}
    return Predictor(b["model"], b["names"], b["features"], b["threshold"], b.get("conf_scale", 0.9), info)


def load_predictor(prefer_user=True, verbose=True):
    """Best available model. Raises FileNotFoundError if no model exists, other errors if it cannot be unpickled."""
    order = ([USER_MODEL] if prefer_user else []) + [FACTORY_MODEL]
    for p in order:
        if p.exists():
            pred = predictor_from_bundle(joblib.load(p))
            if verbose:
                print(f"Loaded {p.name}: {pred.description}")
            return pred
    if LEGACY_MODEL.exists():
        model = joblib.load(LEGACY_MODEL)
        le = joblib.load(MOD / "label_encoder.joblib")
        pred = Predictor(model, list(le.classes_), "v1", None, 0.9, {"legacy": True})
        if verbose:
            print("Loaded the ORIGINAL model (models/best_model.joblib).")
        return pred
    raise FileNotFoundError("No model found in models/")
