import warnings
import numpy as np

N_FRAMES = 60

def _nan_stat(fn, arr, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nan_to_num(fn(arr, axis=axis))


def extract_features_v1(X):
    """(N, T, F) -> (N, 9F+3) = 1137. Identical to extract_features() in psl_code.py (original model)."""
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
    return np.concatenate([mean, std, mn, mx, vel, delta, *segs, pres_all, pres_a, pres_b],
                          axis=1).astype(np.float32)


def normalise_hands(X):
    """Hand SHAPE independent of where the hand is and how big it appears (camera distance / zoom):
    per hand and frame, subtract the wrist and divide by the wrist->middle-finger-base distance."""
    N, T, _ = X.shape
    x = X.reshape(N, T, 2, 21, 3)
    out = np.zeros_like(x)
    for h in range(2):
        p = x[:, :, h]
        present = np.abs(p).sum(axis=(2, 3)) > 0
        rel = p - p[:, :, 0:1, :]
        size = np.linalg.norm(rel[:, :, 9, :2], axis=2)[:, :, None, None] + 1e-6
        out[:, :, h] = np.where(present[:, :, None, None], rel / size, 0)
    return out.reshape(N, T, 126)


def extract_features_v2(X):
    """(N, 60, 126) -> (N, 2274): v1 statistics of the raw landmarks (WHERE the hands are and how they move)
    + v1 statistics of the normalised hands (WHAT shape they have). More robust to a new camera/position."""
    return np.concatenate([extract_features_v1(X), extract_features_v1(normalise_hands(X))], axis=1)


def features(X, version="v2", chunk=256):
    """Chunked so thousands of samples never need gigabytes of RAM."""
    fn = extract_features_v2 if version == "v2" else extract_features_v1
    X = np.asarray(X, np.float32)
    return np.concatenate([fn(X[i:i + chunk]) for i in range(0, len(X), chunk)], axis=0)


def resample(seg, length=N_FRAMES):
    """Nearest-frame time normalisation of a sign to a fixed number of frames."""
    seg = np.asarray(seg, np.float32)
    idx = np.linspace(0, len(seg) - 1, length).round().astype(int)
    return seg[idx]


def live_style(x):
    """What the live engine does to every sign: trim to first..last frame with a hand, resample to 60 frames.
    Training on samples treated the SAME way makes training match what the camera app feeds the model."""
    present = np.where(np.abs(x).sum(axis=1) > 0)[0]
    if len(present) == 0:
        return np.asarray(x, np.float32)
    return resample(x[present[0]:present[-1] + 1])


def augment(x, rng, rot=8.0, scale=(0.85, 1.15), shift=0.05):
    """Small random camera-position change: rotate / zoom / shift the landmarks in the image plane."""
    x = np.asarray(x, np.float32).copy().reshape(-1, 2, 21, 3)
    present = np.abs(x).sum(axis=3, keepdims=True) > 0
    th = np.deg2rad(rng.uniform(-rot, rot))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    xy = (x[..., :2] - 0.5) @ R.T * rng.uniform(*scale) + 0.5 + rng.normal(0, shift, 2)
    x[..., :2] = np.where(present, xy, 0)
    return x.reshape(-1, 126)
