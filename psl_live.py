import argparse
import csv
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import psl_features as PF
import psl_model as PM
import psl_ui

BASE = Path(__file__).resolve().parent
MOD, RES, DATA = BASE / "models", BASE / "results", BASE / "data"
USER_FILE = DATA / "user_samples.npz"
N_FRAMES = PF.N_FRAMES
WIN = "PSL Live - Pakistan Sign Language Recognizer"
GUIDE_FLAG = BASE / ".guide_seen"          # created after the welcome guide was closed once


# ============================================================== sign segmentation engine
class SignEngine:
    """Turns a stream of per-frame keypoints into sign events (no camera/GUI inside -> testable)."""
    WAITING, SIGNING, COOLDOWN = "WAITING", "SIGNING", "COOLDOWN"

    def __init__(self, predictor, threshold=None, start_frames=2, min_active=12,
                 max_len=150, guess_every=3, min_guess_len=20):
        self.p = predictor
        self.threshold = predictor.default_threshold if threshold is None else threshold
        self.start_frames, self.min_active = start_frames, min_active
        self.max_len, self.guess_every, self.min_guess_len = max_len, guess_every, min_guess_len
        self.end_gap = 16
        self.reset()

    def set_fps(self, fps):
        """~0.55 s without hands ends a sign, whatever the camera speed."""
        self.end_gap = int(np.clip(round(0.55 * fps), 10, 18))

    def reset(self):
        self.state = self.WAITING
        self.pending, self.frames = [], []
        self.last_present = -1
        self.gap = 0
        self.hands_now = False
        self.guess = None
        self._tick = 0

    @property
    def n_frames(self):
        return len(self.frames)

    def _finalize(self):
        seg = self.frames[:self.last_present + 1]
        active = int(sum(np.abs(f).sum() > 0 for f in seg))
        self.guess = None
        if active < self.min_active:
            return [dict(type="ignored", active=active)]
        res = self.p.predict(np.array(seg, np.float32))
        res.update(type="result", n_frames=len(seg), active=active,
                   accepted=res["conf"] >= self.threshold, seg=np.array(seg, np.float32))
        return [res]

    def force_finalize(self):
        if self.state == self.SIGNING:
            ev = self._finalize()
            self.state, self.frames, self.gap = self.COOLDOWN, [], 0
            return ev
        return []

    def push(self, kp):
        events = []
        present = bool(np.abs(kp).sum() > 0)
        self.hands_now = present
        if self.state == self.WAITING:
            if present:
                self.pending.append(kp)
                if len(self.pending) >= self.start_frames:
                    self.state = self.SIGNING
                    self.frames, self.pending = list(self.pending), []
                    self.last_present, self.gap, self._tick = len(self.frames) - 1, 0, 0
            else:
                self.pending = []
        elif self.state == self.SIGNING:
            self.frames.append(kp)
            self._tick += 1
            if present:
                self.last_present, self.gap = len(self.frames) - 1, 0
                if len(self.frames) >= self.min_guess_len and self._tick % self.guess_every == 0:
                    g = self.p.predict(np.array(self.frames[:self.last_present + 1], np.float32))
                    self.guess = g
            else:
                self.gap += 1
            if self.gap >= self.end_gap:
                events = self._finalize()
                self.state, self.frames = self.WAITING, []
            elif len(self.frames) >= self.max_len:
                events = self._finalize()
                self.state, self.frames, self.gap = self.COOLDOWN, [], 0
        else:  # COOLDOWN: hands must leave before a new sign can start
            self.gap = 0 if present else self.gap + 1
            if self.gap >= self.end_gap:
                self.state, self.gap = self.WAITING, 0
        return events


# ============================================================== camera + MediaPipe
HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
             (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class HandTracker:
    """MediaPipe Holistic -> 126 numbers (left hand 63 + right hand 63), same as the dataset authors."""

    def __init__(self, complexity=1):
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                f"Your MediaPipe ({mp.__version__}) has no 'solutions' API (removed in 0.10.30+).\n"
                "Use Python 3.11 and:  pip install mediapipe==0.10.14   (see README)")
        self.h = mp.solutions.holistic.Holistic(min_detection_confidence=0.4,
                                                min_tracking_confidence=0.4,
                                                model_complexity=complexity)

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        r = self.h.process(rgb)          # NOT mirrored: the dataset was recorded un-mirrored
        lh, rh = np.zeros(63), np.zeros(63)
        if r.left_hand_landmarks:
            lh = np.array([[l.x, l.y, l.z] for l in r.left_hand_landmarks.landmark]).flatten()
        if r.right_hand_landmarks:
            rh = np.array([[l.x, l.y, l.z] for l in r.right_hand_landmarks.landmark]).flatten()
        return np.concatenate([lh, rh]).astype(np.float32)

    def close(self):
        self.h.close()


def open_camera(index, width, height):
    backends = [getattr(cv2, "CAP_DSHOW", 0), getattr(cv2, "CAP_MSMF", 0), 0] \
        if sys.platform.startswith("win") else [0]
    for b in backends:
        cap = cv2.VideoCapture(index, b) if b else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    return None


class Speaker:
    """Optional text-to-speech in a background thread (pip install pyttsx3)."""

    def __init__(self):
        self.q = queue.Queue()
        self.ok = True
        try:
            import pyttsx3  # noqa: F401
        except Exception:
            self.ok = False
            print("pyttsx3 not installed -> speech disabled (pip install pyttsx3)")
            return
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import pyttsx3
        eng = pyttsx3.init()
        while True:
            eng.say(self.q.get())
            eng.runAndWait()

    def say(self, text):
        if self.ok:
            self.q.put(text.replace("_", " ").replace("-", " "))


# ============================================================== GUI (OpenCV)
BG, PANEL, TEXT, DIM = (28, 26, 24), (42, 38, 36), (238, 238, 238), (150, 150, 150)
GREEN, AMBER, RED, BLUE = (110, 205, 110), (40, 180, 245), (85, 85, 235), (255, 175, 70)


def pretty(w):
    return w.replace("_", " ").replace("-", " ").upper()


def model_label(p):
    i = p.info
    if i.get("legacy"):
        return "original model"
    kind = "personal" if str(i.get("trained_on") or "").startswith("personal") else "factory"
    return f"{kind} model" + (f" +{i['n_user']} own" if i.get("n_user") else "")


def load_word_quality(report_file):
    """word -> F1 from results/report_*.csv (for the vocabulary screen). Optional."""
    path = RES / (report_file or "report_svm.csv")
    q = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in list(csv.reader(f))[1:]:
                try:
                    q[row[0]] = float(row[3])
                except (ValueError, IndexError):
                    pass
    return q


def load_user_samples():
    if USER_FILE.exists():
        try:
            d = np.load(USER_FILE, allow_pickle=False)
            return list(d["X"]), [str(w) for w in d["y"]]
        except Exception as e:
            print(f"Could not read {USER_FILE.name} ({e}); starting with no personal samples.")
    return [], []


def save_user_samples(X, y):
    """Atomic write, so a crash can never corrupt your recordings."""
    DATA.mkdir(exist_ok=True)
    if not X:
        USER_FILE.unlink(missing_ok=True)
        return
    tmp = DATA / "user_samples_tmp.npz"
    np.savez_compressed(tmp, X=np.stack(X).astype(np.float32), y=np.array(y))
    tmp.replace(USER_FILE)


class App:
    def __init__(self, predictor, engine, mirror=True, speaker=None, calib_words=None, calib_reps=3):
        self.p, self.e, self.mirror, self.speaker = predictor, engine, mirror, speaker
        self.last = None            # last result dict (+ time)
        self.sentence = []
        self.toast = ("", TEXT, 0.0)
        self.show_help = False             # vocabulary pop-up
        self.show_guide = not GUIDE_FLAG.exists()   # welcome guide on the very first start
        self.want_shot = self.want_quit = False
        self.ui = psl_ui.UI()
        self.quality = load_word_quality(None)
        self.challenge = False
        self.target = None
        self.attempts = self.correct = 0
        self.log_path = RES / "live_test_log.csv"
        self.fps = 0.0
        self.rng = np.random.default_rng()
        # personal calibration (own recordings)
        self.user_X, self.user_y = load_user_samples()
        self.user_counts = Counter(self.user_y)
        self.calib = False
        self.calib_pool = [w for w in (calib_words or sorted(predictor.names))]
        self.calib_reps = calib_reps
        self.calib_words, self.calib_i = [], 0
        # background training of the personal model
        self.training, self.train_msg, self.train_t0, self.train_err = False, "", 0.0, None
        self._train_done, self._new_pred = False, None

    # ---- calibration (record own samples)
    def start_calib(self):
        need = [w for w in self.calib_pool if self.user_counts[w] < self.calib_reps]
        if not need:
            self.say_toast(f"All words already have {self.calib_reps} recordings. Press U to train.", GREEN, 4)
            return
        self.calib, self.challenge = True, False
        self.calib_words, self.calib_i = need, 0
        self.say_toast("Calibration: sign the word shown, lower your hands, repeat", BLUE, 4)

    def calib_word(self):
        return self.calib_words[self.calib_i]

    def calib_move(self, d):
        self.calib_i += d
        if self.calib_i >= len(self.calib_words):
            self.calib = False
            self.say_toast(f"Done: {len(self.user_X)} recordings saved. Press U to train your model.", GREEN, 6)
        else:
            self.calib_i = max(0, self.calib_i)

    def calib_record(self, ev):
        w = self.calib_word()
        self.user_X.append(PF.resample(ev["seg"]))
        self.user_y.append(w)
        self.user_counts[w] += 1
        save_user_samples(self.user_X, self.user_y)
        have = self.user_counts[w]
        self.say_toast(f"saved {have}/{self.calib_reps} for {pretty(w)}", GREEN, 1.5)
        if have >= self.calib_reps:
            self.calib_move(+1)

    def undo_last(self):
        if not self.user_X:
            return
        w = self.user_y.pop()
        self.user_X.pop()
        self.user_counts[w] -= 1
        save_user_samples(self.user_X, self.user_y)
        if self.calib and w in self.calib_words:
            self.calib_i = self.calib_words.index(w)
        self.say_toast(f"removed last recording ({pretty(w)})", AMBER)

    # ---- personal model training (background thread, camera keeps running)
    def start_training(self):
        if self.training:
            return
        if not self.user_X:
            self.say_toast("Nothing to train on yet - press R and record some signs first", AMBER, 4)
            return
        self.calib = False
        self.training, self.train_msg, self.train_t0, self.train_err = True, "starting ...", time.time(), None
        self._train_done, self._new_pred = False, None
        self.e.reset()

        def work():
            try:
                import psl_train_live as T          # lazy: only needed here
                T.cmd_final(progress=lambda m: setattr(self, "train_msg", m))
                self._new_pred = PM.load_predictor(prefer_user=True, verbose=False)
            except Exception as ex:                 # shown on screen, camera keeps running
                self.train_err = ex
            finally:
                self._train_done = True

        threading.Thread(target=work, daemon=True).start()

    def poll_training(self):
        """Call every frame. Swaps in the new model as soon as the background training has finished."""
        if not (self.training and self._train_done):
            return
        self.training = False
        if self.train_err is not None:
            print("Training failed:", repr(self.train_err))
            if isinstance(self.train_err, FileNotFoundError):
                self.say_toast("Training needs the data/ folder: copy it from your old project", RED, 8)
            else:
                self.say_toast(f"Training failed: {str(self.train_err)[:60]}", RED, 8)
            return
        self.p = self.e.p = self._new_pred
        self.e.reset()
        self.last, self.sentence = None, []
        self.say_toast("Your personal model is ready!", GREEN, 5)

    # ---- events
    def say_toast(self, text, color=TEXT, secs=2.5):
        self.toast = (text, color, time.time() + secs)

    def new_target(self):
        pool = [w for w in self.p.names if self.quality.get(w, 1.0) >= 0.95] or list(self.p.names)
        self.target = str(self.rng.choice(pool))

    def log_attempt(self, ev):
        RES.mkdir(exist_ok=True)
        new = not self.log_path.exists()
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "target", "predicted", "confidence", "accepted", "correct"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.target, ev["word"],
                        round(ev["conf"], 3), int(ev["accepted"]),
                        int(ev["accepted"] and ev["word"] == self.target)])

    def handle(self, ev):
        if ev["type"] == "ignored":
            if ev["active"] >= 5:
                self.say_toast("Too short - sign again", AMBER)
            return
        ev["t"] = time.time()
        self.last = ev
        if self.calib:                       # recording own samples: save, do not add to the sentence
            self.calib_record(ev)
            return
        if ev["accepted"]:
            self.sentence.append(ev["word"])
            self.sentence = self.sentence[-14:]
            if self.speaker:
                self.speaker.say(ev["word"])
        if self.challenge and self.target:
            self.attempts += 1
            ok = ev["accepted"] and ev["word"] == self.target
            self.correct += int(ok)
            self.log_attempt(ev)
            if ok:
                self.say_toast("Correct!", GREEN)
                self.new_target()
            else:
                self.say_toast("Not matched - try again (N = skip)", AMBER)

    def key(self, k):
        if self.show_guide:                    # any key closes the welcome guide
            self.close_guide()
            return
        if k == 27:                            # ESC closes the vocabulary
            self.show_help = False
            return
        if k in (ord("g"), ord("G"), ord("?")):
            self.show_guide = True
        elif k in (ord("c"), ord("C")):
            self.sentence = []
        elif k in (ord("h"), ord("H")):
            self.show_help = not self.show_help
        elif k in (ord("t"), ord("T")):
            self.challenge = not self.challenge
            if self.challenge:
                self.calib = False
                self.new_target()
                self.say_toast("Challenge mode ON: logs live accuracy", BLUE)
        elif k in (ord("n"), ord("N")) and self.challenge:
            self.new_target()
        elif k in (ord("r"), ord("R")):
            if self.calib:
                self.calib = False
                self.say_toast(f"Calibration stopped ({len(self.user_X)} recordings saved). Press U to train.", BLUE, 4)
            elif not self.training:
                self.start_calib()
        elif k in (ord("u"), ord("U")):
            self.start_training()
        elif k in (ord("n"), ord("N")) and self.calib:
            self.calib_move(+1)
        elif k in (ord("b"), ord("B")) and self.calib:
            self.calib_move(-1)
        elif k in (ord("z"), ord("Z")):
            self.undo_last()
        elif k in (ord("+"), ord("=")):
            self.e.threshold = min(0.95, self.e.threshold + 0.05)
        elif k in (ord("-"), ord("_")):
            self.e.threshold = max(0.05, self.e.threshold - 0.05)
        elif k == ord(" "):
            for ev in self.e.force_finalize():
                self.handle(ev)

    # ---- interface (the look is in psl_ui.py)
    def model_text(self):
        return model_label(self.p)

    def modal_open(self):
        return self.show_help or self.show_guide

    def close_guide(self):
        self.show_guide = False
        try:
            GUIDE_FLAG.write_text("seen")
        except OSError:
            pass

    def render(self, frame, kp):
        return self.ui.render(self, frame, kp)

    def mouse(self, ev, x, y, flags):
        act = self.ui.mouse(self, ev, x, y, flags)
        if act:
            self.do(act)

    def do(self, act):
        """A clicked control does exactly what its keyboard shortcut does."""
        keys = {"record": "r", "train": "u", "practice": "t", "words": "h", "clear": "c", "skip": "n",
                "back": "b", "undo": "z", "thr-": "-", "thr+": "+"}
        if act in keys:
            self.key(ord(keys[act]))
        elif act == "help":
            self.show_guide = not self.show_guide
        elif act == "guide_close":
            self.close_guide()
        elif act in ("words_close", "modal_bg"):
            self.show_help = False
        elif act == "shot":
            self.want_shot = True
        elif act == "quit":
            self.want_quit = True
        elif act.startswith("word:"):                    # click a word in the vocabulary -> practise it
            self.show_help, self.calib, self.challenge, self.target = False, False, True, act[5:]
            self.say_toast(f"Practice: sign {pretty(self.target)}", BLUE)


# ============================================================== self-test (no camera)
def selftest(predictor, n=None, seed=0, fps=30):
    """Replays real held-out test samples as one continuous stream through the SAME engine."""
    d = np.load(MOD / "demo_test_samples.npz")
    X, y = d["X"], d["y"]
    if str(predictor.info.get("trained_on") or "").startswith("personal"):
        print("NOTE: the personal model was trained on ALL dataset samples, including these test samples, so this "
              "number is optimistic. Use --factory for the honest held-out result.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))[: n or len(X)]
    eng = SignEngine(predictor)
    eng.set_fps(fps)
    events, truth = [], []
    zeros = np.zeros(126, np.float32)
    for i in order:
        for _ in range(int(rng.integers(25, 50))):
            events += eng.push(zeros)
        truth.append(y[i])
        for f in X[i]:
            events += eng.push(f)
        for _ in range(30):
            events += eng.push(zeros)
    results = [e for e in events if e["type"] == "result"]
    print(f"samples replayed: {len(order)} | sign events detected: {len(results)}")
    if len(results) == len(truth):
        pred = [e["word"] for e in results]
        acc = np.mean([a == b for a, b in zip(pred, truth)])
        conf = [e["accepted"] for e in results]
        ok_conf = [a == b for a, b, c in zip(pred, truth, conf) if c]
        print(f"word accuracy through the live engine: {acc * 100:.1f}%")
        print(f"confirmed (above threshold): {np.mean(conf) * 100:.1f}% of signs, "
              f"accuracy on confirmed: {np.mean(ok_conf) * 100:.1f}%")
    else:
        print("event count differs from sample count (some signs were split or missed).")
    return results, truth


# ============================================================== main
def load_predictor(factory=False):
    try:
        return PM.load_predictor(prefer_user=not factory)
    except FileNotFoundError:
        sys.exit("models/ not found. Keep the models/ folder next to this file (or run psl_code.py first).")
    except Exception as e:
        sys.exit(f"Could not load the model ({type(e).__name__}: {e}).\n"
                 "This usually means a scikit-learn version mismatch. Fix: pip install -r requirements.txt  "
                 "(it pins the right version), or retrain here: python psl_train_live.py --holdout")


def main():
    ap = argparse.ArgumentParser(description="Real-time PSL word recognition")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--threshold", type=float, default=None, help="confidence threshold 0-1")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    ap.add_argument("--speak", action="store_true", help="speak recognised words (pyttsx3)")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe Holistic model complexity (1 = same as dataset)")
    ap.add_argument("--selftest", action="store_true", help="replay test samples, no camera")
    ap.add_argument("--factory", action="store_true", help="ignore the personal model, use the factory model")
    ap.add_argument("--calib-reps", type=int, default=3, help="recordings per word in calibration mode (default 3)")
    ap.add_argument("--words", type=str, default=None,
                    help="calibrate only these words, comma separated (e.g. deer,door) - default: all words")
    args = ap.parse_args()

    predictor = load_predictor(args.factory)
    if args.selftest:
        selftest(predictor)
        return

    try:
        tracker = HandTracker(args.complexity)
    except Exception as e:
        sys.exit(f"MediaPipe problem: {e}")
    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        sys.exit(f"Could not open camera {args.camera}. Close other apps using it, or try --camera 1.")
    engine = SignEngine(predictor, args.threshold)
    words = None
    if args.words:
        words = [w.strip() for w in args.words.split(",") if w.strip()]
        unknown = [w for w in words if w not in predictor.names]
        if unknown:
            sys.exit(f"Unknown word(s): {unknown}. Press H in the app to see the vocabulary.")
    app = App(predictor, engine, mirror=not args.no_mirror, speaker=Speaker() if args.speak else None,
              calib_words=words, calib_reps=args.calib_reps)
    app.quality = load_word_quality(None)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, psl_ui.W, psl_ui.H)
    cv2.setMouseCallback(WIN, lambda ev, x, y, fl, _p: app.mouse(ev, x, y, fl))
    t_prev, shots, prop_ok = time.time(), 0, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            kp = tracker.process(frame)
            app.poll_training()
            if not app.training:                 # recognition is paused while the personal model trains
                for ev in engine.push(kp):
                    app.handle(ev)
            now = time.time()
            app.fps = 0.9 * app.fps + 0.1 / max(now - t_prev, 1e-3) if app.fps else 1 / max(now - t_prev, 1e-3)
            t_prev = now
            engine.set_fps(max(app.fps, 8))
            cv2.imshow(WIN, app.render(frame, kp))
            k = cv2.waitKey(1) & 0xFF
            vis = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE)
            if prop_ok is None:
                prop_ok = vis >= 1            # some GUI backends do not support this query
            if k in (ord("q"), ord("Q")) or (k == 27 and not app.modal_open()) or app.want_quit \
                    or (prop_ok and vis < 1):
                break
            if k in (ord("s"), ord("S")) or app.want_shot:
                app.want_shot = False
                shots += 1
                name = BASE / f"screenshot_{shots}.png"
                cv2.imwrite(str(name), app.render(frame, kp))
                app.say_toast(f"saved {name.name}", BLUE)
            elif k != 255:
                app.key(k)
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        if app.user_X:
            print(f"\n{len(app.user_X)} own recordings saved in {USER_FILE}. "
                  "Press U in the app (or run: python psl_train_live.py) to train your personal model.")
        if app.attempts:
            print(f"\nChallenge mode: {app.correct}/{app.attempts} correct "
                  f"({100 * app.correct / app.attempts:.1f}% live accuracy). Log: {app.log_path}")


if __name__ == "__main__":
    main()
