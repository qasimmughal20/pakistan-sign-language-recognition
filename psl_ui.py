import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:                       # the app still works, just with simpler text
    Image = None

W, H = 1280, 720                          # window canvas
VX, VY, VW, VH = 24, 84, 800, 600         # video card
PX, PY, PW = 848, 84, 408                 # right-hand panel
FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"

# palette (RGB)
BG, CARD, CARD2, LINE = (17, 26, 23), (27, 40, 35), (38, 55, 48), (58, 78, 69)
TEXT, MUTED, DARK = (243, 236, 221), (148, 164, 155), (15, 22, 19)
ACCENT, GOLD, GREEN, BLUE, RED, AMBER = (255, 107, 61), (227, 176, 75), (88, 214, 141), (108, 182, 255), \
    (255, 92, 92), (255, 176, 56)

HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
             (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

TIPS = {
    "record": "Record your own signs so the model learns YOUR camera (R)",
    "train": "Train your personal model from your recordings (U)",
    "practice": "Practice mode: the app names a word, you sign it, accuracy is logged (T)",
    "words": "All 61 words. Click a word to practise it (H)",
    "clear": "Clear the sentence (C)", "shot": "Save a screenshot (S)",
    "skip": "Next word (N)", "back": "Previous word (B)", "undo": "Delete the last recording (Z)",
    "help": "How to use PSL Live (G)", "quit": "Quit (Q)",
    "slider": "Drag: how sure the app must be before it confirms a word (+ / -)",
    "thr-": "Confirm more words, less strict (-)", "thr+": "Confirm fewer words, more strict (+)",
}


def pretty(w):
    return w.replace("_", " ").replace("-", " ").upper()


def lerp(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


# ============================================================== drawing toolkit
@lru_cache(maxsize=512)
def _mask(w, h, r):
    """Anti-aliased rounded-rectangle mask (h, w, 1) float 0..1, drawn at 4x and shrunk."""
    s, r = 4, max(0, min(r, w // 2, h // 2))
    m = np.zeros((h * s, w * s), np.uint8)
    if r == 0:
        m[:] = 255
    else:
        cv2.rectangle(m, (r * s, 0), (w * s - r * s - 1, h * s - 1), 255, -1)
        cv2.rectangle(m, (0, r * s), (w * s - 1, h * s - r * s - 1), 255, -1)
        for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
            cv2.circle(m, (cx * s, cy * s), r * s, 255, -1)
    return (cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[:, :, None]


@lru_cache(maxsize=256)
def _ring(w, h, r, t):
    inner = np.zeros((h, w, 1), np.float32)
    if w - 2 * t > 0 and h - 2 * t > 0:
        inner[t:h - t, t:w - t] = _mask(w - 2 * t, h - 2 * t, max(0, r - t))
    return np.clip(_mask(w, h, r) - inner, 0, 1)


@lru_cache(maxsize=128)
def _font(weight, size):
    names = {"r": "Poppins-Regular.ttf", "m": "Poppins-Medium.ttf", "s": "Poppins-SemiBold.ttf",
             "b": "Poppins-Bold.ttf"}
    for cand in (FONT_DIR / names[weight], Path("C:/Windows/Fonts/segoeui.ttf"),
                 Path("C:/Windows/Fonts/arial.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(str(cand), size)
        except Exception:
            continue
    return ImageFont.load_default()


def tw(s, size, weight="m"):
    if Image is None:
        return int(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, 1)[0][0])
    return int(_font(weight, size).getlength(s))


def fit(s, max_w, size, min_size=14, weight="b"):
    """Largest font size (<= size) that makes s fit in max_w."""
    while size > min_size and tw(s, size, weight) > max_w:
        size -= 2
    return size


def wrap(s, max_w, size, weight="m"):
    """Split text into lines that fit max_w pixels, breaking only between words."""
    lines, cur = [], ""
    for word in s.split():
        t = (cur + " " + word).strip()
        if tw(t, size, weight) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


class Gfx:
    """Thin wrapper over a BGR canvas: shapes immediately, text queued and drawn in one Pillow pass."""

    def __init__(self, canvas):
        self.c, self.q = canvas, []

    def rrect(self, x, y, w, h, r, color, alpha=1.0, border=None, bw=1):
        """Rounded rectangle. Opaque shapes fully inside the canvas take a fast path: solid fill + blend of the
        four corner squares only. Everything else (transparent, clipped) uses a general mask blend."""
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w <= 0 or h <= 0:
            return
        r = max(0, min(int(r), w // 2, h // 2))
        if x >= 0 and y >= 0 and x + w <= W and y + h <= H and alpha >= 1.0 and r > 0:
            roi, m = self.c[y:y + h, x:x + w], _mask(w, h, r)
            spots = ((0, 0), (0, w - r), (h - r, 0), (h - r, w - r))
            if color is not None:
                col = np.array(color, np.float32)
                patches = [(cy, cx, (roi[cy:cy + r, cx:cx + r] * (1 - m[cy:cy + r, cx:cx + r])
                                     + col * m[cy:cy + r, cx:cx + r]).astype(np.uint8)) for cy, cx in spots]
                roi[:] = np.array(color, np.uint8)
                for cy, cx, p in patches:
                    roi[cy:cy + r, cx:cx + r] = p
            if border is not None:
                t, bc = max(1, int(bw)), np.array(border, np.uint8)
                roi[0:t, r:w - r], roi[h - t:h, r:w - r] = bc, bc
                roi[r:h - r, 0:t], roi[r:h - r, w - t:w] = bc, bc
                ring = _ring(w, h, r, t)
                for cy, cx in spots:
                    q = ring[cy:cy + r, cx:cx + r]
                    roi[cy:cy + r, cx:cx + r] = (roi[cy:cy + r, cx:cx + r] * (1 - q) + bc * q).astype(np.uint8)
            return
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.c[y0:y1, x0:x1]
        if color is not None:
            a = _mask(w, h, r)[y0 - y:y1 - y, x0 - x:x1 - x] * alpha
            roi[:] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
        if border is not None:
            a = _ring(w, h, r, max(1, int(bw)))[y0 - y:y1 - y, x0 - x:x1 - x]
            roi[:] = (roi * (1 - a) + np.array(border, np.float32) * a).astype(np.uint8)

    def circle(self, x, y, r, color, thick=-1):
        cv2.circle(self.c, (int(x), int(y)), int(r), color, thick, cv2.LINE_AA)

    def arc(self, x, y, r, a0, a1, color, thick):
        cv2.ellipse(self.c, (int(x), int(y)), (int(r), int(r)), 0, a0, a1, color, thick, cv2.LINE_AA)

    def text(self, x, y, s, size=16, color=TEXT, weight="m", anchor="l", alpha=1.0):
        """y is the vertical middle of the text. anchor: l (left), m (centre), r (right)."""
        self.q.append((int(x), int(y), s, size, color, weight, anchor, alpha))

    def flush(self):
        if not self.q:
            return
        if Image is None:                                   # fallback: plain OpenCV text
            for x, y, s, size, color, weight, anchor, alpha in self.q:
                sc, th = size / 30.0, 2 if weight in ("s", "b") else 1
                wd = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0]
                x -= wd if anchor == "r" else wd // 2 if anchor == "m" else 0
                cv2.putText(self.c, s, (x, y + int(size * 0.35)), cv2.FONT_HERSHEY_SIMPLEX, sc,
                            lerp((0, 0, 0), color, alpha), th, cv2.LINE_AA)
        else:
            img = Image.fromarray(self.c)                   # shares memory with the canvas when possible
            d = ImageDraw.Draw(img, "RGBA")
            for x, y, s, size, color, weight, anchor, alpha in self.q:
                d.text((x, y), s, font=_font(weight, size), fill=(*color, int(255 * alpha)), anchor=anchor + "m")
            arr = np.asarray(img)
            if not np.shares_memory(arr, self.c):
                self.c[:] = arr
        self.q.clear()


# ============================================================== the interactive screen
class UI:
    def __init__(self):
        self.mx = self.my = -1
        self.hover, self.hot, self.drag, self.slider = None, [], False, None
        self.tip = ""
        self._bg = self._make_bg()
        self._chrome, self._chot, self._ckey = None, [], None   # cached top bar + side panel

    @staticmethod
    def _make_bg():
        top, bot = np.array(BG, np.float32) * 1.25, np.array(BG, np.float32) * 0.8
        t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        return np.clip(top * (1 - t) + bot * t, 0, 255).astype(np.uint8).repeat(W, axis=1)

    # ---- mouse
    def hit(self, x, y):
        for cid, bx, by, bw, bh in reversed(self.hot):
            if bx <= x < bx + bw and by <= y < by + bh:
                return cid
        return None

    def mouse(self, app, ev, x, y, flags):
        """Returns the id of a clicked control (or None). The threshold slider is handled here."""
        self.mx, self.my = x, y
        self.hover = self.hit(x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            if self.hover == "slider":
                self.drag = True
                self._slide(app, x)
            elif self.hover and self.hover != "noop":
                return self.hover
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag:
            self._slide(app, x)
        elif ev == cv2.EVENT_LBUTTONUP:
            self.drag = False
        return None

    def _slide(self, app, x):
        if self.slider:
            x0, w = self.slider
            v = (x - x0) / float(w)
            app.e.threshold = float(np.clip(round(v / 0.05) * 0.05, 0.05, 0.95))

    # ---- widgets
    def _reg(self, cid, x, y, w, h):
        self.hot.append((cid, int(x), int(y), int(w), int(h)))

    def button(self, g, cid, x, y, w, h, label, active=False, disabled=False, primary=False, size=15):
        hov = (self.hover == cid) and not disabled
        if disabled:
            fill, fg, border = CARD, (95, 112, 103), LINE
        elif active:
            fill, fg, border = ACCENT, DARK, None
        elif primary:
            fill, fg, border = lerp(ACCENT, (255, 160, 120), 0.4 if hov else 0.0), DARK, None
        else:
            fill, fg, border = (lerp(CARD2, (70, 96, 85), 0.6) if hov else CARD2), TEXT, LINE
        g.rrect(x, y, w, h, 12, fill, border=border)
        g.text(x + w / 2, y + h / 2 + 1, label, size, fg, "s", "m")
        if not disabled:
            self._reg(cid, x, y, w, h)

    def chip(self, g, x, y, s, color, size=12, h=24, anchor="l", filled=False):
        w = tw(s, size, "s") + 22
        x = x - w if anchor == "r" else x
        g.rrect(x, y, w, h, h // 2, color if filled else lerp(CARD, color, 0.20), border=None if filled else color)
        g.text(x + w / 2, y + h / 2 + 1, s, size, DARK if filled else color, "s", "m")
        return w

    def card(self, g, x, y, w, h, r=18):
        g.rrect(x, y, w, h, r, CARD, border=LINE)

    # ---- frame
    def _chrome_key(self, app, now):
        """Everything the top bar + side panel depend on. While it is unchanged the cached picture is reused,
        so only the camera area is redrawn every frame (about 3x faster)."""
        e, last = app.e, app.last
        guess = (e.guess["word"], int(e.guess["conf"] * 100)) if (e.state == e.SIGNING and e.guess) else None
        return (self.step_index(app), id(last), guess, tuple(app.sentence), round(e.threshold, 2), self.hover,
                self.drag, app.calib, app.challenge, app.target, app.attempts, app.correct, len(app.user_X),
                app.calib_i if app.calib else -1, app.training, round(app.fps), app.model_text(),
                int(now * (12 if app.training else 4)))

    def render(self, app, frame, kp):
        now = time.time()
        key = self._chrome_key(app, now)
        if key != self._ckey:
            self.hot = []
            chrome = self._bg.copy()
            gc = Gfx(chrome)
            self.top_bar(gc, app)
            self.panel(gc, app, now)
            tip = TIPS.get(self.hover, "") if self.hover else ""
            gc.text(VX, 706, tip or "Tip: pause between signs, keep your hands inside the frame, good light helps.",
                    13, GOLD if tip else MUTED, "m" if tip else "r")
            gc.text(W - 24, 706, "R record   U train   T practice   H words   G help   Q quit", 12, MUTED, "m", "r")
            gc.flush()
            self._chrome, self._chot, self._ckey = chrome, self.hot, key
        self.hot = list(self._chot)
        canvas = self._chrome.copy()
        g = Gfx(canvas)
        self.video(g, app, frame, kp, now)
        g.flush()
        if app.training:
            self.training_overlay(g, app, now)
        elif app.show_help:
            self.words_modal(g, app)
        elif app.show_guide:
            self.guide_modal(g)
        g.flush()
        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    # ---- top bar
    def top_bar(self, g, app):
        g.rrect(24, 12, 44, 44, 13, ACCENT)
        g.text(46, 35, "P", 24, DARK, "b", "m")
        g.text(82, 26, "PSL Live", 24, TEXT, "b")
        g.text(82, 48, "Pakistan Sign Language, recognised in real time", 12, MUTED, "m")
        x = W - 24
        self.button(g, "quit", x - 44, 14, 44, 40, "X", size=15)
        x -= 44 + 10
        self.button(g, "help", x - 84, 14, 84, 40, "Help", size=14)
        x -= 84 + 14
        fps = app.fps
        col = GREEN if fps >= 15 else AMBER if fps >= 8 else RED
        label = f"{fps:.0f} FPS"
        w = tw(label, 12, "s") + 40
        g.rrect(x - w, 21, w, 26, 13, lerp(CARD, col, 0.18), border=col)
        g.circle(x - w + 14, 34, 4, col)
        g.text(x - w + 25, 35, label, 12, col, "s")
        x -= w + 8
        label = app.model_text()
        w = tw(label, 12, "s") + 22
        g.rrect(x - w, 21, w, 26, 13, CARD2, border=LINE)
        g.text(x - w / 2, 35, label, 12, MUTED, "s", "m")

    # ---- video card
    def video(self, g, app, frame, kp, now):
        e, c = app.e, g.c
        fh, fw = frame.shape[:2]
        s = min(VW / fw, VH / fh)
        nw, nh = int(fw * s), int(fh * s)
        ox, oy = VX + (VW - nw) // 2, VY + (VH - nh) // 2
        vid = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if app.mirror:
            vid = cv2.flip(vid, 1)
        reg = np.empty((VH, VW, 3), np.uint8)
        reg[:] = CARD
        reg[oy - VY:oy - VY + nh, ox - VX:ox - VX + nw] = cv2.cvtColor(vid, cv2.COLOR_BGR2RGB)
        drawn = []
        for part, col in ((kp[:63], BLUE), (kp[63:], (255, 150, 70))):
            if np.abs(part).sum() == 0:
                continue
            xy = part.reshape(21, 3)[:, :2]
            px = (1 - xy[:, 0] if app.mirror else xy[:, 0]) * nw + (ox - VX)
            py = xy[:, 1] * nh + (oy - VY)
            drawn.append((np.stack([px, py], 1).astype(int), col))
        for P, col in drawn:                                  # dark outline first, then the coloured skeleton
            for a, b in HAND_CONN:
                cv2.line(reg, tuple(P[a]), tuple(P[b]), lerp(col, DARK, 0.65), 8, cv2.LINE_AA)
        for P, col in drawn:
            for a, b in HAND_CONN:
                cv2.line(reg, tuple(P[a]), tuple(P[b]), col, 3, cv2.LINE_AA)
            for pt in P:
                cv2.circle(reg, tuple(pt), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(reg, tuple(pt), 5, col, 1, cv2.LINE_AA)
        # soft shades under the status chip and the big message
        shade = np.linspace(0, 0.78, 150, dtype=np.float32)[:, None, None]
        reg[VH - 150:] = (reg[VH - 150:] * (1 - shade) + np.array(DARK, np.float32) * shade).astype(np.uint8)
        top_shade = np.linspace(0.55, 0, 90, dtype=np.float32)[:, None, None]
        reg[:90] = (reg[:90] * (1 - top_shade) + np.array(DARK, np.float32) * top_shade).astype(np.uint8)
        # paste with rounded corners (only the four corner squares need blending)
        r, m = 22, _mask(VW, VH, 22)
        base = c[VY:VY + VH, VX:VX + VW]
        patches = []
        for cy, cx in ((0, 0), (0, VW - r), (VH - r, 0), (VH - r, VW - r)):
            mm = m[cy:cy + r, cx:cx + r]
            patches.append((cy, cx, (base[cy:cy + r, cx:cx + r] * (1 - mm)
                                     + reg[cy:cy + r, cx:cx + r] * mm).astype(np.uint8)))
        base[:] = reg
        for cy, cx, p in patches:
            base[cy:cy + r, cx:cx + r] = p
        last = app.last
        age = now - last["t"] if last else 99
        # border: colour tells the state
        if app.training:
            bcol, ba = AMBER, 0.9
        elif age < 1.0:
            bcol, ba = (GREEN if last["accepted"] else AMBER), 1.0 - age
        elif e.state == e.SIGNING and e.hands_now:
            bcol, ba = RED, 0.55 + 0.45 * math.sin(now * 7) ** 2
        elif e.hands_now:
            bcol, ba = BLUE, 0.9
        else:
            bcol, ba = LINE, 1.0
        g.rrect(VX, VY, VW, VH, 22, None, border=lerp(LINE, bcol, ba), bw=3)
        self.video_overlay(g, app, now, last, age)

    def status_text(self, app):
        e = app.e
        if app.training:
            return "Training: recognition paused", AMBER
        if e.state == e.SIGNING and e.hands_now:
            return ("Recording your sign" if app.calib else "Signing, keep going"), RED
        if e.state == e.SIGNING:
            return "Processing...", AMBER
        if e.state == e.COOLDOWN:
            return "Lower your hands", AMBER
        if e.hands_now:
            return "Hands detected", BLUE
        return "Show your hand(s) to start", MUTED

    def video_overlay(self, g, app, now, last, age):
        e = app.e
        label, col = self.status_text(app)
        w = tw(label, 14, "s") + 44
        g.rrect(VX + 16, VY + 16, w, 34, 17, DARK, alpha=0.72)
        pulse = 0.5 + 0.5 * math.sin(now * 7)
        g.circle(VX + 34, VY + 33, 5 if col != RED else 4 + 2 * pulse, col)
        g.text(VX + 48, VY + 34, label, 14, col if col != MUTED else TEXT, "s")
        if e.state == e.SIGNING:                                   # live frame counter as a progress bar
            bw = 150
            g.rrect(VX + VW - 16 - bw, VY + 26, bw, 10, 5, (60, 60, 60), alpha=0.8)
            g.rrect(VX + VW - 16 - bw, VY + 26, max(10, bw * min(1.0, e.n_frames / 60.0)), 10, 5, col)
        if app.challenge and app.target and not app.calib:         # practice target, top centre
            s = f"Practice: sign  {pretty(app.target)}"
            w = tw(s, 20, "b") + 44
            g.rrect(VX + VW / 2 - w / 2, VY + 14, w, 42, 21, DARK, alpha=0.78, border=GOLD)
            g.text(VX + VW / 2, VY + 36, s, 20, GOLD, "b", "m")
        # toast
        text, color, until = app.toast
        if now < until:
            a = min(1.0, (until - now) * 3)
            w = tw(text, 15, "s") + 40
            y = VY + 70
            g.rrect(VX + VW / 2 - w / 2, y, w, 38, 19, DARK, alpha=0.82 * a, border=lerp(DARK, color[::-1], a))
            g.text(VX + VW / 2, y + 20, text, 15, color[::-1], "s", "m", a)
        # big message at the bottom
        x, y0 = VX + 28, VY + VH - 74
        sub_col = (200, 210, 203)
        if app.training:
            g.text(x, y0, "Training your model...", 30, AMBER, "b")
            g.text(x, y0 + 38, f"{app.train_msg[:70]}  ({now - app.train_t0:.0f}s)", 14, sub_col)
        elif app.calib:
            w_ = app.calib_word()
            g.text(x, y0, f"Sign:  {pretty(w_)}", fit(f"Sign:  {pretty(w_)}", VW - 56, 40, 24), GOLD, "b")
            g.text(x, y0 + 40, f"Recording {app.user_counts[w_] + 1} of {app.calib_reps}  -  lower your hands after "
                               f"each sign", 14, sub_col)
        elif e.state == e.SIGNING and e.guess:
            g.text(x, y0, f"Live guess:  {pretty(e.guess['word'])}", 34, TEXT, "b")
            g.text(x, y0 + 38, "Finish the sign, then lower your hands to confirm", 14, sub_col)
        elif last and age < 5.0:
            if last["accepted"]:
                s = pretty(last["word"])
                g.text(x, y0, s, fit(s, VW - 56, 48, 28), GREEN, "b")
                g.text(x, y0 + 42, f"Confirmed  -  {last['conf'] * 100:.0f}% confident", 15, GREEN, "s")
            else:
                g.text(x, y0, "Not sure - try again", 34, AMBER, "b")
                g.text(x, y0 + 38, f"Best guess: {pretty(last['word'])} ({last['conf'] * 100:.0f}%, below "
                                   f"{e.threshold * 100:.0f}%)", 14, sub_col)
        else:
            g.text(x, y0, "Perform a sign, then lower your hands", 30, TEXT, "b")
            g.text(x, y0 + 38, "Hold each sign clearly and pause between signs", 14, sub_col)

    # ---- right panel
    def step_index(self, app):
        e = app.e
        if e.state == e.SIGNING:
            return 1 if e.hands_now else 2
        if e.state == e.COOLDOWN:
            return 2
        return 1 if e.hands_now else 0

    def panel(self, app_g, app, now):
        g = app_g
        self.steps_card(g, app)
        self.result_card(g, app, PX, 172, PW, 206, now)
        self.sentence_card(g, app, PX, 390, PW, 108)
        self.controls_card(g, app, PX, 510, PW, 170)

    def steps_card(self, g, app):
        self.card(g, PX, PY, PW, 76)
        idx = self.step_index(app)
        labels = ["Show hands", "Sign", "Lower hands"]
        bw = (PW - 24 - 16) // 3
        for i, lab in enumerate(labels):
            x = PX + 12 + i * (bw + 8)
            if i == idx:
                g.rrect(x, PY + 12, bw, 52, 13, ACCENT)
                fg, nc = DARK, DARK
            elif i < idx:
                g.rrect(x, PY + 12, bw, 52, 13, lerp(CARD, GREEN, 0.18), border=GREEN)
                fg, nc = GREEN, GREEN
            else:
                g.rrect(x, PY + 12, bw, 52, 13, CARD2)
                fg, nc = MUTED, MUTED
            g.text(x + 14, PY + 29, str(i + 1) if i >= idx else "OK", 12, nc, "b")
            g.text(x + 14, PY + 49, lab, 14, fg, "s")

    def result_card(self, g, app, x, y, w, h, now):
        e = app.e
        self.card(g, x, y, w, h)
        pad = 20
        if app.training:
            g.text(x + pad, y + 26, "TRAINING", 12, AMBER, "b")
            t0 = now * 280
            g.arc(x + w / 2, y + 100, 30, t0 % 360, t0 % 360 + 110, AMBER, 6)
            g.arc(x + w / 2, y + 100, 30, 0, 360, LINE, 1)
            g.text(x + w / 2, y + 156, "Your personal model is training", 14, TEXT, "s", "m")
            g.text(x + w / 2, y + 180, f"{now - app.train_t0:.0f} s - camera keeps running", 12, MUTED, "m", "m")
            return
        if app.calib:
            w_ = app.calib_word()
            g.text(x + pad, y + 26, "CALIBRATION", 12, BLUE, "b")
            self.chip(g, x + w - pad, y + 12, f"{len(app.user_X)} saved", BLUE, anchor="r")
            s = pretty(w_)
            g.text(x + pad, y + 78, s, fit(s, w - 2 * pad, 40, 22), GOLD, "b")
            g.text(x + pad, y + 118, f"Sample {min(app.user_counts[w_] + 1, app.calib_reps)} of {app.calib_reps}  "
                                      f"-  word {app.calib_i + 1} of {len(app.calib_words)}", 13, MUTED, "m")
            g.rrect(x + pad, y + 140, w - 2 * pad, 10, 5, CARD2)
            frac = app.calib_i / max(1, len(app.calib_words))
            g.rrect(x + pad, y + 140, max(10, (w - 2 * pad) * frac), 10, 5, GREEN)
            g.text(x + pad, y + 174, "Lower your hands after every sign", 12, MUTED, "m")
            return
        live = e.state == e.SIGNING and e.guess
        src = e.guess if live else app.last
        title = "LIVE GUESS" if live else ("PRACTICE RESULT" if app.challenge else "LAST RESULT")
        g.text(x + pad, y + 26, title, 12, BLUE, "b")
        if app.challenge:
            acc = f"{100 * app.correct / app.attempts:.0f}%" if app.attempts else "-"
            self.chip(g, x + w - pad, y + 12, f"{app.correct}/{app.attempts}  {acc}", GOLD, anchor="r")
        if not src:
            g.text(x + pad, y + 84, "Waiting for a sign...", 24, MUTED, "b")
            g.text(x + pad, y + 124, "Show your hand(s), sign a word,", 14, MUTED, "m")
            g.text(x + pad, y + 146, "then lower your hands.", 14, MUTED, "m")
            return
        word, conf = src["top3"][0]
        accepted = (not live) and src.get("accepted", False)
        if live:
            self.chip(g, x + w - pad, y + 12, "LIVE", BLUE, anchor="r")
        elif not app.challenge:
            self.chip(g, x + w - pad, y + 12, "CONFIRMED" if accepted else "NOT SURE",
                      GREEN if accepted else AMBER, anchor="r")
        age = now - src.get("t", now - 99) if not live else 99
        wc = lerp(GREEN, TEXT, age / 1.5) if accepted else TEXT
        s = pretty(word)
        g.text(x + pad, y + 74, s, fit(s, w - 2 * pad, 42, 22), wc, "b")
        bx, bw_ = x + pad, w - 2 * pad
        g.rrect(bx, y + 112, bw_, 12, 6, CARD2)
        col = GREEN if conf >= e.threshold else AMBER
        g.rrect(bx, y + 112, max(12, bw_ * float(np.clip(conf, 0, 1))), 12, 6, col)
        tx = bx + bw_ * e.threshold
        g.rrect(tx - 1, y + 106, 3, 24, 1, TEXT)
        g.text(bx, y + 144, f"Confidence  {conf * 100:.0f}%", 13, TEXT, "s")
        g.text(x + w - pad, y + 144, f"Threshold  {e.threshold * 100:.0f}%", 13, MUTED, "m", "r")
        alts = [pretty(t[0]) for t in src["top3"][1:3]]
        if alts:
            g.text(bx, y + 178, "Also close:", 12, MUTED, "m")
            cx = bx + tw("Also close:", 12) + 12
            for a in alts:
                cx += self.chip(g, cx, y + 165, a, MUTED, size=11, h=26) + 6

    def sentence_card(self, g, app, x, y, w, h):
        self.card(g, x, y, w, h)
        g.text(x + 20, y + 24, "SENTENCE", 12, BLUE, "b")
        if not app.sentence:
            g.text(x + 20, y + 62, "Confirmed words appear here", 14, MUTED, "m")
            return
        cx, cy, lines = x + 20, y + 40, 0
        words = [pretty(wd) for wd in app.sentence]
        shown = []
        for i, wd in enumerate(words):                          # wrap into at most 2 rows
            cw = tw(wd, 13, "s") + 22
            if cx + cw > x + w - 20:
                cx, cy, lines = x + 20, cy + 32, lines + 1
            if lines >= 2:
                shown = words[:i]
                break
            shown.append((wd, cx, cy, cw))
            cx += cw + 6
        for i, item in enumerate(shown):
            if isinstance(item, str):
                continue
            wd, px, py, cw = item
            last = i == len(shown) - 1
            g.rrect(px, py, cw, 26, 13, ACCENT if last else CARD2, border=None if last else LINE)
            g.text(px + cw / 2, py + 14, wd, 13, DARK if last else TEXT, "s", "m")

    def controls_card(self, g, app, x, y, w, h):
        self.card(g, x, y, w, h)
        bw, gap = (w - 28 - 20) // 3, 10
        bx = [x + 14 + i * (bw + gap) for i in range(3)]
        r1, r2 = y + 14, y + 62
        n = len(app.user_X)
        self.button(g, "record", bx[0], r1, bw, 40, "Stop" if app.calib else "Record", active=app.calib)
        self.button(g, "train", bx[1], r1, bw, 40, f"Train ({n})" if n else "Train",
                    disabled=(n == 0 or app.training), primary=n > 0 and not app.calib)
        self.button(g, "practice", bx[2], r1, bw, 40, "Practice", active=app.challenge)
        if app.calib:
            row = [("skip", "Skip"), ("back", "Back"), ("undo", "Undo")]
        elif app.challenge:
            row = [("skip", "New word"), ("clear", "Clear"), ("words", "Words")]
        else:
            row = [("words", "Words"), ("clear", "Clear"), ("shot", "Photo")]
        for i, (cid, lab) in enumerate(row):
            self.button(g, cid, bx[i], r2, bw, 40, lab)
        g.text(x + 20, y + 124, "Confidence needed", 13, TEXT, "s")
        g.text(x + w - 20, y + 124, f"{app.e.threshold * 100:.0f}%", 13, GOLD, "b", "r")
        sx0, sx1, sy = x + 62, x + w - 62, y + 148
        self.button(g, "thr-", x + 14, sy - 14, 34, 28, "-", size=16)
        self.button(g, "thr+", x + w - 48, sy - 14, 34, 28, "+", size=16)
        tw_ = sx1 - sx0
        self.slider = (sx0, tw_)
        g.rrect(sx0, sy - 4, tw_, 8, 4, CARD2, border=LINE)
        g.rrect(sx0, sy - 4, max(8, tw_ * app.e.threshold), 8, 4, GOLD)
        kx = sx0 + tw_ * app.e.threshold
        hot = self.hover == "slider" or self.drag
        g.circle(kx, sy, 11 if hot else 9, GOLD)
        g.circle(kx, sy, 4, DARK)
        self._reg("slider", sx0 - 8, sy - 16, tw_ + 16, 32)

    # ---- pop-ups
    def dim(self, g, alpha=0.8):
        g.rrect(0, 0, W, H, 0, DARK, alpha=alpha)

    def training_overlay(self, g, app, now):
        self.dim(g, 0.55)
        self._reg("noop", 0, 0, W, H)
        cw, ch = 520, 210
        x, y = (W - cw) // 2, (H - ch) // 2
        self.card(g, x, y, cw, ch, 22)
        t0 = now * 300
        g.arc(x + 80, y + ch / 2, 34, t0 % 360, t0 % 360 + 120, AMBER, 7)
        g.arc(x + 80, y + ch / 2, 34, 0, 360, LINE, 1)
        g.text(x + 140, y + 52, "Training your personal model", 22, TEXT, "b")
        g.text(x + 140, y + 92, app.train_msg[:46], 14, MUTED, "m")
        g.text(x + 140, y + 122, f"{now - app.train_t0:.0f} seconds  -  usually about a minute", 13, MUTED, "m")
        g.text(x + 140, y + 160, "The camera keeps running; recognition pauses.", 13, GOLD, "m")
        g.flush()

    def guide_modal(self, g):
        self.dim(g)
        self._reg("noop", 0, 0, W, H)
        cw, ch = 980, 580
        x, y = (W - cw) // 2, (H - ch) // 2 - 6
        self.card(g, x, y, cw, ch, 26)
        g.text(x + 36, y + 44, "How to use PSL Live", 28, TEXT, "b")
        g.text(x + 36, y + 76, "Say a word in Pakistan Sign Language; the app reads it from your camera.", 14, MUTED, "m")
        steps = [("1", "Show your hands", "Keep one or both hands inside the camera picture."),
                 ("2", "Perform the sign", "Sign one word clearly, at a normal speed."),
                 ("3", "Lower your hands", "After half a second the word appears.")]
        sw = (cw - 72 - 32) // 3
        for i, (n, t, d) in enumerate(steps):
            sx = x + 36 + i * (sw + 16)
            g.rrect(sx, y + 104, sw, 140, 18, CARD2, border=LINE)
            g.circle(sx + 38, y + 144, 20, ACCENT)
            g.text(sx + 38, y + 145, n, 20, DARK, "b", "m")
            g.text(sx + 70, y + 144, t, 17, TEXT, "s")
            for j, ln in enumerate(wrap(d, sw - 40, 13)[:3]):
                g.text(sx + 20, y + 190 + j * 22, ln, 13, MUTED, "m")
        g.text(x + 36, y + 282, "TIPS", 12, BLUE, "b")
        tips = ["Use good light and a plain background", "Pause between signs, hands down",
                "Green words in the vocabulary are the most reliable", "Record your own signs (Record) to adapt the model"]
        for i, t in enumerate(tips):
            g.circle(x + 44, y + 316 + i * 30, 4, GOLD)
            g.text(x + 60, y + 316 + i * 30, t, 14, TEXT, "m")
        g.text(x + 520, y + 282, "SHORTCUTS", 12, BLUE, "b")
        keys = [("R", "record own samples"), ("U", "train personal model"), ("T", "practice mode"),
                ("H", "vocabulary"), ("C", "clear sentence"), ("SPACE", "finish sign now"),
                ("+ / -", "confidence needed"), ("S", "photo"), ("Q", "quit")]
        for i, (k, d) in enumerate(keys):
            cx, cy = x + 520 + (i // 5) * 220, y + 316 + (i % 5) * 30
            kw = tw(k, 12, "b") + 18
            g.rrect(cx, cy - 12, kw, 24, 7, CARD2, border=LINE)
            g.text(cx + kw / 2, cy + 1, k, 12, TEXT, "b", "m")
            g.text(cx + kw + 10, cy + 1, d, 13, MUTED, "m")
        self.button(g, "guide_close", x + cw / 2 - 90, y + ch - 76, 180, 48, "Start", primary=True, size=17)
        g.flush()

    def words_modal(self, g, app):
        self.dim(g, 0.86)
        self._reg("modal_bg", 0, 0, W, H)
        cw, ch = 1180, 620
        x, y = (W - cw) // 2, 50
        self.card(g, x, y, cw, ch, 26)
        self._reg("noop", x, y, cw, ch)
        g.text(x + 32, y + 40, "Vocabulary", 26, TEXT, "b")
        g.text(x + 32, y + 70, "61 words. Click a word to practise it.", 14, MUTED, "m")
        lx = x + cw - 32
        for lab, col in (("weaker", AMBER), ("good", (200, 220, 140)), ("very reliable", GREEN)):
            wl = tw(lab, 12, "m") + 22
            lx -= wl
            g.circle(lx + 6, y + 40, 5, col)
            g.text(lx + 18, y + 41, lab, 12, MUTED, "m")
            lx -= 14
        self.button(g, "words_close", x + cw - 32 - 44, y + 56, 44, 34, "X", size=14)
        words = sorted(app.p.names)
        cols, gx, gy = 7, 10, 10
        chw, chh = (cw - 64 - gx * (cols - 1)) // cols, 46
        for i, wd in enumerate(words):
            r, c = divmod(i, cols)
            cx, cy = x + 32 + c * (chw + gx), y + 110 + r * (chh + gy)
            q = app.quality.get(wd)
            col = GREEN if (q is None or q >= 0.97) else (AMBER if q < 0.9 else (200, 220, 140))
            cid = "word:" + wd
            hov = self.hover == cid
            g.rrect(cx, cy, chw, chh, 12, lerp(CARD2, (70, 96, 85), 0.7) if hov else CARD2,
                    border=GOLD if hov else LINE)
            g.circle(cx + 16, cy + chh / 2, 5, col)
            s = pretty(wd)
            g.text(cx + 30, cy + chh / 2 + 1, s, fit(s, chw - 40, 14, 10, "s"), TEXT, "s")
            self._reg(cid, cx, cy, chw, chh)
        g.flush()
