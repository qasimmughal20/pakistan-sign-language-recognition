# PSL Live - real-time Pakistan Sign Language word recognition

Sign a word in front of the webcam; the app detects the sign, predicts the word and shows it with a confidence.
61 words, MediaPipe Holistic hand landmarks, SVM classifier.

```
camera -> MediaPipe Holistic (126 numbers/frame) -> sign start/end detection -> trim + resample to 60 frames
       -> features (psl_features.py) -> SVM (psl_model.py) -> CONFIRMED word or "not sure"
```

## Run (Windows, Python 3.11)
```bat
cd Main
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python psl_live.py --selftest     :: no camera, replays held-out test samples through the live engine
python psl_live.py                :: open the camera
```
Options: `--camera 1`, `--speak`, `--threshold 0.3`, `--no-mirror`, `--complexity 0`, `--factory`
(ignore your personal model), `--words deer,door` and `--calib-reps 3` (calibration).

**Using it:** show your hand(s), perform the sign, **lower your hands**; the word is confirmed ~0.5 s later.
Pause with hands down between signs. H = vocabulary (green = most reliable words).

**The screen (everything is clickable; keys still work):**
- A **welcome guide** opens on the very first start (Help button or G opens it again).
- The three **step pills** (Show hands, Sign, Lower hands) light up so you always know what to do next.
- The **result card** shows the word, a confidence bar with the threshold marker, CONFIRMED / NOT SURE, and the
  other close words. The **sentence card** collects confirmed words.
- **Buttons:** Record (R), Train (U), Practice (T), Words (H), Clear (C), Photo (S), Help (G), X (Q). Hover a button for a hint.
- **Confidence needed:** drag the slider or use + / - (higher = fewer, safer confirmations).
- **Words:** click any word to practise it. Green = most reliable words, good for a demo.
- Other keys: SPACE finish sign now, N / B / Z in calibration (skip, back, undo), ESC closes a pop-up.

## Personal calibration (biggest accuracy gain on your own camera)
1. Press **R**. The app shows a word; sign it, lower your hands; repeat (3 recordings per word by default).
2. Press **U**. A personal model (dataset + your recordings) trains in the background (~1 min; the camera keeps
   running, recognition pauses). It is saved as `models/live_model_user.joblib` and loaded automatically next time.
3. Recordings live in `data/user_samples.npz`. Training needs the `data/` folder (X.npy, y.npy, source.npy, ids.npy)
   created by `psl_code.py`. Copy it from your original project folder if it is missing.

## Challenge mode (T)
The app names a target word, you sign it, and it logs target / prediction / confidence to
`results/live_test_log.csv` and shows your live accuracy. Use it to measure real webcam performance.

## What was measured (and what was not)
All numbers are from the dataset; **no real-webcam test could be run when this was built.**

| Experiment | Accuracy |
|---|---|
| Random 80/20 split, live engine (853 held-out signs) | 98.9% (97.5% of signs confirmed, 99.9% correct among those) |
| New camera: train webcam -> test mobile, original model | 77.6% |
| ... improved model (live-style training, augmentation, hand-shape features, lower gamma) | ~88% |
| New camera + 1 / 3 / 5 own recordings per word | 91.9% / 95.8% / 96.7% |

Stress tests of the live engine (150 held-out signs): signing speed 0.6x-2x gives 99-100%; 300 random 1-6 frame
false hand detections give 0 words; a resting hand with tracker jitter gives only "not sure".

Caveats: the SVM gamma was chosen while looking at the new-camera result, so ~88% is slightly optimistic. The
calibration experiment uses recordings from the same dataset session, so real gains may be smaller. The dataset has
no signer ID, so the random-split score is optimistic; the new-camera numbers are the realistic expectation.
Re-measure everything with `python psl_train_live.py --evaluate` (writes `results/live_eval.csv`).

## Files
```
psl_live.py          camera app (sign engine, calibration, background training, self-test)
psl_ui.py            the interface: cards, buttons, slider, pop-ups, fonts (no ML code)
psl_model.py         model loading + prediction + confidence
psl_features.py      features shared by training and the app (identical by construction)
psl_train_live.py    train / evaluate / personalise  (--holdout, --evaluate, default = personal/final model)
psl_code.py          original training pipeline (load -> clean -> EDA -> train -> evaluate)
assets/fonts/        Poppins font (SIL Open Font License, see OFL.txt) used by the interface
models/              live_model.joblib (factory), best_model.joblib (original, fallback), demo_test_samples.npz
results/, figures/   metrics, reports, plots from psl_code.py
```

## Troubleshooting
- "MediaPipe has no 'solutions' API": wrong version. Use Python 3.11 and `pip install -r requirements.txt`.
- "Could not load the model": scikit-learn version mismatch; install the pinned version or run
  `python psl_train_live.py --holdout`.
- "Could not open camera": close Zoom/Teams/browser tabs using it, or try `--camera 1`.
- Slow: try `--complexity 0`. Good light and a plain background help.
- Always "NOT SURE": keep both hands fully in view, sign at normal pace, lower the threshold with `-`, or calibrate (R, U).

## Limitations
61 isolated words (no sentences/fingerspelling); signs must be separated by lowering the hands; closed-set model, so a
random gesture can still map to some word (the confidence threshold reduces, not removes, this).
