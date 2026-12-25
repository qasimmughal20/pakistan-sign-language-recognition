# PSL Live: Real-Time Pakistan Sign Language Word Recognition

Sign a word in front of your webcam and the app detects the sign, predicts the word and shows its confidence. It recognizes 61 isolated words using MediaPipe Holistic hand landmarks and an SVM classifier.

## How It Works

```
Camera -> MediaPipe Holistic (126 numbers/frame) -> sign start/end detection
       -> trim and resample to 60 frames -> features -> SVM -> CONFIRMED / NOT SURE
```

## Setup (Windows, Python 3.11)

```bat
git clone https://github.com/USERNAME/REPO.git
cd REPO
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bat
python psl_live.py --selftest
python psl_live.py
```

`--selftest` needs no camera: it replays held-out test samples through the live engine.

| Option | Purpose |
|---|---|
| `--camera 1` | Use another camera |
| `--speak` | Turn on speech output |
| `--threshold 0.3` | Set the confidence threshold |
| `--no-mirror` | Disable mirroring |
| `--complexity 0` | Faster tracking on slow computers |
| `--factory` | Ignore your personal model |
| `--words deer,door` | Calibrate selected words |
| `--calib-reps 3` | Recordings per word during calibration |

## Using the App

1. Show your hand(s).
2. Perform the sign.
3. Lower your hands. The word is confirmed about 0.5 s later.

Keep your hands down briefly between signs. Press **H** for the vocabulary (green words are the most reliable) and **G** for the in-app guide.

| Key | Action |
|---|---|
| R | Record calibration samples |
| U | Train your personal model |
| T | Challenge (practice) mode |
| C | Clear the sentence |
| S | Take a photo |
| + / - | Change the confidence threshold |
| Space | Finish the sign now |
| N / B / Z | Skip / back / undo during calibration |
| Esc | Close a pop-up |
| Q | Quit |

## Personal Calibration

Calibration can improve accuracy on your own camera. Press **R**, sign each word shown (3 recordings per word by default), then press **U**. Training runs in the background and takes about 1 minute.

The personal model is saved as `models/live_model_user.joblib` and loaded automatically next time. Recordings are stored in `data/user_samples.npz`.

**Note:** Training needs `X.npy`, `y.npy`, `source.npy` and `ids.npy` in the `data/` folder. These are not included in this repository. Download the dataset and run `psl_code.py` to create them.

## Dataset

Pakistan Sign Language Dataset: [add dataset name, author and link here]

## Results

All results come from the dataset. No real-webcam test had been run when the app was built.

| Experiment | Accuracy |
|---|---|
| Random 80/20 split, live engine (853 held-out signs) | 98.9% |
| Train on webcam, test on mobile (original model) | 77.6% |
| Same test, improved model | ~88% |
| Improved model + 1 / 3 / 5 own recordings per word | 91.9% / 95.8% / 96.7% |

In the random split, 97.5% of signs were confirmed, with 99.9% of those correct.

Stress tests of the live engine:
- Signing speeds of 0.6x to 2x (150 held-out signs): 99-100% accuracy.
- 300 random false hand detections of 1-6 frames: no words produced.
- A resting hand with tracker jitter: only "not sure".

Caveats:
- The SVM gamma was chosen using the new-camera result, so ~88% is slightly optimistic.
- Calibration was tested with recordings from the same dataset session, so real gains may be smaller.
- The dataset has no signer ID, so the random-split score is optimistic.

To re-measure (requires `data/`): `python psl_train_live.py --evaluate`

## Project Structure

| Path | Description |
|---|---|
| `psl_live.py` | Camera app, sign detection, calibration, self-test |
| `psl_ui.py` | User interface |
| `psl_model.py` | Model loading, prediction, confidence |
| `psl_features.py` | Features shared by training and the app |
| `psl_train_live.py` | Training, evaluation, personalization |
| `psl_code.py` | Original training pipeline and EDA |
| `assets/fonts/` | Poppins font (SIL Open Font License) |
| `models/` | Trained models and demo test samples |
| `results/`, `figures/` | Metrics, reports and plots |

## Troubleshooting

| Problem | Fix |
|---|---|
| MediaPipe has no `solutions` API | Use Python 3.11 and reinstall from `requirements.txt` |
| Could not load the model | Install the scikit-learn version in `requirements.txt` |
| Could not open camera | Close apps using the camera, or try `--camera 1` |
| Slow performance | Try `--complexity 0` |
| Always "NOT SURE" | Keep hands in view, use good light, lower the threshold or calibrate |

## Limitations

- Recognizes 61 isolated words only, with no continuous sentences or fingerspelling.
- Hands must be lowered between signs.
- Random gestures can still be matched to a word. The threshold reduces this but does not remove it.
