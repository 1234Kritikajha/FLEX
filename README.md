# FLEX AI TRAINER

A webcam-based workout assistant that watches you exercise, figures out what exercise you're doing, counts your reps, and gives you live feedback. No wearables, no extra hardware, just a normal laptop webcam.

I built this as a way to bring together computer vision, deep learning and plain old software engineering in one project. It currently supports **squats, bicep curls and push-ups**.

> **Heads up:** this is a prototype I built for academic and learning purposes. It is not clinically validated and it's not a replacement for a trainer or physiotherapist. More on the limitations below.

---

## What it does

- **Recognises the exercise** from the live video using a custom CNN I trained in PyTorch
- **Tracks your body** using the Ultralytics YOLO pose model (17 COCO keypoints)
- **Calculates joint angles** (elbow, knee, torso) from those keypoints
- **Counts reps only when they're done properly**, using a finite state machine per exercise, so half squats and lazy curls don't get counted
- **Tracks sets, reps, invalid reps and workout time**
- **Gives feedback** on screen and by voice, like "keep shoulder, elbow and wrist visible"
- **Voice commands** to pick an exercise hands-free (English and Hinglish both work)
- **Saves every session as a JSON file** so you can look back at your history

You can run it with a PyQt6 dashboard, or fall back to a simple OpenCV window if PyQt6 isn't installed.

---

## How it works

The main idea is that I kept two problems separate:

1. **Which exercise is this?** The CNN answers this.
2. **Was that rep actually valid?** Pose keypoints, angle maths and a state machine answer this.

Just because the CNN says "squat" doesn't mean the user did a proper squat, so a machine learning model never decides if a rep is valid. That part is all explicit rules, which makes it easy to read, debug and change.

```
Webcam -> OpenCV (capture + mirror)
            |-> ExerciseCNN -> 7-frame majority vote -> confidence/stability gate
            |-> YOLO Pose -> keypoints -> joint angles
                                   |
                           Exercise FSM tracker
                                   |
                 Dashboard / Voice feedback / JSON report
```

### Exercise recognition

`ExerciseCNN` is a custom CNN with four convolutional blocks (32, 64, 128, 256 channels), each with two convolutions, batch norm, ReLU and max pooling, followed by adaptive average pooling and a small classifier. It has about 1.2M trainable parameters.

Single-frame predictions are noisy, so the classifier keeps the last 7 predictions and takes a majority vote. In auto mode, a new exercise is only accepted once confidence and stability cross a threshold.

### Joint angles

The angle at point `b` formed by points `a`, `b`, `c`:

```
theta = arccos( (a - b) . (c - b) / (|a - b| * |c - b|) )
```

Degenerate cases (overlapping points, zero-length vectors) return `None` instead of crashing.

### Rep counting

Each exercise has a finite state machine:

```
START -> ECCENTRIC -> VALID_BOTTOM -> CONCENTRIC -> VALID_END
```

A rep counts only if the full sequence is completed. If you come back up before reaching the bottom (or peak, for curls), it's rejected, `invalid_reps` goes up, and you get a message like "Incomplete squat depth; rep not counted".

---

## Project structure

```
FLEX-AI/
├── trainer_cnn_integrated.py   # main entry point (live trainer, FSM, voice, reports)
├── src/
│   ├── cnn_model.py            # ExerciseCNN + ConvBlock
│   ├── exercise_classifier.py  # checkpoint loading, inference, temporal smoothing
│   ├── train_cnn.py            # training pipeline
│   └── ui_dashboard.py         # PyQt6 dashboard
├── models/                     # exercise_cnn.pth, exercise_cnn_final.pth, yolo26n-pose.pt
├── dataset/
│   ├── train/                  # bicep_curl/, pushup/, squat/
│   ├── val/
│   └── raw/                    # larger image pack (not used for training)
├── data/sessions/              # saved workout reports (JSON)
└── tests/
    └── test_trainer_cnn_integrated.py
```

---

## Getting started

I developed this on a MacBook Air, so it picks Apple MPS when available and otherwise falls back to CPU.

```bash
# activate your virtual environment
source .venv/bin/activate

# run with the PyQt6 dashboard
python trainer_cnn_integrated.py

# run with the plain OpenCV window
python trainer_cnn_integrated.py --no-ui
```

### Useful options

```bash
# start with a specific exercise
python trainer_cnn_integrated.py --exercise squat        # or bicep_curl / pushup

# stricter auto-recognition
python trainer_cnn_integrated.py --confidence 0.75 --stability 0.60

# change targets
python trainer_cnn_integrated.py --reps 10 --sets 4

# turn off voice output / microphone commands
python trainer_cnn_integrated.py --no-voice
python trainer_cnn_integrated.py --no-mic

# pick a different webcam
python trainer_cnn_integrated.py --camera 1
```

Defaults: 0.65 confidence threshold, 0.55 stability threshold, 12 reps per set, 3 sets.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Q` | End and save the session |
| `R` | Reset counters and classifier history |
| `A` | Auto exercise recognition |
| `1` / `2` / `3` | Lock to squat / bicep curl / push-up |

### Training the CNN yourself

```bash
python -m src.train_cnn                                      # defaults, 20 epochs
python -m src.train_cnn --epochs 25 --batch-size 32 --lr 0.001
```

Training uses AdamW, cross-entropy loss and a ReduceLROnPlateau scheduler, with random flips, small rotations and colour jitter for augmentation. It saves the best-validation checkpoint (`exercise_cnn.pth`, used for inference) and the final-epoch one (`exercise_cnn_final.pth`).

### Running the tests

```bash
python -m pip install pytest
python -m pytest -q tests/test_trainer_cnn_integrated.py
```

The tests cover angle maths, FSM transitions, incomplete reps and voice intent routing.

---

## Voice commands

Audio is recorded with `sounddevice`, sent to Google Speech Recognition, and the text is routed to an action by `route_voice_intent()`. For example, saying "start pushup" locks the app to push-ups and the app answers back with text-to-speech (`pyttsx3`, with the macOS `say` command as a fallback). Voice and the live loop run on separate threads, protected by a lock.

Speech recognition needs an internet connection since it uses Google's service.

---

## Results and honest limitations

I'd rather be upfront about where this stands:

- The best CNN checkpoint got **82.76% validation accuracy (24 out of 29 images)**. The validation set is tiny, so please don't read this as real-world accuracy.
- The dataset is small and imbalanced: **171 images** total (108 squat, 51 push-up, 12 bicep curl).
- There's **no "unknown" class**, so any motion that passes the gate gets labelled as one of the three exercises.
- Rep validation uses **fixed angle thresholds**, which won't suit every body type, mobility level or camera angle.
- I haven't benchmarked **FPS or latency**, so I'm not claiming real-time performance. YOLO pose is the main bottleneck.
- Only overall accuracy is recorded so far. No confusion matrix or per-class precision/recall/F1 yet.
- The app logs completed sets but doesn't auto-stop when the target is reached.
- Voice depends on Google's speech service and is sensitive to noise.
- `requirements.txt` isn't fully complete yet, so a fresh setup might need a few manual installs.

---

## Roadmap

- [ ] More data from more people, cameras and lighting conditions
- [ ] Balance the classes (especially bicep curl)
- [ ] Add an "other / non-exercise" class
- [ ] Subject-separated validation and a proper confusion matrix with precision, recall and F1
- [ ] FPS, latency and memory benchmarks
- [ ] Personalised, adaptive movement thresholds
- [ ] Local (offline) speech recognition
- [ ] Workout-complete state that stops after the last set
- [ ] Complete, tested dependency list and CI
- [ ] More exercises (lunges, planks, hip bridges)
- [ ] Database-backed storage for longer workout history

---

## Tech stack

Python, PyTorch, Torchvision, Ultralytics YOLO Pose, OpenCV, PyQt6, Pillow, python-dotenv, pyttsx3, sounddevice, SpeechRecognition.

## Dataset credit

The larger exercise image pack in `dataset/raw/` (RepDB) comes with its own attribution and license files. Please check `ATTRIBUTION.md` and `LICENSE-DATA.md` there before reusing it.

## Disclaimer

FLEX AI TRAINER counts reps and gives basic feedback based on simple rules. It's not medical advice and has not been tested for clinical or rehabilitation use. If you have an injury or health condition, please talk to a qualified professional.# FLEX
