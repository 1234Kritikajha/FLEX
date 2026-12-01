# FLEX AI CNN + YOLO26 add-on

This add-on is deliberately separate from `trainer_mvp.py`. It adds:
- `src/cnn_model.py`: custom Conv2d classifier
- `src/train_cnn.py`: ImageFolder training/validation with MPS or CPU
- `src/exercise_classifier.py`: frame inference + temporal vote
- `trainer_cnn_integrated.py`: CNN identity gate combined with YOLO26 pose squat logic

## Install

Activate the project's existing `.venv` first. Do not recreate it.

```bash
python -m pip install torchvision pillow
```

If PyTorch is not installed in the existing environment, install a PyTorch/torchvision pair compatible with the Mac's Python version from the official PyTorch installation selector. Do not replace an already working torch install without checking its version first.

## Train

```bash
python -m src.train_cnn --epochs 25 --batch-size 32 --lr 0.001
```

Best checkpoint: `models/exercise_cnn.pth`
Final-epoch checkpoint: `models/exercise_cnn_final.pth`

## Run

```bash
python trainer_cnn_integrated.py --exercise squat --confidence 0.75 --stability 0.60
```

Press `q` to save and quit, `r` to reset. To disable voice:
```bash
python trainer_cnn_integrated.py --exercise squat --no-voice
```

The CNN class labels are derived from `dataset/train` folder names. The scheduled exercise must exactly match a normalized class name. This integrated entry point has a focused squat movement FSM; it does not replace or edit the user's existing `trainer_mvp.py`. Validate thresholds with real test recordings before relying on counts.

## Additive requirements

The add-on needs `torchvision` and `Pillow`. Append these to the existing `requirements.txt` rather than replacing it. A `requirements-cnn-additions.txt` file is included for reference. First check the installed `torch` version and install a compatible `torchvision` build; do not blindly upgrade a working PyTorch/MPS environment.
