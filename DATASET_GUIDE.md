# FLEX AI CNN dataset preparation

The classifier uses `torchvision.datasets.ImageFolder`. Folder names become the class labels.

Required layout:

```text
dataset/
├── raw/                         # Keep original Kaggle download/archive here
├── train/
│   ├── bicep_curl/
│   ├── pushup/
│   └── squat/
└── val/
    ├── bicep_curl/
    ├── pushup/
    └── squat/
```

1. Download an exercise-image dataset from Kaggle using its license and terms.
2. Keep the original ZIP/extracted source in `dataset/raw/`.
3. Inspect the dataset labels. Map only genuine exercise images into the class folders.
4. Split by source image/person/video before training. Do not put near-identical frames or images of the same person/session in both train and val; that causes data leakage.
5. Start with at least 100-200 diverse images per class if possible; more is better. Include varied backgrounds, clothing, camera distances, lighting, and camera angles.
6. Use the same class folder names in `train` and `val`. Keep `squat`, `pushup`, `bicep_curl` spelling consistent.
7. Do not mix unrelated images into an exercise class. Add an `other` class only if you collect a meaningful, diverse set of non-target movements and train it deliberately.

Kaggle CLI is optional:

```bash
python -m pip install kaggle
# Configure ~/.kaggle/kaggle.json using your Kaggle API token.
kaggle datasets list -s "exercise images"
# After choosing a dataset, use its exact owner/dataset-slug:
kaggle datasets download -d OWNER/DATASET-SLUG -p dataset/raw --unzip
```

There is no single Kaggle dataset assumed by this project. Check its class definitions, image quality, license, and terms before use. Many datasets contain still images rather than continuous exercise videos; this CNN therefore predicts the exercise visible in an individual frame, not the temporal correctness of a repetition.
