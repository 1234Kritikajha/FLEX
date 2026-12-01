"""Frame-level exercise classification with a PyTorch checkpoint."""
from collections import Counter, deque
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

try:
    from .cnn_model import build_model
except ImportError:
    from cnn_model import build_model


class ExerciseClassifier:
    def __init__(self, checkpoint_path, device=None, history_size=7):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"CNN checkpoint not found: {self.checkpoint_path}. "
                "Train it first using python -m src.train_cnn."
            )

        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        try:
            checkpoint = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
        except TypeError:  # compatibility with older PyTorch
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        self.classes = checkpoint["classes"]
        self.image_size = int(checkpoint.get("image_size", 224))
        self.mean = checkpoint.get("mean", (0.485, 0.456, 0.406))
        self.std = checkpoint.get("std", (0.229, 0.224, 0.225))

        self.model = build_model(len(self.classes)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])
        self.history = deque(maxlen=history_size)

    @staticmethod
    def _canonical(label):
        return label.lower().strip().replace("-", "_").replace(" ", "_")

    def predict(self, frame_bgr):
        """Return raw top-1 label/confidence and smoothed label/confidence."""
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            confidence, index = probabilities.max(dim=0)

        raw_label = self.classes[int(index.item())]
        raw_confidence = float(confidence.item())
        self.history.append((raw_label, raw_confidence))

        counts = Counter(label for label, _ in self.history)
        stable_label, count = counts.most_common(1)[0]
        stable_confidences = [
            score for label, score in self.history if label == stable_label
        ]
        stable_confidence = sum(stable_confidences) / len(stable_confidences)
        stability = count / len(self.history)

        return {
            "label": raw_label,
            "confidence": raw_confidence,
            "stable_label": stable_label,
            "stable_confidence": stable_confidence,
            "stability": stability,
        }

    def reset_history(self):
        self.history.clear()

    @classmethod
    def normalize_label(cls, label):
        return cls._canonical(label)
