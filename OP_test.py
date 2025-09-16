# rbc_infer.py
import os
import json
import csv
from typing import List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

class RBCPredictor:
    def __init__(
        self,
        model_path: str,
        classes: List[str],
        device: str = None,
        op_classes: List[str] = None,
        op_threshold: float = 0.40,
        topk: int = 5
    ):
        self.classes = classes
        self.num_classes = len(classes)
        self.device = torch.device(device) if device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.op_classes = set(op_classes or [])
        self.op_threshold = float(op_threshold)
        self.topk = min(topk, self.num_classes)

        # Deterministic transform for inference — must match training normalisation
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

        self.model = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()

    def _make_arch(self):
        # Create same architecture used in training
        try:
            net = models.resnet18(weights=None)   # newer torchvision
        except TypeError:
            net = models.resnet18(pretrained=False)  # older torchvision
        in_f = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Linear(in_f, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, self.num_classes)
        )
        return net

    def _load_model(self, path: str) -> torch.nn.Module:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        model = self._make_arch()

        ckpt = torch.load(path, map_location=self.device)
        # Find state_dict in common keys
        state_dict = None
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model_state_dict", "sd", "state"):
                if key in ckpt:
                    state_dict = ckpt[key]
                    break
        if state_dict is None:
            # assume ckpt itself is a state_dict or contains parameter tensors
            state_dict = ckpt

        # Remove common 'module.' prefix from DDP checkpoints
        new_sd = {}
        for k, v in state_dict.items():
            new_key = k.replace("module.", "") if k.startswith("module.") else k
            new_sd[new_key] = v

        try:
            model.load_state_dict(new_sd, strict=False)
        except Exception as e:
            print("Warning: partial state_dict load failed. Error:", e)
            # try loading only matching keys
            model_state = model.state_dict()
            filtered = {k:v for k,v in new_sd.items() if k in model_state and v.shape == model_state[k].shape}
            model_state.update(filtered)
            model.load_state_dict(model_state)
            print(f"Loaded {len(filtered)} matching parameters into the model.")

        return model

    def predict(self, image_path: str) -> Dict:
        # Safe path handling
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # load & transform
        img = Image.open(image_path).convert("RGB")
        x = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)         # shape [1, num_classes]
            probs = F.softmax(logits, dim=1).squeeze(0).cpu()  # shape [num_classes]

        vals, inds = torch.topk(probs, k=self.topk)
        top_k = [(self.classes[int(idx)], float(vals[i].item())) for i, idx in enumerate(inds)]

        # OP detection hits
        op_hits = []
        for op in self.op_classes:
            # match robustly (case insensitive)
            try:
                idx = next(i for i,c in enumerate(self.classes) if c.lower() == op.lower())
            except StopIteration:
                continue
            conf = float(probs[idx].item())
            if conf >= self.op_threshold:
                op_hits.append({"class": self.classes[idx], "confidence": conf})

        result = {
            "image": image_path,
            "top_k": top_k,
            "raw_probs": {self.classes[i]: float(probs[i].item()) for i in range(self.num_classes)},
            "op_alert": len(op_hits) > 0,
            "op_hits": op_hits
        }
        return result

    def batch_predict(self, image_paths: List[str]) -> List[Dict]:
        out = []
        for p in image_paths:
            try:
                out.append(self.predict(p))
            except Exception as e:
                out.append({"image": p, "error": str(e)})
        return out

# Helper to save predictions to CSV
def save_predictions_csv(preds: List[Dict], csv_path: str, classes: List[str]):
    fieldnames = ["image", "op_alert"] + classes
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in preds:
            row = {"image": r.get("image"), "op_alert": r.get("op_alert")}
            for c in classes:
                row[c] = r.get("raw_probs", {}).get(c, "")
            writer.writerow(row)

# -------------------------
# Usage example
# -------------------------
if __name__ == "__main__":
    RBC_CLASSES = [
        "Normal","Macrocyte","Microcyte","Spherocyte","Target Cell","Stomatocyte",
        "Ovalocyte","Tear Drop","Burr cell","Schistocyte","Uncategorised","Hypochromia","Elliptocyte"
    ]
    OP_POISONING_CLASSES = ["Spherocyte","Tear Drop","Burr cell"]
    model_path = "best_rbc_model.pth"

    predictor = RBCPredictor(model_path, RBC_CLASSES, op_classes=OP_POISONING_CLASSES, op_threshold=0.40, topk=5)

    test_image = os.path.join("Chula-RBC-12-Dataset-main", "RBC Diseases", "Megaloblastic anemia", "Megaloblastic anemia_2.jpg")
    result = predictor.predict(test_image)
    print(json.dumps(result, indent=2))

    # Example: batch & save
    # imgs = [".../img1.jpg", ".../img2.jpg"]
    # preds = predictor.batch_predict(imgs)
    # save_predictions_csv(preds, "preds.csv", RBC_CLASSES)

