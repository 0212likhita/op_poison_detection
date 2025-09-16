import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# =============================
# CONFIGURATION
# =============================
MODEL_PATH = "best_rbc_model.pth"   # update with your checkpoint
DATA_DIR = "dataset/val"            # validation dataset path
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RBC_CLASSES = [
    "Normal_cell",     # 0
    "Macrocyte",       # 1
    "Microcyte",       # 2
    "Spherocyte",      # 3
    "Target_cell",     # 4
    "Stomatocyte",     # 5
    "Ovalocyte",       # 6
    "Teardrop",        # 7
    "Burr_cell",       # 8
    "Schistocyte",     # 9
    "Uncategorised",   # 10
    "Hypochromia",     # 11
    "Elliptocyte"      # 12
]

# =============================
# IMAGE TRANSFORMS
# =============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =============================
# LOAD MODEL
# =============================
def load_model(model_path, num_classes, device):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model

# =============================
# EVALUATION
# =============================
def evaluate(model, dataloader, device):
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    return accuracy

# =============================
# MAIN SCRIPT
# =============================
if __name__ == "__main__":
    # Load dataset
    val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Load model
    model = load_model(MODEL_PATH, num_classes=len(RBC_CLASSES), device=DEVICE)

    # Evaluate
    acc = evaluate(model, val_loader, DEVICE)
    print(f"✅ Validation Accuracy: {acc:.2f}%")
