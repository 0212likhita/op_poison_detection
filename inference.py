import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# =============================
# CONFIGURATION
# =============================
MODEL_PATH = "best_rbc_model.pth"   # update with your checkpoint path
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define your RBC classes
RBC_CLASSES = [
    "Normal",           # 0
    "Macrocyte",        # 1
    "Microcyte",        # 2
    "Spherocyte",       # 3
    "Target Cell",      # 4
    "Stomatocyte",      # 5
    "Ovalocyte",        # 6
    "Tear Drop",        # 7
    "Burr cell",        # 8
    "Schistocyte",      # 9
    "Uncategorised",    # 10
    "Hypochromia",      # 11
    "Elliptocyte"       # 12
]

# OP poisoning-related classes
OP_POISONING_CLASSES = {"Spherocyte", "Tear Drop", "Burr cell"}

# Confidence threshold (adjustable)
OP_THRESHOLD = 0.40  # 40%

# =============================
# MODEL LOADER
# =============================
def load_model(model_path, num_classes, device):
    model = models.resnet18(weights=None)   # Use the same ResNet variant as training
    in_features = model.fc.in_features
    
    # Match training head: 512 -> 256 -> num_classes
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    
    # Load checkpoint
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model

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
# INFERENCE FUNCTION
# =============================
def predict_image(image_path, model, device):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0)  # shape: [num_classes]
    
    # Sort all predictions by confidence
    sorted_indices = torch.argsort(probs, descending=True)
    
    result = "🔍 Confidence scores:\n"
    for idx in sorted_indices:
        class_name = RBC_CLASSES[idx.item()]
        confidence = probs[idx].item() * 100
        result += f" - {class_name}: {confidence:.2f}%\n"
    
    # Top prediction
    top_class = RBC_CLASSES[sorted_indices[0].item()]
    top_conf = probs[sorted_indices[0]].item() * 100
    result += f"\n✅ Top Prediction: {top_class} ({top_conf:.2f}%)\n"
    
    # Check OP poisoning risk
    for op_class in OP_POISONING_CLASSES:
        idx = RBC_CLASSES.index(op_class)
        if probs[idx].item() >= OP_THRESHOLD:
            result += f"\n⚠️ Warning: {op_class} detected with {probs[idx].item()*100:.2f}% confidence."
            result += "\n⚠️ There might be OP poisoning"
            break
    
    return result

# =============================
# MAIN SCRIPT
# =============================
if __name__ == "__main__":
    model = load_model(MODEL_PATH, num_classes=len(RBC_CLASSES), device=DEVICE)
    
    test_image = "Chula-RBC-12-Dataset-main\RBC Diseases\Megaloblastic anemia\Megaloblastic anemia_2.jpg"  # change this to your test image
    if os.path.exists(test_image):
    
        prediction = predict_image(test_image, model, DEVICE)
        print(prediction)
    else:
        print("⚠️ Test image not found. Please update the path.")
