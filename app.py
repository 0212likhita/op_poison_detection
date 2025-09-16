# app.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# CONFIG
MODEL_PATH = "best_rbc_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RBC_CLASSES = [
    "Normal","Macrocyte","Microcyte","Spherocyte","Target Cell",
    "Stomatocyte","Ovalocyte","Tear Drop","Burr cell",
    "Schistocyte","Uncategorised","Hypochromia","Elliptocyte"
]
OP_POISONING_CLASSES = {"Spherocyte","Tear Drop","Burr cell"}
OP_THRESHOLD = 0.40

# MODEL LOADER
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

# IMAGE TRANSFORMS
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# PREDICT FUNCTION
def predict_image(image, model, device):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1).squeeze(0)

    sorted_indices = torch.argsort(probs, descending=True)
    result = "🔍 Confidence scores:\n"
    for idx in sorted_indices:
        class_name = RBC_CLASSES[idx.item()]
        confidence = probs[idx].item() * 100
        result += f" - {class_name}: {confidence:.2f}%\n"

    top_class = RBC_CLASSES[sorted_indices[0].item()]
    top_conf = probs[sorted_indices[0]].item() * 100
    result += f"\n✅ Top Prediction: {top_class} ({top_conf:.2f}%)\n"

    for op_class in OP_POISONING_CLASSES:
        idx = RBC_CLASSES.index(op_class)
        if probs[idx].item() >= OP_THRESHOLD:
            result += f"\n⚠️ Warning: {op_class} detected with {probs[idx].item()*100:.2f}% confidence."
            result += "\n⚠️ There might be OP poisoning"
            break

    return result

# STREAMLIT UI
st.title("🩸 RBC Cell Classifier + OP Poisoning Alert")
model = load_model(MODEL_PATH, num_classes=len(RBC_CLASSES), device=DEVICE)

uploaded_file = st.file_uploader("Upload an RBC image", type=["jpg","jpeg","png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    prediction = predict_image(image, model, DEVICE)
    st.text(prediction)
