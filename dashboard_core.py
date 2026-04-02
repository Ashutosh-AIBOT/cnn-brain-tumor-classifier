import json
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T
from path_utils import MODELS, DATA_PROCESSED
import streamlit as st

# Importing components from the modularized notebook files
from notebooks.model_train_02 import BrainTumorCNN
from notebooks.data_setup_01 import get_transforms

@st.cache_resource
def load_model():
    """Load the best state_dict into the upgraded BrainTumorCNN (ResNet18)."""
    model = BrainTumorCNN(num_classes=4)
    model_path = MODELS / "model.pkl"
    if model_path.exists():
        state_dict = torch.load(model_path, map_location="cpu")
        model.load_state_dict(state_dict)
    model.eval()
    return model

def predict_image(pil_image):
    """Perform inference on a single PIL image with caching handled by the component."""
    _, val_tf = get_transforms()
    model = load_model()
    
    # Preprocess
    img_tensor = val_tf(pil_image.convert("RGB")).unsqueeze(0)
    
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        
    conf, class_idx = probs.max(0)
    # Ensure class names match the directory order: glioma, meningioma, notumor, pituitary
    class_names = ["glioma", "meningioma", "notumor", "pituitary"]
    
    label = class_names[class_idx.item()]
    confidence = float(conf.item())
    
    # Format top scores for the UI
    top_scores = []
    for i, name in enumerate(class_names):
        top_scores.append({"class": name, "score": float(probs[i])})
    top_scores = sorted(top_scores, key=lambda x: x["score"], reverse=True)
    
    return label, confidence, top_scores

@st.cache_data
def get_training_curves():
    """Load the training history from JSON."""
    history_path = DATA_PROCESSED / "training_history.json"
    if history_path.exists():
        with open(history_path, "r") as f:
            return json.load(f)
    return None

@st.cache_data
def get_error_samples():
    """Load misclassified samples for error analysis grid."""
    error_path = DATA_PROCESSED / "error_samples.json"
    if error_path.exists():
        with open(error_path, "r") as f:
            return json.load(f)
    return []

@st.cache_data
def get_export_metadata():
    """Load exported model metadata (sizes, etc.)."""
    export_path = MODELS / "export_sizes.json"
    results_path = MODELS / "results.json"
    
    metadata = {}
    if export_path.exists():
        with open(export_path, "r") as f:
            metadata.update(json.load(f))
    if results_path.exists():
        with open(results_path, "r") as f:
            metadata.update(json.load(f))
            
@st.cache_data
def get_dataset_stats():
    """Permanent visibility of model capabilities."""
    return {
        "Glioma": 1621,
        "Meningioma": 1645,
        "No Tumor": 2000,
        "Pituitary": 1757
    }

def get_gpu_info():
    """System Health for GTX 1650."""
    return {
        "gpu": "GTX 1650 (4GB)",
        "vram_limit": "4.0 GB",
        "optimization": "Batch 16 / AMP"
    }
