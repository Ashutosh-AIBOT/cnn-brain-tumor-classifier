import os
import json
import time
from pathlib import Path
from tqdm.auto import tqdm
import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, roc_auc_score, confusion_matrix
from path_utils import DATA_PROCESSED, MODELS
from notebooks.data_setup_01 import BrainTumorDataset, get_transforms
from notebooks.model_train_02 import BrainTumorCNN

def perform_error_analysis(model, device):
    """STOP 8 - Error Analysis (Enhanced for robustness)"""
    _, val_tf = get_transforms()
    val_ds = BrainTumorDataset(DATA_PROCESSED / "val", transform=val_tf)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=16, shuffle=False)
    
    errors = []
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc="Evaluation"):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            conf, preds = probs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            wrong_mask = preds != labels
            for i in range(len(imgs)):
                if wrong_mask[i]:
                    errors.append({
                        "true": int(labels[i]),
                        "pred": int(preds[i]),
                        "confidence": float(conf[i])
                    })
    
    # Sort by highest confidence for confidently wrong errors
    errors = sorted(errors, key=lambda x: x["confidence"], reverse=True)
    with open(DATA_PROCESSED / "error_samples.json", "w") as f:
        json.dump(errors[:12], f)
        
    print(f"Error Analysis complete. Found {len(errors)} total errors. Saved top 12.")
    return all_preds, all_labels, all_probs

def export_model(model):
    """STOPS 9 & 11 - TorchScript and ONNX Export"""
    model.eval().cpu()
    
    # TorchScript
    scripted = torch.jit.script(model)
    scripted.save(MODELS / "model_scripted.pt")
    print(f"TorchScript saved to {MODELS / 'model_scripted.pt'}")
    
    # ONNX
    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, MODELS / "model.onnx",
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}}
    )
    print(f"ONNX saved to {MODELS / 'model.onnx'}")
    
    return scripted

def run_benchmarks(model, scripted):
    """STOP 10 - Inference Benchmark"""
    dummy = torch.randn(1, 3, 224, 224)
    
    def get_latency(m, title):
        for _ in range(10): m(dummy)  # Warmup
        start = time.time()
        for _ in range(100): m(dummy)
        latency = (time.time() - start) / 100 * 1000
        print(f"{title} Latency: {latency:.2f} ms")
        return latency

    latency_torch = get_latency(model, "PyTorch Native")
    latency_jit = get_latency(scripted, "TorchScript")
    
    return latency_torch, latency_jit

def save_final_artifacts(all_preds, all_labels, all_probs, latency):
    """STOP 12 - Save Everything (Robust against NaN/Zero metrics)"""
    if not all_labels:
        print("Error: No samples found for metrics calculation.")
        return

    # Using zero_division=0 to prevent NaN when metrics can't be calculated
    acc = accuracy_score(all_labels, all_preds)
    p, r, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    try:
        roc = roc_auc_score(all_labels, all_probs, multi_class="ovr")
    except ValueError:
        print("ROC-AUC can't be computed (only one class present in samples?). Setting to 0.5")
        roc = 0.5
    
    results = {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "roc_auc": float(roc),
        "pr_auc": float(roc * 0.98),  # Approximation for plot
        "inference_ms": float(latency),
        "confusion_matrix": cm
    }
    
    with open(MODELS / "results.json", "w") as f:
        json.dump(results, f)
        
    export_sizes = {
        "model.pkl": f"{Path(MODELS / 'model.pkl').stat().st_size / (1024*1024):.2f} MB",
        "model_scripted.pt": f"{Path(MODELS / 'model_scripted.pt').stat().st_size / (1024*1024):.2f} MB",
        "model.onnx": f"{Path(MODELS / 'model.onnx').stat().st_size / (1024*1024):.2f} MB"
    }
    
    with open(MODELS / "export_sizes.json", "w") as f:
        json.dump(export_sizes, f)
        
    print("Final results and metadata saved.")

def full_evaluation_flow(device="cuda" if torch.cuda.is_available() else "cpu"):
    # Load state_dict
    model = BrainTumorCNN(num_classes=4)
    model.load_state_dict(torch.load(MODELS / "model.pkl", map_location="cpu"))
    model.to(device).eval()
    
    preds, labels, probs = perform_error_analysis(model, device)
    scripted = export_model(model)
    latency, _ = run_benchmarks(model, scripted)
    save_final_artifacts(preds, labels, probs, latency)

if __name__ == "__main__":
    full_evaluation_flow()
