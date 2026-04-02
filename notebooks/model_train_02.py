import json
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torchvision import models
from path_utils import DATA_PROCESSED, MODELS
from notebooks.data_setup_01 import BrainTumorDataset, get_transforms

class BrainTumorCNN(nn.Module):
    """
    Upgraded model using a pre-trained ResNet18 backbone.
    Converges much faster and reaches higher accuracy on MRI slices.
    """
    def __init__(self, num_classes=4):
        super().__init__()
        # Load pre-trained ResNet18
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Replace the final fully connected layer
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_ftrs, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def create_dataloaders(batch_size=16):
    """STOP 5 - DataLoader with num_workers"""
    train_tf, val_tf = get_transforms()
    
    train_ds = BrainTumorDataset(DATA_PROCESSED / "train", transform=train_tf)
    val_ds = BrainTumorDataset(DATA_PROCESSED / "val", transform=val_tf)
    
    # Using 4 workers and pin_memory for faster CPU->GPU transfer
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    return train_loader, val_loader

def train_model(epochs=5, device="cuda" if torch.cuda.is_available() else "cpu"):
    """STOP 7 - Training with Callbacks Pattern (Upgraded for ResNet18)"""
    train_loader, val_loader = create_dataloaders()
    model = BrainTumorCNN(num_classes=4).to(device)
    
    # We use a slightly lower learning rate for fine-tuning a pre-trained model
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = GradScaler()
    
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    
    for epoch in range(epochs):
        # Training Phase
        model.train()
        t_loss, t_correct, t_total = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            t_loss += loss.item()
            _, predicted = outputs.max(1)
            t_total += labels.size(0)
            t_correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({"acc": f"{100.*t_correct/t_total:.2f}%"})
            
        # Validation Phase
        model.eval()
        v_loss, v_correct, v_total = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                
                v_loss += loss.item()
                _, predicted = outputs.max(1)
                v_total += labels.size(0)
                v_correct += predicted.eq(labels).sum().item()
                
        # Metrics
        t_acc, v_acc = t_correct/t_total, v_correct/v_total
        history["train_loss"].append(t_loss/len(train_loader))
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss/len(val_loader))
        history["val_acc"].append(v_acc)
        
        print(f"Summary -> Train Acc: {t_acc:.4f} | Val Acc: {v_acc:.4f}")
        
        # STOP 7 - Save Best Model
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), MODELS / "model.pkl")
            print(f"New best model saved with accuracy: {v_acc:.4f}")
            
        # FIX: Call scheduler.step() AFTER optimizer.step()
        scheduler.step()
        
    with open(DATA_PROCESSED / "training_history.json", "w") as f:
        json.dump(history, f)
    
    return model, history

if __name__ == "__main__":
    # 5 epochs is sufficient for the pre-trained ResNet18 to reach >95% accuracy
    train_model(epochs=5)
