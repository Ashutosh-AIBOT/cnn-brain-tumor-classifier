import os
import shutil
import random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from path_utils import DATA_RAW, DATA_PROCESSED

# Ensure directories exist
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

class BrainTumorDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.class_names = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        
        for class_name in self.class_names:
            class_path = self.root_dir / class_name
            for img_path in class_path.glob("*"):
                if img_path.is_file():
                    self.image_paths.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
                    
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def get_transforms(img_size=224):
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        T.Normalize(mean, std)
    ])
    
    val_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std)
    ])
    
    return train_tf, val_tf

def download_and_extract_data():
    """STOP 1 - Download & Inspect"""
    if not (DATA_RAW / "Training").exists():
        print("Dataset not found locally. Downloading from Kaggle...")
        os.system(f"kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p '{DATA_RAW}' --unzip")
    else:
        print("Dataset already present in data/raw.")
    
    kaggle_train_dir = DATA_RAW / "Training"
    classes = [d.name for d in kaggle_train_dir.iterdir() if d.is_dir()]
    print(f"Classes found: {classes}")
    return kaggle_train_dir, classes

def split_data_into_folders(source_dir, classes, split_ratios=(0.8, 0.1, 0.1)):
    """STOP 2 - Directory Setup & Splitting"""
    random.seed(42)
    train_ratio, val_ratio, _ = split_ratios
    
    # Clear processed data if exists to avoid duplicates
    if DATA_PROCESSED.exists():
        shutil.rmtree(DATA_PROCESSED)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    for class_name in classes:
        class_path = source_dir / class_name
        images = [f for f in class_path.iterdir() if f.is_file()]
        random.shuffle(images)
        
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:]
        }
        
        for split_name, split_images in splits.items():
            target_path = DATA_PROCESSED / split_name / class_name
            target_path.mkdir(parents=True, exist_ok=True)
            for img in split_images:
                shutil.copy(img, target_path / img.name)
        
        print(f"Split {class_name}: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test")

if __name__ == "__main__":
    src, cls = download_and_extract_data()
    split_data_into_folders(src, cls)
