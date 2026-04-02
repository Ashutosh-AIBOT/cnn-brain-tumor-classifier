import sys
import os
from pathlib import Path

# Add the project root to sys.path
sys.path.append(os.getcwd())

# Import functions from modular modules
from notebooks.data_setup_01 import download_and_extract_data, split_data_into_folders
from notebooks.model_train_02 import train_model
from notebooks.evaluation_export_03 import full_evaluation_flow

def run_full_pipeline():
    print("--- STARTING BRAIN TUMOR CLASSIFICATION PIPELINE ---")
    
    # 1. Data Setup
    print("\n[STAGE 1: DATA SETUP]")
    source_dir, classes = download_and_extract_data()
    split_data_into_folders(source_dir, classes)
    
    # 2. Model Training
    print("\n[STAGE 2: MODEL TRAINING]")
    train_model(epochs=5)
    
    # 3. Evaluation & Export
    print("\n[STAGE 3: EVALUATION & EXPORT]")
    full_evaluation_flow()
    
    print("\n--- PIPELINE SUCCESSFULLY COMPLETED ---")
    print("Artifacts generated in data/processed, models/, and charts/.")
    print("Run 'streamlit run app.py' to launch the dashboard.")

if __name__ == "__main__":
    try:
        run_full_pipeline()
    except Exception as e:
        print(f"\n[PIPELINE FAILED] Error: {e}")
