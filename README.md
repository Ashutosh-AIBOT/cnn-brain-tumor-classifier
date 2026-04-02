# Brain Tumor Classification

MRI brain tumor classification (glioma/meningioma/pituitary/no_tumor) with a stronger CNN and deployment exports. Portfolio-ready medical imaging project.

## What is improved
- Stronger CNN than a baseline: multi-block convs with dropout2d, AdamW, label smoothing.
- Full export stack: `model.pkl`, TorchScript `.pt`, ONNX `.onnx`.
- Cleaner Streamlit app with training, metrics, errors, and export metadata tabs.

## Metrics that matter
- `accuracy`: overall correctness.
- `precision`: use when false alarms are costly.
- `recall`: use when missing a real case is risky.
- `f1`: balance between precision and recall.
- `balanced_accuracy`: better than plain accuracy when classes are uneven.
- `roc_auc`: ranking quality across thresholds.
- `pr_auc`: especially useful if one class is harder to catch.

## Environment and install
Use your conda env as requested:

```bash
conda activate agent
cd "CNN Custom Dataset"
uv pip install -r requirements.txt
```

## Run notebooks

1. `notebooks/01_data_setup.ipynb`
2. `notebooks/02_model_train.ipynb`
3. `notebooks/03_evaluation_export.ipynb`

Then launch the dashboard:
```bash
streamlit run app.py
```

If you want to use the exact environment we discussed:
```bash
conda activate agent
cd "CNN Custom Dataset"
streamlit run app.py
```

## Dataset
- Brain Tumor MRI (public Kaggle). Place the zip in `data/raw/`; notebook 01 unzips and splits into `train/val/test`.

## Project files
- `dashboard_core.py`: app-safe inference and artifact readers.
- `app.py`: polished Streamlit UI.
- `path_utils.py`: central project paths.

## Output artifacts
- `data/processed/dataset_summary.json`
- `data/processed/training_history.json`
- `data/processed/error_samples.json`
- `models/model.pkl`
- `models/model_scripted.pt`
- `models/model.onnx`
- `models/results.json`
- `models/export_sizes.json`
