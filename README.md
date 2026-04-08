# Attention-Guided Tuberculosis Detection (TBX11K)

This project implements a hybrid deep learning model (DeiT + CNN) for detecting Tuberculosis (TB) using the TBX11K dataset. It performs both **classification** (TB vs. Healthy) and **object detection** (highlighting the affected regions using attention-guided bounding boxes).

## Features
- **Dual-Task Architecture:** Combines Data-efficient Image Transformers (DeiT) and Convolutional Neural Networks (CNN).
- **Attention-Guided Training:** Uses object bounding box masks to guide the model's visual attention, improving interpretability and localization.
- **Automated Experiment Tracking:** Automatically saves models, hyperparameter configs, inference visualizations, and metric curves to timestamped folders under `experiments/`.
- **Advanced Metrics:** Monitors Mean Mask IoU and AP50 equivalent to evaluate detection accuracy alongside classification metrics (Sensitivity, Specificity, Accuracy).

## Project Structure
- `model.py`: Defines the `AttentionGuidedDeiT` hybrid architecture and `AttentionGuidedLoss`.
- `dataset.py`: Contains the `Tbx11kDataset` PyTorch dataset parser.
- `train.py`: The main training loop with validation, testing, metric logging, and graph generation.
- `inference.py`: Script to run visual inference on unseen test data using a trained checkpoint.
- `config.json`: Hyperparameter configuration for easy adjustments.

## Setup Instructions

### 1. Prerequisites
Make sure you have Python 3.8+ installed.

### 2. Environment Setup
It is highly recommended to use a virtual environment:
```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Mac/Linux)
source .venv/bin/activate

# For Windows:
# .venv\Scripts\activate
```

### 3. Install Dependencies
You can install the required packages using pip:
```bash
pip install torch torchvision numpy pandas matplotlib tqdm
```
*(If you have a `requirements.txt`, you can run `pip install -r requirements.txt`)*

### 4. Data Preparation
Make sure your dataset is placed securely in your directory. By default, the structure expects:
- `data.csv`: Annotation file containing bounding boxes and labels.
- `images/`: Directory containing the raw chest X-ray images.

## Usage

### Training
Configure your hyperparameters in `config.json`, then run:
```bash
python train.py --config config.json
```
This will automatically create a new timestamped directory in `experiments/` which will include your training curves, logs, and `best_model.pth`.

### Inference
Once training is complete, the test phase will automatically trigger `inference.py`. You can also run it manually to save visualizations for a specific run:
```bash
python inference.py --exp_dir experiments/your_experiment_folder --data_dir . --img_size 224
```
Results will be saved in `experiments/your_experiment_folder/inference_visuals/`.

## License
MIT
