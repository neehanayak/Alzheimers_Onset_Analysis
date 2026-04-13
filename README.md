# Filtering and Classifying ADNI Participants

## Overview

This project implements a two-stage machine learning pipeline to analyze data from the Alzheimer's Disease Neuroimaging Initiative (ADNI). The goal is to improve prediction of Alzheimer’s Disease (AD) progression by first filtering participants based on amyloid-beta risk and then classifying their likelihood of disease conversion.

The approach demonstrates that risk-based filtering improves downstream prediction performance for AD conversion.

---

## Problem Statement

Predicting Alzheimer’s progression is challenging due to:

- Heterogeneous patient data
- High-dimensional imaging + clinical features
- Limited labeled conversion outcomes

This project addresses these challenges using a hybrid statistical + deep learning pipeline.

---
## Pipeline Architecture

### Stage 1: Amyloid Positivity Modeling
- Logistic regression models predict amyloid-beta positivity
- Uses baseline clinical, cognitive, and genetic features
- Outputs filtered high-risk cohort

### Stage 2: Alzheimer’s Conversion Prediction

Two approaches are implemented:

1. CNN-Based Ensemble

- Separate models for MRI and PET scans
- 9-layer 2D CNNs trained on brain slices
- Ensemble prediction across modalities

2. Ridge Logistic Regression (Alternative)

- Uses volumetric MRI + PET biomarkers
- Regularized model for structured clinical data
---

## Dataset

Data is sourced from:

1. Alzheimer's Disease Neuroimaging Initiative
2. Laboratory of Neuro Imaging

### Key Data Types
- Clinical and cognitive assessments
- CSF biomarkers (amyloid-beta)
- MRI brain scans
- PET imaging (FDG, AV45, AV1451)

---
## Repository Structure
```

ADNI_data/        # Raw clinical datasets
processed_data/   # Cleaned + feature-engineered data
R/                # Statistical modeling scripts
CNN/              # Deep learning models (MRI + PET)
nitorch/          # Custom dependencies

```

---
## Setup
### 1. Download Data
Register and download datasets from ADNI portal
Place files inside ADNI_data/
### 2. Imaging Data
Convert scans to .nii format
Organize into:
MRI_Data/
PET_Data/
### 3. Holdout Set
Construct holdout dataset (~36 subjects) using ADNI search tools
Save as:
```
processed_data/holdout.csv
```

---

## How to Run
### Data Processing
```
Rscript R/amyloid_pos.R
Rscript R/MRI_volume.R
Rscript R/PET_volume.R
```

### Stage 1 Modeling
```
Rscript R/amyloid_model_analysis.R
Rscript R/stage1.R
```

### Stage 2 Modeling
Run CNN notebooks:
```
CNN/MRI_Ensemble.ipynb
CNN/PET_Ensemble.ipynb
```
Evaluate ensemble:
```
CNN/Analysis.ipynb
```
Alternative Model
```
Rscript R/volumetric_analysis.R
Rscript R/stage2.R
```
### Key Results
- Filtering patients based on amyloid risk improves prediction accuracy
- CNN ensemble captures spatial patterns in imaging data
- Ridge regression provides a strong baseline for structured features
---
## Outputs

Generated files include:

- processed_data/*.csv → predictions, training sets
- figures/*.png → evaluation plots, confusion matrices

---
## Key Techniques
- Logistic Regression (baseline + feature expansion)
- Cross-validation (5-fold)
- Convolutional Neural Networks (MRI/PET)
- Ensemble Learning
- Regularized Regression (Ridge)

---
## Notes
- Pretrained CNN models are included; retraining is optional
- CNN training is computationally intensive (use GPU/cluster if available)
- nitorch is a custom dependency; avoid replacing it