# Fraud Detection System

A beginner-friendly, end-to-end machine learning project for detecting fraudulent financial transactions.

## Overview

This project builds and compares two fraud detection models:

- Logistic Regression: a supervised baseline classifier.
- Isolation Forest: an unsupervised anomaly detection model.

The pipeline includes:

1. Synthetic data generation (if `transactions.csv` does not exist)
2. Data preprocessing (encoding, scaling, train-test split, SMOTE)
3. Model training
4. Model evaluation with F1-score, ROC-AUC, confusion matrix, and ROC curve plot

## Project Structure

```text
fraud_detection/
│
├── data/
│   └── generate_data.py
│
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│
├── notebooks/
│   └── exploration.ipynb
│
├── main.py
├── requirements.txt
└── README.md
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the `fraud_detection` folder:

```bash
python main.py
```

## Streamlit UI

Run the simple web interface:

```bash
streamlit run streamlit_app.py
```

In the UI, the user enters:

- transaction amount
- transaction hour
- location
- device type

Then clicks **Predict** to get:

- final fraud/normal prediction
- fraud probability from Logistic Regression
- anomaly output from Isolation Forest

## Models Used

### 1. Logistic Regression

- Supervised learning model
- Trained on SMOTE-balanced training data
- Produces probability scores used for ROC-AUC

### 2. Isolation Forest

- Unsupervised anomaly detection model
- Trained mostly on normal transactions to detect outliers
- Outputs anomaly scores used for ROC-AUC

## Example Output

```text
Using existing dataset: D:\codec\fraud_detection\transactions.csv

Training models...
Evaluating models...

Model Performance
========================================

Logistic Regression
----------------------------------------
F1-score: 0.8125
ROC-AUC : 0.9461
Confusion Matrix:
[[922  28]
 [ 11  39]]

Isolation Forest
----------------------------------------
F1-score: 0.5542
ROC-AUC : 0.8679
Confusion Matrix:
[[887  63]
 [ 16  34]]

ROC curve saved to: D:\codec\fraud_detection\reports\roc_curve.png
```

Numbers vary based on random generation and train-test split.
