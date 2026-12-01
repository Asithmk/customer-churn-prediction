
# Telecom Customer Churn Prediction & Analytics Platform

An end-to-end machine learning and business analytics application that analyses telecom customer behaviour, identifies potential churn risks, and provides interactive customer-level predictions.

## Overview

Customer churn is a major challenge for subscription-based businesses. This project uses historical telecom customer data to explore churn patterns, evaluate machine learning models, and estimate the probability of individual customers leaving a service.

The application combines data processing, predictive modelling, model evaluation, interactive visualisation, and SQLite-based prediction history in one Streamlit dashboard.

**Note:** This project uses the public IBM Telco Customer Churn sample dataset. It does not use Telefónica customer data and is not an official Telefónica project.

## Key Features

- Data cleaning, validation, and preprocessing with Pandas
- Exploratory data analysis of customer churn patterns
- Comparison of Logistic Regression and Random Forest
- Model evaluation using precision, recall, F1-score, and ROC-AUC
- Logistic Regression coefficient analysis for model interpretability
- Interactive Streamlit dashboard with Plotly visualisations
- Individual customer churn probability predictions
- Adjustable classification threshold
- SQLite database for persistent prediction history

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Database | SQLite |
| Model Persistence | Joblib |
| Development | Git, GitHub |

## Dataset

The project uses the IBM Telco Customer Churn public sample dataset.

- Original records: 7,043
- Records after cleaning: 7,032
- Churned customers: 1,869
- Retained customers: 5,163
- Churn rate: 26.58%

The dataset contains customer demographics, service subscriptions, contract information, billing details, and churn labels.

## Machine Learning Results

Two classification algorithms were evaluated using a stratified 80/20 train-test split.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 72.57% | 75.20% |
| Precision | 49.01% | 52.46% |
| Recall | 79.68% | 71.39% |
| F1-score | 60.69% | 60.48% |
| ROC-AUC | 83.51% | 82.50% |

**Selected model: Logistic Regression**

Logistic Regression was selected based on its higher ROC-AUC and recall.

The model identifies a relatively high proportion of actual churners, although its precision indicates that some customers flagged as potential churn risks will not actually churn.

The classification threshold can be adjusted in the dashboard to explore the trade-off between identifying more potential churners and generating false alarms.

## Exploratory Analysis

The analysis examines:

- Churn distribution across the customer base
- Churn rates by contract type
- Average monthly charges for churned and retained customers
- Relationships between customer tenure, services, and churn

## Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│       └── customers_cleaned.csv
│
├── models/
│   └── best_churn_model.joblib
│
├── outputs/
│   ├── churn_distribution.png
│   ├── churn_by_contract.png
│   ├── model_metrics.json
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_coefficients.png
│   └── feature_coefficients.csv
│
└── src/
    ├── data_analysis.py
    ├── train_model.py
    ├── evaluate_model.py
    └── prediction_database.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Asithmk/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Development Workflow

1. Load and inspect the raw telecom dataset.
2. Clean missing and invalid values.
3. Perform exploratory data analysis.
4. Split the dataset into stratified training and testing sets.
5. Train Logistic Regression and Random Forest classifiers.
6. Compare model performance.
7. Select and save the best model.
8. Evaluate predictions using classification metrics and ROC analysis.
9. Deploy the model through an interactive Streamlit dashboard.
10. Store submitted predictions in SQLite.

## Business Interpretation

The analysis highlights differences in churn behaviour across contract types. Month-to-month customers show substantially higher churn rates than customers with longer-term contracts.

These findings can help illustrate how customer segmentation and predictive analytics may support retention planning.

Model predictions are statistical estimates, not guarantees of future customer behaviour. Feature coefficients show model associations, not causal relationships.

## Future Improvements

- Experiment with additional classification algorithms
- Perform cross-validation and hyperparameter tuning
- Add model monitoring and drift detection
- Develop customer segmentation
- Add retention strategy recommendations
- Deploy the application to a cloud platform

## Author

**Asith MK**

B.Sc. Information Engineering Student  
Technical University of Munich (TUM)

- GitHub: https://github.com/Asithmk
- LinkedIn: https://www.linkedin.com/in/asithgayasha/

