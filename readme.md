
# Customer Churn Prediction

An end-to-end Machine Learning project that predicts telecom customer churn using customer demographics, service subscriptions, contract information, and billing details.

The project includes data analysis, feature engineering, model comparison, hyperparameter tuning, threshold optimization, and an interactive Streamlit application.

## Project Objective

The objective is to identify customers who are likely to discontinue telecom services and provide actionable customer retention suggestions.

## Dataset

IBM Telco Customer Churn Dataset

- Total customers: 7,043
- Original columns: 21
- Input features: 19
- Target variable: Churn
- Training samples: 5,634
- Testing samples: 1,409
- Train-test split: 80:20

Dataset source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Technology Stack

- Python 3.12.10
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Workflow

1. Data loading and understanding
2. Data cleaning and missing value treatment
3. Train-test splitting
4. Exploratory Data Analysis
5. Feature engineering
6. Numerical feature scaling
7. Categorical feature encoding
8. Machine Learning model training
9. Stratified 5-fold cross-validation
10. Class imbalance handling
11. Model comparison
12. Hyperparameter tuning
13. Classification threshold optimization
14. Final test evaluation
15. Model serialization and verification
16. Streamlit application development

## Exploratory Data Analysis

The analysis identified the following patterns:

- Customers with shorter tenure showed higher churn rates.
- Month-to-month contracts were associated with higher churn.
- Customers without technical support or online security showed higher churn rates.
- Electronic check users showed higher churn rates.
- Customers with longer contracts showed lower churn rates.

These findings represent statistical associations and do not establish causation.

## Data Preprocessing

- Removed customerID from model inputs.
- Converted TotalCharges into numerical values.
- Encoded the target variable as 0 and 1.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Retained SeniorCitizen as a binary feature.
- Combined preprocessing and model training using a Scikit-learn Pipeline.

The original 19 input features were transformed into 45 features.

## Baseline Model Comparison

The following results were obtained using stratified 5-fold cross-validation on the training dataset.

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8025 | 0.6538 | 0.5438 | 0.5931 | 0.8462 |
| Balanced Logistic Regression | 0.7483 | 0.5167 | 0.8013 | 0.6281 | 0.8460 |
| Decision Tree | 0.7425 | 0.5154 | 0.4997 | 0.5072 | 0.6651 |
| Random Forest | 0.7725 | 0.5635 | 0.6301 | 0.5947 | 0.8220 |
| XGBoost | 0.7691 | 0.5558 | 0.6488 | 0.5986 | 0.8251 |

## Hyperparameter Tuning and Threshold Optimization

| Model | Baseline F1 | Tuned F1 | Optimized F1 | Threshold |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6281 | 0.6296 | 0.6371 | 0.55 |
| Random Forest | 0.5947 | 0.6323 | 0.6329 | 0.46 |
| XGBoost | 0.5986 | 0.6361 | 0.6385 | 0.48 |

XGBoost was selected based on its highest optimized validation F1 score among the evaluated models.

## Final Model

- Selected model: XGBoost
- Classification threshold: 0.48
- Optimized validation F1 score: 0.6385
- Input features: 19
- Transformed features: 45

## Final Test Performance

The final model was evaluated on 1,409 held-out test samples.

| Metric | Score |
|---|---:|
| Accuracy | 77.08% |
| Precision | 55.03% |
| Recall | 74.60% |
| F1 Score | 63.34% |
| ROC AUC | 0.8441 |

### Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 807 | 228 |
| Churn | 95 | 279 |

The model successfully identified 279 out of 374 actual churn customers in the test dataset.

## Streamlit Application

The interactive application allows users to:

- Enter customer demographic information.
- Configure telecom service subscriptions.
- Enter contract and billing details.
- Generate customer churn risk scores.
- View churn classification results.
- View model performance metrics.
- Receive rule-based customer retention suggestions.

### Application Testing

| Customer Profile | Churn Score | Prediction |
|---|---:|---|
| High-risk example | 90.83% | Churn |
| Low-risk example | 9.79% | No Churn |
| Default example | 29.27% | No Churn |

These examples demonstrate application functionality rather than additional model accuracy.

## Project Structure

    Customer_Churn_Prediction/
    |
    |-- data/
    |   |-- WA_Fn-UseC_-Telco-Customer-Churn.csv
    |
    |-- models/
    |   |-- churn_model.pkl
    |
    |-- notebooks/
    |   |-- customer_churn_analysis.ipynb
    |
    |-- app.py
    |-- requirements.txt
    |-- .gitignore
    |-- readme.md

## Installation and Usage

### 1. Clone the repository

    git clone https://github.com/rahulkhandvi/Customer_Churn_Prediction.git

    cd Customer_Churn_Prediction

### 2. Create a virtual environment

    python -m venv .venv

### 3. Activate the virtual environment

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Linux or macOS:

    source .venv/bin/activate

### 4. Install dependencies

    python -m pip install -r requirements.txt

### 5. Run the Streamlit application

    python -m streamlit run app.py

Open http://localhost:8501 in your browser, or use the URL displayed in the terminal.

## Model Serialization

The trained model package is saved using Joblib.

It includes the trained preprocessing and prediction pipeline, optimized classification threshold, feature information, and evaluation metrics.

The saved model was reloaded and verified against the original model predictions.

Only load serialized model files from trusted sources.

## Limitations

- The model is trained on a specific telecom dataset.
- Performance may vary on customers from other telecom companies.
- Model scores are not calibrated real-world churn probabilities.
- Retention recommendations are rule-based suggestions rather than causal explanations.
- Validation scores used during model and threshold selection may be optimistic.
- Fairness and external dataset validation require further investigation.
- The application is an educational demonstration, not a production-ready decision system.

## Future Improvements

- SHAP-based model explainability
- Probability calibration
- Business cost-based threshold optimization
- Batch customer prediction
- Customer retention dashboard
- Cloud deployment
- Model monitoring and automated retraining
- External validation

## Conclusion

This project demonstrates a complete Machine Learning workflow, from raw data processing to an interactive prediction application.

The optimized XGBoost model achieved a test accuracy of 77.08%, recall of 74.60%, F1 score of 63.34%, and ROC AUC of 0.8441.

The application demonstrates how Machine Learning can support customer churn identification and customer retention analysis.
