# Customer Churn Prediction Using Machine Learning

## Project Overview

Customer Churn Prediction is a Machine Learning project that aims to identify customers who are likely to discontinue their telecom services.

Telecom companies often lose customers due to pricing, service quality, competition, and other factors. Retaining existing customers is important for maintaining business revenue.

This project analyzes historical customer data and uses Machine Learning techniques to identify patterns associated with customer churn and predict whether a customer is likely to leave.

## Problem Statement

The objective of this project is to develop a Machine Learning-based system that analyzes customer information, identifies churn-related patterns, and predicts whether a customer will continue using a telecom service or discontinue it.

The system can help businesses identify potentially at-risk customers and take suitable customer retention actions.

## Dataset

This project uses the IBM Telco Customer Churn dataset.

- Total Records: 7,043 customers
- Total Columns: 21
- Target Variable: `Churn`
- Problem Type: Binary Classification

The dataset contains information about:

- Customer demographics
- Customer tenure
- Internet and phone services
- Contract information
- Payment methods
- Monthly and total charges
- Customer churn status

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Jupyter Notebook | Development and experimentation |
| Streamlit | Web application |
| Joblib | Model serialization |

## Project Workflow

The project follows an end-to-end Data Science and Machine Learning workflow.

1. Problem Identification
2. Dataset Collection
3. Data Understanding
4. Data Cleaning
5. Train-Test Splitting
6. Exploratory Data Analysis (EDA)
7. Feature Engineering
8. Data Preprocessing
9. Model Training
10. Model Evaluation and Optimization
11. Model Saving
12. Streamlit Application Development
13. Application Testing
14. GitHub Documentation

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer behavior and identify patterns associated with churn.

Some important findings from the training dataset:

- 26.54% of customers had churned, while 73.46% remained with the company.
- Customers who churned had an average tenure of 18.36 months.
- Customers who stayed had an average tenure of 37.59 months.
- Churned customers had higher average monthly charges ($74.86) compared to retained customers ($61.34).
- Customers using month-to-month contracts showed a higher observed churn rate.
- Customers without online security and technical support also showed higher observed churn rates.

These findings provide useful insights into customer behavior and help identify potentially important features for prediction.

## Data Cleaning

The following data cleaning operations were performed:

- Converted the `TotalCharges` column from string to numerical format.
- Identified 11 hidden missing values caused by blank entries.
- Handled these missing values by assigning zero charges to corresponding new customers with zero tenure.
- Checked for duplicate records and duplicate customer IDs.
- No duplicate records or customer IDs were found.

## Machine Learning Approach

This project uses Supervised Learning because the historical dataset contains the actual customer churn labels.

The problem is Binary Classification because the model predicts one of two possible outcomes:

- 0 – Customer stays
- 1 – Customer leaves

Planned algorithms for model training and comparison:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

Models will be evaluated using appropriate classification metrics before selecting the final model.

## Model Evaluation

The following evaluation metrics will be used:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

Special attention will be given to Recall because identifying customers who are likely to leave is important for customer retention.

## Planned Application

A Streamlit web application will allow users to enter customer information and receive:

- Customer churn prediction
- Predicted churn probability
- An easy-to-understand prediction result

The application will use the saved Machine Learning pipeline.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── models/
│   └── churn_model.pkl
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Current Project Status

**Development is in progress.**

Completed:
- Environment Setup
- Dataset Collection
- Data Understanding
- Data Cleaning
- Train-Test Splitting
- Exploratory Data Analysis

Upcoming:
- Feature Engineering
- Data Preprocessing
- Machine Learning Model Training
- Model Evaluation and Optimization
- Model Saving
- Streamlit Application
- Application Testing
- Final Documentation

## Learning Objectives

Through this project, I aim to gain practical experience in:

- Data Cleaning and Data Analysis
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Supervised Machine Learning
- Classification Algorithms
- Model Evaluation
- Model Deployment
- Building End-to-End Machine Learning Applications

## Future Improvements

- Hyperparameter optimization
- Improving model performance
- Better handling of class imbalance
- Interactive customer analytics dashboard
- Model explainability and feature importance

## Author

**Rahul Khandvi**

M.Tech – Modeling and Simulation

Interested in Data Science, Machine Learning, and Artificial Intelligence.

---

*This project is being developed as part of my practical learning journey in Machine Learning and Data Science.*