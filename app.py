
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict telecom customer churn using "
    "an optimized Machine Learning model."
)

# Model path
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"


# Load saved model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    package = load_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


pipeline = package["pipeline"]
threshold = package["threshold"]
metrics = package["test_metrics"]
categories = package["category_values"]


# Sidebar
st.sidebar.title("About the Project")

st.sidebar.write(
    "An end-to-end Machine Learning project "
    "for telecom customer churn prediction."
)

st.sidebar.subheader("Model Information")

st.sidebar.write("Model:", package["model_name"])
st.sidebar.write("Threshold:", threshold)
st.sidebar.write("Input Features:", len(package["feature_names"]))
st.sidebar.write("Training Customers:", package["training_samples"])
st.sidebar.write("Testing Customers:", package["testing_samples"])

st.sidebar.divider()

st.sidebar.subheader("Technology Stack")

st.sidebar.write(
    "Python, Pandas, Scikit-learn, "
    "XGBoost, Joblib and Streamlit"
)


# Model performance
st.subheader("Model Performance on Test Data")

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
m2.metric("Precision", f"{metrics['Precision']:.2%}")
m3.metric("Recall", f"{metrics['Recall']:.2%}")
m4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")
m5.metric("ROC-AUC", f"{metrics['ROC AUC']:.4f}")

st.divider()


# Customer information
st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Personal Details")

    gender = st.selectbox(
        "Gender", categories["gender"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    partner = st.selectbox(
        "Partner", categories["Partner"]
    )

    dependents = st.selectbox(
        "Dependents", categories["Dependents"]
    )

    tenure = st.slider(
        "Tenure (Months)", 0, 72, 24
    )

    phone_service = st.selectbox(
        "Phone Service", categories["PhoneService"]
    )

    if phone_service == "No":
        multiple_lines = "No phone service"
        st.info("Multiple lines: No phone service")
    else:
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )


with col2:

    st.subheader("Service Information")

    internet_service = st.selectbox(
        "Internet Service",
        categories["InternetService"]
    )

    service_features = {
        "OnlineSecurity": "Online Security",
        "OnlineBackup": "Online Backup",
        "DeviceProtection": "Device Protection",
        "TechSupport": "Tech Support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming Movies"
    }

    service_values = {}

    for feature, label in service_features.items():

        if internet_service == "No":

            service_values[feature] = "No internet service"

            st.selectbox(
                label,
                ["No internet service"],
                key=feature,
                disabled=True
            )

        else:

            service_values[feature] = st.selectbox(
                label,
                ["No", "Yes"],
                key=feature
            )


with col3:

    st.subheader("Billing Information")

    contract = st.selectbox(
        "Contract", categories["Contract"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        categories["PaperlessBilling"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        categories["PaymentMethod"]
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=65.0,
        step=1.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=1560.0 if tenure > 0 else 0.0,
        step=10.0,
        disabled=(tenure == 0)
    )


# Prediction button
st.divider()

if st.button(
    "Predict Customer Churn",
    type="primary",
    width="stretch"
):

    if tenure == 0:
        total_charges = 0.0

    # Create customer input
    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": service_values["OnlineSecurity"],
        "OnlineBackup": service_values["OnlineBackup"],
        "DeviceProtection": service_values["DeviceProtection"],
        "TechSupport": service_values["TechSupport"],
        "StreamingTV": service_values["StreamingTV"],
        "StreamingMovies": service_values["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Maintain original feature order
    customer_data = customer_data[
        package["feature_names"]
    ]

    # Generate prediction
    try:

        churn_score = float(
            pipeline.predict_proba(customer_data)[0, 1]
        )

        prediction = int(churn_score >= threshold)

    except Exception as e:

        st.error(f"Prediction failed: {e}")
        st.stop()

    # Display prediction results
    st.header("Prediction Results")

    result1, result2 = st.columns(2)

    with result1:

        st.metric(
            "Churn Risk Score",
            f"{churn_score:.2%}"
        )

        st.progress(churn_score)

    with result2:

        st.metric(
            "Decision Threshold",
            f"{threshold:.2%}"
        )

        if prediction == 1:
            st.error("⚠️ Churn Predicted")
        else:
            st.success("✅ No Churn Predicted")

    st.caption(
        "The churn score is an uncalibrated model score, "
        "not a guaranteed real-world probability."
    )

    # Retention recommendations
    st.subheader("Customer Retention Recommendations")

    if prediction == 1:

        st.write(
            "Consider reviewing the customer's "
            "service experience and retention options."
        )

        if contract == "Month-to-month":
            st.write("- Consider offering a long-term contract.")

        if service_values["TechSupport"] == "No":
            st.write("- Consider providing technical support.")

        if service_values["OnlineSecurity"] == "No":
            st.write("- Consider offering online security.")

        if monthly_charges > 70:
            st.write("- Review pricing and available discounts.")

        st.write("- Contact the customer to understand concerns.")

    else:

        st.write(
            "Maintain service quality and continue "
            "monitoring customer satisfaction."
        )

    st.caption(
        "Recommendations are rule-based suggestions, "
        "not causal explanations of model predictions."
    )

    with st.expander("View Customer Input Data"):

            st.dataframe(
                customer_data.T.astype(str),
                width="stretch"
)


# Footer
st.divider()

st.caption(
    "Customer Churn Prediction | "
    "End-to-End Machine Learning Project | "
    "Educational Demonstration"
)
