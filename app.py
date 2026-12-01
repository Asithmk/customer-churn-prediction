
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.prediction_database import (
    initialise_database,
    save_prediction,
    get_prediction_history,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "customers_cleaned.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📊",
    layout="wide",
)

# Initialise SQLite database
initialise_database()


# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("Telecom Customer Churn Analytics")

st.caption(
    "Customer retention insights and machine-learning predictions"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Dashboard Settings")

threshold = st.sidebar.slider(
    "Churn prediction threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
)

st.sidebar.info(
    "Lower thresholds identify more potential churners, "
    "but may also increase false alarms."
)

st.sidebar.markdown("---")
st.sidebar.caption("Model: Logistic Regression")
st.sidebar.caption("Dataset: IBM Telco Customer Churn sample")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

total_customers = len(df)

churned_customers = (df["Churn"] == "Yes").sum()

churn_rate = (
    churned_customers / total_customers
) * 100

average_monthly_charge = df["MonthlyCharges"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customers",
    f"{total_customers:,}",
)

col2.metric(
    "Churned Customers",
    f"{churned_customers:,}",
)

col3.metric(
    "Churn Rate",
    f"{churn_rate:.2f}%",
)

col4.metric(
    "Average Monthly Charge",
    f"€{average_monthly_charge:.2f}",
)


# --------------------------------------------------
# CUSTOMER CHURN DISTRIBUTION
# --------------------------------------------------

st.markdown("---")

st.subheader("Customer Churn Distribution")

churn_counts = (
    df["Churn"]
    .value_counts()
    .rename_axis("Customer Status")
    .reset_index(name="Customers")
)

fig_churn = px.pie(
    churn_counts,
    names="Customer Status",
    values="Customers",
    hole=0.45,
    title="Retained vs Churned Customers",
)

st.plotly_chart(
    fig_churn,
    width="stretch",
)


# --------------------------------------------------
# CHURN ANALYSIS
# --------------------------------------------------

st.markdown("---")

st.header("Customer Churn Analysis")

left, right = st.columns(2)


# Contract analysis

with left:

    contract_data = (
        pd.crosstab(
            df["Contract"],
            df["Churn"],
            normalize="index",
        ) * 100
    ).reset_index()

    contract_data = contract_data.melt(
        id_vars="Contract",
        var_name="Customer Status",
        value_name="Percentage",
    )

    fig_contract = px.bar(
        contract_data,
        x="Contract",
        y="Percentage",
        color="Customer Status",
        barmode="stack",
        title="Churn Distribution by Contract",
        labels={
            "Contract": "Contract Type",
        },
    )

    st.plotly_chart(
        fig_contract,
        width="stretch",
    )


# Monthly charges analysis

with right:

    charges_data = (
        df.groupby("Churn")["MonthlyCharges"]
        .mean()
        .reset_index()
    )

    fig_charges = px.bar(
        charges_data,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Average Monthly Charges by Churn Status",
        labels={
            "Churn": "Customer Status",
            "MonthlyCharges": "Average Monthly Charges",
        },
    )

    st.plotly_chart(
        fig_charges,
        width="stretch",
    )


# Contract-level churn rates

st.subheader("Contract-Level Churn Rates")

contract_rates = (
    df.assign(
        Churned=(df["Churn"] == "Yes").astype(int)
    )
    .groupby("Contract")["Churned"]
    .mean()
    .mul(100)
    .reset_index(name="Churn Rate (%)")
)

contract_rates["Churn Rate (%)"] = (
    contract_rates["Churn Rate (%)"].round(2)
)

st.dataframe(
    contract_rates,
    width="stretch",
    hide_index=True,
)


# --------------------------------------------------
# MODEL PERFORMANCE AND EXPLAINABILITY
# --------------------------------------------------

st.markdown("---")

st.header("Machine Learning Model Evaluation")

st.write(
    "Evaluation results from the held-out test dataset."
)

metric_col1, metric_col2, metric_col3 = st.columns(3)

metric_col1.metric(
    "ROC-AUC",
    "83.51%",
)

metric_col2.metric(
    "Churn Recall",
    "79.68%",
)

metric_col3.metric(
    "Churn F1-score",
    "60.69%",
)

st.caption(
    "Selected model: Logistic Regression | "
    "Test records: 1,407 | Classification threshold: 0.50"
)


# Evaluation charts

st.subheader("Confusion Matrix and ROC Curve")

chart_col1, chart_col2 = st.columns(2)

confusion_path = OUTPUT_DIR / "confusion_matrix.png"
roc_path = OUTPUT_DIR / "roc_curve.png"
coefficients_path = OUTPUT_DIR / "feature_coefficients.png"
coefficients_csv_path = OUTPUT_DIR / "feature_coefficients.csv"


with chart_col1:

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            caption="Confusion Matrix",
            width="stretch",
        )

    else:

        st.warning(
            "Confusion matrix image not found. "
            "Run python src/evaluate_model.py"
        )


with chart_col2:

    if roc_path.exists():

        st.image(
            str(roc_path),
            caption="ROC Curve (AUC = 0.8351)",
            width="stretch",
        )

    else:

        st.warning(
            "ROC curve image not found. "
            "Run python src/evaluate_model.py"
        )


# Feature coefficients

st.subheader("Factors Associated with Customer Churn")

if coefficients_path.exists():

    st.image(
        str(coefficients_path),
        caption="Logistic Regression Feature Coefficients",
        width="stretch",
    )

else:

    st.warning(
        "Feature coefficient image not found. "
        "Run python src/evaluate_model.py"
    )


# Detailed coefficient table

if coefficients_csv_path.exists():

    with st.expander("View detailed model coefficients"):

        coefficients_df = pd.read_csv(
            coefficients_csv_path
        )

        st.dataframe(
            coefficients_df,
            width="stretch",
            hide_index=True,
        )


# --------------------------------------------------
# INDIVIDUAL CUSTOMER CHURN PREDICTION
# --------------------------------------------------

st.markdown("---")

st.header("Individual Customer Churn Prediction")

st.write(
    "Enter a customer's details to estimate their probability "
    "of leaving the telecom service."
)


with st.form("customer_prediction_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)


    # Personal information

    with col1:

        gender = st.selectbox(
            "Gender",
            sorted(df["gender"].unique()),
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

        partner = st.selectbox(
            "Has Partner",
            sorted(df["Partner"].unique()),
        )

        dependents = st.selectbox(
            "Has Dependents",
            sorted(df["Dependents"].unique()),
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12,
        )


    # Internet and phone services

    with col2:

        phone_service = st.selectbox(
            "Phone Service",
            sorted(df["PhoneService"].unique()),
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            sorted(df["MultipleLines"].unique()),
        )

        internet_service = st.selectbox(
            "Internet Service",
            sorted(df["InternetService"].unique()),
        )

        online_security = st.selectbox(
            "Online Security",
            sorted(df["OnlineSecurity"].unique()),
        )

        online_backup = st.selectbox(
            "Online Backup",
            sorted(df["OnlineBackup"].unique()),
        )


    # Additional services

    with col3:

        device_protection = st.selectbox(
            "Device Protection",
            sorted(df["DeviceProtection"].unique()),
        )

        tech_support = st.selectbox(
            "Tech Support",
            sorted(df["TechSupport"].unique()),
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            sorted(df["StreamingTV"].unique()),
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            sorted(df["StreamingMovies"].unique()),
        )


    # Contract and billing

    st.subheader("Contract and Billing")

    col1, col2 = st.columns(2)

    with col1:

        contract = st.selectbox(
            "Contract Type",
            sorted(df["Contract"].unique()),
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            sorted(df["PaperlessBilling"].unique()),
        )

        payment_method = st.selectbox(
            "Payment Method",
            sorted(df["PaymentMethod"].unique()),
        )

    with col2:

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0,
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=20000.0,
            value=840.0,
            step=10.0,
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        width="stretch",
    )


# --------------------------------------------------
# PREDICTION RESULTS AND DATABASE SAVE
# --------------------------------------------------

if submitted:

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    input_df = pd.DataFrame([customer])

    probability = model.predict_proba(input_df)[0][1]

    prediction = (
        "Likely to Churn"
        if probability >= threshold
        else "Likely to Stay"
    )

    # Save prediction to SQLite
    save_prediction(
        customer_details=customer,
        probability=probability,
        predicted_label=prediction,
        threshold=threshold,
    )

    st.markdown("---")

    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    result_col1.metric(
        "Estimated Churn Probability",
        f"{probability * 100:.2f}%",
    )

    result_col2.metric(
        "Prediction",
        prediction,
    )

    st.progress(float(probability))

    if prediction == "Likely to Churn":

        st.warning(
            "This customer has been flagged as a potential "
            "churn risk. Consider reviewing their contract, "
            "pricing and support experience."
        )

    else:

        st.success(
            "This customer is below the selected churn "
            "prediction threshold."
        )

    st.caption(
        "This is a statistical estimate, not a guarantee "
        "of future customer behaviour."
    )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.markdown("---")

st.header("Prediction History")

st.write(
    "Review previously submitted customer churn predictions."
)

history_df = get_prediction_history()

if not history_df.empty:

    history_col1, history_col2, history_col3 = st.columns(3)

    history_col1.metric(
        "Total Predictions",
        len(history_df),
    )

    churn_count = (
        history_df["predicted_label"]
        .eq("Likely to Churn")
        .sum()
    )

    history_col2.metric(
        "Predicted Churners",
        int(churn_count),
    )

    history_col3.metric(
        "Average Churn Probability",
        f"{history_df['churn_probability'].mean():.2%}",
    )

    display_history = history_df.drop(
        columns=["customer_details"]
    ).copy()

    display_history["churn_probability"] = (
        display_history["churn_probability"].map("{:.2%}".format)
    )

    display_history["threshold"] = (
        display_history["threshold"].map("{:.2f}".format)
    )

    st.dataframe(
        display_history,
        width="stretch",
        hide_index=True,
    )

    with st.expander("View saved customer details"):

        for _, record in history_df.iterrows():

            st.write(f"Prediction #{record['id']}")

            st.json(record["customer_details"])

            st.divider()

else:

    st.info(
        "No predictions saved yet. Submit a customer prediction above."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Portfolio project | Python | Pandas | "
    "Scikit-learn | Plotly | Streamlit | SQLite"
)

st.caption(
    "Data source: IBM Telco Customer Churn public sample dataset. "
    "Data is illustrative and does not represent Telefónica customers."
)
