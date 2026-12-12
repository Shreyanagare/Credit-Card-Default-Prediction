
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="CreditRisk ML",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# Load model and evaluation data
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "best_model.joblib")

@st.cache_data
def load_data():
    with open(BASE_DIR / "model_info.json") as file:
        info = json.load(file)

    comparison = pd.read_csv(
        BASE_DIR / "model_comparison.csv"
    )

    tuned = pd.read_csv(
        BASE_DIR / "tuned_model_comparison.csv"
    )

    return info, comparison, tuned

model = load_model()
info, comparison, tuned = load_data()

# Custom styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #f1f5f9;
    }

    [data-testid="stSidebar"] {
        background-color: #161b26;
    }

    [data-testid="stMetric"] {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        border: none;
        width: 100%;
    }

    h1, h2, h3 {
        color: #f1f5f9;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("💳 CreditRisk ML")
st.sidebar.caption("Machine Learning Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Default Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success(
    f"Selected Model: {info['model_name']}"
)
st.sidebar.caption("Educational prototype only")

# ==========================
# HOME PAGE
# ==========================

if page == "Home":

    st.title("💳 Credit Card Default Prediction")

    st.subheader(
        "Machine Learning Based Credit Risk Analysis"
    )

    st.write("""
    This application demonstrates how machine learning
    can predict next month's credit card payment default
    using historical bills, payments, credit limits and
    repayment behavior.
    """)

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{info['accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Test F1-Score",
        f"{info['f1_score'] * 100:.2f}%"
    )

    col3.metric(
        "ROC-AUC",
        f"{info['roc_auc']:.4f}"
    )

    col4.metric("Dataset Records", "30,000")

    st.divider()

    st.header("Machine Learning Models")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Logistic Regression")
        st.write(
            "Predicts default using a statistical "
            "classification approach."
        )

    with c2:
        st.subheader("K-Nearest Neighbors")
        st.write(
            "Predicts default based on similar "
            "customers in the training dataset."
        )

    with c3:
        st.subheader("Decision Tree")
        st.write(
            "Predicts default using learned "
            "decision rules."
        )

    st.header("Validation F1-Score Comparison")

    st.bar_chart(
        comparison.set_index("Model")[["F1-Score"]]
    )

    st.info(
        "Select Default Prediction from the sidebar "
        "to test the trained model."
    )

# ==========================
# PREDICTION PAGE
# ==========================

elif page == "Default Prediction":

    st.title("🔍 Credit Card Default Prediction")

    st.write(
        "Enter hypothetical customer information "
        "and six months of financial history."
    )

    st.caption(
        "Use fictional information only. "
        "Financial amounts are in New Taiwan Dollars (NT$), "
        "matching the original training dataset."
    )

    with st.form("prediction_form"):

        st.subheader("1. Customer Information")

        col1, col2 = st.columns(2)

        with col1:

            limit_bal = st.number_input(
                "Credit Limit (NT$)",
                min_value=0,
                value=50000,
                step=1000
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

        with col2:

            sex = st.selectbox(
                "Gender (dataset categories)",
                [1, 2],
                format_func=lambda x: {
                    1: "Male",
                    2: "Female"
                }[x]
            )

            education = st.selectbox(
                "Education",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Graduate School",
                    2: "University",
                    3: "High School",
                    4: "Others"
                }[x]
            )

        marriage = st.selectbox(
            "Marital Status",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Married",
                2: "Single",
                3: "Others"
            }[x]
        )

        st.divider()
        st.subheader("2. Repayment History")

        st.caption(
            "Positive values represent months of delay. "
            "-2, -1 and 0 are non-delay status codes "
            "retained from the source dataset."
        )

        months = [
            "September",
            "August",
            "July",
            "June",
            "May",
            "April"
        ]

        pay_features = [
            "PAY_0",
            "PAY_2",
            "PAY_3",
            "PAY_4",
            "PAY_5",
            "PAY_6"
        ]

        repayment = {}
        cols = st.columns(3)

        for i, feature in enumerate(pay_features):

            with cols[i % 3]:

                repayment[feature] = st.selectbox(
                    f"{months[i]} Repayment Status",
                    list(range(-2, 9)),
                    index=2,
                    key=feature
                )

        st.divider()
        st.subheader("3. Monthly Bill Amounts")

        bills = {}
        cols = st.columns(3)

        for i in range(6):

            with cols[i % 3]:

                bills[f"BILL_AMT{i+1}"] = st.number_input(
                    f"{months[i]} Bill (NT$)",
                    value=20000,
                    step=1000,
                    key=f"bill_{i}"
                )

        st.divider()
        st.subheader("4. Monthly Payment Amounts")

        payments = {}
        cols = st.columns(3)

        for i in range(6):

            with cols[i % 3]:

                payments[f"PAY_AMT{i+1}"] = st.number_input(
                    f"{months[i]} Payment (NT$)",
                    min_value=0,
                    value=5000,
                    step=500,
                    key=f"payment_{i}"
                )

        submitted = st.form_submit_button(
            "Predict Default Risk"
        )

    if submitted:

        customer = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age
        }

        customer.update(repayment)
        customer.update(bills)
        customer.update(payments)

        input_df = pd.DataFrame([customer])

        # Maintain the original training feature order
        input_df = input_df[info["features"]]

        prediction = model.predict(input_df)[0]

        default_score = model.predict_proba(
            input_df
        )[0][1]

        st.divider()
        st.header("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:
                st.error("Predicted Class: Default")
            else:
                st.success("Predicted Class: No Default")

        with col2:

            st.metric(
                "Model Default Score",
                f"{default_score * 100:.2f}%"
            )

        st.progress(float(default_score))

        st.caption(
            "This is a class-weighted model score, "
            "not a calibrated real-world probability."
        )

        financial_data = pd.DataFrame({
            "Month": months[::-1],
            "Bill Amount": list(bills.values())[::-1],
            "Payment Amount": list(payments.values())[::-1]
        })

        st.subheader("Customer Financial History")

        st.line_chart(
            financial_data.set_index("Month")
        )

        with st.expander("View Model Input Data"):
            st.dataframe(input_df)

        st.warning(
            "This prediction is for academic demonstration "
            "only. Do not use it for actual lending or "
            "credit approval decisions."
        )

# ==========================
# MODEL PERFORMANCE PAGE
# ==========================

elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    st.subheader(
        f"Selected Model: {info['model_name']}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{info['accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{info['precision'] * 100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{info['recall'] * 100:.2f}%"
    )

    c4.metric(
        "F1-Score",
        f"{info['f1_score'] * 100:.2f}%"
    )

    st.metric(
        "ROC-AUC Score",
        f"{info['roc_auc']:.4f}"
    )

    st.divider()
    st.header("Original Model Comparison")

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}"
        }),
        width="stretch",
        hide_index=True
    )

    st.bar_chart(
        comparison.set_index("Model")
    )

    st.caption(
        "The comparison above uses validation data."
    )

    st.divider()
    st.header("Hyperparameter Tuning Results")

    tuning_comparison = comparison[
        ["Model", "F1-Score"]
    ].merge(
        tuned[["Model", "F1-Score"]],
        on="Model",
        suffixes=("_Before", "_After")
    )

    st.dataframe(
        tuning_comparison,
        hide_index=True,
        width="stretch"
    )

    st.bar_chart(
        tuning_comparison.set_index("Model")
    )

    st.divider()
    st.header("Final Test Confusion Matrix")

    cm = np.array(info["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"],
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Decision Tree - Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True Negative", int(tn))
    c2.metric("False Positive", int(fp))
    c3.metric("False Negative", int(fn))
    c4.metric("True Positive", int(tp))

    st.info(
        "Decision Tree was selected because it achieved "
        "the highest validation F1-score among the "
        "tested configurations."
    )

# ==========================
# ABOUT PROJECT PAGE
# ==========================

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.header("Problem Statement")

    st.write("""
    Predict whether a credit card customer will default
    on the next month's payment using historical
    bills, payments, credit limits and repayment status.
    """)

    st.header("Dataset Information")

    st.write("""
    - Dataset: Default of Credit Card Clients
    - Total records: 30,000
    - Input features: 23
    - Target classes: Default and No Default
    - Data source: UCI / Kaggle
    - Original customer data: Taiwan, 2005
    """)

    st.header("Project Methodology")

    st.markdown("""
    1. Dataset collection
    2. Data cleaning and preprocessing
    3. Exploratory data analysis
    4. Feature scaling and encoding
    5. Training, validation and testing split
    6. Training three classification models
    7. Hyperparameter tuning
    8. Model comparison using F1-score
    9. Final model testing
    10. Model saving using Joblib
    11. Streamlit application deployment
    """)

    st.header("Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib and Seaborn
    - Joblib
    - Google Colab
    - Streamlit
    - GitHub
    """)

    st.header("Project Limitations")

    st.write("""
    The dataset is historical and geographically specific.
    The model has not been validated for modern banking
    decisions. Demographic features are retained for
    reproducing this academic experiment, but their use
    in real lending would require fairness and legal review.
    """)

    st.header("Conclusion")

    st.write(
        f"The {info['model_name']} model was selected "
        f"with a final testing accuracy of "
        f"{info['accuracy'] * 100:.2f}% and "
        f"F1-score of {info['f1_score'] * 100:.2f}%."
    )

st.divider()

st.caption(
    "CreditRisk ML | Credit Card Default Prediction | "
    "Academic Machine Learning Project"
)
