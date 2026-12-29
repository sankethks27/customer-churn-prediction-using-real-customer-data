
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_trusted_model, predict_rows

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def get_model():
    return load_trusted_model()


model, metadata = get_model()

st.title("Customer Churn Prediction")
st.markdown("Machine Learning Portfolio | Sanketh KS")

st.info(
    "Educational demonstration using historical Iranian telecom data. "
    "Do not enter identifiable customer information."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset Records", "3,150")
col2.metric("Test Accuracy", "93.16%")
col3.metric("Test Recall", "93.88%")
col4.metric("Test ROC-AUC", "0.9815")

predict_tab, examples_tab, model_tab = st.tabs(
    ["Customer Prediction", "Example Predictions", "Model Information"]
)

with predict_tab:
    st.subheader("Enter Customer Information")

    with st.form("churn_form"):
        left, right = st.columns(2)

        with left:
            call_failures = st.number_input(
                "Call Failures", min_value=0, value=3
            )

            complains = st.selectbox(
                "Customer Complaint",
                options=[0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            subscription_length = st.number_input(
                "Subscription Length (Months)",
                min_value=1,
                value=38
            )

            charge_amount = st.number_input(
                "Charge Amount Code",
                min_value=0,
                max_value=10,
                value=0
            )

            seconds_of_use = st.number_input(
                "Seconds of Use",
                min_value=0,
                value=2393
            )

        with right:
            frequency_of_use = st.number_input(
                "Frequency of Use",
                min_value=0,
                value=58
            )

            frequency_of_sms = st.number_input(
                "Frequency of SMS",
                min_value=0,
                value=2
            )

            distinct_called_numbers = st.number_input(
                "Distinct Called Numbers",
                min_value=0,
                value=33
            )

            tariff_plan = st.selectbox(
                "Tariff Plan",
                options=[1, 2],
                format_func=lambda x: (
                    "Pay as you go" if x == 1 else "Contractual"
                )
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            type="primary"
        )

    if submitted:
        customer = pd.DataFrame([{
            "call_failures": call_failures,
            "complains": complains,
            "subscription_length": subscription_length,
            "charge_amount": charge_amount,
            "seconds_of_use": seconds_of_use,
            "frequency_of_use": frequency_of_use,
            "frequency_of_sms": frequency_of_sms,
            "distinct_called_numbers": distinct_called_numbers,
            "tariff_plan": tariff_plan
        }])

        try:
            result = predict_rows(customer, model, metadata).iloc[0]

            score_col, threshold_col = st.columns(2)

            score_col.metric(
                "Churn Model Score",
                f"{result['churn_score']:.4f}"
            )

            threshold_col.metric(
                "Decision Threshold",
                f"{result['threshold']:.2f}"
            )

            if int(result["predicted_churn"]) == 1:
                st.warning("Prediction: Customer flagged for churn")
            else:
                st.success("Prediction: Customer not flagged for churn")

            st.caption(
                "The model score is not a calibrated personal probability."
            )

        except ValueError as error:
            st.error(str(error))

with examples_tab:
    st.subheader("Bundled Historical Examples")

    example_path = (
        ROOT / "data" / "processed" /
        "prediction_input_example.csv"
    )

    examples = pd.read_csv(example_path)

    st.dataframe(examples, use_container_width=True)

    if st.button("Run Example Predictions"):
        results = predict_rows(examples, model, metadata)

        st.dataframe(results, use_container_width=True)

with model_tab:
    st.subheader("Model Performance")

    metrics = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "Average Precision"
        ],
        "Held-out Test Result": [
            0.9316,
            0.7132,
            0.9388,
            0.8106,
            0.9815,
            0.9068
        ]
    })

    st.dataframe(metrics, hide_index=True, use_container_width=True)
    st.bar_chart(metrics.set_index("Metric"))

    st.write("Algorithm: Random Forest Classifier")
    st.write("Held-out test records: 629")
    st.write("Decision threshold: 0.17")

    st.warning(
        "Historical educational model only. "
        "Not validated for current customer retention decisions."
    )

    st.markdown(
        "[View Complete GitHub Project]"
        "(https://github.com/sankethks27/"
        "customer-churn-prediction-using-real-customer-data)"
    )

st.divider()
st.caption("Developed by Sanketh KS | Data Science Portfolio")
