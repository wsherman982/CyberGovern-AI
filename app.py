
from pathlib import Path

import streamlit as st
import pandas as pd
from pandas.io.formats.style import Styler
import pyarrow as pa
import numpy as np
import joblib
import plotly.express as px

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CyberGovern AI",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

MODEL_PATH = (
    BASE_DIR / "models" /
    "nist_logistic_regression.joblib"
)

# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(filename):
    return pd.read_csv(RESULTS_DIR / filename)


model = load_model()

model_comparison = load_csv("model_comparison.csv")

generalization = load_csv(
    "model_generalization_comparison.csv"
)

feature_importance = load_csv(
    "tfidf_feature_importance.csv"
)

nist_data = pd.read_csv(
    BASE_DIR / "nist_requirements.csv"
)

# --------------------------------------------------


# PyArrow-compatible DataFrame display
def safe_dataframe(data, **kwargs):

    if isinstance(data, Styler):
        data = data.data

    if isinstance(data, pd.DataFrame):

        data = pa.Table.from_pydict(
            data.to_dict(orient="list")
        )

    return st.dataframe(data, **kwargs)



# CATEGORY INFORMATION
# --------------------------------------------------

function_information = {
    "Govern": {
        "code": "GV",
        "description": (
            "Cybersecurity strategy, policies, oversight, "
            "organizational responsibilities and risk management."
        )
    },
    "Identify": {
        "code": "ID",
        "description": (
            "Understanding cybersecurity risks, assets, "
            "vulnerabilities and improvement opportunities."
        )
    },
    "Protect": {
        "code": "PR",
        "description": (
            "Implementing safeguards to protect information, "
            "systems, services and organizational assets."
        )
    }
}

# --------------------------------------------------
# CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify_requirement(text):

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    probability_df = pd.DataFrame({
        "Function": model.classes_,
        "Probability": probabilities
    }).sort_values(
        "Probability",
        ascending=False
    )

    confidence = float(probabilities.max())

    return prediction, confidence, probability_df


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("CyberGovern AI")

st.sidebar.caption(
    "NIST CSF 2.0 | NLP Research Application"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Requirement Classifier",
        "Batch Classification",
        "Model Analytics",
        "Research Findings"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Developed by:** William Sherman V"
)

st.sidebar.markdown(
    "**Indiana University**"
)

st.sidebar.caption(
    "DSCI-D590 | NLP Final Project"
)

st.sidebar.warning(
    "Research prototype. Not a substitute for "
    "professional cybersecurity or compliance review."
)

# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.title("CyberGovern AI")

    st.subheader(
        "Cybersecurity Requirement Classification and Analytics"
    )

    st.write(
        "An NLP research application designed to explore "
        "automated classification of cybersecurity requirements "
        "using the NIST Cybersecurity Framework 2.0."
    )

    lr_metrics = model_comparison.loc[
        model_comparison["Model"] == "Logistic Regression"
    ].iloc[0]

    synthetic_metrics = generalization.loc[
        generalization["Evaluation Dataset"]
        == "Synthetic External Test Set"
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original Test Accuracy",
        f"{lr_metrics['Test Accuracy']:.2%}"
    )

    c2.metric(
        "Synthetic Test Accuracy",
        f"{synthetic_metrics['Accuracy']:.2%}"
    )

    c3.metric(
        "Original Macro F1",
        f"{lr_metrics['Test Macro F1']:.4f}"
    )

    c4.metric(
        "Vocabulary Features",
        len(
            model.named_steps["tfidf"]
            .get_feature_names_out()
        )
    )

    st.divider()

    st.subheader("Research Objective")

    st.write(
        "Investigate whether traditional machine learning "
        "and transformer-based NLP approaches can effectively "
        "classify cybersecurity requirements into selected "
        "NIST CSF 2.0 functions."
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Dataset Distribution")

        distribution = (
            nist_data["function"]
            .value_counts()
            .rename_axis("Function")
            .reset_index(name="Requirements")
        )

        fig = px.pie(
            distribution,
            names="Function",
            values="Requirements",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with right:

        st.subheader("Supported NIST Functions")

        for name, information in function_information.items():

            st.markdown(
                f"**{name} ({information['code']})**"
            )

            st.write(information["description"])

    st.info(
        "This prototype supports three of the six "
        "NIST CSF 2.0 functions."
    )


# --------------------------------------------------
# INDIVIDUAL CLASSIFICATION PAGE
# --------------------------------------------------

elif page == "Requirement Classifier":

    st.title("Cybersecurity Requirement Classifier")

    st.write(
        "Enter a cybersecurity requirement to receive "
        "a suggested NIST function."
    )

    requirement = st.text_area(
        "Cybersecurity requirement",
        height=180,
        placeholder=(
            "Example: Access permissions are restricted "
            "according to employee responsibilities."
        )
    )

    if st.button(
        "Classify Requirement",
        type="primary"
    ):

        if not requirement.strip():

            st.warning(
                "Please enter a cybersecurity requirement."
            )

        else:

            prediction, confidence, probability_df = (
                classify_requirement(requirement)
            )

            information = function_information[prediction]

            c1, c2 = st.columns(2)

            c1.metric(
                "Predicted NIST Function",
                f"{prediction} ({information['code']})"
            )

            c2.metric(
                "Estimated Probability",
                f"{confidence:.2%}"
            )

            st.write(information["description"])

            st.subheader("Classification Probabilities")

            fig = px.bar(
                probability_df,
                x="Probability",
                y="Function",
                orientation="h",
                color="Function",
                text_auto=".1%"
            )

            fig.update_xaxes(
                range=[0, 1],
                tickformat=".0%"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            safe_dataframe(
                probability_df.style.format({
                    "Probability": "{:.2%}"
                }),
                hide_index=True,
                width="stretch"
            )

            if confidence < 0.50:

                st.warning(
                    "Low estimated confidence. "
                    "Additional human review is recommended."
                )

            st.info(
                "All classifications require human review. "
                "The displayed probabilities are not "
                "independently calibrated."
            )


# --------------------------------------------------
# BATCH CLASSIFICATION PAGE
# --------------------------------------------------

elif page == "Batch Classification":

    st.title("Batch Requirement Classification")

    st.write(
        "Upload a CSV containing a requirement_text column "
        "to classify multiple cybersecurity requirements."
    )

    template = pd.DataFrame({
        "requirement_text": [
            "Access permissions are restricted.",
            "Cybersecurity policies are reviewed by management."
        ]
    })

    st.download_button(
        "Download Example CSV",
        template.to_csv(index=False),
        file_name="requirement_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload requirements",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            if "requirement_text" not in batch_df.columns:

                st.error(
                    "CSV must contain a requirement_text column."
                )

            else:

                batch_df = batch_df.dropna(
                    subset=["requirement_text"]
                ).copy()

                batch_df["requirement_text"] = (
                    batch_df["requirement_text"]
                    .astype(str)
                    .str.strip()
                )

                batch_df = batch_df[
                    batch_df["requirement_text"] != ""
                ].copy()

                st.write(
                    f"Valid requirements: {len(batch_df)}"
                )

                safe_dataframe(batch_df.head())

                if batch_df.empty:

                    st.warning("No valid requirements found.")

                elif st.button(
                    "Classify All Requirements",
                    type="primary"
                ):

                    texts = batch_df["requirement_text"]

                    predictions = model.predict(texts)

                    probabilities = model.predict_proba(texts)

                    batch_df["predicted_function"] = predictions

                    batch_df["confidence"] = (
                        probabilities.max(axis=1)
                    )

                    for index, label in enumerate(model.classes_):

                        batch_df[f"probability_{label}"] = (
                            probabilities[:, index]
                        )

                    batch_df["low_confidence_flag"] = (
                        batch_df["confidence"] < 0.50
                    )

                    st.success("Batch classification completed.")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Classified Requirements",
                        len(batch_df)
                    )

                    c2.metric(
                        "Low Confidence Flags",
                        int(
                            batch_df[
                                "low_confidence_flag"
                            ].sum()
                        )
                    )

                    safe_dataframe(
                        batch_df,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Classification Results",
                        batch_df.to_csv(index=False),
                        file_name="classified_requirements.csv",
                        mime="text/csv"
                    )

                    st.info(
                        "All classifications require human review."
                    )

        except Exception as error:

            st.error(f"Unable to process CSV: {error}")


# --------------------------------------------------
# MODEL ANALYTICS PAGE
# --------------------------------------------------

elif page == "Model Analytics":

    st.title("Model Performance and Interpretability")

    st.subheader("Model Performance Comparison")

    comparison_long = model_comparison.melt(
        id_vars="Model",
        value_vars=[
            "Test Accuracy",
            "Test Macro F1"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        comparison_long,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f"
    )

    fig.update_yaxes(range=[0, 1.1])

    st.plotly_chart(
        fig,
        width="stretch"
    )

    safe_dataframe(
        model_comparison,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "DistilBERT metrics are previously saved "
        "experimental results."
    )

    st.divider()

    st.subheader("Logistic Regression Confusion Matrix")

    st.image(
        str(
            FIGURES_DIR /
            "logistic_regression_confusion_matrix.png"
        ),
        width=650
    )

    st.divider()

    st.subheader("TF-IDF Feature Importance")

    selected_function = st.selectbox(
        "Select NIST function",
        ["Govern", "Identify", "Protect"]
    )

    selected_features = feature_importance[
        feature_importance["Function"]
        == selected_function
    ].head(10)

    fig = px.bar(
        selected_features.sort_values("Coefficient"),
        x="Coefficient",
        y="Feature",
        orientation="h",
        title=f"Top Predictive Features: {selected_function}"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Coefficients represent learned feature associations, "
        "not causal explanations."
    )


# --------------------------------------------------
# RESEARCH FINDINGS PAGE
# --------------------------------------------------

elif page == "Research Findings":

    st.title("Research Findings and Limitations")

    st.subheader("Model Generalization")

    safe_dataframe(
        generalization,
        hide_index=True,
        width="stretch"
    )

    st.image(
        str(
            FIGURES_DIR /
            "model_generalization_comparison.png"
        ),
        width=800
    )

    st.subheader("Key Findings")

    st.markdown("""
    - Logistic Regression achieved 84.21% original test accuracy.
    - DistilBERT achieved 63.16% original test accuracy.
    - The majority-class baseline achieved 42.11%.
    - Logistic Regression classified 13 of 15 synthetic
      requirements correctly without retraining.
    - Overlapping cybersecurity terminology contributed
      to potential classification ambiguity.
    - Incorrect predictions had lower average estimated
      probabilities than correct predictions.
    """)

    st.subheader("Research Limitations")

    st.markdown("""
    - The original dataset contained only 74 requirements.
    - The original test set contained only 19 requirements.
    - Only three NIST CSF 2.0 functions were evaluated.
    - The synthetic evaluation dataset was AI-assisted.
    - Synthetic performance does not establish enterprise
      generalization.
    - Prediction probabilities have not been calibrated.
    - The 50% low-confidence threshold is illustrative,
      not empirically validated.
    """)

    st.subheader("Potential Organizational Applications")

    st.markdown("""
    - Cybersecurity requirement categorization.
    - Governance documentation management.
    - Compliance requirement triage.
    - Initial risk and control classification.
    - Human-in-the-loop decision support.
    """)

    st.warning(
        "CyberGovern AI is an academic research prototype "
        "and should not be used as an independent "
        "compliance decision-making system."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CyberGovern AI | William Sherman V | "
    "Indiana University | DSCI-D590 | 2026"
)
