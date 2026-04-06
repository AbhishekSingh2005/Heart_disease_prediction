"""
Heart Disease Prediction System — Streamlit front-end.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from ml_pipeline import (
    evaluate_models,
    get_dataset_summary,
    load_data,
    predict,
    preprocess_data,
    train_models,
)

# -----------------------------------------------------------------------------
# Page
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction System",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Heart Disease Prediction System")
st.caption("Predict heart disease risk using machine learning")

# -----------------------------------------------------------------------------
# Session defaults
# -----------------------------------------------------------------------------
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "artifacts" not in st.session_state:
    st.session_state.artifacts = None
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None
if "train_done" not in st.session_state:
    st.session_state.train_done = False


@st.cache_data(show_spinner="Loading dataset…")
def cached_load_data():
    return load_data()


@st.cache_resource(show_spinner="Training models…")
def cached_train_models(X_train: pd.DataFrame, y_train: pd.Series, _preprocessor):
    """Cache fitted pipelines; cache key includes training arrays."""
    return train_models(X_train, y_train, _preprocessor)


if st.session_state.raw_df is None:
    st.session_state.raw_df = cached_load_data()

df = st.session_state.raw_df
summary = get_dataset_summary(df)

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Model")
    model_for_predict = st.radio(
        "Select model",
        ["Decision Tree", "KNN"],
        index=0,
        help="Both models are trained together; this choice is used for predictions.",
    )

    if st.button("Train Model", type="primary", use_container_width=True):
        with st.spinner("Preprocessing and tuning (GridSearchCV)…"):
            X_train, X_test, y_train, y_test, pre = preprocess_data(df)
            artifacts = cached_train_models(X_train, y_train, pre)
            artifacts["X_test"] = X_test
            artifacts["y_test"] = y_test
            eval_res = evaluate_models(artifacts, X_test, y_test)
            st.session_state.artifacts = artifacts
            st.session_state.eval_results = eval_res
            st.session_state.train_done = True

    if st.session_state.train_done:
        st.success("Model trained successfully")

# -----------------------------------------------------------------------------
# 1. Predict Heart Disease (main focus)
# -----------------------------------------------------------------------------
st.subheader("Predict Heart Disease")

with st.container():
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        age = st.number_input("Age", min_value=0, max_value=120, value=50, step=1)
        sex_opt = st.selectbox("Sex", ["Male", "Female"])
    with r1c2:
        cp_opt = st.selectbox(
            "Chest Pain Type",
            [
                "Typical angina (1)",
                "Atypical angina (2)",
                "Non-anginal pain (3)",
                "Asymptomatic (4)",
            ],
        )
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=220,
            value=130,
            step=1,
        )
    with r1c3:
        chol = st.number_input(
            "Cholesterol (mg/dl)",
            min_value=100,
            max_value=600,
            value=250,
            step=1,
        )
        thalach = st.number_input(
            "Max Heart Rate",
            min_value=60,
            max_value=220,
            value=150,
            step=1,
        )

    st.markdown("")  # spacing
    predict_btn = st.button("Predict", type="primary", use_container_width=True)

if predict_btn:
    if st.session_state.artifacts is None:
        st.error("Train a model first using the sidebar.")
    else:
        label, proba = predict(
            st.session_state.artifacts,
            age=float(age),
            sex_label=sex_opt,
            cp_label=cp_opt,
            trestbps=float(trestbps),
            chol=float(chol),
            thalach=float(thalach),
            model_name=model_for_predict,
        )
        st.markdown("")
        if label == 1:
            st.error("Heart Disease Detected")
        else:
            st.success("No Heart Disease")
        st.metric(label="Probability (heart disease)", value=f"{proba:.2%}")
        st.caption(
            "Educational estimate only — not a clinical diagnosis. "
            "Based on the Cleveland dataset encoding."
        )

st.divider()

# -----------------------------------------------------------------------------
# 2. Model Performance
# -----------------------------------------------------------------------------
st.subheader("Model Performance")

if st.session_state.eval_results is not None:
    ev = st.session_state.eval_results

    st.markdown("**Decision Tree**")
    dt1, dt2, dt3, dt4 = st.columns(4)
    m_dt = ev["Decision Tree"]
    dt1.metric("Accuracy", f"{m_dt['accuracy']:.4f}")
    dt2.metric("Precision", f"{m_dt['precision']:.4f}")
    dt3.metric("Recall", f"{m_dt['recall']:.4f}")
    dt4.metric("F1 Score", f"{m_dt['f1']:.4f}")

    st.markdown("")
    st.markdown("**KNN**")
    kn1, kn2, kn3, kn4 = st.columns(4)
    m_kn = ev["KNN"]
    kn1.metric("Accuracy", f"{m_kn['accuracy']:.4f}")
    kn2.metric("Precision", f"{m_kn['precision']:.4f}")
    kn3.metric("Recall", f"{m_kn['recall']:.4f}")
    kn4.metric("F1 Score", f"{m_kn['f1']:.4f}")

    st.markdown("")
    comp = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
            "Decision Tree": [
                ev["Decision Tree"]["accuracy"],
                ev["Decision Tree"]["precision"],
                ev["Decision Tree"]["recall"],
                ev["Decision Tree"]["f1"],
            ],
            "KNN": [
                ev["KNN"]["accuracy"],
                ev["KNN"]["precision"],
                ev["KNN"]["recall"],
                ev["KNN"]["f1"],
            ],
        }
    )
    comp["Decision Tree"] = comp["Decision Tree"].round(4)
    comp["KNN"] = comp["KNN"].round(4)
    st.markdown("**Decision Tree vs KNN (test set)**")
    st.dataframe(comp, use_container_width=True, hide_index=True)

    st.markdown("")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ["Decision Tree", "KNN"]):
        cm = ev[name]["confusion_matrix"]
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax, fraction=0.046)
        ax.set(
            xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            title=name,
            ylabel="True label",
            xlabel="Predicted label",
        )
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Train a model from the sidebar to see metrics and confusion matrices.")

st.divider()

# -----------------------------------------------------------------------------
# 3. Dataset (collapsible, last)
# -----------------------------------------------------------------------------
with st.expander("View Dataset"):
    st.caption("Cleveland heart disease dataset (UCI). For reference only.")
    st.write(f"**Shape:** `{summary['shape'][0]}` rows × `{summary['shape'][1]}` columns")
    st.dataframe(df.head(10), use_container_width=True)
