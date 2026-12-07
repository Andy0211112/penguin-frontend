"""Streamlit page: upload a penguin CSV, show predictions, accuracy and a chart."""

import pandas as pd
import streamlit as st

from client import BackendError, predict

st.set_page_config(page_title="Penguin species predictor")
st.title("Penguin species predictor")
st.write(
    "Upload a CSV with the columns id, split (train or test), species and the four "
    "body measurements. The backend learns from the train rows, predicts the "
    "species of each test row, and compares it with the true species. Accuracy is "
    "the share of test penguins it got right."
)

uploaded = st.file_uploader("Penguin CSV", type="csv")

if uploaded is not None and st.button("Send to backend"):
    try:
        result = predict(uploaded.name, uploaded.getvalue())
    except BackendError as err:
        st.error(str(err))
    else:
        st.metric("Accuracy", f"{result['accuracy']:.2%}")
        st.write(
            f"{result['n_correct']} of {result['n_test']} test penguins correct "
            f"(learned from {result['n_train']} train penguins)."
        )

        table = pd.DataFrame(result["predictions"])
        st.subheader("Predictions")
        st.dataframe(table, hide_index=True)

        st.subheader("Correct and wrong predictions per species")
        outcome = table["correct"].map({True: "correct", False: "wrong"})
        st.bar_chart(pd.crosstab(table["actual"], outcome))
