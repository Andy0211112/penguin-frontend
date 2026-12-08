"""Streamlit page: upload a CSV, show predictions, accuracy and a chart."""

import pandas as pd
import streamlit as st

from client import BackendError, predict

st.set_page_config(page_title="Tabular class predictor")
st.title("Tabular class predictor (TabICL)")
st.write(
    "Upload a CSV with the columns id, split (train or test), a target column with "
    "the true class, and numeric feature columns. The backend learns from the train "
    "rows, predicts the class of each test row, and compares it with the true class. "
    "Accuracy is the share of test rows it got right."
)
st.caption("Examples: Palmer Penguins (target: species), Iris (target: species).")

uploaded = st.file_uploader("CSV file", type="csv")
target = st.text_input("Target column (the class to predict)", value="species")

if uploaded is not None and st.button("Send to backend"):
    try:
        result = predict(uploaded.name, uploaded.getvalue(), target.strip())
    except BackendError as err:
        st.error(str(err))
    else:
        st.metric("Accuracy", f"{result['accuracy']:.2%}")
        st.write(
            f"{result['n_correct']} of {result['n_test']} test rows correct "
            f"(learned from {result['n_train']} train rows)."
        )

        table = pd.DataFrame(result["predictions"])
        st.subheader("Predictions")
        st.dataframe(table, hide_index=True)

        st.subheader("Correct and wrong predictions per class")
        outcome = table["correct"].map({True: "correct", False: "wrong"})
        st.bar_chart(pd.crosstab(table["actual"], outcome))
