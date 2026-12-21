"""Streamlit UI.  Run with:  streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from model import FEATURES, grade, train

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")


@st.cache_resource            # train once, then reuse
def load():
    return train(Path(__file__).parent / "student_data.csv")


df, model, best_name, results, (y_test, y_pred) = load()

st.title("🎓 Student Performance Prediction System")
st.caption("Predicts a student's final exam score. Trained on synthetic (simulated) data.")

with st.sidebar:
    st.header("Student details")
    values = [
        st.slider("Study hours per day", 0.5, 9.0, 4.0, 0.1),
        st.slider("Attendance (%)", 40.0, 100.0, 75.0, 0.5),
        st.slider("Previous exam score", 30.0, 100.0, 65.0, 0.5),
        st.slider("Assignments completed (out of 10)", 0, 10, 7),
        st.slider("Sleep hours per night", 4.0, 10.0, 7.0, 0.1),
    ]
    clicked = st.button("Predict score", type="primary", use_container_width=True)

predict_tab, data_tab, perf_tab = st.tabs(["Prediction", "Dataset", "Model performance"])

with predict_tab:
    if clicked:
        score = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
        score = min(max(score, 0), 100)
        a, b, c = st.columns(3)
        a.metric("Predicted score", f"{score:.1f} / 100")
        b.metric("Grade", grade(score))
        c.metric("Result", "Pass" if score >= 40 else "Fail")
        st.progress(score / 100)
        tips = []
        if values[0] < 3: tips.append("Increase daily study time.")
        if values[1] < 75: tips.append("Improve attendance to at least 75%.")
        if values[3] < 7: tips.append("Complete more assignments.")
        if values[4] < 6: tips.append("Get more sleep.")
        st.subheader("Suggestions")
        for t in tips or ["Good habits. Keep it up!"]:
            st.write("•", t)
    else:
        st.info("Set the student details in the sidebar and click **Predict score**.")

with data_tab:
    st.write(f"{len(df)} rows, {len(df.columns)} columns")
    st.dataframe(df.head(10), use_container_width=True)
    feature = st.selectbox("Compare a feature with the final score", FEATURES)
    st.plotly_chart(px.scatter(df, x=feature, y="final_score", opacity=0.5), use_container_width=True)

with perf_tab:
    st.write(f"Best model: **{best_name}** (tested on 200 unseen rows)")
    st.table(pd.DataFrame(results).T.round(3))
    fig = px.scatter(x=y_test, y=y_pred, labels={"x": "Actual score", "y": "Predicted score"})
    fig.add_shape(type="line", x0=20, y0=20, x1=100, y1=100, line=dict(dash="dash"))
    st.plotly_chart(fig, use_container_width=True)
