import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Employee Salary Predictor", page_icon="💼", layout="wide")

st.title("💼 Employee Salary Prediction")
st.write("Predict an estimated annual salary using a trained Linear Regression model.")

MODEL_PATH = "salary_model.joblib"
DATA_PATH = "employee_salaries.csv"

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_columns = bundle["feature_columns"]
metrics = bundle["metrics"]

with st.sidebar:
    st.header("Employee details")
    age = st.slider("Age", min_value=18, max_value=65, value=30)
    experience = st.slider("Years of experience", min_value=0.0, max_value=40.0, value=5.0, step=0.5)
    education = st.selectbox("Education level", ["High School", "Bachelor", "Master"])
    predict_button = st.button("Predict salary", type="primary", use_container_width=True)

left, right = st.columns([1.4, 1])
with left:
    st.subheader("Salary estimate")
    if predict_button:
        row = pd.DataFrame([{
            "Age": age,
            "YearsExperience": experience,
            "EducationLevel": education
        }])
        encoded = pd.get_dummies(row, columns=["EducationLevel"], dtype=int)
        encoded = encoded.reindex(columns=feature_columns, fill_value=0)
        estimate = float(model.predict(encoded)[0])
        st.metric("Predicted annual salary", f"${estimate:,.0f}")
        st.caption("This is an estimate from the training dataset, not a guaranteed salary.")
    else:
        st.info("Choose employee details in the sidebar, then click **Predict salary**.")

with right:
    st.subheader("Model performance")
    st.metric("R² score", f"{metrics['r2']:.3f}")
    st.metric("Mean Absolute Error", f"${metrics['mae']:,.0f}")
    st.metric("Root Mean Squared Error", f"${metrics['rmse']:,.0f}")

st.divider()
st.subheader("Dataset overview")
if os.path.exists(DATA_PATH):
    data = pd.read_csv(DATA_PATH)
    c1, c2, c3 = st.columns(3)
    c1.metric("Employees", len(data))
    c2.metric("Average salary", f"${data['Salary'].mean():,.0f}")
    c3.metric("Average experience", f"{data['YearsExperience'].mean():.1f} years")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.subheader("Experience vs. salary")
    chart_data = data[["YearsExperience", "Salary"]].sort_values("YearsExperience")
    st.scatter_chart(chart_data, x="YearsExperience", y="Salary")
else:
    st.warning("Dataset file not found. Add employee_salaries.csv to this folder.")
