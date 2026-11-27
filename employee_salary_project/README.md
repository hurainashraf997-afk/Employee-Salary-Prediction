# Employee Salary Prediction — Linear Regression + Streamlit

This project trains a Linear Regression model and provides a Streamlit dashboard for salary estimates.

## Dataset
`employee_salaries.csv` is an **illustrative sample dataset created for this project** (120 rows). It is not an official company/payroll dataset. Columns:
- `Age`
- `YearsExperience`
- `EducationLevel`
- `Salary` (prediction target; annual salary in USD)

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Open this project folder in VS Code.
3. Open Terminal and run:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model
```bash
python train_model.py
```
This creates/updates `salary_model.joblib`.

## Run the Streamlit dashboard
```bash
streamlit run app.py
```
The dashboard opens in your browser. Select age, experience and education, then click **Predict salary**.

## Files
- `employee_salaries.csv` — sample dataset
- `train_model.py` — training and evaluation code
- `salary_model.joblib` — saved trained model
- `app.py` — Streamlit frontend
- `requirements.txt` — required Python packages

## Notes
The model uses one-hot encoding for education level. R², MAE and RMSE are shown in the dashboard. Since the sample data is illustrative, predictions are only for demonstrating the machine-learning workflow.
