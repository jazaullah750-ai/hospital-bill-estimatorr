import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Hospital Bill Estimator", page_icon="🏥", layout="wide")

@st.cache_data
def create_data(n=400, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(1, 90, n)
    days_admitted = rng.integers(1, 15, n)
    room_type = rng.integers(0, 3, n)  # 0 General, 1 Semi-private, 2 Private
    num_tests = rng.integers(0, 13, n)
    surgery = rng.integers(0, 2, n)
    icu_days = rng.integers(0, 6, n)
    bed_number = rng.integers(1, 61, n)  # intentionally irrelevant
    patient_id_last_digit = rng.integers(0, 10, n)  # intentionally irrelevant
    random_1 = rng.normal(0, 1, n)  # intentionally irrelevant
    random_2 = rng.normal(0, 1, n)  # intentionally irrelevant

    bill = (2000 + 3500 * days_admitted + 4000 * room_type
            + 800 * num_tests + 25000 * surgery + 9000 * icu_days
            + 25 * age + rng.normal(0, 4500, n))
    bill = np.maximum(bill, 1000)

    return pd.DataFrame({
        "age": age, "days_admitted": days_admitted, "room_type": room_type,
        "num_tests": num_tests, "surgery": surgery, "icu_days": icu_days,
        "bed_number": bed_number, "patient_id_last_digit": patient_id_last_digit,
        "random_1": random_1, "random_2": random_2, "total_bill": bill
    })

data = create_data()
features = ["age", "days_admitted", "room_type", "num_tests", "surgery", "icu_days",
            "bed_number", "patient_id_last_digit", "random_1", "random_2"]
X = data[features]
y = data["total_bill"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=10),
    "Lasso Regression": Lasso(alpha=10, max_iter=10000)
}
metrics = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    metrics[name] = {
        "MAE (₹)": mean_absolute_error(y_test, predictions),
        "R² Score": r2_score(y_test, predictions)
    }

st.title("🏥 Hospital Bill Estimator")
st.caption("AI/ML Internship Project | Regularised Regression: Ridge and Lasso")
st.write("Enter patient admission details below to estimate the hospital bill. This is a demo model using generated sample data—not a real hospital quote.")

with st.sidebar:
    st.header("Patient Details")
    age = st.slider("Patient age", 1, 90, 30)
    days = st.slider("Days admitted", 1, 14, 3)
    room = st.selectbox("Room type", ["General", "Semi-private", "Private"])
    tests = st.slider("Number of tests", 0, 12, 2)
    surgery = st.selectbox("Surgery required?", ["No", "Yes"])
    icu_days = st.slider("ICU days", 0, 5, 0)
    model_choice = st.selectbox("Prediction model", list(models.keys()))

room_value = {"General": 0, "Semi-private": 1, "Private": 2}[room]
surgery_value = {"No": 0, "Yes": 1}[surgery]
patient_row = pd.DataFrame([{
    "age": age, "days_admitted": days, "room_type": room_value,
    "num_tests": tests, "surgery": surgery_value, "icu_days": icu_days,
    "bed_number": 1, "patient_id_last_digit": 0, "random_1": 0.0, "random_2": 0.0
}])[features]
patient_scaled = scaler.transform(patient_row)
estimate = models[model_choice].predict(patient_scaled)[0]
estimate = max(0, estimate)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Estimated Hospital Bill")
    st.metric(label=f"Using {model_choice}", value=f"₹ {estimate:,.0f}")
    st.info("The estimate is for learning/demo purposes. Actual hospital bills can differ.")
with right:
    st.subheader("Entered Details")
    st.write(f"**Age:** {age} years")
    st.write(f"**Admission:** {days} days")
    st.write(f"**Room:** {room}")
    st.write(f"**Tests:** {tests}")
    st.write(f"**Surgery:** {surgery}")
    st.write(f"**ICU:** {icu_days} days")

st.divider()
st.header("📊 Model Performance Comparison")
comparison = pd.DataFrame(metrics).T
st.dataframe(comparison.style.format({"MAE (₹)": "₹{:,.0f}", "R² Score": "{:.3f}"}), use_container_width=True)
st.bar_chart(comparison["MAE (₹)"])

st.header("📁 Sample Dataset")
st.dataframe(data.head(10), use_container_width=True)
csv = data.to_csv(index=False).encode("utf-8")
st.download_button("Download sample dataset (CSV)", data=csv, file_name="hospital_bill_data.csv", mime="text/csv")

with st.expander("Project Methodology"):
    st.markdown("""
    1. Generate 400 sample patient records.
    2. Split data into training and testing sets (80:20).
    3. Standardize input features using StandardScaler.
    4. Train Linear Regression, Ridge Regression, and Lasso Regression.
    5. Compare models using MAE and R² score.
    6. Use the selected model to estimate a patient's bill.
    """)
