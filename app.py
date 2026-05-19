import streamlit as st
import pandas as pd
import numpy as np
from datetime import date
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# ---------------- PAGE ----------------
st.set_page_config(page_title="KNN Classification", layout="centered")

st.title("📊 KNN Classification App (No Notebook Version)")

st.markdown("---")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("knn_regression_dataset.csv")

# ---------------- CLEAN DATA ----------------
df['credit_score'] = df['credit_score'].fillna(df['credit_score'].mean())
df = df.fillna(0)

# ---------------- ENCODING ----------------
df = pd.get_dummies(df, columns=['city', 'employment_type'], drop_first=True)

# ---------------- CREATE CLASS TARGET ----------------
df['target_class'] = pd.qcut(df['target'], q=3, labels=[0,1,2])

# ---------------- SPLIT ----------------
X = df.drop(['target', 'target_class'], axis=1)
y = df['target_class']

# ---------------- SCALE ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- TRAIN MODEL ----------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_scaled, y)

# ---------------- UI ----------------
col1, col2 = st.columns(2)

with col1:
    dob = st.date_input("📅 Date of Birth", value=date(2000, 1, 1))
    income = st.number_input("💰 Income", 10000, 200000, 50000)
    loan_amount = st.number_input("🏦 Loan Amount", 10000, 500000, 200000)

with col2:
    credit_score = st.number_input("📊 Credit Score", 300, 900, 650)
    city = st.selectbox("🏙️ City", ["Chennai", "Bangalore", "Hyderabad", "Mumbai"])
    employment = st.selectbox("👔 Employment", ["Salaried", "Self-Employed", "Unemployed"])

# ---------------- AGE CALC ----------------
today = date.today()
age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

st.info(f"👤 Age Calculated: {age}")

st.markdown("---")

# ---------------- INPUT ----------------
input_df = pd.DataFrame([{
    "age": age,
    "income": income,
    "loan_amount": loan_amount,
    "credit_score": credit_score,
    "city": city,
    "employment_type": employment
}])

# encode input
input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=X.columns, fill_value=0)

# scale input
input_scaled = scaler.transform(input_df)

# ---------------- PREDICT ----------------
if st.button("🔍 Predict"):
    pred = model.predict(input_scaled)[0]

    labels = {
        0: "💸 Low Income Group",
        1: "💼 Medium Income Group",
        2: "💎 High Income Group"
    }

    st.success(f"Prediction: {labels[pred]}")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Built with KNN & Streamlit ")