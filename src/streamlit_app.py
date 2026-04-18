import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="Employee Performance Predictor", layout="wide")

st.title("📊 Employee Performance Predictor Dashboard")

# -------------------------
# Sidebar Navigation
# -------------------------
menu = st.sidebar.selectbox(
    "Navigation",
    ["🏠 Home", "📂 Data", "📊 EDA", "🤖 Model", "🔮 Prediction"]
)

# -------------------------
# Data Generator
# -------------------------
def generate_data(n=300):
    np.random.seed(42)

    df = pd.DataFrame({
        'age': np.random.randint(22, 60, n),
        'experience': np.random.randint(1, 20, n),
        'salary': np.random.randint(20000, 150000, n),
        'training_hours': np.random.randint(10, 100, n),
        'projects_completed': np.random.randint(1, 10, n),
        'department': np.random.choice(['HR', 'IT', 'Sales'], n)
    })

    df['performance'] = (
        df['experience'] * 0.3 +
        df['training_hours'] * 0.2 +
        df['projects_completed'] * 0.5
    )

    df['performance'] = pd.cut(
        df['performance'],
        bins=[0, 30, 60, 100],
        labels=['Low', 'Medium', 'High']
    )

    return df

# -------------------------
# File Upload
# -------------------------
st.sidebar.header("Upload Dataset")
file = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

if file:
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
else:
    df = generate_data()

# -------------------------
# HOME
# -------------------------
if menu == "🏠 Home":
    st.subheader("Project Overview")
    st.write("""
    This dashboard predicts employee performance using Machine Learning.

    ✔ Upload HR dataset  
    ✔ Analyze data  
    ✔ Train model  
    ✔ Predict performance  
    """)

# -------------------------
# DATA VIEW
# -------------------------
elif menu == "📂 Data":
    st.subheader("Dataset")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)

# -------------------------
# EDA
# -------------------------
elif menu == "📊 EDA":
    st.subheader("Exploratory Data Analysis")

    if "performance" in df.columns:
        st.write("### Distribution of Performance")
        st.bar_chart(df['performance'].value_counts())

    st.write("### Salary Distribution")
    fig, ax = plt.subplots()
    ax.hist(df['salary'])
    st.pyplot(fig)

    st.write("### Experience vs Training Hours")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df['experience'], df['training_hours'])
    st.pyplot(fig2)

# -------------------------
# MODEL
# -------------------------
elif menu == "🤖 Model":

    st.subheader("Train Model")

    # ✅ Check target column
    if "performance" not in df.columns:
        st.error("❌ 'performance' column missing!")
        st.stop()

    # ✅ Separate target FIRST
    y = df["performance"]
    X = df.drop("performance", axis=1)

    # ✅ Encode ONLY features
    X = pd.get_dummies(X, drop_first=True)

    if st.button("Train Model"):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        st.success(f"Accuracy: {acc:.2f}")

        # ✅ Create models folder
        os.makedirs("models", exist_ok=True)

        # ✅ Save model + features
        joblib.dump(model, "models/model.pkl")
        joblib.dump(X.columns.tolist(), "models/features.pkl")

        st.info("✅ Model saved successfully!")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        ax.imshow(cm)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

        st.text("Classification Report")
        st.text(classification_report(y_test, y_pred))

# -------------------------
# PREDICTION
# -------------------------
elif menu == "🔮 Prediction":

    st.subheader("Predict Employee Performance")

    age = st.number_input("Age", 20, 60, 30)
    experience = st.number_input("Experience", 0, 30, 5)
    salary = st.number_input("Salary", 20000, 200000, 50000)
    training_hours = st.number_input("Training Hours", 0, 200, 40)
    projects_completed = st.number_input("Projects Completed", 0, 20, 3)

    department = st.selectbox("Department", ["HR", "IT", "Sales"])

    if st.button("Predict"):

        # Load model
        if not os.path.exists("models/model.pkl"):
            st.error("❌ Train model first!")
            st.stop()

        model = joblib.load("models/model.pkl")
        feature_cols = joblib.load("models/features.pkl")

        input_df = pd.DataFrame({
            'age': [age],
            'experience': [experience],
            'salary': [salary],
            'training_hours': [training_hours],
            'projects_completed': [projects_completed],
            'department': [department]
        })

        # Encode input
        input_df = pd.get_dummies(input_df)

        # ✅ Align with training features
        input_df = input_df.reindex(columns=feature_cols, fill_value=0)

        prediction = model.predict(input_df)

        st.success(f"🎯 Predicted Performance: {prediction[0]}")

        # Download result
        input_df["prediction"] = prediction
        csv = input_df.to_csv(index=False)

        st.download_button(
            "Download Result",
            csv,
            "prediction.csv",
            "text/csv"
        )