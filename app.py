import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

# 1. Load Assets
@st.cache_resource
def load_model():
    return joblib.load('models/churn_model.pkl')

@st.cache_data
def load_data():
    return pd.read_csv('data/customer_data.csv')

model = load_model()
df = load_data()

# 2. Header
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("""
This application uses **Machine Learning** to predict if a customer is likely to churn (leave the service).
It helps businesses identify high-risk customers and take proactive retention steps.
""")

# 3. Sidebar - Input Features
st.sidebar.header("User Input Features")

def user_input_features():
    credit_score = st.sidebar.slider('Credit Score', 300, 850, 600)
    age = st.sidebar.slider('Age', 18, 90, 30)
    tenure = st.sidebar.slider('Tenure (Years)', 0, 10, 3)
    balance = st.sidebar.number_input('Account Balance', 0.0, 250000.0, 50000.0)
    products = st.sidebar.selectbox('Number of Products', [1, 2, 3, 4])
    has_card = st.sidebar.checkbox('Has Credit Card?', value=True)
    active = st.sidebar.checkbox('Is Active Member?', value=True)
    salary = st.sidebar.number_input('Estimated Salary', 10000.0, 150000.0, 60000.0)

    data = {
        'CreditScore': credit_score,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': products,
        'HasCrCard': 1 if has_card else 0,
        'IsActiveMember': 1 if active else 0,
        'EstimatedSalary': salary
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# 4. Main Panel - Prediction
st.subheader("1. Prediction Result")
if st.button('Predict Churn Risk'):
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    if prediction[0] == 1:
        st.error(f"⚠️ High Risk! This customer is likely to Churn. (Confidence: {probability[0][1]*100:.2f}%)")
    else:
        st.success(f"✅ Low Risk. Customer is likely to stay. (Confidence: {probability[0][0]*100:.2f}%)")

# 5. Business Insights (EDA Section)
st.markdown("---")
st.subheader("2. Business Insights & Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.write("**Churn by Age Distribution**")
    fig1, ax1 = plt.subplots()
    sns.histplot(data=df, x='Age', hue='Churn', kde=True, ax=ax1, palette="husl")
    st.pyplot(fig1)

with col2:
    st.write("**Churn by Number of Products**")
    fig2, ax2 = plt.subplots()
    sns.countplot(data=df, x='NumOfProducts', hue='Churn', ax=ax2, palette="Set2")
    st.pyplot(fig2)

st.write("**Correlation Heatmap**")
fig3, ax3 = plt.subplots(figsize=(10, 5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax3)
st.pyplot(fig3)