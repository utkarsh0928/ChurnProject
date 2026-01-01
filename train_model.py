import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# 1. Generate Synthetic Data
# We create 1000 rows of customer data
np.random.seed(42)
n_samples = 1000

data = {
    'CreditScore': np.random.randint(300, 850, n_samples),
    'Age': np.random.randint(18, 90, n_samples),
    'Tenure': np.random.randint(0, 10, n_samples),
    'Balance': np.random.uniform(0, 250000, n_samples),
    'NumOfProducts': np.random.randint(1, 4, n_samples),
    'HasCrCard': np.random.randint(0, 2, n_samples),
    'IsActiveMember': np.random.randint(0, 2, n_samples),
    'EstimatedSalary': np.random.uniform(10000, 150000, n_samples),
    'Churn': np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2]) # 20% Churn rate
}

df = pd.DataFrame(data)

# Save raw data for EDA in the dashboard
os.makedirs('data', exist_ok=True)
df.to_csv('data/customer_data.csv', index=False)
print("Data generated and saved to data/customer_data.csv")

# 2. Preprocessing
X = df.drop('Churn', axis=1)
y = df['Churn']

# 3. Train Model
# Using Random Forest as it handles non-linear data well
print("Training Random Forest Model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Save Model
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/churn_model.pkl')
print("Model saved to models/churn_model.pkl")