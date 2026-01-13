import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Sales Prediction Dashboard", layout="wide")
st.title("📊 Sales Prediction Dashboard")
st.markdown("End-to-end ML dashboard built with Streamlit")

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C:/Users/Abishek/Downloads/archive/Train.csv")
    return df

df = load_data()

# ------------------ DATA PREVIEW ------------------
st.header("📁 Dataset Preview")
st.dataframe(df.head())

# ------------------ DATA CLEANING ------------------
st.header("🧹 Data Cleaning")

df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)

mode_outlet_size = df.pivot_table(values='Outlet_Size', columns='Outlet_Type', aggfunc=lambda x: x.mode()[0])
missing = df['Outlet_Size'].isnull()
df.loc[missing, 'Outlet_Size'] = df.loc[missing, 'Outlet_Type'].apply(lambda x: mode_outlet_size[x])

st.success("Missing values handled successfully")

# ------------------ EDA ------------------
st.header("📊 Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Item Weight Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Item_Weight'], ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Item MRP Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Item_MRP'], ax=ax)
    st.pyplot(fig)

st.subheader("Outlet Establishment Year")
fig, ax = plt.subplots(figsize=(8,4))
sns.countplot(x='Outlet_Establishment_Year', data=df, ax=ax)
st.pyplot(fig)

# ------------------ PREPROCESSING ------------------
st.header("⚙️ Data Preprocessing")

df.replace({'Item_Fat_Content': {'low fat':'Low Fat', 'LF':'Low Fat', 'reg':'Regular'}}, inplace=True)

encoder = LabelEncoder()
for col in ['Item_Identifier','Item_Fat_Content','Item_Type','Outlet_Identifier','Outlet_Size','Outlet_Location_Type','Outlet_Type']:
    df[col] = encoder.fit_transform(df[col])

# ------------------ MODEL TRAINING ------------------
st.header("🤖 Model Training")

X = df.drop(columns='Item_Outlet_Sales')
y = df['Item_Outlet_Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

model = XGBRegressor()
model.fit(X_train, y_train)

st.success("Model trained successfully")

# ------------------ MODEL EVALUATION ------------------
st.header("📈 Model Evaluation")

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

r2_train = metrics.r2_score(y_train, train_pred)
r2_test = metrics.r2_score(y_test, test_pred)

col1, col2 = st.columns(2)
with col1:
    st.metric("Train R² Score", round(r2_train, 3))
with col2:
    st.metric("Test R² Score", round(r2_test, 3))

# ------------------ PREDICTION ------------------
st.header("🔮 Predict Sales")

input_data = {}
for col in X.columns:
    input_data[col] = st.number_input(f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].mean()))

if st.button("Predict Sales"):
    input_df = pd.DataFrame([input_data])
    prediction = model.predict(input_df)
    st.success(f"Predicted Item Outlet Sales: ₹ {prediction[0]:.2f}")
