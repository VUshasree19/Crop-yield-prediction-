import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

# Load your dataset (replace 'yield_df.csv' with the actual path)
yield_df = pd.read_csv(r'C:\Users\adhia\Videos\agriculture project\yield_df.csv') 

# Preprocessing steps
yield_df_onehot = pd.get_dummies(yield_df, columns=['Area', "Item"], prefix=['Country', "Item"])
features = yield_df_onehot.loc[:, yield_df_onehot.columns != 'hg/ha_yield']
label = yield_df['hg/ha_yield']
features = features.drop(['Year'], axis=1)

# Convert 'object' columns to numerical representation using one-hot encoding.
for col in features.select_dtypes(include=['object']).columns:
    features = pd.get_dummies(features, columns=[col], prefix=[col], drop_first=True)

# Apply MinMaxScaler
scaler = MinMaxScaler()
features = scaler.fit_transform(features)

# Split data into training and testing sets
train_data, test_data, train_labels, test_labels = train_test_split(features, label, test_size=0.3, random_state=42)

# Train the model
model = DecisionTreeRegressor()
model.fit(train_data, train_labels)

# Streamlit app
st.title("Crop Yield Prediction")

# Input fields for user to enter data
country = st.selectbox("Select Country", yield_df['Area'].unique())
item = st.selectbox("Select Crop", yield_df['Item'].unique())
pesticides_tonnes = st.number_input("Pesticides (tonnes)", min_value=0.0)
avg_temp = st.number_input("Average Temperature", min_value=-50.0, max_value=50.0)
average_rain_fall_mm_per_year = st.number_input("Average Rainfall (mm/year)", min_value=0.0)

# Create input data for prediction
input_data = pd.DataFrame({
    'Area': [country],
    'Item': [item],
    'pesticides_tonnes': [pesticides_tonnes],
    'avg_temp': [avg_temp],
    'average_rain_fall_mm_per_year': [average_rain_fall_mm_per_year]
})

# Preprocess input data (same as training data)
input_data_onehot = pd.get_dummies(input_data, columns=['Area', "Item"], prefix=['Country', "Item"])
input_features = input_data_onehot.reindex(columns=yield_df_onehot.columns, fill_value=0).drop(['hg/ha_yield'], axis=1) 
input_features = input_features.drop(['Year'], axis=1, errors='ignore')  # Ignore if 'Year' is not present
for col in input_features.select_dtypes(include=['object']).columns:
    input_features = pd.get_dummies(input_features, columns=[col], prefix=[col], drop_first=True)
input_features_scaled = scaler.transform(input_features)

# Make prediction
prediction = model.predict(input_features_scaled)[0]

# Display prediction
st.write(f"Predicted Yield (hg/ha): {prediction:.2f}")