import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler 
import pandas as pd
import pickle

model = tf.keras.models.load_model('model.h5')

with open('one_hot_encoder_geography.pkl', 'rb') as f:
    one_hot_encoder = pickle.load(f)

with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)


## STREAMLIT APP
geography = st.selectbox('Select Geography', ['France', 'Spain', 'Germany'])
gender = st.selectbox('Select Gender', label_encoder.classes_)
age = st.number_input('Enter Age', min_value=18, max_value=100, value=30)
balance = st.number_input('Enter Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

input_data = {
    'CreditScore': [credit_score],
    'Geography': [geography],
    'Gender': [label_encoder.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
}

if st.button('Predict'):
    input_df = pd.DataFrame(input_data)
    geo_encoded = one_hot_encoder.transform(input_df[['Geography']]).toarray()
    geo_encoded_df = pd.DataFrame(geo_encoded, columns=one_hot_encoder.get_feature_names_out(['Geography']))
    input_df = pd.concat([input_df.drop(columns=['Geography']), geo_encoded_df], axis=1)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    st.write('Prediction Probability:', prediction[0][0])
    st.write('Prediction:', 'Will Churn' if prediction[0][0] > 0.5 else 'Will Not Churn')
