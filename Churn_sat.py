import streamlit as st
import pandas as pd
import joblib


model = joblib.load('model_saat.pkl')
accuracy = joblib.load('model_aaccuracy.pkl')
encoder = joblib.load('encoders.pkl')

st.title('Customer Churn Satisfaction App')
id = st.number_input('Enter Customer ID:', min_value=0)

x = st.number_input('Enter the age of the customer:', min_value=0)

gender = st.selectbox('Select gender',['Male','Female'])

tenure = st.number_input('Enter tenure', min_value=0)

usage = st.number_input('Usage Frequency',min_value=0)

calls = st.number_input('Support Calls',min_value=0)

payment = st.number_input('Payment Delay',min_value=0)

subscription = st.selectbox('Subscription Type',['Basic', 'Standard', 'Premium'])

contract = st.selectbox('Contract Type',['Monthly', 'Quarterly', 'Annual'])

total = st.number_input('Total spending', min_value=0.0)

interaction = st.number_input('Last Interaction',min_value=0)


if st.button('Predict Churn'):

    input_data = pd.DataFrame({
        'CustomerID': [id],
        'Age': [x],
        'Gender': [gender],
        'Tenure': [tenure],
        'Usage Frequency': [usage],
        'Support Calls': [calls],
        'Payment Delay': [payment],
        'Subscription Type': [subscription],
        'Contract Length': [contract],
        'Total Spend': [total],
        'Last Interaction': [interaction],

    })

    input_data['Gender'] = input_data['Gender'].map({'Male':0,'Female':1})
    input_data['Subscription Type'] = input_data['Subscription Type'].map({'Basic': 0, 'Advanced': 1,'Premium':2})
    input_data['Contract Length'] = input_data['Contract Length'].map({'Monthly': 0, 'Quarterly': 1, 'Annual': 2})


    for col in ['Gender', 'Tenure', 'Subscription Type', 'Contract Length']:
        if col in encoder:
            input_data[col] = encoder[col].transform(input_data[col])


    X = input_data.drop(columns=['CustomerID'])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error('⚠️ Customer is likely to churn.')
    else:
        st.success('✅ Customer is not likely to churn.')








