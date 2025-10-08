import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import joblib

## load all required models
geo_OHE = joblib.load('models/geo_OHE.joblib')

gender_label_encoder = joblib.load('models/gender_label_encoder.joblib')

num_scaler = joblib.load('models/num_scaler.joblib')

ann_model = load_model('models/ann_model.keras')

# title of page
st.title("Churn prediction using ANN")

# input area to get info
geograpy = st.selectbox("Geograpy",geo_OHE.categories_[0])
gender = st.selectbox("Gender",gender_label_encoder.classes_)
age = st.slider("Age",1,100)
credit_score = st.number_input("Credit score")
tenture = st.number_input("Tenure")
no_of_products = st.number_input("No of product")

has_credit_card = st.radio("Has credit card?",("Yes","No"))
is_active = st.radio("Has Active member?",("Yes","No"))

estimated_salary = st.number_input("Estimated salary")
balance = st.number_input("Current balance")

def str2bool(v):
    if v.lower() == "yes":
        return 1
    elif v.lower() == "no":
        return 0
    return None

data = {
'CreditScore': [credit_score],
'Gender': [gender_label_encoder.transform([gender])[0]],
'Geography': [geograpy],
'Age': [age],
'Tenure': [tenture],
'Balance': [balance],
'NumOfProducts': [no_of_products],
'HasCrCard': [str2bool(has_credit_card)],
'IsActiveMember': [str2bool(is_active)],
'EstimatedSalary': [estimated_salary]
}

df = pd.DataFrame(data)

geo_OHE_data = geo_OHE.transform([[geograpy]]).toarray()
geo_OHE_df = pd.DataFrame(geo_OHE_data,columns=geo_OHE.get_feature_names_out())

final_df = pd.concat([df.drop(columns=["Geography"],axis=1),geo_OHE_df],axis=1)

final_df = final_df[num_scaler.feature_names_in_]

print(final_df)
# standard scalar
final_df = num_scaler.transform(final_df)

# prediction from ANN
prediction = ann_model.predict(final_df)[0][0]

st.subheader(f"Probability of Churn: {prediction}")
if prediction > 0.5:
    st.header(f"Customer is like leave")
elif prediction < 0.5:
    st.header(f"Customer is like not to leave")

