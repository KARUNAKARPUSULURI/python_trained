import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('salary_model.pkl')

# Title of the app
st.title("Salary Pre5perience")

# Description
st.write("Enter your years of experience to predict your salary in LPA.")

# Input for experience years
exp_years = st.number_input("Years of Experience", min_value=0.0, step=0.1, value=1.0)

# Button to predict
if st.button("Predict Salary"):
    prediction = model.predict([[exp_years]])
    st.success(f"Predicted Salary: {prediction[0]:.2f} LPA")

# Optional: Display the training data
st.subheader("Training Data")
data = {
    "experience_years": [1, 2, 3, 4, 5],
    "salary_lpa": [3, 4, 5, 6, 7]
}
df = pd.DataFrame(data)
df.loc[2, 'salary_lpa'] = None
df = df.dropna()
st.dataframe(df)
