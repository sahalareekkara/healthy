import streamlit as st
import pandas as pd
import joblib

# 1. Page Styling
st.set_page_config(page_title="AI-Bridge Healthy Status Predictor", layout="centered")

st.title("📈 Healthy Status Predictor")
st.write("Enter the blood result details to predict healthy status.")

try:
    # 2. Load the trained model Glucose','Bloodpressure','BMI
    model = joblib.load('Healthy.pkl')

    # 3. Create a Layout with Columns for User Input
    col1, col2, col3 = st.columns(3)

    with col1:
        Glucose = st.number_input("Enter the Glucose Level", min_value=0.0, max_value=500.0, value=0.0)

    with col2:
        Bloodpressure = st.number_input("Enter the Blood Pressure", min_value=0.0, max_value=100.0, value=37.8)

    with col3:
        BMI = st.number_input("Enter the BMI", min_value=0.0, max_value=200.0, value=69.2)

    # 4. Create a 'Predict' button
    if st.button("Healthy Status Prediction"):
        # Create a DataFrame from the dynamic user input
        user_input = pd.DataFrame([{
            'Glucose': Glucose,
            'Bloodpressure': Bloodpressure,
            'BMI': BMI
        }])

        # Get prediction
        prediction = model.predict(user_input)

        # 5. Display Result in a nice box
        st.divider()
        st.subheader("Results")
        st.metric(label="Estimated Sales Units", value=f"{prediction[0]:.2f}")

        # Show how the input compares
        st.bar_chart(user_input.T)

except Exception as e:
    st.error(f"Model Error: {e}")
