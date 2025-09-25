import streamlit as st
import pandas as pd
import pickle

# Load trained KNN model and scaler
model = pickle.load(open("Diabetesmodel.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page configuration
st.set_page_config(page_title="Diabetes Prediction App", page_icon="🩺", layout="centered")

# App title
st.markdown("<h1 style='text-align: center; color: darkblue;'>🩺 Diabetes Prediction App</h1>", unsafe_allow_html=True)
st.write("Enter your health parameters below to predict the risk of diabetes:")

# Sidebar for user inputs
st.sidebar.header("Patient Health Parameters")
pregnancies = st.sidebar.slider("Pregnancies", 0, 20, 0)
glucose = st.sidebar.slider("Glucose Level", 0, 200, 120)
bp = st.sidebar.slider("Blood Pressure", 0, 150, 70)
skin_thickness = st.sidebar.slider("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.slider("Insulin Level", 0, 900, 79)
bmi = st.sidebar.slider("BMI", 0.0, 70.0, 25.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.sidebar.slider("Age", 0, 120, 30)

# Predict button
if st.button("Predict"):
    # Prepare input dataframe
    input_data = pd.DataFrame([[pregnancies, glucose, bp, skin_thickness, insulin, bmi, dpf, age]],
                              columns=["Pregnancies","Glucose","BloodPressure","SkinThickness",
                                       "Insulin","BMI","DiabetesPedigreeFunction","Age"])
    
    # Scale input for KNN
    input_scaled = scaler.transform(input_data)
    
    # Prediction
    prediction = model.predict(input_scaled)
    
    if prediction[0] == 1:
        st.markdown(
            "<div style='padding:20px; background-color:#ff4b5c; color:white; border-radius:10px; text-align:center;'>"
            "<h2>⚠️ High Risk: Diabetic</h2></div>", unsafe_allow_html=True)
        st.subheader("💊 Personalized Suggestions:")
        
        # Pregnancies
        if pregnancies > 5:
            st.write("- 🔴 High number of pregnancies. Regular check-ups recommended.")
        else:
            st.write("- 🟢 Pregnancies are within normal range.")
        
        # Glucose
        if glucose > 140:
            st.write("- 🔴 Glucose is high. Consult a doctor; **Metformin** may be suggested.")
        else:
            st.write("- 🟢 Glucose level is normal. Maintain this level.")
        
        # BMI
        if bmi > 25:
            st.write("- 🔴 BMI is high. Focus on **exercise and diet control**.")
        else:
            st.write("- 🟢 BMI is normal. Keep up your healthy lifestyle.")
        
        # Blood Pressure
        if bp > 120:
            st.write("- 🔴 Blood pressure is high. Monitor regularly; doctor may suggest **antihypertensives**.")
        else:
            st.write("- 🟢 Blood pressure is normal.")
        
        # Insulin
        if insulin > 150:
            st.write("- 🔴 Insulin level is high. Discuss with your doctor.")
        else:
            st.write("- 🟢 Insulin level is normal.")
        
        st.write("- Follow a **balanced diet**, stay active, and monitor health regularly.")
        
    else:
        st.markdown(
            "<div style='padding:20px; background-color:#4CAF50; color:white; border-radius:10px; text-align:center;'>"
            "<h2>✅ Low Risk: Not Diabetic</h2></div>", unsafe_allow_html=True)
        st.write("- Maintain a healthy lifestyle and continue monitoring.")

# Optional: show dataset for reference
if st.checkbox("Show sample dataset"):
    st.dataframe(pd.read_csv("diabetes.csv").head())
