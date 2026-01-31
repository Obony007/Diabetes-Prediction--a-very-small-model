import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load the model
with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)

# Main Logic
def predict_diabetes(pregnancies, glucose, bp, skin, insulin, bmi, pedigree, age):
    input_dict = {
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [bp],
        'SkinThickness': [skin],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [pedigree],
        'Age': [age]
    }
    

    input_df = pd.DataFrame(input_dict)
    
    # Prediction
    prediction = model.predict_proba(input_df)[0][1]

    risk_score = round(prediction * 100, 1)
    
    if risk_score < 30:
        return f"✅ Low Risk ({risk_score}%): \nSTATUS: Low Chance / Healthy"
    elif 30 <= risk_score < 70:
        return f"🟠 Moderate/Borderline Risk ({risk_score}%): \nSTATUS: Moderate Chance / Pre-Diabetic. Caution advised. Consult a doctor"
    else:
        return f"⚠️ High Risk ({risk_score}%): \nSTATUS: High Chance / Diabetic"
    

# Interface
app = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose (mg/dL)"),
        gr.Number(label="Blood Pressure (mm Hg)"),
        gr.Number(label="Skin Thickness (mm)"),
        gr.Number(label="Insulin (mu U/ml)"),
        gr.Number(label="BMI (Weight in kg/(height in m)^2)"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Number(label="Age (Years)")
    ],
    outputs="text",
    title="Diabetes Prediction System",
    description="Enter patient clinical data to get a real-time risk assessment", 
    theme="dark"
)

# Launching
if __name__ == "__main__":
    app.launch(share=True)

