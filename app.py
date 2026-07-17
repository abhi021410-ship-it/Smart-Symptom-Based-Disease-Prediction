# app.py
# ======
# Flask backend – loads model, serves prediction API, renders frontend.

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Global variables
model = None
symptom_columns = None
disease_encoder = None

# Precaution and description mapping (you can extend this with real data)
# For 41 diseases, here are some examples; for production, load from CSV.
PRECAUTIONS = {
    "Fungal infection": ["Keep affected area dry", "Apply antifungal cream", "Wear loose cotton clothing", "Avoid sharing towels"],
    "Allergy": ["Avoid allergens", "Take antihistamines", "Use air purifier", "Keep windows closed during high pollen"],
    "GERD": ["Avoid spicy/fatty foods", "Eat small meals", "Don't lie down after eating", "Elevate head while sleeping"],
    "Chronic cholestasis": ["Low-fat diet", "Vitamin supplements", "Avoid alcohol", "Regular liver function tests"],
    "Drug Reaction": ["Stop suspected drug", "Consult doctor immediately", "Antihistamines for rash", "Stay hydrated"],
    "Peptic ulcer disease": ["Avoid NSAIDs", "No smoking/alcohol", "Antacids as prescribed", "Small frequent meals"],
    "AIDS": ["Strict ART adherence", "Prevent infections", "Healthy diet", "Regular CD4 count monitoring"],
    "Diabetes": ["Monitor blood sugar", "Low-carb diet", "Regular exercise", "Foot care"],
    "Gastroenteritis": ["Oral rehydration", "BRAT diet", "Rest", "Avoid dairy"],
    "Bronchial Asthma": ["Use inhalers as prescribed", "Avoid triggers", "Breathing exercises", "Keep rescue inhaler ready"],
    "Hypertension": ["Reduce salt", "Regular exercise", "Stress management", "Take BP meds regularly"],
    "Migraine": ["Avoid triggers (light/sound)", "Stay hydrated", "Sleep routine", "Prescribed triptans"],
    "Cervical spondylosis": ["Neck exercises", "Good posture", "Heat/ice therapy", "Soft cervical collar if needed"],
    "Paralysis (brain hemorrhage)": ["Physiotherapy", "Speech therapy", "Blood pressure control", "Fall prevention"],
    "Jaundice": ["Rest", "Fluids", "Avoid alcohol", "Follow dietary restrictions"],
    "Malaria": ["Complete antimalarial course", "Use mosquito nets", "Fever management", "Hydration"],
    "Chicken pox": ["Calamine lotion for itching", "Isolation until crusting", "Oatmeal baths", "Avoid scratching"]
}
# Default precautions for any disease not in above dict
DEFAULT_PRECAUTIONS = ["Consult a doctor", "Take prescribed medication", "Maintain hygiene", "Get adequate rest"]

DESCRIPTIONS = {
    "Fungal infection": "Fungal infections are caused by microscopic fungi and often affect skin, nails, or mucous membranes.",
    "Allergy": "An allergy is an immune system reaction to a foreign substance (allergen) like pollen, bee venom, or pet dander.",
    "GERD": "Gastroesophageal reflux disease occurs when stomach acid frequently flows back into the tube connecting your mouth and stomach.",
    "Chronic cholestasis": "Slowing or stopping of bile flow from the liver, causing buildup of bile acids.",
    "Drug Reaction": "Adverse reaction to a medication, ranging from mild rash to severe anaphylaxis.",
    "Peptic ulcer disease": "Open sores that develop on the inside lining of your stomach and the upper portion of your small intestine.",
    "AIDS": "Acquired immunodeficiency syndrome is a chronic, potentially life-threatening condition caused by HIV.",
    "Diabetes": "A group of diseases that result in too much sugar in the blood (high blood glucose).",
    "Gastroenteritis": "Inflammation of the lining of the intestines caused by a virus, bacteria, or parasites.",
    "Bronchial Asthma": "A condition in which airways narrow and swell, producing extra mucus.",
    "Hypertension": "Another name for high blood pressure, a condition that increases the risk of heart disease and stroke.",
    "Migraine": "A headache of varying intensity, often accompanied by nausea and sensitivity to light and sound.",
    "Cervical spondylosis": "Age-related wear and tear affecting the spinal disks in your neck.",
    "Paralysis (brain hemorrhage)": "Loss of muscle function due to bleeding in the brain, often from stroke or injury.",
    "Jaundice": "Yellowing of the skin and eyes caused by high bilirubin levels.",
    "Malaria": "A mosquito-borne infectious disease caused by Plasmodium parasites.",
    "Chicken pox": "Highly contagious viral infection causing an itchy, blister-like rash."
}
DEFAULT_DESCRIPTION = "No detailed description available for this disease. Please consult a healthcare professional."

def load_artifacts():
    global model, symptom_columns, disease_encoder
    try:
        model = joblib.load("models/best_model.joblib")
        symptom_columns = joblib.load("models/symptom_columns.joblib")
        disease_encoder = joblib.load("models/disease_encoder.joblib")
        print("✅ Model and artifacts loaded.")
    except Exception as e:
        print(f"❌ Error loading artifacts: {e}")
        raise

def symptoms_to_vector(selected_symptoms):
    vector = np.zeros(len(symptom_columns), dtype=int)
    for sym in selected_symptoms:
        if sym in symptom_columns:
            vector[symptom_columns.index(sym)] = 1
        else:
            print(f"Warning: '{sym}' not in training columns.")
    return vector.reshape(1, -1)

@app.route('/')
def home():
    return render_template('index.html', symptoms=symptom_columns)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'symptoms' not in data:
            return jsonify({"error": "No symptoms provided"}), 400
        selected = data['symptoms']
        if not isinstance(selected, list) or len(selected) == 0:
            return jsonify({"error": "Provide a non-empty list of symptoms"}), 400

        X_input = symptoms_to_vector(selected)
        pred_encoded = model.predict(X_input)[0]
        probas = model.predict_proba(X_input)[0]

        top3_indices = np.argsort(probas)[-3:][::-1]
        top3 = []
        for idx in top3_indices:
            disease = disease_encoder.inverse_transform([idx])[0]
            conf = float(probas[idx]) * 100
            top3.append({"disease": disease, "confidence": round(conf, 2)})

        predicted_disease = disease_encoder.inverse_transform([pred_encoded])[0]
        confidence = float(np.max(probas)) * 100

        precautions = PRECAUTIONS.get(predicted_disease, DEFAULT_PRECAUTIONS)
        description = DESCRIPTIONS.get(predicted_disease, DEFAULT_DESCRIPTION)
        doctor_msg = "⚠️ This prediction is for informational purposes only. Always consult a qualified doctor for diagnosis and treatment."

        response = {
            "predicted_disease": predicted_disease,
            "confidence": round(confidence, 2),
            "top3": top3,
            "precautions": precautions,
            "description": description,
            "doctor_message": doctor_msg
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    load_artifacts()
    app.run(debug=True, host='0.0.0.0', port=5000)