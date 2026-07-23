import os
import io
import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model and label encoder
try:
    model = joblib.load('model.pkl')
    le = joblib.load('label_encoder.pkl')
    print("Model and Label Encoder loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    le = None

# The 38 symptoms in exact order expected by the dataset and model
SYMPTOMS = [
    'abdominal_pain', 'blurred_vision', 'body_aches', 'chest_pain',
    'chest_tightness', 'chills', 'constipation', 'cough', 'diarrhea',
    'dizziness', 'dry_skin', 'facial_pain', 'fatigue', 'fever',
    'frequent_urination', 'headache', 'increased_thirst', 'itching',
    'itchy_eyes', 'joint_pain', 'loss_of_taste', 'nasal_congestion',
    'nausea', 'night_sweats', 'pale_skin', 'rash', 'runny_nose',
    'sensitivity_to_light', 'sensitivity_to_sound', 'shortness_of_breath',
    'sneezing', 'sore_throat', 'stiffness', 'swelling', 'vomiting',
    'weakness', 'weight_loss', 'wheezing'
]

@app.route('/')
def home():
    return render_template('index.html', symptoms=SYMPTOMS)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json or {}
        input_data = []
        for symptom in SYMPTOMS:
            value = 1 if data.get(symptom) else 0
            input_data.append(value)
            
        input_df = pd.DataFrame([input_data], columns=SYMPTOMS)
        
        prediction_encoded = model.predict(input_df)[0]
        disease_name = le.inverse_transform([prediction_encoded])[0]
        
        # Calculate probabilities
        probabilities = {}
        confidence = 0.0
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(input_df)[0]
            confidence = float(probs[prediction_encoded]) * 100.0
            
            # Map top probabilities
            prob_pairs = sorted(zip(le.classes_, probs), key=lambda x: x[1], reverse=True)
            for disease_label, prob in prob_pairs:
                probabilities[disease_label] = round(float(prob) * 100.0, 2)
        else:
            confidence = 100.0
            probabilities[disease_name] = 100.0

        return jsonify({
            'success': True,
            'disease': disease_name,
            'confidence': round(confidence, 1),
            'probabilities': probabilities,
            'input_data': {s: (1 if data.get(s) else 0) for s in SYMPTOMS}
        })

    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        records = []
        
        # Check if CSV file was uploaded
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                df_raw = pd.read_csv(file)
                # Align columns with SYMPTOMS
                for s in SYMPTOMS:
                    if s not in df_raw.columns:
                        df_raw[s] = 0
                df_input = df_raw[SYMPTOMS].fillna(0).astype(int)
                records = df_input.to_dict(orient='records')
        
        # Or JSON array passed
        elif request.is_json:
            req_data = request.json
            if isinstance(req_data, list):
                records = req_data
            elif isinstance(req_data, dict) and 'records' in req_data:
                records = req_data['records']

        if not records:
            return jsonify({'error': 'No input records provided for batch prediction', 'success': False}), 400

        # Construct dataframe
        input_df = pd.DataFrame(records)[SYMPTOMS].fillna(0).astype(int)
        
        # Predictions & Probabilities
        preds_encoded = model.predict(input_df)
        disease_names = le.inverse_transform(preds_encoded)
        
        probs_all = None
        if hasattr(model, 'predict_proba'):
            probs_all = model.predict_proba(input_df)

        prediction_results = []
        class_counts = {}
        total_confidence = 0.0

        for idx in range(len(records)):
            pred_class_idx = preds_encoded[idx]
            pred_disease = disease_names[idx]
            
            conf_val = 100.0
            top_probs = {}
            if probs_all is not None:
                probs_row = probs_all[idx]
                conf_val = float(probs_row[pred_class_idx]) * 100.0
                prob_pairs = sorted(zip(le.classes_, probs_row), key=lambda x: x[1], reverse=True)
                for d_name, p_val in prob_pairs[:5]:
                    top_probs[d_name] = round(float(p_val) * 100.0, 1)

            total_confidence += conf_val
            class_counts[pred_disease] = class_counts.get(pred_disease, 0) + 1

            prediction_results.append({
                'row': idx + 1,
                'prediction': pred_disease,
                'confidence': round(conf_val, 1),
                'top_probabilities': top_probs,
                'input_data': records[idx]
            })

        avg_confidence = round(total_confidence / len(records), 1) if records else 0.0

        return jsonify({
            'success': True,
            'prediction_type': 'Multi-class classification',
            'summary': {
                'total_records': len(records),
                'class_distribution': class_counts,
                'average_confidence': avg_confidence
            },
            'predictions': prediction_results
        })

    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/sample_data', methods=['GET'])
def sample_data():
    try:
        count = request.args.get('count', default=10, type=int)
        if os.path.exists('disease_symptom_dataset_5000.csv'):
            df = pd.read_csv('disease_symptom_dataset_5000.csv')
            sample_df = df.sample(n=min(count, len(df)), random_state=42)
            records = sample_df[SYMPTOMS].to_dict(orient='records')
            actual_labels = sample_df['disease'].tolist() if 'disease' in sample_df.columns else []
            return jsonify({
                'success': True,
                'records': records,
                'actual_labels': actual_labels
            })
        else:
            return jsonify({'error': 'Dataset file not found', 'success': False}), 404
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
