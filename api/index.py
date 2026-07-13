from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import os

app = Flask(__name__, template_folder='../templates')

# Resolve paths correctly for Vercel's serverless environment
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pred_path = os.path.join(BASE_DIR, 'pred.pkl')

# Load the model
with open(pred_path, 'rb') as f:
    model = pickle.load(f)

# Hardcoding the exact columns your model expects so we don't need columns.pkl
model_columns = [
    'temperature', 'humidity', 'rainfall', 'soil_pH', 
    'temperature_category_Medium', 'temperature_category_High'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df_input = pd.DataFrame([data])
        
        # This aligns the user input with the model's exact expected shape, filling missing categories with 0
        df_final = df_input.reindex(columns=model_columns, fill_value=0)
        
        prediction = model.predict(df_final)
        result = "Disease Detected ⚠️" if prediction[0] == 1 else "Crop is Healthy ✨"
        return jsonify({'prediction': result})
        
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)