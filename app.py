import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify
import joblib
import logging

# Initialize Flask App
app = Flask(__name__)

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = app.logger

# Load the trained pipeline
try:
    logger.info("Loading model pipeline...")
    model = joblib.load('model/house_price_model.pkl')
    feature_names = joblib.load('model/model_features.pkl')
    logger.info("Model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None
    feature_names = []

@app.route('/')
def home():
    """Renders the main page with the input form."""
    return render_template('index.html', features = feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles form submission, processes data, and returns prediction.
    """
    if not model:
        return render_template('index.html', error="Model not loaded. Please contact administrator.", features = feature_names)

    try:
        # 1. Extract data from form
        # We must cast inputs to float, as HTML forms send strings
        input_data = []
        for feature in feature_names:
            value = float(request.form[feature])
            input_data.append(value)
        
        # 2. Create a DataFrame matching the training data structure exactly
        # The pipeline requires these specific column names

        df = pd.DataFrame([input_data], columns=feature_names)
  
        # 3. Make Prediction
        # The pipeline handles scaling and one-hot encoding automatically
        prediction = model.predict(df)[0]

        result_text = f"${prediction:,.2f}"
        
        # 4. Return result
        return render_template(
            'index.html', 
            prediction = result_text,
            features = feature_names,
            input_values= request.form # Pass back input to keep form filled (optional)
        )

    except ValueError as ve:
        logger.error(f"Value Error: {ve}")
        return render_template('index.html', error="Invalid input. Please ensure all numeric fields contain numbers.", features = feature_names)
    except Exception as e:
        logger.error(f"Prediction Error: {e}")
        return render_template('index.html', error=f"An error occurred: {str(e)}", features = feature_names)


if __name__ == "__main__":
    app.run(debug=True)