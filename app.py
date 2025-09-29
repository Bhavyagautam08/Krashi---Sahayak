from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
from iqr_clipper import IQRClipper


# Load pipeline
with open("crop_yield_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)
CORS(app)  # Allow CORS for all domains (okay for dev)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        
        # Basic validation: check for required keys
        required_keys = ["State", "Crop", "Season", "Area", "Fertilizer", "Pesticide", "Rainfall"]
        if not all(key in data for key in required_keys):
            return jsonify({"error": "Missing required fields"}), 400

        df = pd.DataFrame([data])

        # --- THIS IS THE FIX ---
        # The model expects 'Annual_Rainfall', but we receive 'Rainfall'.
        # We must rename the column to match the model's training data.
        df.rename(columns={'Rainfall': 'Annual_Rainfall'}, inplace=True)
        # --- END OF FIX ---

        try:
            df['Area'] = df['Area'].astype(float)
            df['Fertilizer'] = df['Fertilizer'].astype(float)
            df['Pesticide'] = df['Pesticide'].astype(float)
            # Use the new, correct column name here as well
            df['Annual_Rainfall'] = df['Annual_Rainfall'].astype(float)
            df['State'] = df['State'].astype(str)
            df['Crop'] = df['Crop'].astype(str)
            df['Season'] = df['Season'].astype(str)
        except (ValueError, TypeError) as e:
            return jsonify({"error": f"Invalid data type for input fields: {e}"}), 400
        # --- END OF FIX ---

        predicted_yield = model.predict(df)[0]
        area = df["Area"].iloc[0]
        
        # Avoid division by zero or invalid area
        if area <= 0:
            return jsonify({"error": "Area must be a positive number"}), 400

        production = predicted_yield * area

        return jsonify({
            "yield": float(predicted_yield),
            "production": float(production)
        })
    except Exception as e:
        # This part catches the crash and prints the real error to your terminal
        print(f"An error occurred during prediction: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500

if __name__ == "__main__":
    app.run(debug=True)
