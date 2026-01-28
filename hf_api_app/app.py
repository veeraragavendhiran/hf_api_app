from flask import Flask, request, jsonify
from transformers import pipeline
from flask_cors import CORS
import time

# 1. Initialize the Flask App
app = Flask(__name__)
# Enable CORS to allow the frontend to communicate with this server
CORS(app) 

# 2. Load the Hugging Face Model
print("Loading Hugging Face model... This may take a moment.")
start_time = time.time()
try:
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    classifier = pipeline("sentiment-analysis", model=model_name)
    print(f"Model loaded successfully in {time.time() - start_time:.2f} seconds.")
except Exception as e:
    print(f"Error loading model: {e}")
    classifier = None

# 3. Define the REST API Endpoint: /predict
@app.route('/predict', methods=['POST'])
def predict():
    # Basic check for model load failure
    if classifier is None:
        return jsonify({"error": "Model initialization failed."}), 500
        
    # Expect a JSON payload with a 'text' field
    if not request.json or 'text' not in request.json:
        return jsonify({"error": "Please provide a 'text' field in the JSON payload."}), 400
    
    text_input = request.json['text']
    
    # Run the model prediction
    # Output is typically a list: [{'label': 'POSITIVE', 'score': 0.999}]
    results = classifier(text_input)
    
    # Return the first result as JSON
    return jsonify(results[0])

# 4. Run the Server on http://127.0.0.1:5000/
if __name__ == '__main__':
    print("\n--- STARTING FLASK SERVER ---")
    print("API is available at: http://127.0.0.1:5000/predict")
    print("Open index.html in your browser to use the frontend.")
    app.run(debug=True, host='127.0.0.1', port=5000)