"""
Flask REST API for Medical Image Analysis
==========================================

A RESTful API for integrating medical image classification into other applications.

Endpoints:
- POST /predict - Classify a medical image
- POST /predict/batch - Classify multiple images
- GET /health - Check API health
- GET /model/info - Get model information

Run with: python app/flask_app.py
"""

import os
import sys
import json
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import base64
from PIL import Image
import io

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import TensorFlow (do this after path setup)
import tensorflow as tf
from tensorflow import keras

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm'}

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for model
model = None
class_names = ["Normal", "Pneumonia"]  # Default, can be updated


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model():
    """Load the trained model."""
    global model
    
    model_paths = [
        "models/best_model.keras",
        "models/final_model.keras"
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            try:
                model = keras.models.load_model(path)
                print(f"✓ Model loaded from: {path}")
                return True
            except Exception as e:
                print(f"Error loading model from {path}: {e}")
    
    print("⚠ No trained model found. API will run in demo mode.")
    return False


def preprocess_image(image, target_size=(224, 224)):
    """Preprocess image for prediction."""
    # Resize
    image = image.resize(target_size)
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to array and normalize
    img_array = np.array(image) / 255.0
    
    return img_array


def predict_single(image_array):
    """Make prediction on single image."""
    global model, class_names
    
    # Add batch dimension
    input_image = np.expand_dims(image_array, axis=0)
    
    if model is not None:
        predictions = model.predict(input_image, verbose=0)
        
        if len(class_names) == 2:
            prob = float(predictions[0][0]) if predictions.shape[-1] == 1 else float(predictions[0][1])
            predicted_idx = 1 if prob > 0.5 else 0
            probabilities = [1 - prob, prob]
        else:
            probabilities = predictions[0].tolist()
            predicted_idx = int(np.argmax(predictions[0]))
    else:
        # Demo mode
        probabilities = [np.random.random() for _ in class_names]
        total = sum(probabilities)
        probabilities = [p/total for p in probabilities]
        predicted_idx = np.argmax(probabilities)
    
    return {
        "predicted_class": class_names[predicted_idx],
        "predicted_class_index": predicted_idx,
        "confidence": float(max(probabilities)),
        "probabilities": {
            name: float(prob) 
            for name, prob in zip(class_names, probabilities)
        }
    }


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """API home endpoint."""
    return jsonify({
        "name": "Medical Image Analysis API",
        "version": "1.0.0",
        "description": "AI-powered medical image classification",
        "endpoints": {
            "/health": "GET - Check API health",
            "/predict": "POST - Classify a single image",
            "/predict/batch": "POST - Classify multiple images",
            "/model/info": "GET - Get model information"
        },
        "documentation": "/docs"
    })


@app.route('/health', methods=['GET'])
def health_check():
    """Check API health status."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat(),
        "tensorflow_version": tf.__version__
    })


@app.route('/model/info', methods=['GET'])
def model_info():
    """Get information about the loaded model."""
    if model is None:
        return jsonify({
            "status": "no_model",
            "message": "No model is currently loaded",
            "demo_mode": True
        })
    
    return jsonify({
        "status": "loaded",
        "model_name": model.name,
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape),
        "num_layers": len(model.layers),
        "class_names": class_names,
        "num_classes": len(class_names)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict class for a single medical image.
    
    Accepts:
    - File upload: multipart/form-data with 'file' field
    - Base64: JSON with 'image' field containing base64 encoded image
    
    Returns:
    {
        "success": true,
        "prediction": {
            "predicted_class": "Pneumonia",
            "confidence": 0.95,
            "probabilities": {...}
        }
    }
    """
    try:
        image = None
        
        # Check for file upload
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"success": False, "error": "No file selected"}), 400
            
            if file and allowed_file(file.filename):
                image = Image.open(file.stream)
            else:
                return jsonify({
                    "success": False, 
                    "error": f"Invalid file type. Allowed: {ALLOWED_EXTENSIONS}"
                }), 400
        
        # Check for base64 image
        elif request.is_json:
            data = request.get_json()
            if 'image' in data:
                try:
                    image_data = base64.b64decode(data['image'])
                    image = Image.open(io.BytesIO(image_data))
                except Exception as e:
                    return jsonify({
                        "success": False, 
                        "error": f"Invalid base64 image: {str(e)}"
                    }), 400
        
        if image is None:
            return jsonify({
                "success": False,
                "error": "No image provided. Send as 'file' or base64 'image'"
            }), 400
        
        # Preprocess and predict
        processed = preprocess_image(image)
        result = predict_single(processed)
        
        return jsonify({
            "success": True,
            "prediction": result,
            "demo_mode": model is None,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict classes for multiple images.
    
    Accepts: multipart/form-data with multiple 'files' fields
    
    Returns:
    {
        "success": true,
        "predictions": [...]
    }
    """
    try:
        if 'files' not in request.files:
            return jsonify({
                "success": False,
                "error": "No files provided"
            }), 400
        
        files = request.files.getlist('files')
        
        if len(files) == 0:
            return jsonify({
                "success": False,
                "error": "No files selected"
            }), 400
        
        if len(files) > 50:
            return jsonify({
                "success": False,
                "error": "Maximum 50 images per batch"
            }), 400
        
        predictions = []
        
        for file in files:
            if file.filename == '' or not allowed_file(file.filename):
                predictions.append({
                    "filename": file.filename,
                    "success": False,
                    "error": "Invalid file"
                })
                continue
            
            try:
                image = Image.open(file.stream)
                processed = preprocess_image(image)
                result = predict_single(processed)
                
                predictions.append({
                    "filename": file.filename,
                    "success": True,
                    "prediction": result
                })
            except Exception as e:
                predictions.append({
                    "filename": file.filename,
                    "success": False,
                    "error": str(e)
                })
        
        return jsonify({
            "success": True,
            "total_files": len(files),
            "successful": sum(1 for p in predictions if p.get("success")),
            "failed": sum(1 for p in predictions if not p.get("success")),
            "predictions": predictions,
            "demo_mode": model is None,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/configure', methods=['POST'])
def configure():
    """
    Configure the API (e.g., change class names).
    
    Body:
    {
        "class_names": ["Class1", "Class2"]
    }
    """
    global class_names
    
    try:
        data = request.get_json()
        
        if 'class_names' in data:
            class_names = data['class_names']
        
        return jsonify({
            "success": True,
            "configuration": {
                "class_names": class_names
            }
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/docs', methods=['GET'])
def documentation():
    """API documentation."""
    return jsonify({
        "name": "Medical Image Analysis API",
        "version": "1.0.0",
        "endpoints": [
            {
                "path": "/health",
                "method": "GET",
                "description": "Check API health status"
            },
            {
                "path": "/model/info",
                "method": "GET",
                "description": "Get loaded model information"
            },
            {
                "path": "/predict",
                "method": "POST",
                "description": "Classify a single medical image",
                "content_types": ["multipart/form-data", "application/json"],
                "parameters": [
                    {"name": "file", "type": "file", "description": "Image file (form-data)"},
                    {"name": "image", "type": "string", "description": "Base64 encoded image (JSON)"}
                ],
                "response": {
                    "success": "boolean",
                    "prediction": {
                        "predicted_class": "string",
                        "confidence": "float",
                        "probabilities": "object"
                    }
                }
            },
            {
                "path": "/predict/batch",
                "method": "POST",
                "description": "Classify multiple images",
                "content_type": "multipart/form-data",
                "parameters": [
                    {"name": "files", "type": "file[]", "description": "Multiple image files"}
                ]
            },
            {
                "path": "/configure",
                "method": "POST",
                "description": "Configure API settings",
                "content_type": "application/json",
                "parameters": [
                    {"name": "class_names", "type": "array", "description": "List of class names"}
                ]
            }
        ],
        "examples": {
            "curl_file_upload": 'curl -X POST -F "file=@image.jpg" http://localhost:5000/predict',
            "curl_base64": '''curl -X POST -H "Content-Type: application/json" -d '{"image": "base64_string"}' http://localhost:5000/predict''',
            "python": '''
import requests

# File upload
with open("image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:5000/predict",
        files={"file": f}
    )
    print(response.json())
'''
        }
    })


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
        "message": "Check /docs for available endpoints"
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error",
        "message": str(error)
    }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "File too large",
        "message": "Maximum file size is 16MB"
    }), 413


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Medical Image Analysis - Flask API")
    print("="*60)
    
    # Load model
    load_model()
    
    print(f"\nClass names: {class_names}")
    print("\nStarting server...")
    print("="*60)
    print("API Endpoints:")
    print("  • http://localhost:5000/         - Home")
    print("  • http://localhost:5000/health   - Health check")
    print("  • http://localhost:5000/predict  - Single prediction")
    print("  • http://localhost:5000/docs     - Documentation")
    print("="*60 + "\n")
    
    # Run server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
