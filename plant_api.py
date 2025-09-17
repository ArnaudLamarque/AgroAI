"""
Plant Disease Detection API
Flask API for plant disease detection using trained ResNet18 model.
Supports image upload and returns top-k predictions with probabilities.
"""

import os
import io
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from flask import Flask, request, jsonify
import argparse


class ResNet18Classifier(nn.Module):
    """ResNet18 model for image classification"""

    def __init__(self, num_classes, pretrained=True):
        super(ResNet18Classifier, self).__init__()

        # Load ResNet18 pretrained or not
        self.backbone = models.resnet18(pretrained=pretrained)

        # Replace the last fully connected layer
        # ResNet18 has 512 features output before FC layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class PlantDiseasePredictor:
    """Plant disease predictor using ResNet18"""

    def __init__(self, model_path, device='auto'):
        """
        Initialize the predictor

        Args:
            model_path (str): Path to the .pth model file
            device (str): 'auto', 'cpu', or 'cuda'
        """
        self.model_path = model_path

        # Configure device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Device used: {self.device}")

        # Initialize variables
        self.model = None
        self.label_mapping = {}
        self.idx_to_label = {}
        self.image_size = (128, 128)
        self.transform = None

        # Load model
        self._load_model()
        self._create_transform()

    def _load_model(self):
        """Load model from .pth file"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        print(f"Loading model from: {self.model_path}")

        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)

        # Extract information from checkpoint
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # New format (from training script)
            self.label_mapping = checkpoint.get('label_mapping', {})
            self.idx_to_label = checkpoint.get('idx_to_label', {})
            num_classes = checkpoint.get('num_classes', len(self.label_mapping))
            self.image_size = tuple(checkpoint.get('image_size', [128, 128]))

            # Create model
            self.model = ResNet18Classifier(num_classes=num_classes, pretrained=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])

            print(f"✅ Model loaded with {num_classes} classes")
            print(f"📊 Test accuracy: {checkpoint.get('test_accuracy', 'N/A')}%")

        else:
            # Legacy format - cannot determine classes without metadata
            raise ValueError(
                "Model file doesn't contain class information. "
                "Please retrain your model with the updated training script to include class metadata."
            )

        # Set model to evaluation mode
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"Available classes: {list(self.label_mapping.keys())}")

    def _create_transform(self):
        """Create transformations for image preprocessing"""
        self.transform = A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet normalization
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])

    def predict_image(self, image, top_k=5):
        """
        Make prediction on an image

        Args:
            image (PIL.Image): PIL Image object
            top_k (int): Number of top predictions to return

        Returns:
            dict: Prediction results
        """
        try:
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Convert to numpy array
            image_np = np.array(image)

            # Apply transformations
            transformed = self.transform(image=image_np)
            image_tensor = transformed["image"].unsqueeze(0).to(self.device)  # Add batch dimension

            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)[0]  # Normalized probabilities

                # Sort by descending probability
                sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)

            # Prepare results
            predictions = []

            # Number of predictions to return
            top_k = min(top_k, len(self.idx_to_label))

            # Add top-k predictions
            for i in range(top_k):
                class_idx = sorted_indices[i].item()
                probability = sorted_probs[i].item()
                class_name = self.idx_to_label[class_idx]

                predictions.append({
                    'class': class_name,
                    'probability': round(probability, 4)
                })

            return {
                'success': True,
                'predictions': predictions
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


# Initialize Flask app
app = Flask(__name__)

# Global predictor instance
predictor = None


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict plant disease from uploaded image

    Expects:
        - Multipart form with 'image' file
        - Optional 'top_k' parameter (default: 5)

    Returns:
        JSON with predictions and probabilities
    """
    global predictor

    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500

    # Check if image was uploaded
    if 'image' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No image file provided'
        }), 400

    file = request.files['image']

    # Check if file is valid
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'Empty filename'
        }), 400

    try:
        # Get top_k parameter
        top_k = int(request.form.get('top_k', 5))
        top_k = max(1, min(top_k, 10))  # Limit between 1 and 10

        # Load image from uploaded file
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))

        # Make prediction
        result = predictor.predict_image(image, top_k=top_k)

        if result['success']:
            return jsonify(result)
        else:
            return jsonify(result), 500

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Processing error: {str(e)}'
        }), 500


def main():
    parser = argparse.ArgumentParser(description="Plant Disease Detection API")

    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained ResNet18 model (.pth file)')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                       help='Host address (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port number (default: 5000)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                       help='Device to use (default: auto)')

    args = parser.parse_args()

    # Check that model exists
    if not os.path.exists(args.model):
        print(f"❌ Model file not found: {args.model}")
        return

    try:
        # Initialize global predictor
        global predictor
        print("🚀 Initializing Plant Disease Detection API...")
        predictor = PlantDiseasePredictor(args.model, device=args.device)

        print(f"✅ Model loaded successfully!")
        print(f"🌐 Starting API server on {args.host}:{args.port}")
        print(f"📍 Health check: http://{args.host}:{args.port}/health")
        print(f"🔍 Prediction endpoint: http://{args.host}:{args.port}/predict")

        # Start Flask app
        app.run(host=args.host, port=args.port, debug=args.debug)

    except Exception as e:
        print(f"❌ Error starting API: {e}")


if __name__ == '__main__':
    main()