# 🌿 Plant Disease Detection with ResNet18

This project enables training a **ResNet18** model for plant disease classification, automatically detecting various **plant diseases from leaf images**. It includes scripts for training, inference on single images or image batches, and a Flask API for integration into web applications.

**Dataset**: Compatible with [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) and any image dataset organized by class folders.

---

## 🧠 Model: ResNet18

The model can be:
- Trained from scratch
- Fine-tuned from a pre-existing model
- Automatically adapts to any number of plant disease classes

Typical classes include: `Apple___Apple_scab`, `Tomato___Early_blight`, `Potato___Late_blight`, `Corn___Common_rust`, etc.

---

## 📁 Project Structure

```
.
├── train_resnet18.py           # Main training script
├── predict_image.py            # Prediction script (single/batch/directory)
├── plant_api.py                # Flask API for web integration
├── test_basic_functionality.py # Basic functionality tests
├── USAGE_EXAMPLES.md           # Comprehensive usage examples
├── models/                     # Saved trained models
├── PlantVillage/              # Dataset (download separately)
│   └── color/                 # Contains class folders
│       ├── Apple___Apple_scab/
│       ├── Apple___Black_rot/
│       └── ...
└── requirements.txt           # Python dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download PlantVillage Dataset

Download from: https://www.kaggle.com/datasets/emmarex/plantdisease

Extract so it follows this structure:
```
PlantVillage/color/Apple___Apple_scab/image1.jpg
PlantVillage/color/Apple___Black_rot/image2.jpg
...
```

### 3. Train the Model

```bash
python train_resnet18.py --data_dir PlantVillage/color --epochs 50
```

### 4. Start the API Server

```bash
python plant_api.py --model models/resnet18_trained_YYYYMMDD_HHMMSS.pth
```

### 5. Test the API

```bash
curl -X POST \
  -F "image=@test_leaf.jpg" \
  -F "top_k=5" \
  http://localhost:5000/predict
```

---

## 🚀 Training

### ➤ Basic Training

```bash
python train_resnet18.py --data_dir PlantVillage/color
```

### ➤ Advanced Training Options

```bash
python train_resnet18.py \
  --data_dir PlantVillage/color \
  --epochs 100 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --image_size 224 224
```

### ➤ Resume from Existing Model

```bash
python train_resnet18.py \
  --data_dir PlantVillage/color \
  --model_path models/existing_model.pth \
  --epochs 25 \
  --learning_rate 0.0001
```

---

## 🔍 Prediction

### ➤ Single Image Prediction

```bash
python predict_image.py \
  --model models/resnet18_trained_YYYYMMDD_HHMMSS.pth \
  --image leaf_sample.jpg
```

### ➤ Batch Image Prediction

```bash
python predict_image.py \
  --model models/resnet18_trained_YYYYMMDD_HHMMSS.pth \
  --batch image1.jpg image2.jpg image3.jpg
```

### ➤ Directory Prediction

```bash
python predict_image.py \
  --model models/resnet18_trained_YYYYMMDD_HHMMSS.pth \
  --directory test_images/ \
  --output results.json
```

### ➤ Useful Options

| Option      | Description                                         |
|-------------|-----------------------------------------------------|
| `--top_k`   | Number of top predictions to display (default: 3)  |
| `--output`  | JSON file to save results                          |
| `--device`  | Device to use: `cpu`, `cuda`, or `auto`           |

---

## 🌐 Flask API

### ➤ Start API Server

```bash
python plant_api.py --model models/resnet18_trained_YYYYMMDD_HHMMSS.pth
```

### ➤ API Endpoints

**Health Check:**
```bash
curl http://localhost:5000/health
```

**Plant Disease Prediction:**
```bash
curl -X POST \
  -F "image=@plant_leaf.jpg" \
  -F "top_k=5" \
  http://localhost:5000/predict
```

**Response Format:**
```json
{
  "success": true,
  "predictions": [
    {"class": "Apple___Apple_scab", "probability": 0.87},
    {"class": "Apple___Black_rot", "probability": 0.07},
    {"class": "Apple___Cedar_apple_rust", "probability": 0.03},
    {"class": "Apple___healthy", "probability": 0.02},
    {"class": "Bell_pepper___healthy", "probability": 0.01}
  ]
}
```

### ➤ API Configuration Options

| Option     | Description                          | Default     |
|------------|--------------------------------------|-------------|
| `--model`  | Path to trained model                | Required    |
| `--host`   | Server host address                  | 127.0.0.1   |
| `--port`   | Server port                          | 5000        |
| `--debug`  | Enable debug mode                    | False       |
| `--device` | Computation device (auto/cpu/cuda)   | auto        |

---

## 💾 Model Saving

Models are saved in `models/` with unique timestamps:

```
models/resnet18_trained_YYYYMMDD_HHMMSS.pth
```

Model file contents:
- `model_state_dict` - PyTorch model weights
- `label_mapping` - Class name to index mapping
- `idx_to_label` - Index to class name mapping
- `num_classes` - Number of disease classes
- `test_accuracy` - Final test accuracy
- `image_size` - Input image dimensions
- `training_params` - Training hyperparameters

---

## 📊 Expected Performance

With PlantVillage dataset:
- **Training Time**: 2-4 hours on GPU (50 epochs)
- **Test Accuracy**: 85-95% (depending on dataset size)
- **Model Size**: ~45MB
- **Inference Speed**:
  - GPU: ~5-10ms per image
  - CPU: ~50-100ms per image

---

## 📁 Dataset Structure

Your dataset should be organized as follows:

```
PlantVillage/color/
├── Apple___Apple_scab/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Apple___Black_rot/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Tomato___Early_blight/
│   └── ...
└── ...
```

Each folder represents a **plant disease class**. The model automatically detects classes from folder names.

---

## 🧪 Testing

Run basic functionality tests:

```bash
python test_basic_functionality.py
```

This tests:
- Module imports
- Model architecture
- Dataset loading
- Basic trainer initialization

---

## 🔧 Troubleshooting

### Common Issues

**CUDA Out of Memory:**
```bash
python train_resnet18.py --data_dir PlantVillage/color --batch_size 16
```

**Low Accuracy:**
- Increase epochs: `--epochs 100`
- Reduce learning rate: `--learning_rate 0.0001`
- Use larger images: `--image_size 224 224`

**API Issues:**
- Check model file exists
- Verify port availability: `lsof -i :5000`
- Try different host/port: `--host 0.0.0.0 --port 8080`

---

## 📚 Documentation

For detailed usage examples, see [USAGE_EXAMPLES.md](USAGE_EXAMPLES.md).

---

## 🤝 Contributing

This is a generic ResNet18 implementation that works with any image classification dataset. Feel free to adapt it for other plant diseases, crop types, or general image classification tasks.

---

## 📄 License

This project is designed for educational and research purposes in agricultural technology and plant disease detection.