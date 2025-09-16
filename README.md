# Handwritten Digit Recognition using CNN

This project implements a Convolutional Neural Network (CNN) for recognizing handwritten digits using the MNIST dataset.

## Project Structure
```
.
├── requirements.txt
├── README.md
└── src/
    ├── model.py      # CNN model architecture
    ├── train.py      # Training script
    ├── evaluate.py   # Model evaluation
    ├── utils.py      # Utility functions
    ├── visualize.py  # Visualization functions
    └── demo.py       # Interactive demo for predictions
```

## Setup
1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model
```bash
python src/train.py
```

### Evaluating the Model
```bash
python src/evaluate.py
```

### Interactive Demo
Run the interactive demo to visualize predictions and test custom images:
```bash
python src/demo.py
```

The demo provides the following options:
1. Visualize sample predictions from the test set
   - Shows 10 random samples from the MNIST test set
   - Displays true labels and model predictions
   - Saves visualization as 'sample_predictions.png'

2. Test with custom image
   - Opens a file dialog to select an image
   - Supports PNG, JPG, JPEG, and BMP formats
   - Shows prediction and confidence score
   - Saves visualization as 'custom_prediction.png'

3. Exit the demo

## Model Architecture
The CNN architecture consists of:
- Input Layer: 28x28 grayscale image
- Convolutional Layers: Feature extraction
- Pooling Layers: Downsampling
- Dense Layers: Classification
- Output Layer: 10 classes (0-9)

## Performance Metrics
- Accuracy
- Confusion Matrix
- Precision, Recall, and F1-score

## Dataset
- MNIST dataset (60,000 training images, 10,000 test images)
- 28x28 pixel grayscale images
- 10 classes (digits 0-9)

## Custom Image Requirements
When testing with custom images:
- Images should contain a single handwritten digit
- Black digit on white background (or white digit on black background)
- The digit should be centered in the image
- The image will be automatically resized to 28x28 pixels
- Supported formats: PNG, JPG, JPEG, BMP 