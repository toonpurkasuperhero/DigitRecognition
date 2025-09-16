import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import tkinter as tk
from tkinter import filedialog
from train import load_and_preprocess_data

def visualize_sample_predictions(model, num_samples=10):
    """
    Visualize random sample predictions from the test set.
    """
    # Load test data
    _, _, test_images, test_labels = load_and_preprocess_data()
    
    # Get random samples
    indices = np.random.randint(0, len(test_images), num_samples)
    sample_images = test_images[indices]
    sample_labels = test_labels[indices]
    
    # Make predictions
    predictions = model.predict(sample_images)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # Create figure
    plt.figure(figsize=(20, 4))
    for i in range(num_samples):
        plt.subplot(2, 5, i + 1)
        plt.imshow(sample_images[i].reshape(28, 28), cmap='gray')
        color = 'green' if predicted_labels[i] == sample_labels[i] else 'red'
        plt.title(f'True: {sample_labels[i]}\nPred: {predicted_labels[i]}', color=color)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_predictions.png')
    plt.close()
    print("Sample predictions visualization saved as 'sample_predictions.png'")

def preprocess_custom_image(image_path):
    """
    Preprocess a custom image for the model.
    """
    # Open and convert to grayscale
    img = Image.open(image_path).convert('L')
    
    # Invert if white background (assuming black digits on white background)
    img = ImageOps.invert(img)
    
    # Resize to 28x28
    img = img.resize((28, 28))
    
    # Convert to numpy array and normalize
    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0
    
    # Reshape for model
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array

def predict_custom_image(model, image_path):
    """
    Make prediction on a custom image.
    """
    # Preprocess image
    processed_image = preprocess_custom_image(image_path)
    
    # Make prediction
    prediction = model.predict(processed_image)
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    
    # Display image and prediction
    plt.figure(figsize=(4, 4))
    plt.imshow(processed_image.reshape(28, 28), cmap='gray')
    plt.title(f'Prediction: {predicted_label}\nConfidence: {confidence:.2f}%')
    plt.axis('off')
    plt.savefig('custom_prediction.png')
    plt.close()
    
    print(f"Predicted digit: {predicted_label}")
    print(f"Confidence: {confidence:.2f}%")
    print("Prediction visualization saved as 'custom_prediction.png'")

def main():
    # Load the trained model
    print("Loading model...")
    model = tf.keras.models.load_model('models/best_model.h5')
    
    while True:
        print("\nOptions:")
        print("1. Visualize sample predictions from test set")
        print("2. Test with custom image")
        print("3. Exit")
        
        choice = input("Enter your choice (1-3): ")
        
        if choice == '1':
            print("\nVisualizing sample predictions...")
            visualize_sample_predictions(model)
        
        elif choice == '2':
            print("\nSelect an image file...")
            root = tk.Tk()
            root.withdraw()  # Hide the main window
            
            file_path = filedialog.askopenfilename(
                title="Select Image",
                filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
            )
            
            if file_path:
                predict_custom_image(model, file_path)
            else:
                print("No file selected.")
        
        elif choice == '3':
            print("Exiting...")
            break
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == '__main__':
    main() 