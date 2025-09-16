import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from train import load_and_preprocess_data

def plot_training_history(history):
    """
    Plot training and validation metrics.
    
    Args:
        history: Training history object from model.fit()
    """
    # Plot accuracy
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

def visualize_predictions(model_path='models/best_model.h5', num_samples=5):
    """
    Visualize model predictions on random samples.
    
    Args:
        model_path (str): Path to the saved model
        num_samples (int): Number of samples to visualize
    """
    # Load the model
    model = tf.keras.models.load_model(model_path)
    
    # Load and preprocess test data
    _, _, test_images, test_labels = load_and_preprocess_data()
    
    # Select random samples
    indices = np.random.randint(0, len(test_images), num_samples)
    sample_images = test_images[indices]
    sample_labels = test_labels[indices]
    
    # Make predictions
    predictions = model.predict(sample_images)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # Plot samples
    plt.figure(figsize=(15, 3))
    for i in range(num_samples):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(sample_images[i].reshape(28, 28), cmap='gray')
        plt.title(f'True: {sample_labels[i]}\nPred: {predicted_labels[i]}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_predictions.png')
    plt.close()

if __name__ == '__main__':
    print("Generating visualizations...")
    # Note: This script should be run after training the model
    # and having the history object available
    print("Please run this script after training the model") 