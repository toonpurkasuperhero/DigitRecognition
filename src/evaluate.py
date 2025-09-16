import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from train import load_and_preprocess_data

def evaluate_model(model_path='models/best_model.h5'):
    """
    Evaluate the trained model on the test set.
    
    Args:
        model_path (str): Path to the saved model
    """
    # Load the model
    model = tf.keras.models.load_model(model_path)
    
    # Load and preprocess test data
    _, _, test_images, test_labels = load_and_preprocess_data()
    
    # Make predictions
    predictions = model.predict(test_images)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(test_labels, predicted_labels))
    
    # Create confusion matrix
    cm = confusion_matrix(test_labels, predicted_labels)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # Calculate and print accuracy
    test_loss, test_accuracy = model.evaluate(test_images, test_labels)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")

if __name__ == '__main__':
    print("Starting model evaluation...")
    evaluate_model()
    print("Evaluation completed!") 