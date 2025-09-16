import tensorflow as tf
import numpy as np
from model import create_model, create_data_augmentation
import os

def load_and_preprocess_data():
    """
    Load and preprocess the MNIST dataset.
    
    Returns:
        tuple: (train_images, train_labels, test_images, test_labels)
    """
    # Load MNIST dataset
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
    
    # Normalize pixel values
    train_images = train_images.astype('float32') / 255.0
    test_images = test_images.astype('float32') / 255.0
    
    # Reshape images for CNN
    train_images = train_images.reshape(-1, 28, 28, 1)
    test_images = test_images.reshape(-1, 28, 28, 1)
    
    return train_images, train_labels, test_images, test_labels

def train_model():
    """
    Train the CNN model on the MNIST dataset.
    """
    # Create output directory for saving the model
    os.makedirs('models', exist_ok=True)
    
    # Load and preprocess data
    train_images, train_labels, test_images, test_labels = load_and_preprocess_data()
    
    # Create and compile model
    model = create_model()
    
    # Create data augmentation
    data_augmentation = create_data_augmentation()
    
    # Create callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'models/best_model.h5',
            monitor='val_accuracy',
            save_best_only=True
        )
    ]
    
    # Train the model
    history = model.fit(
        data_augmentation(train_images),
        train_labels,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        callbacks=callbacks
    )
    
    # Save the final model
    model.save('models/final_model.h5')
    
    return history

if __name__ == '__main__':
    print("Starting model training...")
    history = train_model()
    print("Training completed!") 