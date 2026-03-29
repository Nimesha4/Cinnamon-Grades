import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

# --- Load dataset ---
def load_dataset(dataset_path, img_size=(224, 224), batch_size=32):
    """
    Load dataset from folder and prepare for training.
    """
    dataset = image_dataset_from_directory(
        dataset_path,
        image_size=img_size,
        batch_size=batch_size
    )
    class_names = dataset.class_names
    print("Detected classes:", class_names)
    return dataset, class_names

# --- Build model ---
def build_model(num_classes):
    """
    Build a simple CNN model placeholder for multi-label classification.
    """
    model = models.Sequential([
        layers.Rescaling(1./255, input_shape=(224, 224, 3)),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='sigmoid')  # sigmoid for multi-label
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',  # for multi-label
        metrics=['accuracy']
    )
    return model

# --- Train model ---
def train_model(dataset, model, epochs=5):
    """
    Placeholder training loop.
    """
    print("Training started...")
    model.fit(dataset, epochs=epochs)
    print("Training finished!")
    model.save("../models/cinnamon_model.h5")
    print("Model saved to ../models/cinnamon_model.h5")

# --- Main ---
if __name__ == "__main__":
    dataset_path = "../dataset/"  # update later when dataset ready
    dataset, class_names = load_dataset(dataset_path)
    model = build_model(num_classes=len(class_names))
    train_model(dataset, model, epochs=5)