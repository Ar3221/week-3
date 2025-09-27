import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout

# --- Data Loading and Preprocessing ---
def load_and_preprocess_data():
    """Loads the MNIST dataset and normalizes the pixel values."""
    print("Loading MNIST dataset...")
    # Load the built-in MNIST dataset. 
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Normalize the data: convert 0-255 integer pixel values to 0.0-1.0 float
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Test data shape: {x_test.shape}")
    print(f"Number of classes: {len(set(y_train))}")
    
    return x_train, y_train, x_test, y_test

# --- Model Definition ---
def build_model(input_shape):
    """Defines and compiles the Feed-Forward Neural Network (FNN) model."""
    model = Sequential([
        # Flattens the 28x28 image array into a 1D vector of 784 pixels
        Flatten(input_shape=input_shape), 
        
        # Hidden Layer 1
        Dense(128, activation='relu'),
        
        # Dropout layer to prevent overfitting (regularization)
        Dropout(0.2), 
        
        # Hidden Layer 2
        Dense(64, activation='relu'),
        
        # Output Layer: 10 neurons (for digits 0-9) with softmax activation
        Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',                   
        loss='sparse_categorical_crossentropy', 
        metrics=['accuracy']                
    )
    
    model.summary()
    return model

# --- Training and Evaluation ---
def train_and_evaluate(model, x_train, y_train, x_test, y_test, epochs=20):
    """Trains the model and evaluates its performance."""
    print(f"\nStarting model training for {epochs} epochs...")
    
    model.fit(
        x_train, 
        y_train, 
        epochs=epochs,         
        validation_split=0.1, # Use 10% of training data for validation
        verbose=1 
    )
    
    print("\nEvaluating model performance on the test data...")
    # Evaluate the model on the unseen test data
    loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
    
    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    return loss, accuracy

# --- Main execution block ---
if __name__ == '__main__':
    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    
    # The input shape is (28, 28) for the 28x28 pixel images
    input_shape = x_train.shape[1:] 
    
    model = build_model(input_shape)
    
    # Train and evaluate the model
    train_and_evaluate(model, x_train, y_train, x_test, y_test, epochs=20)
    
    # Save the trained model
    model_filename = 'fnn_handwriting_recognizer_v2.h5'
    model.save(model_filename)
    print(f"\nModel saved successfully as {model_filename}")