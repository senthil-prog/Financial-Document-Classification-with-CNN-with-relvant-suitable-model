import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import cv2
import os
from PIL import Image
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class FinancialDocumentClassifier:
    def __init__(self, img_height=224, img_width=224, num_classes=5):
        """
        Initialize the Financial Document Classifier
        
        Args:
            img_height: Height of input images
            img_width: Width of input images  
            num_classes: Number of document classes to classify
        """
        self.img_height = img_height
        self.img_width = img_width
        self.num_classes = num_classes
        self.model = None
        self.label_encoder = LabelEncoder()
        
        # Common financial document classes
        self.document_classes = [
            'invoice', 'receipt', 'bank_statement', 
            'tax_form', 'insurance_document'
        ]
    
    def preprocess_image(self, image_path):
        """
        Preprocess individual image for classification
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image array
        """
        try:
            # Load and resize image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, (self.img_width, self.img_height))
            
            # Normalize pixel values to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            return img
            
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def load_dataset(self, data_dir):
        """
        Load dataset from directory structure
        Expected structure:
        data_dir/
            invoice/
            receipt/
            bank_statement/
            tax_form/
            insurance_document/
        
        Args:
            data_dir: Root directory containing class subdirectories
            
        Returns:
            X: Image arrays
            y: Labels
        """
        images = []
        labels = []
        
        print("Loading dataset...")
        
        for class_name in self.document_classes:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"Warning: Directory {class_dir} not found, skipping...")
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf', '.tiff')):
                    image_path = os.path.join(class_dir, filename)
                    
                    # Special handling for PDF files (convert first page to image)
                    if filename.lower().endswith('.pdf'):
                        # For PDF files, you'd need to convert to image first
                        # This requires additional libraries like pdf2image
                        continue
                    
                    img = self.preprocess_image(image_path)
                    if img is not None:
                        images.append(img)
                        labels.append(class_name)
        
        if not images:
            print("No images found! Creating synthetic data for demonstration...")
            return self.create_synthetic_data()
        
        X = np.array(images)
        y = self.label_encoder.fit_transform(labels)
        
        print(f"Loaded {len(X)} images across {len(set(labels))} classes")
        return X, y
    
    def create_synthetic_data(self, num_samples=1000):
        """
        Create synthetic data for demonstration purposes
        
        Args:
            num_samples: Number of synthetic samples to generate
            
        Returns:
            X: Synthetic image arrays
            y: Synthetic labels
        """
        print("Creating synthetic financial document data...")
        
        X = np.random.rand(num_samples, self.img_height, self.img_width, 3)
        y = np.random.randint(0, self.num_classes, num_samples)
        
        # Add some structure to make it more realistic
        for i in range(num_samples):
            # Add document-like patterns
            if y[i] == 0:  # Invoice
                X[i, :50, :, :] = 0.9  # Header area
                X[i, 50:100, :50, :] = 0.8  # Text blocks
            elif y[i] == 1:  # Receipt
                X[i, :, :50, :] = 0.85  # Narrow format
                X[i, -50:, :, :] = 0.9  # Footer with totals
            # Add more patterns for other classes...
        
        return X, y
    
    def build_cnn_model(self):
        """
        Build CNN model for financial document classification
        
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=(self.img_height, self.img_width, 3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global Average Pooling (alternative to Flatten + Dense)
            layers.GlobalAveragePooling2D(),
            
            # Dense Layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def build_transfer_learning_model(self, base_model_name='ResNet50'):
        """
        Build transfer learning model using pre-trained base
        
        Args:
            base_model_name: Name of pre-trained model to use as base
            
        Returns:
            Compiled Keras model
        """
        # Load pre-trained model
        if base_model_name == 'ResNet50':
            base_model = keras.applications.ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=(self.img_height, self.img_width, 3)
            )
        elif base_model_name == 'VGG16':
            base_model = keras.applications.VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=(self.img_height, self.img_width, 3)
            )
        else:
            raise ValueError(f"Unsupported base model: {base_model_name}")
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classification head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, X_train, y_train, X_val, y_val, 
                   model_type='cnn', epochs=50, batch_size=32):
        """
        Train the classification model
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            model_type: 'cnn' or 'transfer'
            epochs: Number of training epochs
            batch_size: Training batch size
            
        Returns:
            Training history
        """
        # Build model based on type
        if model_type == 'cnn':
            self.model = self.build_cnn_model()
        elif model_type == 'transfer':
            self.model = self.build_transfer_learning_model()
        else:
            raise ValueError("model_type must be 'cnn' or 'transfer'")
        
        print(f"Model architecture ({model_type}):")
        self.model.summary()
        
        # Define callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'best_financial_doc_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Train model
        print("Starting training...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate trained model on test set
        
        Args:
            X_test: Test images
            y_test: Test labels
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Get predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred_classes,
            target_names=self.document_classes[:self.num_classes]
        ))
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test, y_pred_classes)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', 
                   xticklabels=self.document_classes[:self.num_classes],
                   yticklabels=self.document_classes[:self.num_classes])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.show()
        
        # Calculate accuracy
        accuracy = np.mean(y_test == y_pred_classes)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        return accuracy, y_pred_classes
    
    def plot_training_history(self, history):
        """
        Plot training history
        
        Args:
            history: Training history from model.fit()
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(history.history['loss'], label='Training Loss')
        axes[1].plot(history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def predict_document(self, image_path):
        """
        Predict document class for a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Predicted class and confidence
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Preprocess image
        img = self.preprocess_image(image_path)
        if img is None:
            return None, None
        
        # Add batch dimension
        img_batch = np.expand_dims(img, axis=0)
        
        # Get prediction
        prediction = self.model.predict(img_batch)
        predicted_class_idx = np.argmax(prediction[0])
        confidence = prediction[0][predicted_class_idx]
        
        predicted_class = self.document_classes[predicted_class_idx]
        
        return predicted_class, confidence
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.model is not None:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")


# Example usage and training pipeline
def main():
    """Main function demonstrating the complete pipeline"""
    
    # Initialize classifier
    classifier = FinancialDocumentClassifier(
        img_height=224, 
        img_width=224, 
        num_classes=5
    )
    
    # Load dataset (or create synthetic data if no real data available)
    # X, y = classifier.load_dataset('path/to/your/financial_documents')
    X, y = classifier.create_synthetic_data(1000)
    
    # Split dataset
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples") 
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model (try both CNN and transfer learning)
    print("\n" + "="*50)
    print("Training Custom CNN Model")
    print("="*50)
    
    history_cnn = classifier.train_model(
        X_train, y_train, X_val, y_val,
        model_type='cnn',
        epochs=30,
        batch_size=32
    )
    
    # Plot training history
    classifier.plot_training_history(history_cnn)
    
    # Evaluate model
    print("\n" + "="*50)
    print("Evaluating CNN Model")
    print("="*50)
    
    accuracy_cnn, _ = classifier.evaluate_model(X_test, y_test)
    
    # Save model
    classifier.save_model('financial_doc_cnn_model.h5')
    
    # Try transfer learning approach
    print("\n" + "="*50)
    print("Training Transfer Learning Model")
    print("="*50)
    
    classifier_tl = FinancialDocumentClassifier(
        img_height=224,
        img_width=224, 
        num_classes=5
    )
    
    history_tl = classifier_tl.train_model(
        X_train, y_train, X_val, y_val,
        model_type='transfer',
        epochs=20,
        batch_size=32
    )
    
    # Plot training history for transfer learning
    classifier_tl.plot_training_history(history_tl)
    
    # Evaluate transfer learning model
    print("\n" + "="*50)
    print("Evaluating Transfer Learning Model")
    print("="*50)
    
    accuracy_tl, _ = classifier_tl.evaluate_model(X_test, y_test)
    
    # Save transfer learning model
    classifier_tl.save_model('financial_doc_transfer_model.h5')
    
    # Compare results
    print("\n" + "="*50)
    print("FINAL COMPARISON")
    print("="*50)
    print(f"Custom CNN Accuracy: {accuracy_cnn:.4f}")
    print(f"Transfer Learning Accuracy: {accuracy_tl:.4f}")
    
    if accuracy_tl > accuracy_cnn:
        print("Transfer Learning model performed better!")
        best_model = classifier_tl
    else:
        print("Custom CNN model performed better!")
        best_model = classifier
    
    # Example prediction (if you have a real image)
    # predicted_class, confidence = best_model.predict_document('path/to/test/image.jpg')
    # print(f"Predicted: {predicted_class} (Confidence: {confidence:.4f})")

if __name__ == "__main__":
    main()