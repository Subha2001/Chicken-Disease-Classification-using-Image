import numpy as np
import tensorflow as tf
import os

class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename

    def predict(self):
        model = tf.keras.models.load_model(os.path.join("model", "model.h5")) # Load the pre-trained model
        test_image = tf.keras.utils.load_img(self.filename, target_size=(224, 224)) # Load and resize the image
        test_image = tf.keras.utils.img_to_array(test_image) # Convert image to array
        test_image = np.expand_dims(test_image, axis=0) # Expand dimensions to match model input
        result = np.argmax(model.predict(test_image), axis=1) # Get prediction
        return [{"image": "Healthy" if result[0] == 1 else "Coccidiosis"}] # Map prediction to labelss