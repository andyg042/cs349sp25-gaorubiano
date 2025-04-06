# imports
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
import seaborn as sns

import kagglehub
from sklearn.model_selection import train_test_split

# Download latest version
dataset_dir = kagglehub.dataset_download("mehradaria/leukemia")
dataset_dir

class_names = ['Benign', 'Pre', 'Pro', 'Early']

images = []
image_vectors = []  # For storing image vectors
labels = []

for class_name in class_names:
    class_dir = os.path.join(dataset_dir, "Segmented", class_name)
    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)

        img = Image.open(img_path)

        # Resize to consistent dimensions if needed
        img_resized = img.resize((224, 224))  # Common size for many models

        # Convert to numpy array
        img_array = np.array(img_resized)

        # Normalize pixel values to range 0-1
        img_array = img_array / 255.0

        # Flatten the image to a 1D vector if needed
        # (for traditional ML algorithms like SVM, Random Forest)
        img_vector = img_array.flatten()

        # Store original image and vector
        images.append(img)
        image_vectors.append(img_vector)
        labels.append(class_name)

# Convert lists to numpy arrays for machine learning
image_vectors = np.array(image_vectors)
labels = np.array(labels)

print(f"Image vector shape: {image_vectors.shape}")

import sklearn.model_selection

# First item in tuple contains image
# Second item is the label
train_images, test_images = train_test_split((image_vectors, labels), test_size=0.2, random_state=42)


import tensorflow as tf

from tensorflow.keras import datasets, layers, models

model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(10))

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

history = model.fit(train_images[0], train_images[1], epochs=10,
                    validation_data=(test_images[0], test_images[1]))