import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# 1. Setup Paths
# Based on your screenshot: Train -> Train -> [Female/Male]
base_dir = 'Train/Train'

# 2. Data Augmentation (Essential for small datasets)
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # 20% for testing
)

# 3. Load Images
train_data = datagen.flow_from_directory(
    base_dir,
    target_size=(48, 48), # Matches the 48x48 logic in main.py
    batch_size=32,
    color_mode='grayscale',
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    base_dir,
    target_size=(48, 48),
    batch_size=32,
    color_mode='grayscale',
    class_mode='binary',
    subset='validation'
)

# 4. Build the CNN
model = models.Sequential([
    layers.Input(shape=(48, 48, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid') # Binary: 0 or 1
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 5. Train
print("Starting training...")
model.fit(train_data, validation_data=val_data, epochs=15)

# 6. Save the 'Brain'
model.save('gender_model.h5')
print("✅ Training Complete. gender_model.h5 created.")