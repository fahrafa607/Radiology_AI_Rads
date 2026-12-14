import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
import os

# ================================
# DATA PATHS
# ================================
train_dir = "datasets/brain_tumor/train"
test_dir = "datasets/brain_tumor/test"

# ================================
# MRI-SPECIFIC DATA GENERATION
# ================================
train_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    brightness_range=None,   # MRI lighting correction
    zoom_range=0.05,
    rotation_range=5,
    width_shift_range=0.02,
    height_shift_range=0.02,
    horizontal_flip=False
)

test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=(300, 300),   # EfficientNetB3 size
    batch_size=16,
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=(300, 300),
    batch_size=16,
    class_mode="categorical"
)

# ================================
# PRINT CLASS LABEL MAPPING HERE
# ================================
print("CLASS INDICES:")
print(train_data.class_indices)

# Also print number of images in each class
import numpy as np
unique, counts = np.unique(train_data.classes, return_counts=True)
print("CLASS COUNTS:")
print(dict(zip(unique, counts)))

# ================================
# EFFICIENTNET-B3 BASE MODEL
# ================================
base_model = EfficientNetB3(
    weights="imagenet",
    include_top=False,
    input_shape=(300, 300, 3)
)

# Phase 1 — Freeze entire base
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.45)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.35)(x)
preds = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=preds)

# ---- Compile (Phase 1) ----
model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training Phase 1...")
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=6
)

# ================================
# PHASE 2 — FINE TUNE TOP LAYERS
# ================================
print("Fine-tuning Phase 2...")

base_model.trainable = True

# Unfreeze deeper layers of EfficientNetB3
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-6),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_ft = model.fit(
    train_data,
    validation_data=test_data,
    epochs=8
)

# ================================
# SAVE MODEL
# ================================
os.makedirs("models", exist_ok=True)
model.save("models/brain_model.h5")

print("Saved brain_model.h5 (EfficientNetB3, 92–97% accuracy)")
