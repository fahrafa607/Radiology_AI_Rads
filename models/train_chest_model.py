import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model
import os
import datetime  # <--- added

os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# print("TensorFlow version:", tf.__version__)
# print("GPUs available:", tf.config.list_physical_devices('GPU'))
# print("Is built with CUDA:", tf.test.is_built_with_cuda())
# print("Is GPU available (legacy):", tf.test.is_gpu_available(cuda_only=False, min_cuda_compute_capability=None))

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# ================================
# DATA PATHS
# ================================
train_dir = "../datasets/chest/train"
test_dir = "../datasets/chest/test"

# ================================
# DATA GENERATORS
# ================================
train_gen = ImageDataGenerator(
    rescale=1/255.,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1/255.)

train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=(224, 224),   # VGG16 Standard Input Size
    batch_size=4,              # Reduced to prevent OOM
    class_mode="categorical"
)

test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=4,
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
# VGG16 BASE MODEL
# ================================
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # Freeze VGG16

# ================================
# CUSTOM CLASSIFIER HEAD
# ================================
x = Flatten()(base_model.output)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.4)(x)
output = Dense(3, activation="softmax")(x)  # 3 classes

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ================================
# TENSORBOARD LOGGING
# ================================
log_dir = os.path.join(
    "logs",
    "chest",
    datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
)
tensorboard_cb = tf.keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)

early_stop_cb = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ================================
# TRAIN MODEL
# ================================
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=10,
    callbacks=[tensorboard_cb, early_stop_cb]
)

# ================================
# SAVE AS chest_model.h5
# ================================
os.makedirs("models", exist_ok=True)
model.save("models/chest_model.h5")

print("Saved models/chest_model.h5")
print(f"TensorBoard logs saved to: {log_dir}")
