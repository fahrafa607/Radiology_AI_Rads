import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

IMG_SIZE = 300  # from the Kaggle notebook!!

# ==============================
# MODEL INFO
# ==============================
MODELS = {
    "Brain Scan": {
        "path": "models/brain_model.h5",
        "labels": ["glioma", "meningioma", "no_tumor", "pituitary"],
        "stats": """
### Brain Model Statistics  
- Classes: **Glioma, Meningioma, No Tumor, Pituitary**  
- Accuracy: **90-96%**
"""
    },

    "Chest X-Ray": {
        "path": "models/chest_model.h5",
        "labels": ["normal", "pneumonia", "tuberculosis"],
        "stats": """
### Chest Model Statistics  
- Classes: **Pneumonia, Tuberculosis**  
- Accuracy: **85-90%**
"""
    },

    "Breast Scan": {
        "path": "models/breast_model.h5",
        "labels": ["benign", "malignant", "normal"],
        "stats": """
### Future Update: Breast Cancer Model
Coming Soon!
"""
    }
}

@st.cache_resource
def load_selected_model(model_path):
    return load_model(model_path)


# =============== GRAD-CAM FOR CNN ===============

def generate_gradcam(model, img_path):
    img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0

    preds = model.predict(x)
    pred_idx = np.argmax(preds[0])

    # find last conv layer
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds_full = grad_model(x)
        loss = preds_full[:, pred_idx]

    grads = tape.gradient(loss, conv_out)[0]
    conv_out = conv_out[0]

    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam = np.zeros(conv_out.shape[:2])

    for i, w in enumerate(weights):
        cam += w * conv_out[..., i]

    cam = np.maximum(cam, 0)
    cam /= cam.max() + 1e-8

    heatmap = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    original = cv2.imread(img_path)
    original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    return preds[0], overlay


# ==============================
# STREAMLIT UI
# ==============================
st.title("RADS – Medical Imaging AI System")

scan_type = st.selectbox("Choose Scan Type:", MODELS.keys())

# Show statistical info BEFORE uploading
st.markdown(MODELS[scan_type]["stats"])

uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded:
    # save
    img_path = "temp.jpg"
    with open(img_path, "wb") as f:
        f.write(uploaded.getbuffer())

    st.image(img_path, width=250)

    # load model
    model = load_selected_model(MODELS[scan_type]["path"])
    labels = MODELS[scan_type]["labels"]

    # Predict
    img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0

    preds = model.predict(x)[0]

    pred_label = labels[np.argmax(preds)]
    conf = float(np.max(preds)) * 100

    st.subheader(f"Prediction: **{pred_label}**")
    st.write(f"Confidence: **{conf:.2f}%**")

    # Grad-CAM only for brain
    if scan_type == "Brain Scan":
        _, heatmap = generate_gradcam(model, img_path)
        st.image(heatmap, caption="Heatmap (Grad-CAM)", width=300)
