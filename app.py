# app.py
# Version 1.1 - Forcing a fresh deployment on Streamlit Cloud

import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import json
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="centered"
)

# --- Constants ---
CONFIDENCE_THRESHOLD = 0.50 # 50% confidence

# --- Model and Class Names Loading ---
@st.cache_resource
def load_animal_model():
    """Loads the pre-trained Keras model for animal classification."""
    try:
        model = load_model('animal_model.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_class_names():
    """Loads the class names from the JSON file."""
    try:
        with open('class_names.json', 'r') as f:
            class_names = json.load(f)
        return class_names
    except Exception as e:
        st.error(f"Error loading class names: {e}")
        return []

# Load the resources
model = load_animal_model()
class_names = load_class_names()


# --- Image Preprocessing Function ---
def preprocess_image(image):
    """
    Preprocesses the uploaded image to the required format for the model.
    """
    # --- THIS IS THE ROBUST FIX ---
    # Step 1: Ensure the image is in RGB format (3 channels).
    # This is the most critical step to prevent the shape mismatch error.
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    # Step 2: Resize the image to the size the model expects.
    image = image.resize((224, 224))

    # Step 3: Convert the image to a NumPy array.
    image_array = np.array(image)

    # Step 4: Add a batch dimension for the model.
    image_array = np.expand_dims(image_array, axis=0)
    
    return image_array

# --- Main Application ---
st.title("🐾 What's That Animal?")
st.write("Let's identify animals from your photos! Upload an image and our AI will do its best to classify it.")

# File uploader widget
uploaded_file = st.file_uploader("Upload an animal picture here...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    st.image(image, caption='Your Uploaded Image.', use_container_width=True)
    
    if model is not None and class_names:
        with st.spinner('Our AI is thinking... 🤔'):
            processed_image = preprocess_image(image)
            prediction = model.predict(processed_image)

            top_k = 3
            top_indices = np.argsort(prediction[0])[-top_k:][::-1]
            
            top_predictions = [
                (class_names[i], prediction[0][i]) for i in top_indices
            ]

            st.write("") # Spacer
            
            top_label, top_confidence = top_predictions[0]

            if top_confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"**Hmm, I'm not very sure...**\n\n"
                    f"My best guess is **{top_label.capitalize()}** with only "
                    f"`{top_confidence:.2%}` confidence. Try a clearer picture or a different animal!"
                )
            else:
                st.subheader(f"I'm pretty sure it's a {top_label.capitalize()}!")
                st.write("Here are the top 3 possibilities I considered:")

                # Display the results as a vertical list
                for label, conf in top_predictions:
                    st.write(f"- **{label.capitalize()}**: {conf:.2%}")

    else:
        st.error("Model or class names could not be loaded. Cannot make a prediction.")

# --- Sidebar ---
st.sidebar.header("About this App")
st.sidebar.info(
    "This app uses a deep learning model (EfficientNetB0) to classify animal images. "
    "It's a fun demonstration of how AI can 'see' and understand pictures."
)
