import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():
    model = MobileNetV2(weights='imagenet')
    return model

def preprocess_image(image):
    image = np.array(image)
    # Ensure image is in RGB format (OpenCV handles arrays as RGB when converted from PIL)
    image = cv2.resize(image, (224, 224))
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image

def classify_image(image, model):
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_res = decode_predictions(predictions, top=3)[0]
        return decoded_res  # <-- FIX: Added the missing return statement
    except Exception as e:
        st.error(f"Error during classifying your image: {e}")
        return None
    
def main():
    st.set_page_config(page_title="Image Classification", page_icon=":picture:", layout="centered")

    st.title("Image Classification")
    st.write("Upload an image to classify using AI") 

    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # FIX: Keep widget display separate from the data variable
        st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
        
        btn = st.button("Classify Image")

        if btn:
            with st.spinner("Analyzing Image..."):
                pil_image = Image.open(uploaded_file)
                predictions = classify_image(pil_image, model)
                
                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        st.write(f"**{label.replace('_', ' ').title()}**: {score:.2%}")
                else:
                    st.warning("No predictions returned.")

if __name__ == "__main__":
    main()