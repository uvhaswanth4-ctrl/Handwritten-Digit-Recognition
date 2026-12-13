
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from streamlit_drawable_canvas import st_canvas

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Load trained model
model = tf.keras.models.load_model("digit_model.keras")

# Application title
st.title("Handwritten Digit Recognition")
st.write("Draw a digit between 0 and 9.")

# Drawing canvas
canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 1)",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key="canvas"
)

# Prediction button
if st.button("Predict Digit"):

    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")

    else:
        try:
            img = canvas_result.image_data.astype(np.uint8)

            gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

            resized = cv2.resize(gray, (28, 28))

            normalized = resized.astype("float32") / 255.0

            input_image = normalized.reshape(1, 28, 28, 1)

            prediction = model.predict(input_image, verbose=0)

            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            st.success(f"Predicted Digit: {digit}")
            st.write(f"Confidence: {confidence:.2f}%")

        except Exception as e:
            st.error(f"Prediction Error: {e}")
