
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# 1. Configure page
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# 2. Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_model.keras")

model = load_model()

# 3. Application heading
st.title("Handwritten Digit Recognition")
st.write("Draw a digit between 0 and 9.")

# 4. Drawing canvas
canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 1)",
    stroke_width=15,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="digit_canvas"
)

# 5. Prediction button
if st.button("Predict Digit"):

    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")

    else:
        try:
            # Convert canvas data to image
            img = canvas_result.image_data.astype(np.uint8)

            # Convert RGBA image to grayscale
            gray = Image.fromarray(img).convert("L")

            # Resize to MNIST dimensions
            resized = gray.resize((28, 28))

            # Convert to NumPy array
            image_array = np.array(resized).astype("float32")

            # Normalize pixel values
            image_array = image_array / 255.0

            # Reshape for CNN
            input_image = image_array.reshape(1, 28, 28, 1)

            # Predict digit
            prediction = model.predict(input_image, verbose=0)

            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            # Display prediction
            st.success(f"Predicted Digit: {digit}")
            st.write(f"Confidence: {confidence:.2f}%")

        except Exception as e:
            st.error(f"Prediction Error: {e}")
