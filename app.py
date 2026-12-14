
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from streamlit_drawable_canvas import st_canvas

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F5F8FC;
}

.main-title {
    text-align: center;
    color: #173B67;
    font-size: 34px;
    font-weight: 700;
}

.subtitle {
    text-align: center;
    color: #64748B;
    font-size: 16px;
}

.result-card {
    background-color: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCE5F0;
    text-align: center;
    margin-top: 15px;
}

.result-digit {
    font-size: 65px;
    font-weight: bold;
    color: #2563EB;
}

div.stButton > button {
    border-radius: 10px;
    height: 45px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_model.keras")

model = load_model()

# ---------------- TITLE ----------------

st.markdown(
    '<div class="main-title">🔢 Handwritten Digit Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Draw a digit from 0 to 9 and let AI recognize it.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- DRAWING CANVAS ----------------

st.subheader("✏️ Draw Your Digit")

st.write("Use your mouse or touchscreen to draw inside the white canvas.")

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    width=280,
    height=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key=f"canvas_{st.session_state.canvas_key}"
)

# ---------------- PREPROCESSING ----------------

def preprocess_image(image):

    img = image.astype(np.uint8)

    # Convert RGBA to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

    # Invert: MNIST uses white digits on a black background
    inverted = 255 - gray

    # Remove faint background noise
    _, threshold = cv2.threshold(
        inverted, 30, 255, cv2.THRESH_BINARY
    )

    # Find the digit boundaries
    points = cv2.findNonZero(threshold)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    digit = threshold[y:y+h, x:x+w]

    # Resize while maintaining aspect ratio
    scale = 20 / max(w, h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        digit,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Place digit in the center of a 28x28 image
    final_image = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    final_image[
        y_offset:y_offset+new_h,
        x_offset:x_offset+new_w
    ] = resized

    # Normalize and reshape
    normalized = final_image.astype("float32") / 255.0

    return normalized.reshape(1, 28, 28, 1)

# ---------------- BUTTONS ----------------

col1, col2 = st.columns(2)

with col1:
    predict_button = st.button(
        "🔍 Predict Digit",
        use_container_width=True,
        type="primary"
    )

with col2:
    clear_button = st.button(
        "🗑️ Clear Canvas",
        use_container_width=True
    )

# ---------------- CLEAR CANVAS ----------------

if clear_button:
    st.session_state.canvas_key += 1
    st.session_state.prediction = None
    st.rerun()

# ---------------- PREDICTION ----------------

if predict_button:

    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")

    else:
        processed_image = preprocess_image(
            canvas_result.image_data
        )

        if processed_image is None:
            st.warning("Please draw a digit before predicting.")

        else:
            prediction = model.predict(
                processed_image,
                verbose=0
            )

            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            st.session_state.prediction = {
                "digit": digit,
                "confidence": confidence
            }

            st.session_state.history.insert(
                0,
                {
                    "Digit": digit,
                    "Confidence": f"{confidence:.2f}%"
                }
            )

# ---------------- DISPLAY RESULT ----------------

if st.session_state.prediction is not None:

    digit = st.session_state.prediction["digit"]
    confidence = st.session_state.prediction["confidence"]

    st.divider()

    st.subheader("🎯 Prediction Result")

    st.markdown(
        f"""
        <div class="result-card">
            <p style="color:#64748B;">Predicted Digit</p>
            <div class="result-digit">{digit}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("**Prediction Confidence**")

    st.progress(confidence / 100)

    st.write(f"Confidence: **{confidence:.2f}%**")

# ---------------- PREDICTION HISTORY ----------------

if st.session_state.history:

    st.divider()

    st.subheader("📊 Prediction History")

    st.dataframe(
        st.session_state.history,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.session_state.prediction = None
        st.rerun()

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center style='color:#64748B;'>"
    "Built using Python • TensorFlow • CNN • Streamlit"
    "</center>",
    unsafe_allow_html=True
)
