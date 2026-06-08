import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ------------------------------
# Fire Detection Streamlit App
# ------------------------------

st.set_page_config(page_title="Fire Detection App", layout="wide")
st.title("🔥 Fire Detection App")

# Upload image
uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded_file:
    # Open image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Load YOLO model
    @st.cache_resource  # cache the model so it loads only once
    def load_model():
        return YOLO("runs/detect/train3/weights/best.pt")

    model = load_model()

    # Run prediction
    with st.spinner("Detecting fire..."):
        results = model(np.array(image))  # convert PIL to numpy array

    # Get image with bounding boxes drawn
    results_image = results[0].plot()  # returns numpy array
    st.image(results_image, caption="Predictions", use_column_width=True)

    # Show detected boxes info
    if results[0].boxes:
        st.subheader("Detected Objects")
        for box in results[0].boxes.data.tolist():
            # box format: [x1, y1, x2, y2, confidence, class]
            x1, y1, x2, y2, conf, cls = box
            st.write(f"Class: {model.names[int(cls)]}, Confidence: {conf:.2f}, Box: [{int(x1)},{int(y1)},{int(x2)},{int(y2)}]")
    else:
        st.info("No fire detected in this image.")
