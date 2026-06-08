import streamlit as st
import cv2
import time
import tempfile
import numpy as np
from ultralytics import YOLO

# ================= CONFIG =================
MODEL_PATH = "runs/detect/runs/detect/yolo11_preproc/weights/best.pt"
CONF_THRES = 0.25
IMG_SIZE = 640
# =========================================

st.set_page_config(page_title="YOLO Video Detection", layout="wide")
st.title("🎥 YOLO Video Detection (with FPS)")

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

uploaded_video = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)

col1, col2 = st.columns(2)
start_btn = col1.button("▶ Start Detection")
stop_placeholder = col2.empty()

frame_container = st.empty()
stats_container = st.empty()

if uploaded_video and start_btn:
    # Save uploaded video to temp file
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        st.error("❌ Failed to open video")
        st.stop()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    st.info(f"📼 Video FPS: {video_fps:.2f} | Total frames: {total_frames}")

    frame_count = 0
    fps_list = []
    stop = False

    stop_btn = stop_placeholder.button("⏹ Stop")

    while cap.isOpened():
        if stop_btn:
            break

        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # YOLO inference
        results = model.predict(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            verbose=False
        )[0]

        annotated = results.plot()

        end_time = time.time()
        frame_time = end_time - start_time
        fps = 1.0 / frame_time if frame_time > 0 else 0
        fps_list.append(fps)

        frame_count += 1

        # Display frame
        frame_container.image(
            annotated,
            channels="BGR",
            use_container_width=True
        )

        # Stats
        stats_container.markdown(
            f"""
            **Frame:** {frame_count}  
            **Instant FPS:** {fps:.2f}  
            **Average FPS:** {np.mean(fps_list):.2f}
            """
        )

    cap.release()
    st.success("✅ Finished processing video")
