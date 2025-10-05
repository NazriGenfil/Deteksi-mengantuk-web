import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque
import base64, io, time, wave, struct, math

# ================= CONFIG =================
MODEL_PATH = "best_model.keras"
SEQ_LEN = 16
IMG_SIZE = (224, 224)
THRESHOLD = 0.5
SMOOTH_K = 8

# Alarm config
ALARM_FREQ_HZ   = 1000
ALARM_DURATION  = 0.5
ALARM_COOLDOWN  = 2.0
ALARM_SUSTAIN_N = 3
# ==========================================

# ==== STYLING ====
st.set_page_config(page_title="Driver Drowsiness Detection", layout="wide")
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {display: none;}
        [data-testid="stAppViewContainer"] {
            background-color: #000;
            padding: 0 !important;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 0rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }
        button[kind="primary"] {
            background-color: #FFD700;
            color: black;
            font-weight: bold;
            border-radius: 10px;
            height: 3rem;
        }
        h1, p, .label {color: yellow;}
        .status-box {
            font-weight: bold;
            font-size: 1.2rem;
            color: yellow;
            margin-bottom: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("<h1 style='text-align:center;'>🚗 Driver Drowsiness Detection</h1>", unsafe_allow_html=True)

# ---- Session state setup ----
if "running" not in st.session_state:
    st.session_state.running = False
if "last_alarm_ts" not in st.session_state:
    st.session_state.last_alarm_ts = 0.0
if "above_thr_streak" not in st.session_state:
    st.session_state.above_thr_streak = 0

# ---- Alarm helpers ----
def synth_beep_wav(freq_hz=1000, duration_sec=0.5, sample_rate=16000, volume=0.4) -> bytes:
    n_samples = int(duration_sec * sample_rate)
    buff = io.BytesIO()
    with wave.open(buff, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            sample = volume * math.sin(2 * math.pi * freq_hz * (i / sample_rate))
            wf.writeframes(struct.pack('<h', int(max(-1, min(1, sample)) * 32767)))
    return buff.getvalue()

ALARM_WAV_BYTES = synth_beep_wav(ALARM_FREQ_HZ, ALARM_DURATION)

def play_alarm():
    b64 = base64.b64encode(ALARM_WAV_BYTES).decode('ascii')
    st.markdown(
        f"""
        <audio autoplay style="display:none">
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>
        """,
        unsafe_allow_html=True
    )

def maybe_trigger_alarm():
    now = time.time()
    if now - st.session_state.last_alarm_ts >= ALARM_COOLDOWN:
        play_alarm()
        st.session_state.last_alarm_ts = now

# ---- Load model ----
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model

model = load_model()

# ---- Mediapipe Face Detection ----
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(min_detection_confidence=0.5)

# ---- Inference helpers ----
def preprocess_frame(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return img

def predict_clip(frames):
    X = np.array(frames, dtype="float32")
    X = np.expand_dims(X, axis=0)
    preds = model.predict(X, verbose=0)
    if isinstance(preds, dict):
        p = preds.get("y_main", list(preds.values())[0])
    else:
        p = preds
    return float(np.ravel(p)[0])

# ---- UI ----
status_box = st.markdown('<div class="status-box">Status: Menunggu wajah...</div>', unsafe_allow_html=True)
stframe = st.empty()

# Tombol START / STOP
col_center = st.columns([3, 1, 3])[1]
with col_center:
    start = st.button("▶️ Start Detecting", type="primary", use_container_width=True)

stop_placeholder = st.empty()

if start:
    st.session_state.running = True

# ---- MAIN LOOP ----
if st.session_state.running:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    frames = deque(maxlen=SEQ_LEN)
    smooth = deque(maxlen=SMOOTH_K)

    stop_btn = stop_placeholder.button("⏹ Stop Detecting", key="stop_btn", use_container_width=True)

    while st.session_state.running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠️ Kamera tidak terdeteksi atau izin belum diberikan.")
            st.session_state.running = False
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_detection.process(rgb)

        avg_score = None
        if result.detections:
            for det in result.detections:
                bboxC = det.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                x, y = int(bboxC.xmin * iw), int(bboxC.ymin * ih)
                w, h = int(bboxC.width * iw), int(bboxC.height * ih)
                x, y = max(0, x), max(0, y)
                x2, y2 = min(iw, x + w), min(ih, y + h)
                roi = frame[y:y2, x:x2]
                if roi.size == 0:
                    continue

                roi = preprocess_frame(roi)
                frames.append(roi)

                if len(frames) == SEQ_LEN:
                    score = predict_clip(list(frames))
                    smooth.append(score)
                    avg_score = float(np.mean(smooth))
                    is_drowsy = avg_score > THRESHOLD

                    if is_drowsy:
                        st.session_state.above_thr_streak += 1
                    else:
                        st.session_state.above_thr_streak = 0

                    label = "Drowsy!" if is_drowsy else "Alert"
                    color = (0, 0, 255) if is_drowsy else (0, 255, 0)
                    cv2.rectangle(frame, (x, y), (x2, y2), color, 3)
                    cv2.putText(frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                    if st.session_state.above_thr_streak >= ALARM_SUSTAIN_N:
                        maybe_trigger_alarm()

        if avg_score is not None:
            status_text = "Drowsy! 🔔" if avg_score > THRESHOLD else "Alert ✅"
            status_box.markdown(f'<div class="status-box">Status: {status_text}</div>', unsafe_allow_html=True)
        else:
            status_box.markdown('<div class="status-box">Status: Menunggu wajah...</div>', unsafe_allow_html=True)

        stframe.image(frame, channels="BGR", use_container_width=True)

        if stop_btn:
            st.session_state.running = False
            break

    cap.release()
    stop_placeholder.empty()
    st.success("✅ Detection stopped.")
