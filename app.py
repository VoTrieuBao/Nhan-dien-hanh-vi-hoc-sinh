import os
import cv2
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, GlobalAveragePooling2D, LSTM, Dense, Dropout, BatchNormalization

# Cấu hình trang web
st.set_page_config(page_title="Nhận Diện Hành Vi Học Sinh", page_icon="🎓", layout="wide")

# Tham số mô hình
SEQUENCE_LENGTH = 16
IMG_SIZE = (80, 80)
CLASSES = ['Noi_chuyen', 'Tap_trung', 'Ngu_gat', 'Dien_thoai']
MODEL_PATH = "model_video_4hanhvi.weights.h5"

LABEL_DISPLAY_MAP = {
    'Noi_chuyen': 'Nói chuyện riêng',
    'Tap_trung': 'Tập trung học tập',
    'Ngu_gat': 'Ngủ gật / Mất tập trung',
    'Dien_thoai': 'Sử dụng điện thoại'
}

@st.cache_resource
def load_action_model():
    model = Sequential([
        # Khối CNN 1
        TimeDistributed(Conv2D(16, (3, 3), padding='same', activation='relu'), input_shape=(SEQUENCE_LENGTH, IMG_SIZE[0], IMG_SIZE[1], 3)),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D(pool_size=(2, 2))),
        
        # Khối CNN 2
        TimeDistributed(Conv2D(32, (3, 3), padding='same', activation='relu')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D(pool_size=(2, 2))),
        
        # Khối CNN 3
        TimeDistributed(Conv2D(64, (3, 3), padding='same', activation='relu')),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling2D(pool_size=(2, 2))),
        
        # Gom đặc trưng & LSTM
        TimeDistributed(GlobalAveragePooling2D()),
        LSTM(64, return_sequences=False),
        
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(len(CLASSES), activation='sigmoid')
    ])
    
    if os.path.exists(MODEL_PATH):
        model.load_weights(MODEL_PATH)
        return model, True
    return None, False

def extract_video_frames(video_path, sequence_length=16, img_size=(80, 80)):
    frames = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        return None
    
    indices = np.linspace(0, max(0, total_frames - 1), sequence_length, dtype=int)
    current_frame = 0
    frame_dict = {}
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if current_frame in indices:
            frame_dict[current_frame] = frame
        current_frame += 1
    cap.release()
    
    for idx in indices:
        if idx in frame_dict:
            img = frame_dict[idx]
        else:
            img = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
            
        img = cv2.resize(img, img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img / 255.0)
        
    return np.array(frames)

# ==================== GIAO DIỆN CHÍNH ====================
st.title("🎓 Hệ Thống Nhận Diện Hành Vi Học Sinh")
st.write("Mô hình AI Multi-label LRCN (CNN + LSTM) phát hiện đồng thời nhiều hành vi học đường.")

# Nạp model
model, loaded = load_action_model()
if not loaded:
    st.error(f"❌ Không tìm thấy tệp `{MODEL_PATH}` trên GitHub!")
    st.stop()

# Cài đặt Sidebar
st.sidebar.header("⚙️ Cài đặt phân tích")
confidence_threshold = st.sidebar.slider(
    "Ngưỡng tin cậy nhận diện (%)",
    min_value=10,
    max_value=90,
    value=40,
    step=5
) / 100.0

uploaded_file = st.file_uploader("Tải lên video lớp học (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📹 Video đầu vào")
        st.video(uploaded_file)
        
    with col2:
        st.subheader("📊 Kết quả phân tích")
        with st.spinner("Đang trích xuất 16 khung hình và dự đoán..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
                tfile.write(uploaded_file.read())
                temp_video_path = tfile.name
            
            frames_tensor = extract_video_frames(temp_video_path, SEQUENCE_LENGTH, IMG_SIZE)
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            
            if frames_tensor is not None:
                # Dự đoán xác suất
                input_tensor = np.expand_dims(frames_tensor, axis=0)
                predictions = model.predict(input_tensor)[0]
                
                # Hiển thị thanh đo xác suất từng nhãn
                st.write("**Xác suất từng hành vi:**")
                for idx, class_name in enumerate(CLASSES):
                    prob = float(predictions[idx])
                    label_vn = LABEL_DISPLAY_MAP.get(class_name, class_name)
                    st.progress(prob, text=f"{label_vn}: {prob*100:.1f}%")
                
                # Lọc các hành vi vượt ngưỡng
                detected_actions = [
                    (LABEL_DISPLAY_MAP[CLASSES[idx]], float(predictions[idx]) * 100)
                    for idx, prob in enumerate(predictions)
                    if prob >= confidence_threshold
                ]
                
                st.divider()
                if detected_actions:
                    st.success("🎯 **Hành vi được phát hiện:**")
                    for act_name, conf in detected_actions:
                        st.markdown(f"- **{act_name}** (Độ tin cậy: `{conf:.1f}%`)")
                else:
                    st.warning(f"⚠️ Chưa có hành vi nào vượt qua ngưỡng tin cậy {int(confidence_threshold*100)}%.")
