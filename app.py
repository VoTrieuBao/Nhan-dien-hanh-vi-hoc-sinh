import os
import cv2
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout

# Cấu hình giao diện trang web
st.set_page_config(
    page_title="Hệ thống Nhận diện Hành vi Học sinh",
    page_icon="🎓",
    layout="wide"
)

# Khởi tạo tham số cấu hình
SEQUENCE_LENGTH = 16
IMG_SIZE = (64, 64)
CLASSES = ['Noi_chuyen', 'Tap_trung', 'Ngu_gat', 'Dien_thoai']
MODEL_PATH = "model_video_4hanhvi.h5"

LABEL_DISPLAY_MAP = {
    'Noi_chuyen': 'Nói chuyện riêng',
    'Tap_trung': 'Tập trung học tập',
    'Ngu_gat': 'Ngủ gật / Mất tập trung',
    'Dien_thoai': 'Sử dụng điện thoại'
}

# Hàm khởi tạo kiến trúc Multi-label LRCN
@st.cache_resource
def load_action_model():
    model = Sequential([
        TimeDistributed(Conv2D(16, (3, 3), activation='relu'), input_shape=(SEQUENCE_LENGTH, IMG_SIZE[0], IMG_SIZE[1], 3)),
        TimeDistributed(MaxPooling2D(pool_size=(2, 2))),
        
        TimeDistributed(Conv2D(32, (3, 3), activation='relu')),
        TimeDistributed(MaxPooling2D(pool_size=(2, 2))),
        
        TimeDistributed(Flatten()),
        
        LSTM(32, return_sequences=False),
        
        Dense(32, activation='relu'),
        Dropout(0.3),
        
        # Sigmoid: Đánh giá xác suất độc lập cho từng hành vi
        Dense(len(CLASSES), activation='sigmoid')
    ])
    
    if os.path.exists(MODEL_PATH):
        model.load_weights(MODEL_PATH)
        return model, True
    return None, False

# Hàm trích xuất 16 khung hình từ video tải lên
def extract_frames_from_video(video_path, sequence_length=16, img_size=(64, 64)):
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

# ==============================================================================
# GIAO DIỆN STREAMLIT
# ==============================================================================
st.title("🎓 Hệ thống Nhận diện Hành vi Học sinh qua Video")
st.markdown("Hệ thống phân tích hành vi lớp học ứng dụng mô hình học sâu **Multi-label LRCN** (Spatio-Temporal Deep Learning).")

# Thanh điều khiển Sidebar
st.sidebar.header("⚙️ Cấu hình hệ thống")
threshold_slider = st.sidebar.slider(
    "Ngưỡng tin cậy cảnh báo (%)",
    min_value=10,
    max_value=90,
    value=40,
    step=5,
    help="Hành vi có xác suất lớn hơn hoặc bằng ngưỡng này sẽ kích hoạt cảnh báo."
)
confidence_threshold = threshold_slider / 100.0

model, is_loaded = load_action_model()
if is_loaded:
    st.sidebar.success("✅ Đã nạp thành công mô hình (4 hành vi - Multi-label)!")
else:
    st.sidebar.error(f"❌ Không tìm thấy tệp trọng số `{MODEL_PATH}`!")

# Khu vực tải tệp
uploaded_file = st.file_uploader("Chọn video phòng học cần kiểm tra (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None and is_loaded:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("🎬 Video kiểm tra")
        st.video(video_path)

    with col2:
        st.subheader("📊 Kết quả phân tích đa hành vi")
        with st.spinner("Đang trích xuất chuỗi khung hình và phân tích mô hình..."):
            frames_tensor = extract_frames_from_video(video_path, SEQUENCE_LENGTH, IMG_SIZE)
            
            if frames_tensor is not None:
                # Dự báo xác suất độc lập qua Sigmoid
                input_data = np.expand_dims(frames_tensor, axis=0)
                predictions = model.predict(input_data)[0]

                # Lọc danh sách hành vi vượt ngưỡng
                detected_actions = []
                for idx, prob in enumerate(predictions):
                    if prob >= confidence_threshold:
                        detected_actions.append((LABEL_DISPLAY_MAP[CLASSES[idx]], prob * 100))

                # Hiển thị cảnh báo
                if len(detected_actions) > 1:
                    warning_text = "\n".join([f"- **{name}**: `{conf:.1f}%`" for name, conf in detected_actions])
                    st.warning(f"⚠️ **Phát hiện đồng thời nhiều hành vi vượt ngưỡng ({threshold_slider}%):**\n\n{warning_text}")
                elif len(detected_actions) == 1:
                    st.warning(f"⚠️ **Cảnh báo hành vi:** **{detected_actions[0][0]}** (`{detected_actions[0][1]:.1f}%`)")
                else:
                    st.success("✅ **Trạng thái:** Không phát hiện hành vi vi phạm vượt ngưỡng tin cậy.")

                # Thanh tiến trình chi tiết từng hành vi
                st.markdown("---")
                st.write("**Xác suất độc lập từng hành vi:**")
                for idx, class_name in enumerate(CLASSES):
                    prob = float(predictions[idx])
                    label_vn = LABEL_DISPLAY_MAP[class_name]
                    st.write(f"• {label_vn}: **{prob * 100:.1f}%**")
                    st.progress(min(max(prob, 0.0), 1.0))
            else:
                st.error("Không thể đọc được các khung hình từ video!")
