import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from tensorflow.keras.models import load_model

# Cấu hình trang
st.set_page_config(
    page_title="Nhận diện Hành vi Học sinh qua Video",
    page_icon="🎓",
    layout="wide"
)

IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
SEQUENCE_LENGTH = 16

# Nạp nhãn và mô hình
@st.cache_resource
def load_action_model():
    model = load_model("model_video_3hanhvi.h5")
    with open("labels_video.txt", "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines()]
    return model, labels

# Hàm trích xuất 16 khung hình từ video
def extract_frames_from_video(video_path):
    frames_list = []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_interval = max(int(total_frames / SEQUENCE_LENGTH), 1)

    for i in range(SEQUENCE_LENGTH):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip_interval)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        frame = frame / 255.0
        frames_list.append(frame)
    cap.release()
    
    while len(frames_list) < SEQUENCE_LENGTH:
        frames_list.append(np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3)))
    return np.array(frames_list)

# Giao diện chính
st.title("🎓 HỆ THỐNG NHẬN DIỆN HÀNH VI HỌC SINH QUA VIDEO")
st.markdown("### Trường THCS Thị trấn Long Thành - Luận văn Thạc sĩ CNTT")

# Sidebar
st.sidebar.header("⚙️ Cấu hình hệ thống")
confidence_threshold = st.sidebar.slider("Ngưỡng độ tin cậy cảnh báo (%)", min_value=50, max_value=95, value=70, step=5)

try:
    model, labels = load_action_model()
    st.sidebar.success("✅ Đã nạp mô hình Video LRCN (CNN+LSTM)!")
except Exception as e:
    st.sidebar.error(f"❌ Lỗi nạp mô hình: {e}")
    st.stop()

# Khu vực upload video
uploaded_file = st.file_uploader("Tải lên video hành vi học sinh (.mp4, .avi, .mov)...", type=["mp4", "avi", "mov", "mkv"])

if uploaded_file is not None:
    # Lưu file tạm để OpenCV đọc
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("🎬 Video đầu vào")
        st.video(uploaded_file)

    with col2:
        st.subheader("📊 Kết quả phân tích hành vi")
        with st.spinner("Đang trích xuất chuỗi khung hình và dự đoán..."):
            frames = extract_frames_from_video(video_path)
            input_tensor = np.expand_dims(frames, axis=0)
            
            predictions = model.predict(input_tensor)[0]
            pred_idx = np.argmax(predictions)
            pred_label = labels[pred_idx]
            confidence = predictions[pred_idx] * 100

        # Hiển thị thẻ kết quả
        if pred_label == "Tap_trung":
            st.success(f"### Hành vi chính: **Tập trung học bài** ({confidence:.1f}%)")
        elif pred_label == "Noi_chuyen":
            st.warning(f"### Cảnh báo: **Nói chuyện riêng** ({confidence:.1f}%)")
        elif pred_label == "Ngu_gat":
            st.error(f"### Cảnh báo: **Ngủ gật trong giờ** ({confidence:.1f}%)")
        else:
            st.info(f"### Hành vi: **{pred_label}** ({confidence:.1f}%)")

        st.markdown("---")
        st.write("**Chi tiết phân bổ xác suất các hành vi:**")
        
        # Bảng biểu đồ tiến trình xác suất
        label_display = {
            "Tap_trung": "Tập trung học tập",
            "Noi_chuyen": "Nói chuyện riêng",
            "Ngu_gat": "Ngủ gật / Mất tập trung"
        }
        
        for idx, prob in enumerate(predictions):
            name = label_display.get(labels[idx], labels[idx])
            val = float(prob)
            st.write(f"- {name}: **{val * 100:.1f}%**")
            st.progress(val)

    # Xóa file tạm sau khi xử lý
    os.remove(video_path)
