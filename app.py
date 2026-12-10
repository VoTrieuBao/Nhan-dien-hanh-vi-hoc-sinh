
import os

# CPU configuration - Streamlit Cloud
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import cv2
import time
import json
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO

tf.config.optimizer.set_jit(False)
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


# =========================================================
# 1. CAU HINH HE THONG
# =========================================================

st.set_page_config(
    page_title="Nhận diện hành vi học sinh",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "LRCN_Expanded878_Best.keras"

YOLO_PATH = "yolov8n.pt"

SEQUENCE_LENGTH = 16
IMG_SIZE = (224, 224)

CLASSES = [
    "Tap_trung",
    "Dien_thoai",
    "Ngu_gat",
    "Noi_chuyen"
]

DISPLAY_NAMES = {
    "Tap_trung": "Tập trung",
    "Dien_thoai": "Điện thoại",
    "Ngu_gat": "Ngủ gật",
    "Noi_chuyen": "Nói chuyện",
    "Chua_xac_dinh": "Chưa xác định"
}

COLORS = {
    "Tap_trung": (70, 140, 40),
    "Dien_thoai": (30, 155, 235),
    "Ngu_gat": (65, 65, 210),
    "Noi_chuyen": (190, 105, 60),
    "Chua_xac_dinh": (150, 150, 150)
}

# =========================================================
# 2. GIAO DIEN
# =========================================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.main-header {
    background: linear-gradient(120deg, #12365b, #246ba0);
    padding: 28px;
    border-radius: 14px;
    color: white;
    margin-bottom: 22px;
}
.main-header h1 {
    color: white;
    font-size: 32px;
    margin: 0;
}
.main-header p {
    margin-top: 10px;
    color: #e5efff;
}
[data-testid="stMetric"] {
    border: 1px solid #dce3eb;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
<h1>🎓 HỆ THỐNG NHẬN DIỆN HÀNH VI HỌC SINH</h1>
<p>Ứng dụng học sâu và xử lí ảnh trong nhận diện hành vi học sinh</p>
<p>YOLOv8n + ByteTrack + LRCN Expanded 878</p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 3. THANH DIEU KHIEN
# =========================================================

with st.sidebar:

    st.header("⚙️ Cấu hình hệ thống")

    mode = st.radio(
        "Chế độ hoạt động",
        [
            "Phân tích video tải lên",
            "Giám sát camera",
            "Thông tin mô hình"
        ]
    )

    st.divider()

    confidence_threshold = st.slider(
        "Ngưỡng tin cậy (%)",
        min_value=40,
        max_value=95,
        value=60,
        step=5
    ) / 100.0

    detection_threshold = st.slider(
        "Ngưỡng phát hiện YOLO (%)",
        10, 90, 25, 5
    ) / 100.0

    sample_fps = st.selectbox(
        "FPS lấy mẫu",
        [2, 3, 5, 10],
        index=2
    )

    smooth_window = st.selectbox(
        "Cửa sổ ổn định dự đoán",
        [1, 3, 5, 7],
        index=1
    )

    max_seconds = st.number_input(
        "Thời lượng phân tích tối đa (giây)",
        min_value=5,
        max_value=600,
        value=30,
        step=5
    )

    st.divider()

    st.caption("Mô hình: LRCN Expanded 878")
    st.caption("Sequence length: 16")
    st.caption("ROI: 224 × 224")
    st.caption("Phiên bản thử nghiệm")

# =========================================================
# 4. NAP MO HINH
# =========================================================

@st.cache_resource
def load_lrcn():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    if tuple(model.input_shape[1:]) != (16, 224, 224, 3):
        raise ValueError("Input mô hình không đúng cấu hình.")

    if model.output_shape[-1] != 4:
        raise ValueError("Output mô hình phải có 4 lớp.")

    return model


# =========================================================
# 5. XU LY VIDEO
# =========================================================

def analyze_video(
    video_path,
    preview,
    progress_bar,
    status_box
):

    lrcn = load_lrcn()

    # Khoi tao tracker moi cho moi phien
    detector = YOLO(YOLO_PATH)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Không thể mở video.")

    original_fps = cap.get(cv2.CAP_PROP_FPS)

    if original_fps <= 0:
        original_fps = 20.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frame_step = max(
        1, round(original_fps / sample_fps)
    )

    limit = int(original_fps * max_seconds)

    if total_frames > 0:
        limit = min(limit, total_frames)

    buffers = defaultdict(
        lambda: deque(maxlen=SEQUENCE_LENGTH)
    )

    histories = defaultdict(
        lambda: deque(maxlen=smooth_window)
    )

    last_seen = {}
    prediction_records = []
    detection_records = []

    frame_index = -1
    processed_frames = 0

    started = time.time()

    try:

        while frame_index + 1 < limit:

            success, frame = cap.read()

            if not success:
                break

            frame_index += 1

            if frame_index % frame_step != 0:
                continue

            processed_frames += 1

            timestamp = frame_index / original_fps

            results = detector.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=detection_threshold,
                iou=0.45,
                imgsz=960,
                verbose=False,
                device="cpu"
            )

            # So do an danh, khong hien thi anh hoc sinh
            canvas = np.full_like(frame, 235)

            boxes = results[0].boxes

            current_count = 0
            ready_sequences = []
            ready_metadata = []

            # Xoa chuoi da bi gian doan
            stale_ids = [
                tid for tid, last in last_seen.items()
                if processed_frames - last > 5
            ]

            for tid in stale_ids:
                buffers.pop(tid, None)
                histories.pop(tid, None)
                last_seen.pop(tid, None)

            if boxes is not None and boxes.id is not None:

                coordinates = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.cpu().numpy().astype(int)
                scores = boxes.conf.cpu().numpy()

                current_count = len(track_ids)

                for box, track_id, det_conf in zip(
                    coordinates, track_ids, scores
                ):

                    x1, y1, x2, y2 = map(int, box)

                    height, width = frame.shape[:2]

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    if x2 <= x1 or y2 <= y1:
                        continue

                    last_seen[track_id] = processed_frames

                    roi = frame[y1:y2, x1:x2]

                    if roi.size == 0:
                        continue

                    roi = cv2.cvtColor(
                        roi, cv2.COLOR_BGR2RGB
                    )

                    roi = cv2.resize(roi, IMG_SIZE)

                    # Model da co lop Rescaling 1/255
                    buffers[track_id].append(
                        roi.astype(np.uint8)
                    )

                    if len(buffers[track_id]) == SEQUENCE_LENGTH:

                        ready_sequences.append(
                            np.array(buffers[track_id])
                        )

                        ready_metadata.append(
                            (track_id, float(det_conf))
                        )

                    # Hien thi vi tri doi tuong an danh
                    cv2.rectangle(
                        canvas,
                        (x1, y1),
                        (x2, y2),
                        (155, 155, 155),
                        2
                    )

            frame_counts = {
                key: 0 for key in DISPLAY_NAMES
            }

            if ready_sequences:

                batch = np.asarray(
                    ready_sequences,
                    dtype=np.float32
                )

                probabilities = lrcn.predict(
                    batch,
                    verbose=0,
                    batch_size=8
                )

                for probs, metadata in zip(
                    probabilities,
                    ready_metadata
                ):

                    track_id, det_conf = metadata

                    histories[track_id].append(probs)

                    mean_probs = np.mean(
                        histories[track_id],
                        axis=0
                    )

                    raw_index = int(np.argmax(probs))
                    best_index = int(np.argmax(mean_probs))

                    confidence = float(
                        mean_probs[best_index]
                    )

                    raw_label = CLASSES[raw_index]

                    if (
                        len(histories[track_id]) < smooth_window
                        or confidence < confidence_threshold
                    ):
                        stable_label = "Chua_xac_dinh"
                    else:
                        stable_label = CLASSES[best_index]

                    frame_counts[stable_label] += 1

                    # Khong luu ID ca nhan hoac anh ROI
                    prediction_records.append({
                        "Frame": frame_index,
                        "Thoi_gian_video_giay": round(timestamp, 3),
                        "Nhan_du_doan_goc": raw_label,
                        "Nhan_du_doan_on_dinh": stable_label,
                        "Do_tin_cay": confidence,
                        "Detection_confidence": det_conf,
                        "P_Tap_trung": float(probs[0]),
                        "P_Dien_thoai": float(probs[1]),
                        "P_Ngu_gat": float(probs[2]),
                        "P_Noi_chuyen": float(probs[3])
                    })

            detection_records.append({
                "Frame": frame_index,
                "Thoi_gian_video_giay": round(timestamp, 3),
                "So_doi_tuong": current_count,
                **frame_counts
            })

            cv2.putText(
                canvas,
                f"Time: {timestamp:.1f}s | Objects: {current_count}",
                (30, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (40, 40, 40),
                3
            )

            preview.image(
                canvas,
                channels="BGR",
                use_container_width=True
            )

            progress_bar.progress(
                min((frame_index + 1) / max(limit, 1), 1.0)
            )

            status_box.info(
                f"Thời gian video: {timestamp:.1f}s | "
                f"Đối tượng: {current_count} | "
                f"Lượt dự đoán: {len(prediction_records)}"
            )

    finally:
        cap.release()

    elapsed = time.time() - started

    progress_bar.progress(1.0)

    predictions = pd.DataFrame(prediction_records)
    detections = pd.DataFrame(detection_records)

    run_info = {
        "Run_ID": datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        ),
        "Model": "LRCN Expanded 878",
        "Mode": mode,
        "Original_FPS": original_fps,
        "Sample_FPS": original_fps / frame_step,
        "Processed_frames": processed_frames,
        "Predictions": len(predictions),
        "Processing_seconds": round(elapsed, 2),
        "Processing_FPS": round(
            processed_frames / max(elapsed, 0.001), 2
        ),
        "Confidence_threshold": confidence_threshold,
        "Smooth_window": smooth_window
    }

    return predictions, detections, run_info


# =========================================================
# 6. HIEN THI KET QUA
# =========================================================

def show_results(predictions, detections, run_info):

    st.subheader("📊 Kết quả phân tích")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Khung hình xử lý",
        run_info["Processed_frames"]
    )

    c2.metric(
        "Lượt dự đoán",
        len(predictions)
    )

    c3.metric(
        "Thời gian xử lý",
        f'{run_info["Processing_seconds"]:.1f}s'
    )

    c4.metric(
        "Tốc độ xử lý",
        f'{run_info["Processing_FPS"]:.2f} FPS'
    )

    if predictions.empty:
        st.warning(
            "Chưa đủ chuỗi ROI để phân loại hành vi."
        )
        return

    summary = (
        predictions["Nhan_du_doan_on_dinh"]
        .value_counts()
        .reindex(DISPLAY_NAMES.keys(), fill_value=0)
        .rename("So_luot_du_doan")
        .reset_index()
    )

    summary.columns = [
        "Nhan_hanh_vi",
        "So_luot_du_doan"
    ]

    summary["Ty_le_phan_tram"] = (
        summary["So_luot_du_doan"]
        / len(predictions) * 100
    ).round(2)

    summary["Hành vi"] = summary[
        "Nhan_hanh_vi"
    ].map(DISPLAY_NAMES)

    st.bar_chart(
        summary.set_index("Hành vi")["So_luot_du_doan"]
    )

    st.dataframe(
        summary[
            ["Hành vi", "So_luot_du_doan", "Ty_le_phan_tram"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Đây là số lượt dự đoán, không phải số học sinh "
        "hay kết luận về mức độ tập trung thực tế."
    )

    if not detections.empty:

        st.subheader("Số đối tượng theo thời gian")

        st.line_chart(
            detections.set_index(
                "Thoi_gian_video_giay"
            )["So_doi_tuong"]
        )

    st.subheader("📥 Xuất báo cáo")

    col1, col2, col3 = st.columns(3)

    col1.download_button(
        "Tải thống kê hành vi",
        summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="Camera_Behavior_Summary.csv",
        mime="text/csv"
    )

    col2.download_button(
        "Tải nhật ký phát hiện",
        detections.to_csv(index=False).encode("utf-8-sig"),
        file_name="Camera_Detection_Log.csv",
        mime="text/csv"
    )

    col3.download_button(
        "Tải cấu hình phiên",
        json.dumps(
            run_info,
            ensure_ascii=False,
            indent=4
        ),
        file_name="Camera_Run_Config.json",
        mime="application/json"
    )

    st.info(
        "Kết quả hiện được xuất dưới dạng báo cáo tải xuống. "
        "Kết nối Google Drive API sẽ được cấu hình riêng."
    )


# =========================================================
# 7. THONG TIN MO HINH
# =========================================================

if mode == "Thông tin mô hình":

    st.header("Thông tin mô hình LRCN Expanded 878")

    a, b, c = st.columns(3)

    a.metric("Dataset", "878 ROI")
    b.metric("Test Accuracy", "70.77%")
    c.metric("Macro F1-score", "68.43%")

    d, e, f = st.columns(3)

    d.metric("Balanced Accuracy", "70.21%")
    e.metric("Best Epoch", "7")
    f.metric("Test Dataset", "130 ROI")

    st.subheader("Kết quả theo nhóm hành vi")

    report = pd.DataFrame({
        "Hành vi": [
            "Tập trung",
            "Điện thoại",
            "Ngủ gật",
            "Nói chuyện"
        ],
        "Precision (%)": [74.24, 82.61, 90.00, 48.39],
        "Recall (%)": [76.56, 57.58, 52.94, 93.75],
        "F1-score (%)": [75.38, 67.86, 66.67, 63.83]
    })

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(report.set_index("Hành vi"))

    st.caption(
        "Các chỉ số được lấy từ kết quả kiểm thử Cell 28I.5, "
        "không phải độ chính xác trên video camera mới."
    )

    st.stop()


# =========================================================
# 8. HAI CHE DO HOAT DONG
# =========================================================

if mode == "Phân tích video tải lên":

    st.header("📁 Phân tích video tải lên")

    st.write(
        "Tải video lớp học để thực hiện "
        "phát hiện và phân loại hành vi."
    )

else:

    st.header("📹 Giám sát camera")

    st.info(
        "Chế độ mô phỏng camera bằng video ghi sẵn. "
        "Chưa kết nối camera trực tiếp."
    )

    st.write(
        "Hệ thống xử lý tuần tự các khung hình "
        "và hiển thị sơ đồ đối tượng ẩn danh."
    )

uploaded_file = st.file_uploader(
    "Chọn video",
    type=["mp4", "avi", "mov"],
    key=mode
)

if uploaded_file is not None:

    st.write(
        f"Video: {uploaded_file.name} | "
        f"{uploaded_file.size / 1024**2:.2f} MB"
    )

    if st.button(
        "▶ Bắt đầu phân tích",
        type="primary",
        use_container_width=True
    ):

        temp_path = None

        try:

            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getbuffer()
                )

                temp_path = temp_file.name

            preview = st.empty()
            progress_bar = st.progress(0)
            status_box = st.empty()

            with st.spinner("Đang xử lý video..."):

                predictions, detections, run_info = analyze_video(
                    temp_path,
                    preview,
                    progress_bar,
                    status_box
                )

            st.session_state["analysis_result"] = {
                "mode": mode,
                "predictions": predictions,
                "detections": detections,
                "run_info": run_info
            }

            status_box.success(
                "Đã hoàn thành phân tích video."
            )

        except Exception as error:

            st.error(f"Lỗi xử lý: {error}")

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    if result["mode"] == mode:

        show_results(
            result["predictions"],
            result["detections"],
            result["run_info"]
        )

# =========================================================
# 9. FOOTER
# =========================================================

st.divider()

st.markdown("""
**Đề tài:** Ứng dụng học sâu và xử lí ảnh trong nhận diện hành vi học sinh

**Học viên:** Võ Triệu Bảo

**Mã học viên:** 924000248

**Chuyên ngành:** Công nghệ thông tin

**Trường Đại học Lạc Hồng**

Hệ thống thử nghiệm phục vụ nghiên cứu khoa học.
Kết quả dự đoán không được sử dụng độc lập để đánh giá
hoặc xử lý kỷ luật học sinh.
""")
