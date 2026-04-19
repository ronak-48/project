"""TrafficVision: Flask app for traffic image/video detection (YOLOv8)."""

import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime

import cv2
from flask import Flask, render_template, request
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

MODEL_PATH = "models/50_epoch_best.pt"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "yolov8n.pt"
model = YOLO(MODEL_PATH)
model_person = YOLO("yolov8n.pt")

CUSTOM_CLASS_NAMES = {
    0: "Car",
    1: "number_plate",
    2: "blur_number_plate",
    3: "Two Wheeler",
    4: "Auto",
    5: "Bus",
    6: "Truck",
}

COLORS = [
    (59, 130, 246),
    (6, 182, 212),
    (16, 185, 129),
    (245, 158, 11),
    (244, 63, 94),
    (139, 92, 246),
    (236, 72, 153),
    (14, 165, 233),
]

SKIP_LABELS = frozenset({"number_plate", "blur_number_plate"})
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
MAX_VIDEO_DURATION_SEC = 30


def _remove_if_exists(path):
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _ffmpeg_executable():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg")


def _transcode_to_browser_h264(src_path, dst_path):
    """H.264 yuv420p for HTML5 video; OpenCV mp4v is often not decodable in browsers."""
    exe = _ffmpeg_executable()
    if not exe:
        return False

    tmp_dst = dst_path + ".encoding.mp4"
    cmd = [
        exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        src_path,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        tmp_dst,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=900)
        os.replace(tmp_dst, dst_path)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        _remove_if_exists(tmp_dst)
        return False


def annotate_frame(img_bgr, confidence):
    """Run vehicle + person models on one BGR frame; return annotated image and metadata."""
    results_vehicles = model(img_bgr, conf=confidence, verbose=False)
    results_people = model_person(img_bgr, conf=confidence, classes=[0], verbose=False)

    out = img_bgr.copy()
    detections = []
    class_counts = {}

    for res_list, names_dict, custom_map in (
        (results_vehicles, model.names, CUSTOM_CLASS_NAMES),
        (results_people, model_person.names, None),
    ):
        for r in res_list:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                if custom_map is not None:
                    label = custom_map.get(int(cls), names_dict[int(cls)])
                    color_idx = int(cls) % len(COLORS)
                else:
                    label = names_dict[int(cls)].capitalize()
                    color_idx = 7

                if label in SKIP_LABELS:
                    continue

                x1, y1, x2, y2 = map(int, box)
                conf_val = float(conf)
                class_counts[label] = class_counts.get(label, 0) + 1
                color_bgr = COLORS[color_idx]

                detections.append(
                    {
                        "label": label,
                        "confidence": round(conf_val, 4),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )

                cv2.rectangle(out, (x1, y1), (x2, y2), color_bgr, 2)
                text = f"{label} {conf_val:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(out, (x1, y1 - th - 10), (x1 + tw + 8, y1), color_bgr, -1)
                cv2.putText(
                    out,
                    text,
                    (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    return out, detections, class_counts


def _render_results(
    output_filename,
    detections,
    class_counts,
    inference_time,
    result_is_video,
    playback_warning=False,
):
    class_counts = dict(sorted(class_counts.items(), key=lambda x: x[1], reverse=True))
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    total_count = len(detections)
    unique_classes = len(class_counts)
    avg_confidence = (
        round(sum(d["confidence"] for d in detections) / total_count * 100, 1)
        if total_count > 0
        else 0
    )
    timestamp = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")

    if total_count == 0:
        return render_template("index.html", show_no_results=True)

    return render_template(
        "index.html",
        filename=output_filename,
        detections=detections,
        class_counts=class_counts,
        total_count=total_count,
        unique_classes=unique_classes,
        avg_confidence=avg_confidence,
        inference_time=inference_time,
        timestamp=timestamp,
        result_is_video=result_is_video,
        playback_warning=playback_warning,
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file or file.filename == "":
        return render_template("index.html")

    safe_name = secure_filename(file.filename)
    if not safe_name:
        return render_template("index.html", error_msg="Invalid file name.")

    confidence = int(request.form.get("confidence", 25)) / 100.0
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file.save(filepath)

    ext = os.path.splitext(safe_name)[1].lower()
    if ext in VIDEO_EXTENSIONS:
        return _handle_video_upload(filepath, safe_name, confidence)
    return _handle_image_upload(filepath, safe_name, confidence)


def _handle_image_upload(filepath, original_filename, confidence):
    start_time = time.time()
    img = cv2.imread(filepath)
    if img is None:
        return render_template("index.html", error_msg="Could not read image file.")

    annotated, detections, class_counts = annotate_frame(img, confidence)
    inference_ms = round((time.time() - start_time) * 1000, 1)

    output_filename = "result_" + original_filename
    output_path = os.path.join(app.config["UPLOAD_FOLDER"], output_filename)
    cv2.imwrite(output_path, annotated)

    return _render_results(
        output_filename=output_filename,
        detections=detections,
        class_counts=class_counts,
        inference_time=inference_ms,
        result_is_video=False,
    )


def _handle_video_upload(filepath, original_filename, confidence):
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return render_template("index.html", error_msg="Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1:
        fps = 25.0

    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count_meta > 0 and (frame_count_meta / fps) > MAX_VIDEO_DURATION_SEC + 0.01:
        cap.release()
        return render_template(
            "index.html",
            error_msg=f"Video must be {MAX_VIDEO_DURATION_SEC} seconds or shorter.",
        )

    stem = os.path.splitext(original_filename)[0]
    output_filename = f"result_{stem}.mp4"
    output_path = os.path.join(app.config["UPLOAD_FOLDER"], output_filename)

    rec_fd, recording_path = tempfile.mkstemp(suffix="_traffic_rec.mp4")
    os.close(rec_fd)

    writer = None
    start_time = time.time()
    best_detections = []
    best_class_counts = {}
    best_total = -1
    frame_idx = 0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    exceeded_duration = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx + 1) / fps > MAX_VIDEO_DURATION_SEC + 0.01:
                exceeded_duration = True
                break

            h, w = frame.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(recording_path, fourcc, fps, (w, h))
                if not writer.isOpened():
                    writer = None
                    _remove_if_exists(recording_path)
                    return render_template(
                        "index.html", error_msg="Could not create output video."
                    )

            annotated, detections, class_counts = annotate_frame(frame, confidence)
            if annotated.shape[1] != w or annotated.shape[0] != h:
                annotated = cv2.resize(annotated, (w, h))
            writer.write(annotated)

            n = len(detections)
            if n > best_total:
                best_total = n
                best_detections = list(detections)
                best_class_counts = dict(class_counts)

            frame_idx += 1
    finally:
        if cap.isOpened():
            cap.release()
        if writer is not None:
            writer.release()

    inference_ms = round((time.time() - start_time) * 1000, 1)

    if exceeded_duration:
        _remove_if_exists(recording_path)
        return render_template(
            "index.html",
            error_msg=f"Video must be {MAX_VIDEO_DURATION_SEC} seconds or shorter.",
        )

    if frame_idx == 0:
        _remove_if_exists(recording_path)
        return render_template("index.html", error_msg="Video has no frames.")

    if best_total <= 0:
        _remove_if_exists(recording_path)
        return render_template("index.html", show_no_results=True)

    _remove_if_exists(output_path)
    encoded_ok = _transcode_to_browser_h264(recording_path, output_path)
    if encoded_ok:
        _remove_if_exists(recording_path)
    else:
        shutil.copyfile(recording_path, output_path)
        _remove_if_exists(recording_path)

    return _render_results(
        output_filename=output_filename,
        detections=best_detections,
        class_counts=best_class_counts,
        inference_time=inference_ms,
        result_is_video=True,
        playback_warning=not encoded_ok,
    )


if __name__ == "__main__":
    app.run(debug=True)
