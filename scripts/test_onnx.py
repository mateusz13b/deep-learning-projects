from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


COLORS = {"Mask": (50, 190, 70), "No Mask": (50, 50, 225)}


def classify_face(session, input_name: str, frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float]:
    x, y, width, height = box
    frame_height, frame_width = frame.shape[:2]
    margin_x = int(width * 0.15)
    margin_y = int(height * 0.15)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(frame_width, x + width + margin_x)
    bottom = min(frame_height, y + height + margin_y)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return "No Mask", 0.0
    image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224)).astype(np.float32)
    image = (image / 127.5 - 1.0)[None, ...]
    probabilities = session.run(None, {input_name: image})[0].reshape(-1)
    class_id = int(np.argmax(probabilities))
    label = "Mask" if class_id == 0 else "No Mask"
    return label, float(probabilities[class_id])


def draw_label(frame: np.ndarray, box: tuple[int, int, int, int], label: str, confidence: float) -> None:
    x, y, width, height = box
    color = COLORS[label]
    text = f"{label} ({confidence:.0%})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, 0.65, 2)
    label_y = max(text_height + baseline + 4, y)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
    cv2.rectangle(frame, (x, label_y - text_height - baseline - 8), (x + text_width + 10, label_y), color, -1)
    cv2.putText(frame, text, (x + 5, label_y - 5), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a ready-made ONNX mask classifier with YuNet.")
    parser.add_argument("--model", type=Path, default=Path("models/mask_detector.onnx"))
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--detection-threshold", type=float, default=0.7)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"ONNX classifier not found: {args.model}")
    if not args.face_model.exists():
        raise FileNotFoundError(f"YuNet model not found: {args.face_model}")

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"ONNX input: {input_name} {session.get_inputs()[0].shape}")
    detector = cv2.FaceDetectorYN.create(str(args.face_model), "", (320, 320), args.detection_threshold, 0.3, 5000)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = detector.detect(frame)
            if faces is not None:
                for face in faces:
                    box = tuple(int(value) for value in face[:4])
                    label, confidence = classify_face(session, input_name, frame, box)
                    draw_label(frame, box, label, confidence)
            cv2.putText(frame, "ONNX baseline | Press Q or ESC to quit", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            try:
                cv2.imshow("ONNX Face Mask Baseline", frame)
            except cv2.error as exc:
                raise RuntimeError("OpenCV GUI support is unavailable. Install regular opencv-python.") from exc
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
