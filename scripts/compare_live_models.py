from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from _bootstrap import add_src_to_path

add_src_to_path()

from masknet.app import FaceMaskApp, COLORS, DISPLAY_LABELS


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    frame_height, frame_width = frame.shape[:2]
    margin_x = int(width * 0.15)
    margin_y = int(height * 0.15)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(frame_width, x + width + margin_x)
    bottom = min(frame_height, y + height + margin_y)
    return frame[top:bottom, left:right]


def onnx_predict(session, input_name: str, crop: np.ndarray) -> tuple[str, float]:
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    image = cv2.resize(rgb, (224, 224)).astype(np.float32)
    image = (image / 127.5 - 1.0)[None, ...]
    probabilities = session.run(None, {input_name: image})[0].reshape(-1)
    class_id = int(np.argmax(probabilities))
    label = "Mask" if class_id == 0 else "No Mask"
    return label, float(probabilities[class_id])


def draw_text(frame: np.ndarray, position: tuple[int, int], text: str, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare our CNN and the ready-made ONNX model on identical face crops.")
    parser.add_argument("--checkpoint", type=Path, default=Path("results/runs/cnn/baseline/seed_88/checkpoint.pt"))
    parser.add_argument("--onnx-model", type=Path, default=Path("models/mask_detector.onnx"))
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    app = FaceMaskApp(
        checkpoint=args.checkpoint,
        face_model=args.face_model,
        model_name="cnn",
        variant="baseline",
        device_name=args.device,
        camera_index=args.camera,
        detection_threshold=0.7,
        nms_threshold=0.3,
        smoothing=1,
    )
    session = ort.InferenceSession(str(args.onnx_model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    debug_dir = Path("results/debug_crops")
    debug_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)
            app.detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = app.detector.detect(frame)
            if faces is not None:
                for face in faces:
                    box = app._box_from_detection(face, frame.shape)
                    crop = crop_face(frame, box)
                    cnn_label, cnn_confidence = app._classify_face(frame, box)
                    onnx_label, onnx_confidence = onnx_predict(session, input_name, crop)
                    x, y, width, height = box
                    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 2)
                    draw_text(frame, (x, max(25, y - 42)), f"CNN: {DISPLAY_LABELS.get(cnn_label, cnn_label)} {cnn_confidence:.0%}", COLORS.get(cnn_label, (255, 255, 255)))
                    draw_text(frame, (x, max(25, y - 18)), f"ONNX: {onnx_label} {onnx_confidence:.0%}", COLORS.get("correct" if onnx_label == "Mask" else "no_mask", (255, 255, 255)))

            cv2.putText(frame, "S: save crop | Q/ESC: quit", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("CNN vs ONNX", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("s"), ord("S")) and faces is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                for index, face in enumerate(faces):
                    box = app._box_from_detection(face, frame.shape)
                    crop = crop_face(frame, box)
                    cv2.imwrite(str(debug_dir / f"webcam_{timestamp}_{index}.jpg"), crop)
                print(f"Saved {len(faces)} crop(s) to {debug_dir}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
