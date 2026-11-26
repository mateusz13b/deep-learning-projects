from __future__ import annotations
 #python scripts\app.py --checkpoint results\runs\cnn\baseline\seed_88\checkpoint.pt --face-model models\face_detection_yunet_2023mar.onnx --model-name cnn --variant baseline --camera 0 --device auto --smoothing 5
import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from .config import ImageConfig, LABELS
from .dataset import build_transforms
from .models import build_model


DISPLAY_LABELS = {
    "correct": "Mask correct",
    "no_mask": "Mask incorrect",
    "mask_chin": "Mask incorrect",
    "mask_mouth_chin": "Mask incorrect",
    "mask_nose_mouth": "Mask incorrect",
}

COLORS = {
    "correct": (55, 190, 75),
    "no_mask": (55, 55, 225),
    "mask_chin": (0, 165, 255),
    "mask_mouth_chin": (0, 105, 255),
    "mask_nose_mouth": (0, 215, 255),
}


@dataclass
class FaceTrack:
    bbox: tuple[int, int, int, int]
    labels: deque[str] = field(default_factory=lambda: deque(maxlen=5))
    confidences: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    missed_frames: int = 0

    def update(self, bbox: tuple[int, int, int, int], label: str, confidence: float) -> None:
        self.bbox = bbox
        self.labels.append(label)
        self.confidences.append(confidence)
        self.missed_frames = 0

    @property
    def stable_label(self) -> str:
        return Counter(self.labels).most_common(1)[0][0]

    @property
    def stable_confidence(self) -> float:
        label = self.stable_label
        values = [confidence for current, confidence in zip(self.labels, self.confidences) if current == label]
        return float(np.mean(values)) if values else 0.0


class FaceMaskApp:
    def __init__(
        self,
        checkpoint: Path,
        face_model: Path,
        model_name: str,
        variant: str,
        device_name: str,
        camera_index: int,
        detection_threshold: float,
        nms_threshold: float,
        smoothing: int,
    ) -> None:
        self.device = self._select_device(device_name)
        self.camera_index = camera_index
        self.smoothing = max(1, smoothing)
        self.tracks: list[FaceTrack] = []
        self.transform = build_transforms(ImageConfig(), train=False)
        self.labels, self.model = self._load_classifier(checkpoint, model_name, variant)
        self.detector = self._load_detector(face_model, detection_threshold, nms_threshold)
        for track in self.tracks:
            track.labels = deque(maxlen=self.smoothing)
            track.confidences = deque(maxlen=self.smoothing)

    @staticmethod
    def _select_device(name: str) -> torch.device:
        if name == "auto":
            name = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(name)

    def _load_classifier(self, checkpoint_path: Path, model_name: str, variant: str):
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        labels = checkpoint.get("labels", list(LABELS))
        saved_model_name = checkpoint.get("model_name", model_name)
        saved_variant = checkpoint.get("variant", variant)
        model = build_model(saved_model_name, saved_variant, num_classes=len(labels), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        print(f"Classifier: {saved_model_name}/{saved_variant}")
        print(f"Device: {self.device}")
        print(f"Classes: {', '.join(labels)}")
        return labels, model

    @staticmethod
    def _load_detector(face_model: Path, detection_threshold: float, nms_threshold: float):
        if not face_model.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {face_model}\n"
                "Download face_detection_yunet_2023mar.onnx and pass its path with --face-model."
            )
        return cv2.FaceDetectorYN.create(
            str(face_model),
            "",
            (320, 320),
            detection_threshold,
            nms_threshold,
            5000,
        )

    def _classify_face(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[str, float]:
        height, width = frame.shape[:2]
        x, y, box_width, box_height = bbox
        margin_x = int(box_width * 0.15)
        margin_y = int(box_height * 0.15)
        left = max(0, x - margin_x)
        top = max(0, y - margin_y)
        right = min(width, x + box_width + margin_x)
        bottom = min(height, y + box_height + margin_y)
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            return "no_mask", 0.0
        image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        class_id = int(torch.argmax(probabilities).item())
        return self.labels[class_id], float(probabilities[class_id].item())

    @staticmethod
    def _box_from_detection(detection: np.ndarray, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        frame_height, frame_width = frame_shape[:2]
        x, y, width, height = [int(value) for value in detection[:4]]
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        width = max(1, min(width, frame_width - x))
        height = max(1, min(height, frame_height - y))
        return x, y, width, height

    @staticmethod
    def _center_distance(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
        first_center = (first[0] + first[2] / 2, first[1] + first[3] / 2)
        second_center = (second[0] + second[2] / 2, second[1] + second[3] / 2)
        return float(np.linalg.norm(np.asarray(first_center) - np.asarray(second_center)))

    def _update_tracks(
        self,
        detections: list[tuple[int, int, int, int, str, float]],
    ) -> list[FaceTrack]:
        used_tracks: set[int] = set()
        for bbox_x, bbox_y, bbox_w, bbox_h, label, confidence in detections:
            bbox = (bbox_x, bbox_y, bbox_w, bbox_h)
            candidates = [
                (self._center_distance(track.bbox, bbox), index, track)
                for index, track in enumerate(self.tracks)
                if index not in used_tracks
            ]
            max_distance = max(bbox_w, bbox_h) * 1.5
            candidates = [candidate for candidate in candidates if candidate[0] <= max_distance]
            if candidates:
                _, index, track = min(candidates, key=lambda item: item[0])
                track.update(bbox, label, confidence)
                used_tracks.add(index)
            else:
                track = FaceTrack(bbox=bbox, labels=deque(maxlen=self.smoothing), confidences=deque(maxlen=self.smoothing))
                track.update(bbox, label, confidence)
                self.tracks.append(track)
                used_tracks.add(len(self.tracks) - 1)

        for index, track in enumerate(self.tracks):
            if index not in used_tracks and not any(track.bbox == item[:4] for item in detections):
                track.missed_frames += 1
        self.tracks = [track for track in self.tracks if track.missed_frames <= 10]
        return self.tracks

    @staticmethod
    def _draw_label(frame: np.ndarray, bbox: tuple[int, int, int, int], text: str, color: tuple[int, int, int]) -> None:
        x, y, width, height = bbox
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.58
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
        label_top = max(text_height + baseline + 4, y)
        label_bottom = label_top + text_height + baseline + 8
        label_left = max(0, x)
        label_right = min(frame.shape[1], label_left + text_width + 10)
        cv2.rectangle(frame, (label_left, label_top - text_height - baseline - 8), (label_right, label_bottom), color, -1)
        cv2.putText(frame, text, (label_left + 5, label_top - 5), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def run(self) -> None:
        camera = cv2.VideoCapture(self.camera_index)
        if not camera.isOpened():
            raise RuntimeError(f"Could not open camera {self.camera_index}")

        previous_time = time.perf_counter()
        try:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Could not read a frame from the camera.")
                    break
                frame = cv2.flip(frame, 1)
                self.detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, detected_faces = self.detector.detect(frame)
                detections: list[tuple[int, int, int, int, str, float]] = []
                if detected_faces is not None:
                    for detected_face in detected_faces:
                        bbox = self._box_from_detection(detected_face, frame.shape)
                        label, confidence = self._classify_face(frame, bbox)
                        detections.append((*bbox, label, confidence))

                tracks = self._update_tracks(detections)
                for track in tracks:
                    if track.missed_frames > 0:
                        continue
                    label = track.stable_label
                    confidence = track.stable_confidence
                    color = COLORS.get(label, (200, 200, 200))
                    x, y, width, height = track.bbox
                    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
                    text = f"{DISPLAY_LABELS.get(label, label)} ({confidence:.0%})"
                    self._draw_label(frame, track.bbox, text, color)

                current_time = time.perf_counter()
                fps = 1.0 / max(current_time - previous_time, 1e-6)
                previous_time = current_time
                cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, "Press Q or ESC to quit", (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                try:
                    cv2.imshow("Face Mask Recognition", frame)
                except cv2.error as exc:
                    raise RuntimeError(
                        "OpenCV GUI support is unavailable. Uninstall opencv-python-headless "
                        "and install regular opencv-python."
                    ) from exc
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
        finally:
            camera.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time face mask recognition with OpenCV and YuNet.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2023mar.onnx"))
    parser.add_argument("--model-name", choices=["cnn", "vit", "hybrid"], default="cnn")
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--detection-threshold", type=float, default=0.7)
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    parser.add_argument("--smoothing", type=int, default=5)
    args = parser.parse_args()
    app = FaceMaskApp(
        checkpoint=args.checkpoint,
        face_model=args.face_model,
        model_name=args.model_name,
        variant=args.variant,
        device_name=args.device,
        camera_index=args.camera,
        detection_threshold=args.detection_threshold,
        nms_threshold=args.nms_threshold,
        smoothing=args.smoothing,
    )
    app.run()


if __name__ == "__main__":
    main()
