from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def largest_object_center(image: Image.Image) -> tuple[float, float, float]:
    """Find a washer center from the strongest local edge/texture region."""
    gray = np.asarray(image.convert("L").resize((160, 160)), dtype=np.float32)
    gradient = np.zeros_like(gray)
    gradient[:, 1:] += np.abs(gray[:, 1:] - gray[:, :-1])
    gradient[1:, :] += np.abs(gray[1:, :] - gray[:-1, :])
    window = 28
    integral = np.pad(gradient, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    scores = (integral[window:, window:] - integral[:-window, window:]
              - integral[window:, :-window] + integral[:-window, :-window])
    border = 18
    scores[:border, :] = -1
    scores[-border:, :] = -1
    scores[:, :border] = -1
    scores[:, -border:] = -1
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    center_x = (x + window / 2) * image.width / 160
    center_y = (y + window / 2) * image.height / 160
    return float(center_x), float(center_y), float(min(image.width, image.height) * 0.28)


def _legacy_component_center(image: Image.Image) -> tuple[float, float, float]:
    """Fallback component detector retained for reference/debugging."""
    gray = np.asarray(image.convert("L").resize((320, 320)))
    threshold = min(float(np.percentile(gray, 35)), float(np.median(gray) - 18))
    mask = gray < threshold
    margin = 12
    mask[:margin, :] = False
    mask[-margin:, :] = False
    mask[:, :margin] = False
    mask[:, -margin:] = False

    visited = np.zeros(mask.shape, dtype=bool)
    best = None
    for y, x in zip(*np.where(mask & ~visited)):
        if visited[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        visited[y, x] = True
        points = []
        while queue:
            cy, cx = queue.popleft()
            points.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < 320 and 0 <= nx < 320 and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if best is None or len(points) > len(best):
            best = points

    if not best or len(best) < 30:
        return image.width / 2, image.height / 2, min(image.width, image.height) * 0.28
    points = np.asarray(best)
    y_min, x_min = points.min(axis=0)
    y_max, x_max = points.max(axis=0)
    center_x = ((x_min + x_max) / 2) * image.width / 320
    center_y = ((y_min + y_max) / 2) * image.height / 320
    diameter = max(x_max - x_min, y_max - y_min) * max(image.width, image.height) / 320 * 1.8
    return float(center_x), float(center_y), float(max(diameter, min(image.width, image.height) * 0.22))


def square_crop(image: Image.Image, center_x: float, center_y: float, side: float) -> Image.Image:
    # Keep the washer close-up while leaving a small border around it.
    side = min(side, image.width, image.height, min(image.width, image.height) * 0.35)
    left = max(0, min(int(round(center_x - side / 2)), image.width - int(side)))
    top = max(0, min(int(round(center_y - side / 2)), image.height - int(side)))
    crop = image.crop((left, top, left + int(side), top + int(side)))
    return crop.resize((512, 512), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description="Crop real washer photos to 512x512.")
    parser.add_argument("--input", default="data/test")
    parser.add_argument("--output", default="data/test_512")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    input_root, output_root = Path(args.input), Path(args.output)
    count = 0
    for source in sorted(input_root.glob("*/*")):
        if source.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        image = Image.open(source).convert("RGB")
        center_x, center_y, side = largest_object_center(image)
        result = square_crop(image, center_x, center_y, side)
        destination = output_root / source.parent.name / f"{source.stem}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        result.save(destination, quality=95)
        if args.preview:
            preview = image.copy()
            draw = ImageDraw.Draw(preview)
            draw.rectangle((center_x - side / 2, center_y - side / 2,
                            center_x + side / 2, center_y + side / 2), outline="red", width=8)
            preview.thumbnail((800, 800))
            preview.save(output_root / source.parent.name / f"{source.stem}_crop_preview.jpg")
        count += 1
    print(f"Cropped {count} images to {output_root}")


if __name__ == "__main__":
    main()
