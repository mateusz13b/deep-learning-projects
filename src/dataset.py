from pathlib import Path
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class YoloDetectionDataset(Dataset):
    """Read a Roboflow YOLO detection split and return torchvision targets."""

    def __init__(self, split_dir: str | Path, image_size: int = 512, augment: bool = False):
        self.root = Path(split_dir)
        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"
        self.image_size = image_size
        self.augment = augment
        self.images = sorted(p for p in self.image_dir.iterdir()
                             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        image = Image.open(image_path).convert("RGB")
        image = TF.resize(image, [self.image_size, self.image_size])
        label_path = self.label_dir / f"{image_path.stem}.txt"
        boxes, labels = [], []
        if label_path.exists():
            for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                values = line.split()
                if len(values) != 5:
                    raise ValueError(f"Invalid label {label_path}:{line_number}")
                class_id, xc, yc, bw, bh = map(float, values)
                boxes.append([(xc - bw / 2) * self.image_size,
                              (yc - bh / 2) * self.image_size,
                              (xc + bw / 2) * self.image_size,
                              (yc + bh / 2) * self.image_size])
                labels.append(int(class_id) + 1)
        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        if self.augment:
            image, boxes_tensor = self._augment(image, boxes_tensor)

        image = TF.to_tensor(image)
        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        target = {
            "boxes": boxes_tensor, "labels": labels_tensor,
            "image_id": torch.tensor([index]), "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
            "path": str(image_path),
        }
        return image, target

    def _augment(self, image, boxes):
        """Apply image-space transforms and keep detection boxes aligned."""
        size = float(self.image_size)

        if random.random() < 0.5:
            image = TF.hflip(image)
            if len(boxes):
                x1, y1, x2, y2 = boxes.unbind(dim=1)
                boxes = torch.stack((size - x2, y1, size - x1, y2), dim=1)

        if random.random() < 0.5:
            image = TF.vflip(image)
            if len(boxes):
                x1, y1, x2, y2 = boxes.unbind(dim=1)
                boxes = torch.stack((x1, size - y2, x2, size - y1), dim=1)

        quarter_turns = random.randrange(4)
        if quarter_turns:
            image = TF.rotate(image, angle=90 * quarter_turns)
            if len(boxes):
                x1, y1, x2, y2 = boxes.unbind(dim=1)
                if quarter_turns == 1:
                    boxes = torch.stack((y1, size - x2, y2, size - x1), dim=1)
                elif quarter_turns == 2:
                    boxes = torch.stack((size - x2, size - y2, size - x1, size - y1), dim=1)
                else:
                    boxes = torch.stack((size - y2, x1, size - y1, x2), dim=1)

        if random.random() < 0.8:
            image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
            image = TF.adjust_saturation(image, random.uniform(0.85, 1.15))
            image = TF.adjust_hue(image, random.uniform(-0.03, 0.03))

        return image, boxes.clamp(0, self.image_size)


def collate_fn(batch):
    return tuple(zip(*batch))
