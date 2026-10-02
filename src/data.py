from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from timm.data import create_transform
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_image_folder(raw_data_dir: str | Path) -> pd.DataFrame:
    raw_data_dir = Path(raw_data_dir)
    rows = []
    for class_dir in sorted(path for path in raw_data_dir.iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"image_path": str(image_path), "label": class_dir.name})

    if not rows:
        raise FileNotFoundError(
            f"No images found in {raw_data_dir}. Expected data/raw/<class_name>/*.jpg"
        )
    return pd.DataFrame(rows)


def create_stratified_split(
    raw_data_dir: str | Path,
    output_csv: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    if round(train_ratio + val_ratio + test_ratio, 6) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    df = scan_image_folder(raw_data_dir)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        random_state=seed,
        stratify=df["label"],
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_df["label"],
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    split_df["label_id"] = split_df["label"].astype("category").cat.codes

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_csv, index=False)
    return split_df


class ImageClassificationDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int], transform):
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = self.class_to_idx[row["label"]]
        if self.transform:
            image = self.transform(image)
        return image, label


def load_splits(splits_csv: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = pd.read_csv(splits_csv)
    classes = sorted(frame["label"].unique().tolist())
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    return frame, class_to_idx


def build_transforms(image_size: int, is_training: bool, augment: bool = True):
    if is_training and augment:
        return create_transform(
            input_size=(3, image_size, image_size),
            is_training=True,
            color_jitter=0.2,
            auto_augment="rand-m9-mstd0.5-inc1",
            re_prob=0.1,
        )
    return create_transform(
        input_size=(3, image_size, image_size),
        is_training=False,
    )


def build_dataloaders(
    splits_csv: str | Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    augment: bool = True,
) -> tuple[dict[str, DataLoader], dict[str, int]]:
    frame, class_to_idx = load_splits(splits_csv)
    loaders = {}
    for split in ["train", "val", "test"]:
        split_frame = frame[frame["split"] == split]
        dataset = ImageClassificationDataset(
            split_frame,
            class_to_idx,
            build_transforms(image_size, split == "train", augment=augment),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
        )
    return loaders, class_to_idx

