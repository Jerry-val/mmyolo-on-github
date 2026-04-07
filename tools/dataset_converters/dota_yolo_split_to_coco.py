"""Convert split YOLO-format DOTA dataset to COCO json annotations.

Expected input layout::

    ROOT/
      images/
        train/*.jpg
        val/*.jpg
        test/*.jpg
      labels/
        train/*.txt
        val/*.txt
        test/*.txt

Each label line must follow standard YOLO HBB format::

    class_id center_x center_y width height

where coordinates are normalized to [0, 1].

This script writes::

    ROOT/annotations/train.json
    ROOT/annotations/val.json
    ROOT/annotations/test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from PIL import Image


DOTA_CLASSES = (
    'plane',
    'baseball-diamond',
    'bridge',
    'ground-track-field',
    'small-vehicle',
    'large-vehicle',
    'ship',
    'tennis-court',
    'basketball-court',
    'storage-tank',
    'soccer-ball-field',
    'roundabout',
    'harbor',
    'swimming-pool',
    'helicopter',
)

IMG_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert split YOLO-format DOTA dataset to COCO json.')
    parser.add_argument(
        'root',
        nargs='?',
        default='DOTA_yolo',
        help='Dataset root containing images/ and labels/ subdirectories.')
    return parser.parse_args()


def iter_images(img_dir: Path) -> Iterable[Path]:
    return sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_SUFFIXES)


def build_categories() -> list[dict]:
    return [{'id': idx + 1, 'name': name} for idx, name in enumerate(DOTA_CLASSES)]


def convert_one_split(root: Path, split: str) -> None:
    img_dir = root / 'images' / split
    label_dir = root / 'labels' / split
    out_dir = root / 'annotations'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.is_dir():
        raise FileNotFoundError(f'Missing image directory: {img_dir}')
    if not label_dir.is_dir():
        raise FileNotFoundError(f'Missing label directory: {label_dir}')

    coco = {
        'images': [],
        'annotations': [],
        'categories': build_categories(),
    }

    ann_id = 1
    for image_id, img_path in enumerate(iter_images(img_dir), start=1):
        with Image.open(img_path) as img:
            width, height = img.size

        coco['images'].append(
            dict(
                id=image_id,
                file_name=img_path.name,
                width=width,
                height=height))

        label_path = label_dir / f'{img_path.stem}.txt'
        if not label_path.exists():
            continue

        for line_num, line in enumerate(
                label_path.read_text(encoding='utf-8').splitlines(), start=1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f'Expected 5 columns in {label_path} line {line_num}, '
                    f'but got {len(parts)}: {line}')

            cls_id = int(parts[0])
            if cls_id < 0 or cls_id >= len(DOTA_CLASSES):
                raise ValueError(
                    f'Class id {cls_id} out of range in {label_path} line {line_num}.')

            cx, cy, bw, bh = map(float, parts[1:])
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            box_w = bw * width
            box_h = bh * height

            # Clamp to image boundary to avoid invalid boxes after conversion.
            x1 = max(0.0, min(x1, width))
            y1 = max(0.0, min(y1, height))
            box_w = max(0.0, min(box_w, width - x1))
            box_h = max(0.0, min(box_h, height - y1))

            coco['annotations'].append(
                dict(
                    id=ann_id,
                    image_id=image_id,
                    category_id=cls_id + 1,
                    bbox=[x1, y1, box_w, box_h],
                    area=box_w * box_h,
                    segmentation=[[x1, y1, x1 + box_w, y1, x1 + box_w,
                                   y1 + box_h, x1, y1 + box_h]],
                    iscrowd=0))
            ann_id += 1

    out_file = out_dir / f'{split}.json'
    out_file.write_text(json.dumps(coco), encoding='utf-8')
    print(
        f'Converted {split}: {len(coco["images"])} images, '
        f'{len(coco["annotations"])} annotations -> {out_file}')


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    for split in ('train', 'val', 'test'):
        convert_one_split(root, split)


if __name__ == '__main__':
    main()
