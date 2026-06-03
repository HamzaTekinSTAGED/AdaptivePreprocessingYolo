from __future__ import annotations

import ast
import csv
import hashlib
import math
import random
import shutil
import struct
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
RESULTS_ROOT = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_ROOT / "csv"
TABLE_DIR = RESULTS_ROOT / "tables"
FIGURE_DIR = RESULTS_ROOT / "figures"

SEED = 42
SPLIT_COUNTS = {"train": 240, "valid": 48, "test": 32}
SPLITS = tuple(SPLIT_COUNTS)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASS_NAMES = [
    "blue_circle",
    "blue_rectangle",
    "blue_square",
    "green_circle",
    "green_rectangle",
    "green_square",
    "red_circle",
    "red_rectangle",
    "red_square",
    "reference_point",
]

FONT = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
}


@dataclass(frozen=True)
class Record:
    image_path: Path
    label_path: Path
    stem: str
    classes: frozenset[int]
    annotation_classes: tuple[int, ...]


@dataclass(frozen=True)
class Annotation:
    split: str
    image_name: str
    label_name: str
    class_id: int
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float
    image_width: int
    image_height: int


class Canvas:
    def __init__(self, width: int, height: int, background: tuple[int, int, int] = (255, 255, 255)):
        self.width = width
        self.height = height
        self.pixels = bytearray(background * width * height)

    def _offset(self, x: int, y: int) -> int:
        return (y * self.width + x) * 3

    def pixel(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            offset = self._offset(x, y)
            self.pixels[offset : offset + 3] = bytes(color)

    def line(self, x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int]) -> None:
        dx = abs(x2 - x1)
        sx = 1 if x1 < x2 else -1
        dy = -abs(y2 - y1)
        sy = 1 if y1 < y2 else -1
        err = dx + dy
        while True:
            self.pixel(x1, y1, color)
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x1 += sx
            if e2 <= dx:
                err += dx
                y1 += sy

    def rect(self, x: int, y: int, width: int, height: int, color: tuple[int, int, int], fill: bool = True) -> None:
        if fill:
            x0 = max(0, x)
            x1 = min(self.width, x + width)
            y0 = max(0, y)
            y1 = min(self.height, y + height)
            for yy in range(y0, y1):
                start = self._offset(x0, yy)
                end = self._offset(x1 - 1, yy) + 3 if x1 > x0 else start
                row = bytes(color) * max(0, x1 - x0)
                self.pixels[start:end] = row
        else:
            self.line(x, y, x + width, y, color)
            self.line(x, y, x, y + height, color)
            self.line(x + width, y, x + width, y + height, color)
            self.line(x, y + height, x + width, y + height, color)

    def circle(self, x: int, y: int, radius: int, color: tuple[int, int, int]) -> None:
        for yy in range(y - radius, y + radius + 1):
            for xx in range(x - radius, x + radius + 1):
                if (xx - x) ** 2 + (yy - y) ** 2 <= radius**2:
                    self.pixel(xx, yy, color)

    def text(self, x: int, y: int, value: str, color: tuple[int, int, int] = (20, 20, 20), scale: int = 2) -> None:
        cursor = x
        for char in value.upper():
            pattern = FONT.get(char, FONT[" "])
            for row_index, row in enumerate(pattern):
                for col_index, bit in enumerate(row):
                    if bit == "1":
                        self.rect(cursor + col_index * scale, y + row_index * scale, scale, scale, color, fill=True)
            cursor += 6 * scale

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = bytearray()
        row_length = self.width * 3
        for y in range(self.height):
            raw.append(0)
            start = y * row_length
            raw.extend(self.pixels[start : start + row_length])

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        png = bytearray(b"\x89PNG\r\n\x1a\n")
        png.extend(chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)))
        png.extend(chunk(b"IDAT", zlib.compress(bytes(raw), level=9)))
        png.extend(chunk(b"IEND", b""))
        path.write_bytes(bytes(png))


def parse_class_names() -> list[str]:
    data_yaml = DATA_ROOT / "data.yaml"
    if not data_yaml.exists():
        return DEFAULT_CLASS_NAMES
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            _, value = line.split(":", 1)
            parsed = ast.literal_eval(value.strip())
            if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                return parsed
    return DEFAULT_CLASS_NAMES


def image_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data.startswith(b"\xff\xd8"):
        i = 2
        while i < len(data):
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > len(data):
                break
            segment_length = struct.unpack(">H", data[i : i + 2])[0]
            if segment_length < 2 or i + segment_length > len(data):
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if segment_length >= 7:
                    height, width = struct.unpack(">HH", data[i + 3 : i + 7])
                    return width, height
            i += segment_length
    raise ValueError(f"Unsupported or unreadable image dimensions: {path}")


def split_dirs(split: str) -> tuple[Path, Path]:
    return DATA_ROOT / split / "images", DATA_ROOT / split / "labels"


def list_images(split: str) -> list[Path]:
    images_dir, _ = split_dirs(split)
    if not images_dir.exists():
        return []
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def parse_label_classes(label_path: Path) -> tuple[frozenset[int], tuple[int, ...]]:
    classes: list[int] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Invalid class id in {label_path}:{line_number}") from exc
        classes.append(class_id)
    return frozenset(classes), tuple(classes)


def records_from_split(split: str) -> list[Record]:
    images_dir, labels_dir = split_dirs(split)
    records: list[Record] = []
    for image_path in list_images(split):
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path}")
        classes, annotation_classes = parse_label_classes(label_path)
        records.append(Record(image_path, label_path, image_path.stem, classes, annotation_classes))
    return records


def choose_split(records: list[Record], class_count: int) -> dict[str, list[Record]]:
    if len(records) != sum(SPLIT_COUNTS.values()):
        raise ValueError(f"Expected {sum(SPLIT_COUNTS.values())} records before split, found {len(records)}")

    total_image_classes = Counter(class_id for record in records for class_id in record.classes)
    total_annotation_classes = Counter(class_id for record in records for class_id in record.annotation_classes)
    indexes = list(range(len(records)))
    rng = random.Random(SEED)
    best_key: tuple[float, int, float] | None = None
    best_assignment: dict[str, list[Record]] | None = None

    for _ in range(20000):
        rng.shuffle(indexes)
        cursor = 0
        assignment: dict[str, list[Record]] = {}
        for split, count in SPLIT_COUNTS.items():
            assignment[split] = [records[index] for index in indexes[cursor : cursor + count]]
            cursor += count

        hard_penalty = 0
        distribution_score = 0.0
        for split, split_records in assignment.items():
            split_ratio = SPLIT_COUNTS[split] / len(records)
            image_counts = Counter(class_id for record in split_records for class_id in record.classes)
            annotation_counts = Counter(class_id for record in split_records for class_id in record.annotation_classes)
            for class_id in range(class_count):
                if total_image_classes[class_id] and image_counts[class_id] == 0:
                    hard_penalty += 1_000_000
                if total_annotation_classes[class_id] and annotation_counts[class_id] == 0:
                    hard_penalty += 1_000_000
                distribution_score += abs(image_counts[class_id] - total_image_classes[class_id] * split_ratio)
                distribution_score += 0.2 * abs(annotation_counts[class_id] - total_annotation_classes[class_id] * split_ratio)

        key = (hard_penalty + distribution_score, hard_penalty, distribution_score)
        if best_key is None or key < best_key:
            best_key = key
            best_assignment = {split: list(split_records) for split, split_records in assignment.items()}

    if best_assignment is None or best_key is None or best_key[1] != 0:
        raise RuntimeError("Could not create a stratified split with every class represented in every split")
    return best_assignment


def perform_split_if_needed(class_names: list[str]) -> bool:
    existing_counts = {split: len(list_images(split)) for split in SPLITS}
    if existing_counts == SPLIT_COUNTS:
        return False
    if existing_counts["valid"] or existing_counts["test"]:
        raise RuntimeError(f"Unexpected existing split counts: {existing_counts}")
    if existing_counts["train"] != sum(SPLIT_COUNTS.values()):
        raise RuntimeError(f"Expected unsplit train count of {sum(SPLIT_COUNTS.values())}, found {existing_counts['train']}")

    records = records_from_split("train")
    assignment = choose_split(records, len(class_names))
    for split in SPLITS:
        images_dir, labels_dir = split_dirs(split)
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    for split, split_records in assignment.items():
        target_images_dir, target_labels_dir = split_dirs(split)
        for record in split_records:
            target_image_path = target_images_dir / record.image_path.name
            target_label_path = target_labels_dir / record.label_path.name
            if record.image_path.resolve() != target_image_path.resolve():
                shutil.move(str(record.image_path), str(target_image_path))
            if record.label_path.resolve() != target_label_path.resolve():
                shutil.move(str(record.label_path), str(target_label_path))
    return True


def backup_original_labels() -> bool:
    backup_root = DATA_ROOT / "_original_labels"
    existing_backups = list(backup_root.glob("*/*.txt")) if backup_root.exists() else []
    if existing_backups:
        return False
    for split in SPLITS:
        _, labels_dir = split_dirs(split)
        target_dir = backup_root / split
        target_dir.mkdir(parents=True, exist_ok=True)
        for label_path in sorted(labels_dir.glob("*.txt")):
            shutil.copy2(label_path, target_dir / label_path.name)
    return True


def clip01(value: float) -> float:
    if value < 0 or value > 1:
        raise ValueError(f"Value outside [0, 1]: {value}")
    return value


def fmt(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".")


def convert_line_to_bbox(line: str, label_path: Path, line_number: int, class_count: int) -> tuple[int, float, float, float, float, bool]:
    parts = line.split()
    if not parts:
        raise ValueError(f"Empty annotation line in {label_path}:{line_number}")
    class_id = int(parts[0])
    if class_id < 0 or class_id >= class_count:
        raise ValueError(f"Class id out of range in {label_path}:{line_number}: {class_id}")
    values = [clip01(float(value)) for value in parts[1:]]
    if len(values) == 4:
        x_center, y_center, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid bbox size in {label_path}:{line_number}")
        return class_id, x_center, y_center, width, height, False
    if len(values) >= 6 and len(values) % 2 == 0:
        xs = values[0::2]
        ys = values[1::2]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max_x - min_x
        height = max_y - min_y
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid polygon bbox size in {label_path}:{line_number}")
        return class_id, (min_x + max_x) / 2, (min_y + max_y) / 2, width, height, True
    raise ValueError(f"Expected YOLO bbox or polygon line in {label_path}:{line_number}")


def normalize_labels(class_names: list[str]) -> tuple[int, int]:
    converted_polygon_lines = 0
    total_lines = 0
    for split in SPLITS:
        _, labels_dir = split_dirs(split)
        for label_path in sorted(labels_dir.glob("*.txt")):
            output_lines = []
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                class_id, x_center, y_center, width, height, converted = convert_line_to_bbox(
                    line, label_path, line_number, len(class_names)
                )
                converted_polygon_lines += int(converted)
                total_lines += 1
                output_lines.append(
                    f"{class_id} {fmt(x_center)} {fmt(y_center)} {fmt(width)} {fmt(height)}"
                )
            label_path.write_text("\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8")
    return total_lines, converted_polygon_lines


def write_data_yaml(class_names: list[str]) -> None:
    current = DATA_ROOT / "data.yaml"
    roboflow_lines: list[str] = []
    if current.exists():
        lines = current.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.strip() == "roboflow:":
                roboflow_lines = lines[index:]
                break
    content = [
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        f"nc: {len(class_names)}",
        f"names: {class_names!r}",
    ]
    if roboflow_lines:
        content.extend(["", *roboflow_lines])
    current.write_text("\n".join(content) + "\n", encoding="utf-8")


def load_annotations(class_names: list[str]) -> tuple[list[dict[str, str]], list[Annotation]]:
    manifest_rows: list[dict[str, str]] = []
    annotations: list[Annotation] = []
    for split in SPLITS:
        images_dir, labels_dir = split_dirs(split)
        for image_path in sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
            label_path = labels_dir / f"{image_path.stem}.txt"
            width_px, height_px = image_size(image_path)
            label_lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            manifest_rows.append(
                {
                    "split": split,
                    "image": image_path.name,
                    "label": label_path.name,
                    "width": str(width_px),
                    "height": str(height_px),
                    "extension": image_path.suffix.lower(),
                    "annotation_count": str(len(label_lines)),
                }
            )
            for line_number, line in enumerate(label_lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Non-bbox label remains in {label_path}:{line_number}")
                class_id = int(parts[0])
                x_center, y_center, bbox_width, bbox_height = (float(value) for value in parts[1:])
                annotations.append(
                    Annotation(
                        split=split,
                        image_name=image_path.name,
                        label_name=label_path.name,
                        class_id=class_id,
                        class_name=class_names[class_id],
                        x_center=x_center,
                        y_center=y_center,
                        width=bbox_width,
                        height=bbox_height,
                        image_width=width_px,
                        image_height=height_px,
                    )
                )
    return manifest_rows, annotations


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(class_names: list[str], manifest_rows: list[dict[str, str]], annotations: list[Annotation]) -> None:
    write_csv(
        CSV_DIR / "dataset_split_manifest.csv",
        ["split", "image", "label", "width", "height", "extension", "annotation_count"],
        manifest_rows,
    )
    annotation_rows = [
        {
            "split": annotation.split,
            "image": annotation.image_name,
            "label": annotation.label_name,
            "class_id": annotation.class_id,
            "class_name": annotation.class_name,
            "x_center": fmt(annotation.x_center),
            "y_center": fmt(annotation.y_center),
            "width": fmt(annotation.width),
            "height": fmt(annotation.height),
            "area_norm": fmt(annotation.width * annotation.height),
            "image_width": annotation.image_width,
            "image_height": annotation.image_height,
        }
        for annotation in annotations
    ]
    write_csv(
        CSV_DIR / "dataset_annotations.csv",
        [
            "split",
            "image",
            "label",
            "class_id",
            "class_name",
            "x_center",
            "y_center",
            "width",
            "height",
            "area_norm",
            "image_width",
            "image_height",
        ],
        annotation_rows,
    )

    stats_rows: list[dict[str, object]] = []
    all_splits = [*SPLITS, "total"]
    for split in all_splits:
        split_manifest = manifest_rows if split == "total" else [row for row in manifest_rows if row["split"] == split]
        split_annotations = annotations if split == "total" else [row for row in annotations if row.split == split]
        resolution_count = len({(row["width"], row["height"]) for row in split_manifest})
        row: dict[str, object] = {
            "split": split,
            "image_count": len(split_manifest),
            "annotation_count": len(split_annotations),
            "unique_resolutions": resolution_count,
            "avg_annotations_per_image": fmt(len(split_annotations) / len(split_manifest)) if split_manifest else "0",
        }
        class_counter = Counter(annotation.class_name for annotation in split_annotations)
        for class_name in class_names:
            row[class_name] = class_counter[class_name]
        stats_rows.append(row)
    write_csv(
        TABLE_DIR / "dataset_statistics.csv",
        ["split", "image_count", "annotation_count", "unique_resolutions", "avg_annotations_per_image", *class_names],
        stats_rows,
    )


def nice_max(value: int) -> int:
    if value <= 10:
        return 10
    magnitude = 10 ** int(math.log10(value))
    return int(math.ceil(value / magnitude) * magnitude)


def draw_axes(canvas: Canvas, left: int, top: int, right: int, bottom: int, y_max: int) -> None:
    axis_color = (35, 35, 35)
    grid_color = (225, 225, 225)
    canvas.line(left, top, left, bottom, axis_color)
    canvas.line(left, bottom, right, bottom, axis_color)
    for step in range(6):
        y = bottom - int((bottom - top) * step / 5)
        value = int(y_max * step / 5)
        canvas.line(left, y, right, y, grid_color if step else axis_color)
        canvas.text(12, y - 7, str(value), (70, 70, 70), scale=1)


def draw_bar_chart(
    path: Path,
    title: str,
    labels: list[str],
    values: list[int],
    colors: list[tuple[int, int, int]],
    legend: list[str] | None = None,
) -> None:
    canvas = Canvas(1200, 720)
    left, top, right, bottom = 80, 85, 840, 580
    y_max = nice_max(max(values) if values else 1)
    canvas.text(80, 30, title, (20, 20, 20), scale=3)
    draw_axes(canvas, left, top, right, bottom, y_max)
    slot = (right - left) / max(1, len(values))
    bar_width = int(slot * 0.62)
    for index, value in enumerate(values):
        bar_height = int((bottom - top) * value / y_max)
        x = int(left + index * slot + (slot - bar_width) / 2)
        y = bottom - bar_height
        canvas.rect(x, y, bar_width, bar_height, colors[index % len(colors)], fill=True)
        canvas.text(x + max(0, bar_width // 2 - 4), bottom + 16, labels[index], (30, 30, 30), scale=2)
        canvas.text(x, y - 22, str(value), (30, 30, 30), scale=1)
    if legend:
        canvas.text(890, 90, "LEGEND", (20, 20, 20), scale=2)
        for index, item in enumerate(legend):
            y = 125 + index * 36
            canvas.rect(890, y, 20, 20, colors[index % len(colors)], fill=True)
            canvas.text(920, y + 2, item[:32], (25, 25, 25), scale=1)
    canvas.save(path)


def draw_scatter(path: Path, annotations: list[Annotation]) -> None:
    canvas = Canvas(1000, 720)
    left, top, right, bottom = 90, 80, 790, 610
    colors_by_split = {"train": (58, 111, 191), "valid": (229, 134, 6), "test": (93, 164, 88)}
    canvas.text(90, 30, "BBOX WIDTH HEIGHT SCATTER", (20, 20, 20), scale=3)
    canvas.line(left, top, left, bottom, (35, 35, 35))
    canvas.line(left, bottom, right, bottom, (35, 35, 35))
    max_width = max(annotation.width for annotation in annotations) if annotations else 1.0
    max_height = max(annotation.height for annotation in annotations) if annotations else 1.0
    max_width = max_width * 1.05
    max_height = max_height * 1.05
    for step in range(6):
        x = left + int((right - left) * step / 5)
        y = bottom - int((bottom - top) * step / 5)
        canvas.line(x, bottom, x, top, (230, 230, 230))
        canvas.line(left, y, right, y, (230, 230, 230))
        canvas.text(x - 10, bottom + 14, fmt(max_width * step / 5)[:5], (55, 55, 55), scale=1)
        canvas.text(20, y - 5, fmt(max_height * step / 5)[:5], (55, 55, 55), scale=1)
    canvas.line(left, top, left, bottom, (35, 35, 35))
    canvas.line(left, bottom, right, bottom, (35, 35, 35))
    for annotation in annotations:
        x = left + int((right - left) * annotation.width / max_width)
        y = bottom - int((bottom - top) * annotation.height / max_height)
        canvas.circle(x, y, 2, colors_by_split[annotation.split])
    canvas.text(340, 665, "NORMALIZED WIDTH", (30, 30, 30), scale=2)
    canvas.text(810, 110, "SPLIT", (20, 20, 20), scale=2)
    for index, split in enumerate(SPLITS):
        y = 150 + index * 42
        canvas.rect(812, y, 20, 20, colors_by_split[split], fill=True)
        canvas.text(842, y + 2, split, (30, 30, 30), scale=2)
    canvas.save(path)


def draw_resolution_histogram(path: Path, manifest_rows: list[dict[str, str]]) -> None:
    resolution_counts = Counter(f"{row['width']}x{row['height']}" for row in manifest_rows)
    items = resolution_counts.most_common()
    labels = [str(index) for index, _ in enumerate(items)]
    values = [count for _, count in items]
    colors = [(58, 111, 191), (229, 134, 6), (93, 164, 88), (204, 80, 62), (160, 117, 161)]
    legend = [f"{index}: {resolution} ({count})" for index, (resolution, count) in enumerate(items)]
    draw_bar_chart(path, "IMAGE RESOLUTION HISTOGRAM", labels, values, colors, legend)


def write_figures(class_names: list[str], manifest_rows: list[dict[str, str]], annotations: list[Annotation]) -> None:
    colors = [
        (58, 111, 191),
        (229, 134, 6),
        (93, 164, 88),
        (204, 80, 62),
        (160, 117, 161),
        (82, 188, 163),
        (198, 145, 43),
        (121, 112, 110),
        (237, 201, 72),
        (176, 122, 161),
    ]
    class_counts = Counter(annotation.class_name for annotation in annotations)
    draw_bar_chart(
        FIGURE_DIR / "class_distribution.png",
        "CLASS DISTRIBUTION",
        [str(index) for index in range(len(class_names))],
        [class_counts[class_name] for class_name in class_names],
        colors,
        [f"{index}: {name} ({class_counts[name]})" for index, name in enumerate(class_names)],
    )
    split_counts = Counter(row["split"] for row in manifest_rows)
    draw_bar_chart(
        FIGURE_DIR / "split_image_counts.png",
        "TRAIN VALID TEST IMAGE COUNTS",
        list(SPLITS),
        [split_counts[split] for split in SPLITS],
        colors,
    )
    draw_scatter(FIGURE_DIR / "bbox_width_height_scatter.png", annotations)
    draw_resolution_histogram(FIGURE_DIR / "image_resolution_histogram.png", manifest_rows)


def validate_outputs(class_names: list[str], manifest_rows: list[dict[str, str]], annotations: list[Annotation]) -> None:
    actual_counts = {split: len(list_images(split)) for split in SPLITS}
    if actual_counts != SPLIT_COUNTS:
        raise AssertionError(f"Split counts mismatch: {actual_counts}")

    for split in SPLITS:
        images_dir, labels_dir = split_dirs(split)
        image_stems = {path.stem for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS}
        label_stems = {path.stem for path in labels_dir.glob("*.txt")}
        if image_stems != label_stems:
            missing_labels = sorted(image_stems - label_stems)[:5]
            missing_images = sorted(label_stems - image_stems)[:5]
            raise AssertionError(f"Image/label mismatch in {split}: {missing_labels=}, {missing_images=}")

    for split in SPLITS:
        _, labels_dir = split_dirs(split)
        for label_path in labels_dir.glob("*.txt"):
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.split()
                if len(parts) != 5:
                    raise AssertionError(f"Non-bbox line in {label_path}:{line_number}")
                class_id = int(parts[0])
                values = [float(value) for value in parts[1:]]
                if class_id < 0 or class_id >= len(class_names) or not all(0 <= value <= 1 for value in values):
                    raise AssertionError(f"Invalid YOLO values in {label_path}:{line_number}")

    yaml_text = (DATA_ROOT / "data.yaml").read_text(encoding="utf-8")
    expected_yaml_paths = ["train: train/images", "val: valid/images", "test: test/images"]
    for expected in expected_yaml_paths:
        if expected not in yaml_text:
            raise AssertionError(f"Missing data.yaml path: {expected}")

    for relative in ["train/images", "valid/images", "test/images"]:
        if not (DATA_ROOT / relative).exists():
            raise AssertionError(f"data.yaml path does not exist: {relative}")

    split_class_presence = {
        split: {class_name: 0 for class_name in class_names}
        for split in SPLITS
    }
    for annotation in annotations:
        split_class_presence[annotation.split][annotation.class_name] += 1
    missing = [
        f"{split}/{class_name}"
        for split, counts in split_class_presence.items()
        for class_name, count in counts.items()
        if count == 0
    ]
    if missing:
        raise AssertionError(f"Missing class representation after split: {missing}")

    expected_outputs = [
        CSV_DIR / "dataset_split_manifest.csv",
        CSV_DIR / "dataset_annotations.csv",
        TABLE_DIR / "dataset_statistics.csv",
        FIGURE_DIR / "class_distribution.png",
        FIGURE_DIR / "split_image_counts.png",
        FIGURE_DIR / "bbox_width_height_scatter.png",
        FIGURE_DIR / "image_resolution_histogram.png",
    ]
    for path in expected_outputs:
        if not path.exists() or path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty output: {path}")

    if (RESULTS_ROOT / "samples").exists() and any((RESULTS_ROOT / "samples").iterdir()):
        raise AssertionError("Stage 2 must not create sample visualization outputs")

    if len(manifest_rows) != sum(SPLIT_COUNTS.values()):
        raise AssertionError("Manifest row count mismatch")
    if not annotations:
        raise AssertionError("No annotations were loaded")


def main() -> None:
    class_names = parse_class_names()
    for directory in (CSV_DIR, TABLE_DIR, FIGURE_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    split_performed = perform_split_if_needed(class_names)
    backup_created = backup_original_labels()
    total_label_lines, polygon_lines_converted = normalize_labels(class_names)
    write_data_yaml(class_names)
    manifest_rows, annotations = load_annotations(class_names)
    write_outputs(class_names, manifest_rows, annotations)
    write_figures(class_names, manifest_rows, annotations)
    validate_outputs(class_names, manifest_rows, annotations)

    split_counts = Counter(row["split"] for row in manifest_rows)
    annotation_counts = Counter(annotation.split for annotation in annotations)
    class_counts = Counter(annotation.class_name for annotation in annotations)
    print("Stage 2 dataset split and inspection completed.")
    print(f"Split performed: {split_performed}")
    print(f"Original label backup created: {backup_created}")
    print(f"Total annotation lines: {total_label_lines}")
    print(f"Polygon lines converted to bbox: {polygon_lines_converted}")
    print("Image counts:", dict(split_counts))
    print("Annotation counts:", dict(annotation_counts))
    print("Class counts:", {name: class_counts[name] for name in class_names})


if __name__ == "__main__":
    main()
