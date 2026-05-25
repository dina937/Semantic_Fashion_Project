"""
preprocess.py - Semantic_Fashion_AI

Resizes every image in the dataset to IMAGE_SIZE and saves it to
data_processed/ with the same folder structure.

Run from the project root:
    uv run python -m src.preprocess
    uv run python -m src.preprocess --redo
"""

from pathlib import Path
from PIL import Image
from tqdm import tqdm

from src.config import DATA_DIR, PROCESSED_DIR, IMAGE_SIZE
from src.data_loader import get_dataset


def process_image(src_path: Path, dst_path: Path, size=IMAGE_SIZE) -> bool:
    """
    Open one image, convert to RGB, resize, and save as JPEG.
    Returns True on success, False on failure.
    """
    try:
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(size, Image.LANCZOS)

            dst_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst_path, format="JPEG", quality=90)
        return True
    except Exception as e:
        print(f"Failed: {src_path.name} -> {e}")
        return False


def get_processed_path(src_path: Path) -> Path:
    """
    Map a raw image path to its processed counterpart.

    Example:
        data/MEN/Denim/id_00000080/01_1_front.jpg
        -> data_processed/MEN/Denim/id_00000080/01_1_front.jpg
    """
    relative = src_path.relative_to(DATA_DIR).with_suffix(".jpg")
    return PROCESSED_DIR / relative


def preprocess_all(skip_existing: bool = True) -> None:
    """
    Resize every image listed in the dataset index.

    Arguments:
        skip_existing: if True, skip images that already exist in
                       data_processed/ (allows resuming after interruption).
    """
    df = get_dataset()

    print(f"Preprocessing {len(df):,} images -> {PROCESSED_DIR}")
    print(f"Target size: {IMAGE_SIZE}")

    processed = 0
    skipped   = 0
    failed    = 0

    for src_str in tqdm(df["path"], desc="Resizing"):
        src_path = Path(src_str)
        dst_path = get_processed_path(src_path)

        if skip_existing and dst_path.exists():
            skipped += 1
            continue

        if process_image(src_path, dst_path):
            processed += 1
        else:
            failed += 1

    print()
    print("PREPROCESSING COMPLETE")
    print("-" * 45)
    print(f"Processed : {processed:,}")
    print(f"Skipped   : {skipped:,}  (already existed)")
    print(f"Failed    : {failed:,}")
    print()


if __name__ == "__main__":
    import sys

    skip = "--redo" not in sys.argv
    preprocess_all(skip_existing=skip)