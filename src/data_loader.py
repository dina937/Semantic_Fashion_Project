"""
data_loader.py - Semantic_Fashion_AI

Scans the dataset, validates images, and returns a pandas DataFrame
with one row per valid image.

Folder layout:
    data/<GENDER>/<category>/<product_id>/<image>.jpg

Run from the project root:
    uv run python -m src.data_loader
    uv run python -m src.data_loader --rescan
"""

from pathlib import Path
import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.config import DATA_DIR, IMAGE_EXTS, INDEX_FILE
# Add this near the top of data_loader.py, with the other constants
SKIP_FILENAME_PATTERNS = ("_segment",)  # exclude segmentation masks


# Then inside scan_dataset(), modify the inner file loop:
for img_path in sorted(product_dir.iterdir()):
    if not img_path.is_file():
        continue
    if img_path.suffix.lower() not in IMAGE_EXTS:
        continue

    # NEW: skip segmentation masks and other label files
    if any(pattern in img_path.stem for pattern in SKIP_FILENAME_PATTERNS):
        continue

    if not is_valid_image(img_path):
        skipped += 1
        continue

    rows.append({...})

def is_valid_image(path: Path) -> bool:
    """Return True if Pillow can open the file without errors."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, SyntaxError):
        return False


def scan_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Walk through the dataset and return a DataFrame with columns:
        path | filename | gender | category | product_id
    """
    rows = []
    skipped = 0

    print(f"Scanning dataset at: {data_dir}")

    # Level 1: gender folders (MEN, WOMEN)
    for gender_dir in sorted(data_dir.iterdir()):
        if not gender_dir.is_dir() or gender_dir.name.startswith("."):
            continue
        gender = gender_dir.name

        # Level 2: category folders (Dresses, Denim, ...)
        for category_dir in sorted(gender_dir.iterdir()):
            if not category_dir.is_dir() or category_dir.name.startswith("."):
                continue
            category = category_dir.name

            # Level 3: product folders (id_00000019, ...)
            for product_dir in sorted(category_dir.iterdir()):
                if not product_dir.is_dir() or product_dir.name.startswith("."):
                    continue
                product_id = product_dir.name

                # Level 4: image files
                for img_path in sorted(product_dir.iterdir()):
                    if not img_path.is_file():
                        continue
                    if img_path.suffix.lower() not in IMAGE_EXTS:
                        continue

                    if not is_valid_image(img_path):
                        skipped += 1
                        continue

                    rows.append({
                        "path":       str(img_path),
                        "filename":   img_path.name,
                        "gender":     gender,
                        "category":   category,
                        "product_id": product_id,
                    })

    df = pd.DataFrame(rows)

    if skipped > 0:
        print(f"Skipped {skipped} corrupted file(s).")

    return df


def get_dataset(force_rescan: bool = False) -> pd.DataFrame:
    """
    Load the dataset index from CSV if it exists, otherwise scan and save.

    Arguments:
        force_rescan: if True, always rescan even if the CSV exists.
    """
    if INDEX_FILE.exists() and not force_rescan:
        print(f"Loading cached index from {INDEX_FILE.name}")
        df = pd.read_csv(INDEX_FILE)
        print(f"Loaded {len(df):,} rows.")
        return df

    df = scan_dataset()
    df.to_csv(INDEX_FILE, index=False)
    print(f"Index saved to {INDEX_FILE.name}")
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print a plain-text summary of the dataset."""
    if df.empty:
        print("No valid images found. Check your data/ folder.")
        return

    print()
    print("DATASET SUMMARY")
    print("-" * 50)
    print(f"Total images       : {len(df):,}")
    print(f"Unique products    : {df['product_id'].nunique():,}")
    print(f"Unique categories  : {df['category'].nunique()}")
    print(f"Unique genders     : {df['gender'].nunique()}")
    print(f"Avg images/product : {len(df) / df['product_id'].nunique():.2f}")

    print("\nImages per gender:")
    print(df["gender"].value_counts().to_string())

    print("\nProducts per gender:")
    print(df.groupby("gender")["product_id"].nunique().to_string())

    print("\nImages per category (top 10):")
    print(df["category"].value_counts().head(10).to_string())

    print("\nSample row:")
    print(df.head(1).to_string(index=False))
    print()


if __name__ == "__main__":
    import sys

    force = "--rescan" in sys.argv
    df = get_dataset(force_rescan=force)
    print_summary(df)