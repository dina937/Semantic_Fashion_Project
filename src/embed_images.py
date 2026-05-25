"""
embed_images.py - Semantic_Fashion_AI

Generates CLIP embeddings for every image in the dataset and saves
them to a single .npz file for fast loading later.

Output file contains:
    vectors  - shape (N, 512), float32, L2-normalized
    paths    - shape (N,),    string, processed image paths

Run from the project root:
    uv run python -m src.embed_images
    uv run python -m src.embed_images --redo
"""

from pathlib import Path
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

from src.config import (
    DATA_DIR,
    PROCESSED_DIR,
    EMBEDDINGS_FILE,
    CLIP_MODEL_NAME,
    CLIP_PRETRAINED,
    CLIP_BATCH_SIZE,
)
from src.data_loader import get_dataset


def pick_device() -> str:
    """Use GPU if available, otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_clip_model(device: str):
    """Load the CLIP model and its image preprocessor."""
    print(f"Loading CLIP model: {CLIP_MODEL_NAME} ({CLIP_PRETRAINED})")
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME,
        pretrained=CLIP_PRETRAINED,
    )
    model = model.to(device)
    model.eval()
    print(f"Model loaded on: {device}")
    return model, preprocess


def get_processed_path_for_row(row) -> Path:
    """
    Map a raw image path from the dataset index to its processed
    counterpart in data_processed/.

    Example:
        data/MEN/Denim/id_00000080/01_1_front.jpg
        -> data_processed/MEN/Denim/id_00000080/01_1_front.jpg
    """
    raw_path = Path(row["path"])
    relative = raw_path.relative_to(DATA_DIR).with_suffix(".jpg")
    return PROCESSED_DIR / relative


def embed_batch(model, preprocess, paths, device) -> np.ndarray:
    """Run one batch of images through CLIP and return their embeddings."""
    images = [preprocess(Image.open(p).convert("RGB")) for p in paths]
    batch_tensor = torch.stack(images).to(device)

    with torch.no_grad():
        features = model.encode_image(batch_tensor)
        features = features / features.norm(dim=-1, keepdim=True)

    return features.cpu().numpy().astype(np.float32)


def embed_all(skip_existing: bool = True) -> None:
    """Generate embeddings for every image and save to EMBEDDINGS_FILE."""
    if skip_existing and EMBEDDINGS_FILE.exists():
        print(f"Embeddings already exist at: {EMBEDDINGS_FILE}")
        print("Pass --redo to regenerate.")
        return

    # Build list of processed image paths from the dataset index
    df = get_dataset()
    processed_paths = [str(get_processed_path_for_row(row))
                       for _, row in df.iterrows()]

    # Sanity check: make sure the first few processed images exist
    missing = [p for p in processed_paths[:5] if not Path(p).exists()]
    if missing:
        print("ERROR: Some processed images are missing. Examples:")
        for p in missing:
            print(f"  {p}")
        print("Run 'uv run python -m src.preprocess' first.")
        return

    # Load CLIP
    device = pick_device()
    model, preprocess = load_clip_model(device)

    # Embed in batches
    print(f"Embedding {len(processed_paths):,} images "
          f"(batch size {CLIP_BATCH_SIZE})")

    all_vectors = []
    for i in tqdm(range(0, len(processed_paths), CLIP_BATCH_SIZE),
                  desc="Embedding"):
        batch_paths = processed_paths[i : i + CLIP_BATCH_SIZE]
        vectors = embed_batch(model, preprocess, batch_paths, device)
        all_vectors.append(vectors)

    vectors = np.vstack(all_vectors)
    paths_array = np.array(processed_paths)

    np.savez(EMBEDDINGS_FILE, vectors=vectors, paths=paths_array)

    print()
    print("EMBEDDINGS COMPLETE")
    print("-" * 45)
    print(f"Vectors shape : {vectors.shape}")
    print(f"Dtype         : {vectors.dtype}")
    print(f"Saved to      : {EMBEDDINGS_FILE}")
    print(f"File size     : {EMBEDDINGS_FILE.stat().st_size / 1e6:.1f} MB")
    print()


if __name__ == "__main__":
    import sys
    skip = "--redo" not in sys.argv
    embed_all(skip_existing=skip)