"""
config.py - Semantic_Fashion_AI
Central configuration. All paths and settings live here.
"""

from pathlib import Path

# Project root: this file is src/config.py, so go up two levels
ROOT_DIR = Path(__file__).parent.parent

# Data paths
DATA_DIR      = ROOT_DIR / "data"
PROCESSED_DIR = ROOT_DIR / "data_processed"
INDEX_FILE    = ROOT_DIR / "dataset_index.csv"

# Embeddings
EMBEDDINGS_DIR  = ROOT_DIR / "embeddings"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "embeddings.npz"

# Submissions
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

# Image settings
IMAGE_SIZE = (224, 224)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# CLIP model settings
CLIP_MODEL_NAME = "ViT-B-32-quickgelu"   # was: "ViT-B-32"
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"
CLIP_BATCH_SIZE = 32

# Search settings
DEFAULT_TOP_K = 10

# Auto-create folders that should always exist
REQUIRED_DIRS = [DATA_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, SUBMISSIONS_DIR]

for folder in REQUIRED_DIRS:
    folder.mkdir(parents=True, exist_ok=True)