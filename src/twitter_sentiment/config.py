"""
Configuration utilities for the twitter_sentiment project.
This module will later hold path constants and training configuration.
"""

from pathlib import Path

# Project root will be refined later if needed.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
