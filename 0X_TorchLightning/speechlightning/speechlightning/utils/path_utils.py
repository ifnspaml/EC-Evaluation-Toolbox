import os
from pathlib import Path

from omegaconf import OmegaConf

CACHE_DIR_ENV = "SL_CACHE_DIR"


def get_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def get_resources() -> Path:
    return get_root() / "resources"


def get_default_cache_dir() -> Path:
    """Dataset cache directory if none is configured: $SL_CACHE_DIR or <repository root>/cache."""
    return Path(os.environ.get(CACHE_DIR_ENV, get_root() / "cache"))


def register_resolvers() -> None:
    """Register the OmegaConf resolvers used by the configs (needed before composing them)."""
    if not OmegaConf.has_resolver("sl_root"):
        OmegaConf.register_new_resolver("sl_root", lambda: str(get_root()))
