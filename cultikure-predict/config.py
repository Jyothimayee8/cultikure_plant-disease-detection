"""
config.py — CultiKure Application Configuration
=================================================
Loads settings from environment variables (or .env via python-dotenv).
Three tiers: DevelopmentConfig, ProductionConfig, TestingConfig.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class BaseConfig:
    # ── Security ──────────────────────────────────────────────────────────────
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-me-in-production-use-a-long-random-string")

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    SQLALCHEMY_DATABASE_URI     = os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:password@localhost:5432/cultikure"   # dev default
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # ── Paths ─────────────────────────────────────────────────────────────────
    BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER  = os.path.join(BASE_DIR, "static", "uploads")
    DATA_DIR       = os.path.join(BASE_DIR, "data")
    MODEL_PATH     = os.path.join(BASE_DIR, "trained_model.pth")

    # ── Upload restrictions ───────────────────────────────────────────────────
    ALLOWED_EXTENSIONS  = {"jpg", "jpeg", "png", "avif"}
    MAX_CONTENT_LENGTH  = 10 * 1024 * 1024

    # ── Upload cleanup ────────────────────────────────────────────────────────
    UPLOAD_MAX_AGE_SECONDS = 3600
    UPLOAD_MAX_FILES       = 200

    # ── Image proxy ───────────────────────────────────────────────────────────
    PROXY_TIMEOUT          = 8
    PROXY_MAX_CACHE        = 500

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

    # ── Model ─────────────────────────────────────────────────────────────────
    NUM_CLASSES = 39


class DevelopmentConfig(BaseConfig):
    DEBUG   = True
    TESTING = False


class ProductionConfig(BaseConfig):
    DEBUG   = False
    TESTING = False
    SECRET_KEY = os.environ.get("SECRET_KEY")

    @classmethod
    def validate(cls):
        missing = []
        if not cls.SECRET_KEY:
            missing.append("SECRET_KEY")
        if not os.environ.get("DATABASE_URL"):
            missing.append("DATABASE_URL")
        if missing:
            raise RuntimeError(
                f"Missing required environment variables: {', '.join(missing)}. "
                "Set them before starting the production server."
            )


class TestingConfig(BaseConfig):
    DEBUG   = False
    TESTING = True
    SECRET_KEY          = "test-secret-key"
    SQLALCHEMY_DATABASE_URI = "postgresql://postgres:password@localhost:5432/cultikure_test"


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production":  ProductionConfig,
    "testing":     TestingConfig,
}

def get_config():
    env = os.environ.get("FLASK_ENV", "development").lower()
    cfg = CONFIG_MAP.get(env, DevelopmentConfig)
    if hasattr(cfg, "validate"):
        cfg.validate()
    return cfg
