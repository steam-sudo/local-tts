from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    model_id: str = "mlx-community/Breeze-TTS-2-mlx-8bit"
    default_voice: str = ""
    api_key: str = ""
    preload_model: bool = True

    max_chars_per_chunk: int | None = None
    sentence_pause_ms: int = 250
    paragraph_pause_ms: int = 450
    loudnorm: bool = True
    streaming_interval: float = 1.5

    voices_dir: Path = BASE_DIR / "voices"

    @field_validator("max_chars_per_chunk", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value


settings = Settings()
settings.voices_dir.mkdir(parents=True, exist_ok=True)
