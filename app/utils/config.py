from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):

    IMAGE_MODEL_NAME: str
    TEXT_MODEL_NAME: str
    SIMILARITY_THRESHOLD: float
    TOP_K: int
    QDRANT_URL: str | None = None
    LOG_LEVEL: str
    DB_POOL_MIN: int 
    DB_POOL_MAX: int 
    EMBED_WORKERS: int=2
    COLLECTION_NAME: str="products"
    IMAGE_VECTOR_DIMENSION: int=768
    TEXT_VECTOR_DIMENSION: int=512
    
    STT_PROVIDER: str = "openai"            # openai | gemini | munsit
    STT_MODEL: str = "whisper-1"             # openai: whisper-1 | gemini: gemini-2.0-flash | munsit: munsit-1
    STT_LANGUAGE: str = "ar"                 # ar | en | both  (munsit: Arabic only)
    MAX_FILE_SIZE_MB: float = 25.0
    ALLOWED_AUDIO_TYPES: list[str] = ["audio/mpeg", "audio/wav", "audio/webm", "audio/ogg", "audio/mp4", "audio/flac"]

    OPENAI_API_KEY: str 
    GEMINI_API_KEY: str 
    MUNSIT_API_KEY: str 
    QDRANT__SERVICE__API_KEY: str | None = None 


    API_KEY: str
    @property
    def MAX_FILE_SIZE_BYTES(self) -> float:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()


if __name__ == "__main__":
    get_settings()
    print("Settings loaded successfully.")