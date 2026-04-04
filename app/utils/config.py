from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):

    IMAGE_MODEL_NAME: str
    TEXT_MODEL_NAME: str
    SIMILARITY_THRESHOLD: float
    TOP_K: int
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    LOG_LEVEL: str
    DB_POOL_MIN: int 
    DB_POOL_MAX: int 
    EMBED_WORKERS: int=2
    COLLECTION_NAME: str="products"
    IMAGE_VECTOR_DIMENSION: int=768
    TEXT_VECTOR_DIMENSION: int=512

    
    class Config:
        env_file = r"E:\snapdeal\image_search\app\.env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()


if __name__ == "__main__":
    get_settings()
    print("Settings loaded successfully.")