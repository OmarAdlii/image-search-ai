import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from models.database import init_client
from models.embedder import embedder
from routers.products import router as products_router
from routers.search import router as search_router
from utils.config import get_settings


settings = get_settings()
logger.remove()
logger.add(
    sys.stdout,
    level=settings.LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)
logger.add(
    "logs/app.log",
    rotation="20 MB",
    retention="14 days",
    compression="zip",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} | {message}",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")
    embedder.initialize()
    await init_client()
    logger.info("Application ready")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Image Search API",
    description="Visual similarity search using CLIP embeddings + pgvector",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(products_router)
app.include_router(search_router)


@app.get("/health")
async def health():
    return {"status": "ok"}