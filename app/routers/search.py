import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from loguru import logger

from models.database import search_similar_image, search_similar_text
from models.embedder import ImageTextEmbedder
from utils.config import get_settings
from utils.image_processing import load_image
from utils.text_processing import TextPreprocessor

router = APIRouter(prefix="/search", tags=["search"])
settings = get_settings()

_executor = ThreadPoolExecutor(max_workers=settings.EMBED_WORKERS)
embedder = ImageTextEmbedder()
pre = TextPreprocessor()
embedder.initialize()


@router.post("/image")
async def search_products_image(
    image: UploadFile = File(...),
):
    try:
        # Read and validate image
        image_bytes = await image.read()
        if not image.content_type.startswith("image/"):
            raise ValueError("File must be an image")
        if not image_bytes:
            raise ValueError("Empty file")

        img = load_image(image_bytes)

        # Offload CPU‑bound embedding
        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(_executor, embedder.embed_image, img)

        # Perform search
        results = await search_similar_image(vector)

        logger.info(f"Search completed | found={len(results)}")
        return {"count": len(results), "results": results}

    except ValueError as e:
        logger.warning(f"Invalid request: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/text")
async def search_products_text(
    text: str = Query(...),
):
    try:
        # Preprocess and embed
        processed_text = pre.process(text)

        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(_executor, embedder.embed_text, processed_text)

        # Perform search
        results = await search_similar_text(vector)

        logger.info(f"Search completed | found={len(results)}")
        return {"count": len(results), "results": results}

    except ValueError as e:
        logger.warning(f"Invalid request: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")