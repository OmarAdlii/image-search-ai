import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from loguru import logger

from models.database import insert_product
from models.embedder import ImageTextEmbedder
from utils.config import get_settings
from utils.image_processing import load_image
from utils.text_processing import TextPreprocessor

router = APIRouter(prefix="/products", tags=["products"])
settings = get_settings()

pre = TextPreprocessor()
_executor = ThreadPoolExecutor(max_workers=settings.EMBED_WORKERS)

embedder = ImageTextEmbedder()
embedder.initialize()


@router.post("/", status_code=201)
async def add_product(
    id: str = Form(...),
    name: str = Form(...),
    image: UploadFile = File(...),
):
    try:
        # Read image file
        image_bytes = await image.read()
        img = load_image(image_bytes)

        # Preprocess text
        processed_text = pre.process(name)

        # Offload CPU‑bound embedding tasks to a thread pool
        loop = asyncio.get_event_loop()
        text_vector, img_vector = await asyncio.gather(
            loop.run_in_executor(_executor, embedder.embed_text, processed_text),
            loop.run_in_executor(_executor, embedder.embed_image, img),
        )

        # Insert into database (async)
        result = await insert_product(id, name, img_vector, text_vector)

        logger.info(f"Product inserted | id={result['id']} name={name}")
        return result

    except ValueError as e:
        logger.warning(f"Invalid image: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to insert product: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")