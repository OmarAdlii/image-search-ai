import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, Depends, Header
from loguru import logger

from models.database import search_similar_image, search_similar_text
from models.embedder import embedder
from models.stt import stt_service, AudioValidationError, Language
from utils.config import get_settings
from utils.image_processing import load_image
from utils.text_processing import TextPreprocessor



settings = get_settings()

API_KEY = settings.API_KEY

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized") 
    
    
_executor = ThreadPoolExecutor(max_workers=settings.EMBED_WORKERS)

pre = TextPreprocessor()
embedder.initialize()

router = APIRouter(prefix="/search", tags=["search"], dependencies=[Depends(verify_api_key)])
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
    


@router.post("/speech")
async def search_products_speech(
    file: UploadFile = File(...),
    language: Language = "ar",
):
    try:
        audio_bytes = await file.read()
        result = await stt_service.speech_to_text(   
            audio_bytes=audio_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type or "",
            language=language,
        )
        
        if language == "both":
            text = result.get("arabic") or result.get("english") or ""
        else:
            text = result.get("text", "")
        
        if not text:
            raise ValueError("Empty transcription result")

        # Preprocess and embed
        processed_text = pre.process(text)
        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(_executor, embedder.embed_text, processed_text)

        # Perform search
        results = await search_similar_text(vector)

        logger.info(f"Search completed | found={len(results)}")
        return {"count": len(results), "results": results}

    except AudioValidationError as e:
        logger.warning(f"Invalid audio: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        logger.error(f"STT provider error: {e}")
        raise HTTPException(status_code=502, detail="Speech recognition service error")
    except ValueError as e:
        logger.warning(f"Invalid request: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")