import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Depends, Header
from loguru import logger

from models.database import insert_product
from models.embedder import ImageTextEmbedder
from utils.config import get_settings
from utils.image_processing import load_image
from utils.text_processing import TextPreprocessor




settings = get_settings()



API_KEY = settings.API_KEY

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

pre = TextPreprocessor()
_executor = ThreadPoolExecutor(max_workers=settings.EMBED_WORKERS)

embedder = ImageTextEmbedder()
embedder.initialize()

router = APIRouter(prefix="/products", tags=["products"], dependencies=[Depends(verify_api_key)])

async def _process_single(id: str, name: str, image: UploadFile) -> dict:
    """Process and insert a single product."""
    image_bytes = await image.read()
    img = load_image(image_bytes)
    processed_text = pre.process(name)

    loop = asyncio.get_event_loop()
    text_vector, img_vector = await asyncio.gather(
        loop.run_in_executor(_executor, embedder.embed_text, processed_text),
        loop.run_in_executor(_executor, embedder.embed_image, img),
    )

    result = await insert_product(id, name, img_vector, text_vector)
    logger.info(f"Product inserted | id={result['id']} name={name}")
    return result


@router.post("/", status_code=201)
async def add_products_batch(
    ids: list[str] = Form(...),
    names: list[str] = Form(...),
    images: list[UploadFile] = File(...),
):
    # ── Validate all lists are the same length ──────────────────────────────
    if not (len(ids) == len(names) == len(images)):
        raise HTTPException(
            status_code=400,
            detail=f"Mismatched inputs: ids={len(ids)}, names={len(names)}, images={len(images)}",
        )

    if len(ids) == 0:
        raise HTTPException(status_code=400, detail="Batch must contain at least one product.")

    # ── Process all products concurrently ───────────────────────────────────
    tasks = [
        _process_single(id, name, image)
        for id, name, image in zip(ids, names, images)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # ── Separate successes from failures ────────────────────────────────────
    successes, failures = [], []

    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.warning(f"Failed to insert product id={ids[i]}: {result}")
            failures.append({"id": ids[i], "error": str(result)})
        else:
            successes.append(result)

    if failures and not successes:
        raise HTTPException(status_code=500, detail={"message": "All products failed.", "failures": failures})

    return {
        "inserted": len(successes),
        "failed": len(failures),
        "results": successes,
        "errors": failures,
    }