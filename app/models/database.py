import numpy as np
from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from utils.config import get_settings

settings = get_settings()

client: AsyncQdrantClient | None = None
COLLECTION_NAME = settings.COLLECTION_NAME or "products"


async def init_client() -> None:
    """Initialize Qdrant client and ensure collection exists."""
    global client
    if settings.QDRANT_URL:
        client = AsyncQdrantClient(
            url=settings.QDRANT_URL,
            api_key=getattr(settings, "QDRANT_API_KEY", None),
        )
    else:
        client = AsyncQdrantClient(host="localhost", port=6333)

    logger.info(f"Qdrant client initialized: {'local' if not settings.QDRANT_URL else settings.QDRANT_URL}")

    # Ensure exists with named vectors for image & text
    collections = await client.get_collections()  
    if not any(c.name == COLLECTION_NAME for c in collections.collections):
        try:
            image_dim = settings.IMAGE_VECTOR_DIMENSION
            text_dim = settings.TEXT_VECTOR_DIMENSION
        except AttributeError:
            raise RuntimeError("VECTOR_DIMENSIONS must be set in settings: IMAGE_VECTOR_DIMENSION, TEXT_VECTOR_DIMENSION")

        await client.create_collection(  
            collection_name=COLLECTION_NAME,
            vectors_config={
                "image": models.VectorParams(size=image_dim, distance=models.Distance.COSINE),
                "text": models.VectorParams(size=text_dim, distance=models.Distance.COSINE),
            },
        )
        logger.info(f"Collection {COLLECTION_NAME} created with image_dim={image_dim} & text_dim={text_dim}")
    else:
        logger.info(f"Collection {COLLECTION_NAME} already exists.")


async def insert_product(
    id: int,
    name: str,
    image_vector: np.ndarray,
    text_vector: np.ndarray,
) -> dict:
    """Insert a product with image and text embeddings."""
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    await client.upsert(  
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=int(id),
                vectors={
                    "image": image_vector.tolist(),
                    "text": text_vector.tolist()
                },
                payload={
                    "id": id,
                    "name": name
                }
            )
        ],
    )
    logger.info(f"Inserted | id={id} name={name}")
    return {"id": id, "name": name}


async def search_similar_image(
    image_vector: np.ndarray,
) -> list[dict]:
    """Search similar products by image vector."""
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    results = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=image_vector.tolist(),
        using="image",
        limit=settings.TOP_K,
        score_threshold=settings.SIMILARITY_THRESHOLD,
        with_payload=True,
    )

    return [
        {
            "id": hit.payload.get("id"),
            "name": hit.payload.get("name"),
            "score": hit.score
        }
        for hit in results.points  
    ]


async def search_similar_text(
    text_vector: np.ndarray
) -> list[dict]:
    """Search similar products by text vector."""
    if client is None:
        raise RuntimeError("Qdrant client is not initialized")

    results = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=text_vector.tolist(),
        using="text",
        limit=settings.TOP_K,
        score_threshold=settings.SIMILARITY_THRESHOLD,
        with_payload=True,
    )

    return [
        {
            "id": hit.payload.get("id"),
            "name": hit.payload.get("name"),
            "score": hit.score
        }
        for hit in results.points 
    ]