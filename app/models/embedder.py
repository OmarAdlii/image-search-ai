import sys
import os
sys.path.append(os.path.abspath(r"E:\snapdeal\image_search\app"))
import torch
import numpy as np
from transformers import CLIPProcessor, CLIPVisionModel
from PIL import Image
from loguru import logger
from sentence_transformers import SentenceTransformer
from utils.config import get_settings


settings = get_settings()

class ImageTextEmbedder:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(self) -> None:
        if self._initialized:
            return

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading models on device '{self.device}'")

        # --- Image model (CLIP Vision) ---
        self.vision_model = CLIPVisionModel.from_pretrained(
            settings.IMAGE_MODEL_NAME, use_safetensors=True,
            ignore_mismatched_sizes=False
        )
        self.processor = CLIPProcessor.from_pretrained(
            settings.IMAGE_MODEL_NAME,
            use_fast=False
        )
        self.vision_model.eval().to(self.device)

        if self.device == "cuda":
            self.vision_model = self.vision_model.half()
            logger.info("Using FP16 precision on CUDA for image model")

        # --- Text model (sentence-transformers) ---
        self.text_model = SentenceTransformer(
            settings.TEXT_MODEL_NAME,
            device=self.device
        )

        self._initialized = True
        logger.info("Models ready")

    @torch.no_grad()
    def embed_image(self, image: Image.Image) -> np.ndarray:
        """Return normalized image embedding."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        if self.device == "cuda":
            inputs = {
                k: v.half() if v.dtype == torch.float32 else v
                for k, v in inputs.items()
            }

        outputs = self.vision_model(**inputs)
        features = outputs.pooler_output  # shape [1, hidden_dim]

        # Normalize
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()[0]

    def embed_text(self, text: str) -> np.ndarray:
        """Return normalized text embedding using sentence-transformers."""
        # sentence-transformers handles tokenization internally
        features = self.text_model.encode(text, normalize_embeddings=True)
        return features

# Singleton instance
embedder = ImageTextEmbedder()
embedder.initialize()