"""Service for embeddings (text and image)."""
import logging
import numpy as np
from typing import Optional
from PIL import Image
import clip
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel




logger = logging.getLogger(__name__)


class EmbeddingService:
    """Handles text and image embeddings via local models."""

    def __init__(self):
        self._clip_model = None
        self._clip_preprocess = None
        self._transformer_model = None
        self._transformer_tokenizer = None
        self._device = None

    def get_text_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text."""
        return self._get_text_embedding_local(text)

    def get_image_embedding(self, image_path: str) -> Optional[np.ndarray]:
        """Get embedding for image."""
        return self._get_image_embedding_local(image_path)

    def _get_text_embedding_local(self, text: str) -> np.ndarray:
        """Get text embedding using local Sentence Transformer."""
        if self._transformer_model is None:
            self._load_transformer_model()

        try:
            # Tokenize
            encoded = self._transformer_tokenizer(
                [text],
                padding=True,
                truncation=True,
                return_tensors='pt'
            ).to(self._device)

            # Get embeddings
            with torch.no_grad():
                model_output = self._transformer_model(**encoded)

            # Mean pooling
            token_embeddings = model_output[0]
            attention_mask = encoded['attention_mask']
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(
                token_embeddings.size()
            ).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask

            # Normalize
            embeddings = F.normalize(embeddings, p=2, dim=1)

            return embeddings.cpu().numpy()[0]

        except Exception as e:
            logger.error(f"Error in local text embedding: {e}")
            raise


    def _get_image_embedding_local(self, image_path: str) -> np.ndarray:
        """Get image embedding using local CLIP model."""
        if self._clip_model is None:
            self._load_clip_model()

        try:
            # Load and preprocess
            image = self._clip_preprocess(
                Image.open(image_path).convert("RGB")
            ).unsqueeze(0).to(self._device)

            # Get features
            with torch.no_grad():
                features = self._clip_model.encode_image(image)
                embedding = features.cpu().numpy()[0]
                # Normalize
                embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except Exception as e:
            logger.error(f"Error in local image embedding: {e}")
            raise

    def _load_transformer_model(self):
        """Load Sentence Transformer model."""
        logger.info("Loading Sentence Transformer model...")
        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._transformer_tokenizer = AutoTokenizer.from_pretrained(
                'sentence-transformers/all-mpnet-base-v2'
            )
            self._transformer_model = AutoModel.from_pretrained(
                'sentence-transformers/all-mpnet-base-v2'
            ).to(self._device)

            logger.info(f"Loaded on {self._device}")
        except Exception as e:
            logger.error(f"Error loading transformer model: {e}")
            raise

    def _load_clip_model(self):
        """Load CLIP model."""
        logger.info("Loading CLIP model...")
        try:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._clip_model, self._clip_preprocess = clip.load(
                "ViT-L/14",
                device=self._device
            )

            logger.info(f"Loaded on {self._device}")
        except Exception as e:
            logger.error(f"Error loading CLIP model: {e}")
            raise
