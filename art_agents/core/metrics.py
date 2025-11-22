import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


def calculate_novelty(current_embedding: np.ndarray, previous_embeddings: List[np.ndarray]) -> float:
    """
    Calculate novelty as the minimum distance (1 - cosine similarity) to any previous embedding.

    Returns:
        float: Novelty score in the range [0, 1], where higher is more novel
    """
    if not previous_embeddings:
        return 0.0

    current_emb = current_embedding.flatten()
    previous_embs = [emb.flatten() for emb in previous_embeddings]

    similarities = cosine_similarity([current_emb], previous_embs)[0]

    # Novelty is the inverse of maximum similarity to the most similar previous embedding
    max_similarity = np.max(similarities)
    novelty = 1.0 - max_similarity

    return float(novelty)


def evaluate_open_novelty(prompt_text: str, image_path: str, history_recorder, text_only: bool = False, embedding_service=None) -> Dict[str, Any]:
    """
    Evaluate the novelty of both the text prompt and the generated image compared to all
    previous generations.

    Args:
        prompt_text: The text prompt used to generate the artwork
        image_path: Path to the generated image
        history_recorder: HistoryRecorder instance containing previous generation data
        text_only: If True, only calculate text novelty and skip image embedding
        embedding_service: EmbeddingService instance (required)

    Returns:
        Dict with keys:
            success: Whether novelty calculation was successful
            error: Error message if not successful
            text_novelty: Novelty score for the text prompt (0-1)
            image_novelty: Novelty score for the image (0-1, or 0.0 if text_only=True)
            combined_novelty: Combined novelty score (0-1, equals text_novelty if text_only=True)
            text_embedding: Embedding of the text prompt
            image_embedding: Embedding of the image (or None if text_only=True)
    """
    try:
        if embedding_service is None:
            raise ValueError("embedding_service is required")

        text_embedding = embedding_service.get_text_embedding(prompt_text)
        previous_text_embeddings = history_recorder.get_text_embeddings()
        text_novelty = calculate_novelty(text_embedding, previous_text_embeddings)

        if text_only:
            image_embedding = None
            image_novelty = 0.0
            combined_novelty = text_novelty
        else:
            image_embedding = embedding_service.get_image_embedding(image_path)
            previous_image_embeddings = history_recorder.get_image_embeddings()
            image_novelty = calculate_novelty(image_embedding, previous_image_embeddings)
            combined_novelty = (text_novelty + image_novelty) / 2.0

        return {
            "success": True,
            "text_novelty": text_novelty,
            "image_novelty": image_novelty,
            "combined_novelty": combined_novelty,
            "text_embedding": text_embedding,
            "image_embedding": image_embedding
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
