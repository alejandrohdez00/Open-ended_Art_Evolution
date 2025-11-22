import numpy as np
from typing import List, Dict, Any

class HistoryRecorder:
    """Records the history of generations, including novelty scores and embeddings"""
    def __init__(self):
        self.generations = []
        self.prompt_texts = []
        self.image_paths = []
        self.fitness_scores = []
        self.combined_novelty_scores = []
        self.text_novelty_scores = []
        self.image_novelty_scores = []
        self.text_embeddings = []
        self.image_embeddings = []
        self.concepts_used = []

    def record_generation(self, generation: int, prompt_text: str, image_path: str,
                         fitness_score: float, combined_novelty: float, text_novelty: float, image_novelty: float,
                         text_embedding: np.ndarray, image_embedding: np.ndarray,
                         concepts_used: List[str]) -> None:
        self.generations.append(generation)
        self.prompt_texts.append(prompt_text)
        self.image_paths.append(image_path)
        self.fitness_scores.append(fitness_score)
        self.combined_novelty_scores.append(combined_novelty)
        self.text_novelty_scores.append(text_novelty)
        self.image_novelty_scores.append(image_novelty)
        self.text_embeddings.append(text_embedding)
        self.image_embeddings.append(image_embedding)
        self.concepts_used.append(concepts_used)

    def get_fitness_history(self) -> List[float]:
        return self.fitness_scores

    def get_novelty_history(self) -> List[float]:
        return self.combined_novelty_scores

    def get_text_novelty_history(self) -> List[float]:
        return self.text_novelty_scores

    def get_image_novelty_history(self) -> List[float]:
        return self.image_novelty_scores

    def get_text_embeddings(self) -> List[np.ndarray]:
        return self.text_embeddings

    def get_image_embeddings(self) -> List[np.ndarray]:
        return self.image_embeddings

    def get_prompt_texts(self) -> List[str]:
        return self.prompt_texts

    def get_image_paths(self) -> List[str]:
        return self.image_paths

    def get_concepts_used(self) -> List[List[str]]:
        return self.concepts_used

    def get_last_generation_data(self) -> Dict[str, Any]:
        """Get data for the last recorded generation"""
        if not self.generations:
            return None

        idx = -1
        return {
            "generation": self.generations[idx],
            "prompt_text": self.prompt_texts[idx],
            "image_path": self.image_paths[idx],
            "fitness_score": self.fitness_scores[idx],
            "combined_novelty": self.combined_novelty_scores[idx],
            "text_novelty": self.text_novelty_scores[idx],
            "image_novelty": self.image_novelty_scores[idx],
            "text_embedding": self.text_embeddings[idx],
            "image_embedding": self.image_embeddings[idx],
            "concepts_used": self.concepts_used[idx]
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert HistoryRecorder to a dictionary for serialization"""
        return {
            "generations": self.generations,
            "prompt_texts": self.prompt_texts,
            "image_paths": self.image_paths,
            "fitness_scores": self.fitness_scores,
            "combined_novelty_scores": [float(score) for score in self.combined_novelty_scores],
            "text_novelty_scores": [float(score) for score in self.text_novelty_scores],
            "image_novelty_scores": [float(score) for score in self.image_novelty_scores],
            "concepts_used": self.concepts_used
        }

    def from_dict(self, data: Dict[str, Any]) -> None:
        """Load HistoryRecorder state from a dictionary"""
        self.generations = data["generations"]
        self.prompt_texts = data["prompt_texts"]
        self.image_paths = data["image_paths"]
        self.fitness_scores = data["fitness_scores"]
        self.combined_novelty_scores = data["combined_novelty_scores"]
        self.text_novelty_scores = data["text_novelty_scores"]
        self.image_novelty_scores = data["image_novelty_scores"]
        self.text_embeddings = []
        self.image_embeddings = []
        self.concepts_used = data["concepts_used"] 