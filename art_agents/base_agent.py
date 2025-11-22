import json
import os
import time
import sys
import openai
from typing import List, Dict, Optional, Any, Tuple
from safetensors.numpy import save_file as save_numpy_tensors, load_file as load_numpy_tensors
import numpy as np
import logging

from .core.novelty import NoveltyPool
from .core.history import HistoryRecorder

logger = logging.getLogger(__name__)


class ArtEvolutionBaseAgent:
    """Streamlined base class for art evolution agents with shared functionality.
    
    This base class provides all the common infrastructure needed by art evolution agents:
    - OpenAI client management
    - Novelty pool and history tracking
    - State persistence (save/load)
    - Configuration management
    - Embedding storage and retrieval
    
    """
    
    def __init__(self):
        """Initialize the base agent."""
        self.messages = []
        self.config = {}
        self.client = None
        
        self.novelty_pool = None
        self.history_recorder = None
        
        self.fitness_history = []
        self.novelty_history = []
        self.text_novelty_history = []
        self.image_novelty_history = []
        self.text_embeddings = []
        self.image_embeddings = []
    
    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialize the agent with configuration.
        
        Args:
            config: Configuration dictionary containing agent settings
        """
        self.config = config
        self.client = openai.OpenAI()
        
        self.novelty_pool = NoveltyPool(
            config["concepts"], 
            config.get("max_unsuccessful_uses", 3)
        )
        
        self.history_recorder = HistoryRecorder()

        save_dir_for_this_run = self.config.get("save_dir")
        if save_dir_for_this_run:
            self._persist_config(save_dir_for_this_run)
        
        if config.get("resume"):
            self._load_from_resume_path(config["resume"])
        else:
            self.messages = []
    
    def _load_from_resume_path(self, resume_path: str) -> None:
        """Load saved state when resuming from a previous run.

        Args:
            resume_path: Path to the run directory or messages.json file to resume from
        """
        if os.path.isdir(resume_path):
            messages_path = os.path.join(resume_path, "messages.json")
        else:
            messages_path = resume_path

        self.messages = json.load(open(messages_path, "r"))

        if self.messages and self.messages[-1]["role"] == "assistant":
            logger.info("Last message was from assistant - removing to retry generation")
            self.messages.pop()

        if self.messages and self.messages[-1]["role"] != "user":
            raise ValueError(f"Expected last message to be from user, got: {self.messages[-1]['role']}")

        self._load_novelty_pool(messages_path)

        self._load_history(messages_path)

        logger.info(f"Resumed from: {messages_path}")
    
    def _load_novelty_pool(self, resume_path: str) -> None:
        """Load the novelty pool from disk.
        
        Args:
            resume_path: Path to the messages.json file (used to find novelty_pool.json)
        """
        pool_path = os.path.dirname(resume_path) + "/novelty_pool.json"
        if os.path.exists(pool_path):
            with open(pool_path, "r") as f:
                pool_data = json.load(f)
                self.novelty_pool.from_dict(pool_data)
            logger.info(f"Loaded novelty pool from: {pool_path}")
    
    def _load_history(self, resume_path: str) -> None:
        """Load the history from disk.
        
        Args:
            resume_path: Path to the messages.json file (used to find history files)
        """
        history_json_path = os.path.dirname(resume_path) + "/history.json"
        embeddings_path = os.path.dirname(resume_path) + "/embeddings.safetensors"

        if os.path.exists(history_json_path):
            with open(history_json_path, "r") as f:
                history_data = json.load(f)
                self.history_recorder.from_dict(history_data)
            logger.info(f"Loaded history (excluding embeddings) from: {history_json_path}")
            
            self.fitness_history = self.history_recorder.get_fitness_history()
            self.novelty_history = self.history_recorder.get_novelty_history()
            self.text_novelty_history = self.history_recorder.get_text_novelty_history()
            self.image_novelty_history = self.history_recorder.get_image_novelty_history()

        if os.path.exists(embeddings_path):
            try:
                loaded_tensor_dict = load_numpy_tensors(embeddings_path)
                
                # Load text embeddings
                stacked_text_embeddings = loaded_tensor_dict.get("text_embeddings")
                if stacked_text_embeddings is not None and stacked_text_embeddings.size > 0:
                    self.text_embeddings = [np.array(emb) for emb in stacked_text_embeddings]
                else:
                    self.text_embeddings = []

                # Load image embeddings
                stacked_image_embeddings = loaded_tensor_dict.get("image_embeddings")
                if stacked_image_embeddings is not None and stacked_image_embeddings.size > 0:
                    self.image_embeddings = [np.array(emb) for emb in stacked_image_embeddings]
                else:
                    self.image_embeddings = []
                
                # Update history recorder with embeddings
                self.history_recorder.text_embeddings = self.text_embeddings
                self.history_recorder.image_embeddings = self.image_embeddings
                logger.info(f"Loaded embeddings from: {embeddings_path}")
            except Exception as e:
                logger.error(f"Error loading embeddings from {embeddings_path}: {e}. Continuing without them.")
                self.text_embeddings = []
                self.image_embeddings = []
                self.history_recorder.text_embeddings = []
                self.history_recorder.image_embeddings = []
        else:
            logger.info(f"Embeddings file not found: {embeddings_path}. Initializing empty embeddings.")
            self.text_embeddings = []
            self.image_embeddings = []
            self.history_recorder.text_embeddings = []
            self.history_recorder.image_embeddings = []
            
        if os.path.exists(history_json_path) and not os.path.exists(embeddings_path):
            self.text_embeddings = self.history_recorder.get_text_embeddings()
            self.image_embeddings = self.history_recorder.get_image_embeddings()
    
    def _persist_config(self, save_dir: str) -> None:
        """Persist the agent's current configuration to config.json.
        
        Args:
            save_dir: Directory to save the configuration in
        """
        if not save_dir:
            logger.error("save_dir not provided to _persist_config. Cannot save config.json.")
            return
        try:
            config_path = os.path.join(save_dir, "config.json")
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, "w") as f:
                json.dump(self.config, f, indent=4)
            logger.info(f"Agent configuration saved to: {config_path}")
        except Exception as e:
            logger.error(f"Error saving agent configuration to {config_path}: {e}")

    def save_state(self, save_dir: str) -> None:
        """Save the agent's complete state to disk.
        
        Args:
            save_dir: Directory to save all state files to
        """
        with open(os.path.join(save_dir, "messages.json"), "w") as f:
            json.dump(self.messages, f, indent=4)
            
        with open(os.path.join(save_dir, "novelty_pool.json"), "w") as f:
            json.dump(self.novelty_pool.to_dict(), f, indent=4)
            
        with open(os.path.join(save_dir, "history.json"), "w") as f:
            json.dump(self.history_recorder.to_dict(), f, indent=4)

        self._save_embeddings(save_dir)

        self._save_visualization_history(save_dir)

        logger.info(f"Agent state saved to: {save_dir}")
    
    def _save_embeddings(self, save_dir: str) -> None:
        """Save embeddings to safetensors format.
        
        Args:
            save_dir: Directory to save embeddings to
        """
        embeddings_to_save = {}
        
        #Text embeddings
        if self.text_embeddings and all(isinstance(emb, np.ndarray) for emb in self.text_embeddings):
            try:
                embeddings_to_save["text_embeddings"] = np.stack(self.text_embeddings)
            except ValueError as e:
                logger.warning(f"Could not stack text_embeddings: {e}. Saving as empty array.")
                embeddings_to_save["text_embeddings"] = np.array([])
        else:
            embeddings_to_save["text_embeddings"] = np.array([])

        # Image embeddings
        if self.image_embeddings and all(isinstance(emb, np.ndarray) for emb in self.image_embeddings):
            try:
                embeddings_to_save["image_embeddings"] = np.stack(self.image_embeddings)
            except ValueError as e:
                logger.warning(f"Could not stack image_embeddings: {e}. Saving as empty array.")
                embeddings_to_save["image_embeddings"] = np.array([])
        else:
            embeddings_to_save["image_embeddings"] = np.array([])

        # Save if we have any non-empty embeddings
        save_safetensors_file = (
            (embeddings_to_save.get("text_embeddings") is not None and embeddings_to_save["text_embeddings"].size > 0) or
            (embeddings_to_save.get("image_embeddings") is not None and embeddings_to_save["image_embeddings"].size > 0)
        )

        if save_safetensors_file:
            try:
                save_numpy_tensors(embeddings_to_save, os.path.join(save_dir, "embeddings.safetensors"))
                logger.info(f"Embeddings saved to: {os.path.join(save_dir, 'embeddings.safetensors')}")
            except Exception as e:
                logger.error(f"Error saving embeddings to safetensors: {e}")
    
    def _save_visualization_history(self, save_dir: str) -> None:
        """Save history data specifically for visualization.
        
        Args:
            save_dir: Directory to save visualization history to
        """
        history_data = {
            "fitness_history": self.fitness_history,
            "novelty_history": self.novelty_history,
            "text_novelty_history": self.text_novelty_history,
            "image_novelty_history": self.image_novelty_history,
        }
        with open(os.path.join(save_dir, "visualization_history.json"), "w") as f:
            json.dump(history_data, f, indent=4)
    
    def load_state(self, save_dir: str) -> None:
        """Load the agent's state from disk.
        
        Args:
            save_dir: Directory to load state from
        """
        # Load conversation history
        messages_path = os.path.join(save_dir, "messages.json")
        if os.path.exists(messages_path):
            with open(messages_path, "r") as f:
                self.messages = json.load(f)
        
        # Load novelty pool state
        pool_path = os.path.join(save_dir, "novelty_pool.json")
        if os.path.exists(pool_path):
            with open(pool_path, "r") as f:
                pool_data = json.load(f)
                self.novelty_pool.from_dict(pool_data)
        
        # Load history recorder state
        history_path = os.path.join(save_dir, "history.json")
        if os.path.exists(history_path):
            with open(history_path, "r") as f:
                history_data = json.load(f)
                self.history_recorder.from_dict(history_data)
            
            # Extract history from the recorder
            self.fitness_history = self.history_recorder.get_fitness_history()
            self.novelty_history = self.history_recorder.get_novelty_history()
            self.text_novelty_history = self.history_recorder.get_text_novelty_history()
            self.image_novelty_history = self.history_recorder.get_image_novelty_history()
            self.text_embeddings = self.history_recorder.get_text_embeddings()
            self.image_embeddings = self.history_recorder.get_image_embeddings()
    
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the agent's current state.
        
        Returns:
            Dictionary with agent statistics
        """
        return {
            "generations_completed": len(self.fitness_history),
            "total_concepts": len(self.novelty_pool.get_concepts()) if self.novelty_pool else 0,
            "original_concepts": len(self.novelty_pool.get_original_concepts()) if self.novelty_pool else 0,
            "conversation_length": len(self.messages),
            "has_embeddings": len(self.text_embeddings) > 0 or len(self.image_embeddings) > 0,
            "config_keys": list(self.config.keys()) if self.config else []
        } 