"""Artwork formatting utilities for artwork info and metadata."""

import os
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class ArtworkFormatter:
    """Formats artwork info and metadata for the evolution agent."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize the artwork formatter.

        Args:
            config: Agent configuration dictionary
        """
        self.config = config

    def create_artwork_info(self, generation: int, response_json: Dict[str, Any],
                          image_path: Optional[str], concepts_used: List[str],
                          improved_fitness: bool, fitness_score: float,
                          combined_novelty: float, text_novelty: float,
                          image_novelty: float, save_dir: str,
                          ai_inspiration_metadata: Optional[Dict[str, Any]] = None,
                          concept_selection_analysis: Optional[Dict[str, Any]] = None,
                          llm_decision_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Create the artwork info dictionary.

        Args:
            generation: Generation number
            response_json: JSON response from the LLM
            image_path: Path to generated image (None in text-only mode)
            concepts_used: List of concepts used in this generation
            improved_fitness: Whether fitness improved from previous generation
            fitness_score: Fitness score for this generation
            combined_novelty: Combined novelty score
            text_novelty: Text novelty score
            image_novelty: Image novelty score
            save_dir: Directory where results are saved
            ai_inspiration_metadata: Metadata from AI inspiration provider
            concept_selection_analysis: Analysis of concept selection
            llm_decision_metadata: Metadata from LLM human simulator decision

        Returns:
            Dictionary with complete artwork info
        """
        # Base info
        info = {
            "generation": generation,
            "name": response_json.get("name", ""),
            "prompt": response_json.get("prompt", ""),
            "thought": response_json.get("thought", ""),
            "action": "recombine",  # All unified agents perform recombination
            "concepts_used": concepts_used,
            "new_concept": response_json.get("new_concept", None),
            "new_concepts": response_json.get("new_concepts", []),
            "improved_novelty": improved_fitness,
        }

        # Add image path only if available (not in text-only mode)
        if image_path is not None:
            info["path"] = os.path.relpath(image_path, save_dir)
        else:
            info["path"] = None

        # Add fitness and novelty scores
        info.update({
            "fitness": fitness_score,
            "combined_novelty": float(combined_novelty),
            "text_novelty": float(text_novelty),
            "image_novelty": float(image_novelty)
        })

        # Add concept selection metadata if available
        concept_selection_info = self._get_concept_selection_metadata(
            generation, concept_selection_analysis
        )
        if concept_selection_info:
            info["concept_selection"] = concept_selection_info

        # Add inspiration provider metadata if available (specifically for GPT responses)
        inspiration_provider_info = self._get_inspiration_provider_metadata(
            generation, ai_inspiration_metadata
        )
        if inspiration_provider_info:
            info["inspiration_provider"] = inspiration_provider_info

        # Add LLM human simulator decision metadata if available
        llm_decision_info = self._get_llm_decision_metadata(
            generation, llm_decision_metadata
        )
        if llm_decision_info:
            info["llm_human_decision"] = llm_decision_info

        return info

    def _get_concept_selection_metadata(self, generation: int,
                                       concept_selection_analysis: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Get concept selection metadata for the artwork JSON.

        Args:
            generation: Current generation number
            concept_selection_analysis: Analysis of concept selection

        Returns:
            Dictionary with concept selection metadata or None if not available
        """
        # For generation 0, create metadata based on initial concepts
        if generation == 0:
            initial_concepts = self.config.get("concepts", [])
            return {
                "selected_concepts": initial_concepts,
                "used_ai_suggestion": False,
                "selection_method": "initial_concepts",
                "ai_source": "none"
            }

        # For other generations, use stored analysis if available
        if concept_selection_analysis:
            # Make a copy to avoid modifying the stored analysis
            metadata = dict(concept_selection_analysis)
            # Remove generation field as it's redundant in artwork info
            metadata.pop("generation", None)
            return metadata

        
        return {
            "selected_concepts": [],
            "used_ai_suggestion": False,
            "selection_method": "unknown",
            "ai_source": "none"
        }

    def _get_inspiration_provider_metadata(self, generation: int,
                                          ai_inspiration_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Get inspiration provider metadata for the artwork JSON.

        Only saves for GPT responses to capture the full reasoning and analysis.

        Args:
            generation: Current generation number
            ai_inspiration_metadata: Metadata from AI inspiration provider

        Returns:
            Dictionary with inspiration provider metadata or None if not relevant
        """
        # Only save for generations > 0 and when we have GPT inspiration metadata
        if generation > 0 and ai_inspiration_metadata:
            ai_source = ai_inspiration_metadata.get("source", "none")

            # Only save for GPT responses
            if ai_source == "gpt":
                gpt_response = ai_inspiration_metadata.get("gpt_response", {})
                if gpt_response:
                    # Return the full GPT response which includes analysis, reasoning, etc.
                    return gpt_response

        # Don't save inspiration provider info for other cases
        return None

    def _get_llm_decision_metadata(self, generation: int,
                                  llm_decision_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Get LLM human simulator decision metadata for the artwork JSON.

        Args:
            generation: Current generation number
            llm_decision_metadata: Metadata from LLM human simulator

        Returns:
            Dictionary with LLM decision metadata or None if not available
        """
        # Only save for generations > 0 when LLM human simulator was used
        if generation > 0 and llm_decision_metadata:
            return {
                "thought": llm_decision_metadata.get("thought", ""),
                "reasoning": llm_decision_metadata.get("reasoning", ""),
                "decision": llm_decision_metadata.get("decision", ""),
                "selected_concepts": llm_decision_metadata.get("selected_concepts", [])
            }

        return None

    def create_display_info(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        """Create display info dictionary for the artifact.

        Args:
            artifact: The generated artifact

        Returns:
            Dictionary with display information
        """
        return {
            "name": artifact["name"],
            "prompt": artifact["prompt"],
            "thought": artifact.get("thought", ""),
            "action": "recombine",  # All unified agents perform recombination
            "concepts_used": artifact["concepts_used"],
            "new_concept": artifact.get("new_concept", None),
            "new_concepts": artifact.get("new_concepts", [])
        }
