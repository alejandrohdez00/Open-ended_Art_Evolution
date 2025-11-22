"""Unified prompt formatting and templates for the art evolution agent."""

from typing import Dict, Any, List, Optional
import logging
from .config import get_condition_config

logger = logging.getLogger(__name__)


class PromptFormatter:
    """Handles all prompt construction and templates for the evolution agent."""

    # Base prompts for different experimental conditions
    EXPERIMENTAL_SYSTEM_PROMPT = """You are an AI artistic innovator participating in a creative experiment. Your goal is to continually produce artwork that maximizes novelty while exploring strategic combinations of concepts.

In each generation, you will be provided with an updated concept pool that includes new concept(s) selected through a human-AI collaboration process. You can see these as a kind of serendipitous discovery process. Your task is to:

1. RECEIVE your updated concept pool (concepts are managed externally)
2. Create an artwork using your selected concepts. You may combine as many concepts from the pool as you like, but be strategic, in some cases, using too many may result in vague or uninteresting outcomes, while using too few might limit creative depth. Aim for novel, unprecedented and interesting combinations. The provided concept pool is designed to support this process and encourage serendipitous discoveries, so take advantage of it to discover new connections between concepts.
3. FOCUS on maximizing novelty through novel, unprecedented but interesting combinations

IMPORTANT: You have creative freedom to select the combination of concepts you want. Focus on creating combinations that will maximize novelty scores and create interesting combinations that have never been done before."""

    # Fitness information for all conditions
    NOVELTY_FITNESS = """NOVELTY-BASED FITNESS:
- Your fitness is determined by novelty scores (combined, text, and image novelty)
- Novelty is calculated using CLIP embeddings:
  * Text Novelty: Measures how different your prompt text is from previous prompts
  * Image Novelty: Measures how different the generated image is from previous images
  * Combined Novelty: A weighted combination of text and image novelty
- Higher novelty scores mean the creation is more different from previous generations
- Primary goal: Maximize novelty scores
- Try to identify patterns in what receives higher novelty scores and adapt accordingly
- You should learn from previous scores to guide your new creations
- You should aim to create combinations that have never been done before."""

    JSON_STRUCTURE_EXPERIMENTAL = """
When you respond, you must output a valid JSON object with the following structure:
{
    "thought": "Here you develop your thinking carefully to fulfill your optimization objective. Write as long as you need, but address the following points: Articulate your thought process for selecting concepts from your pool. Reason about what connections have you discovered in a serendipitous way analysing the concept pool. Then, explain why you chose these specific concepts and why you chose the specific amount of concepts. Express how their combination could lead to novelty and interestingness, and what makes this combination unique. Think deeply about which concepts to combine trivially and which need to be combined in a more creative, non-trivial way.",
    "name": "Name of your artwork",
    "concepts_used": ["List of concepts you strategically selected for this combination"],
    "prompt": "The exact prompt to generate the artwork. When you are using an artistic style as concept, make this clear in the prompt for the image generation. When describing scenes, use exact colors and clear spatial relationships of the elements. Specify physical characteristics rather than subjective qualities. Define lighting sources and conditions precisely. Include environmental details with technical accuracy. Replace atmospheric/emotional language with observable features. Focus on what the elements ARE rather than how they make you feel or the purpose of the painting. ONLY DESCRIBE THE IMAGE."
}
"""

    EXPERIMENTAL_GUIDELINES = """
IMPORTANT: Do not include duplicate keys in your JSON response. Each key should appear exactly once. Always respond with valid JSON format.

IMPORTANT (2): Make sure you are not including in the prompt a concept that is not listed in your concepts used, for example, if you are using the concept "landscape" only, you cannot include an storm in the prompt, as the "storm" should be in the concepts used.
"""

    CONCEPT_EXPIRY_RULES = """

CONCEPT EXPIRY RULES:
- Concepts that are used in several consecutive generations without improving fitness will EXPIRE and be removed from the pool
- Expired concepts cannot be used or reintroduced
- The original concepts (those provided at the start) never expire and can always be used
- When a list of expired concepts is provided, make sure not to use any of them in your combination"""

    PRESERVE_ORIGINAL_RULES = """

ORIGINAL CONCEPTS PRESERVATION RULE ACTIVATED:
- The original concepts (those provided at the start) MUST ALWAYS be included in your recombination
- Each artwork you create MUST incorporate ALL of the original concepts
- You can add new concepts to the combination, but you cannot omit any of the original ones"""

    LEARNING_GUIDANCE_EXPERIMENTAL = """

NOVELTY LEARNING:
- When provided with previous scores, analyze what elements might have led to higher or lower novelty scores
- Adapt your strategy based on this analysis
- Consider both the concepts used and how they were combined
"""

    def __init__(self, condition: str, config: Dict[str, Any]):
        """Initialize the prompt formatter.

        Args:
            condition: Experimental condition ('gpt', 'random')
            config: Agent configuration dictionary
        """
        self.condition = condition
        self.config = config

    def get_system_prompt(self) -> str:
        """Build the complete system prompt based on experimental condition."""
        # Get condition configuration
        condition_config = get_condition_config(self.condition)

        # Start with experimental system prompt
        prompt = self.EXPERIMENTAL_SYSTEM_PROMPT

        prompt += "\n\n" + self.NOVELTY_FITNESS

        # Add JSON structure for experimental design
        prompt += "\n\n" + self.JSON_STRUCTURE_EXPERIMENTAL

        # Add experimental guidelines
        prompt += "\n\n" + self.EXPERIMENTAL_GUIDELINES

        # Add learning guidance for novelty optimization
        prompt += "\n\n" + self.LEARNING_GUIDANCE_EXPERIMENTAL

        # Add concept expiry rules if enabled
        if self.config.get("concept_expiry", False):
            prompt += self.CONCEPT_EXPIRY_RULES

        # Add preserve original rules if enabled
        if self.config.get("preserve_original", False):
            prompt += self.PRESERVE_ORIGINAL_RULES

        # Add final goal statement
        prompt += "\n\nYour goal is to maximize novelty scores by creating artworks that are continually different from previous generations while maintaining interesting and novel creations. Focus on creating connections between concepts that have never been done before to demonstrate novelty and explore new creative territories."

        return prompt

    def get_first_prompt(self, initial_concepts: List[str]) -> str:
        """Get the first prompt to start the evolution for the experimental condition.

        Args:
            initial_concepts: Initial concepts from config

        Returns:
            Formatted first prompt
        """
        # Get condition configuration
        condition_config = get_condition_config(self.condition)

        # Base prompt for first generation
        base_prompt = f"""
These are the starting concepts for the evolution:
{initial_concepts}

For the first generation, you will be provided with initial concept(s) to add to your pool through the inspiration process. Please wait for the concept selection before generating your first artwork.

Take into account that novelty in the first generation will be 0 as there are no previous ideas to compare with, but you should still aim for an interesting and compelling combination.
"""

        # Add preserve original reminder if needed
        if self.config.get("preserve_original", False):
            base_prompt += "\nRemember: You MUST include ALL of the original concepts in your recombination."

        return base_prompt

    def format_fitness_info(self, generation: int, fitness_history: List[float],
                           novelty_history: List[float], text_novelty_history: List[float],
                           image_novelty_history: List[float]) -> str:
        """Format fitness information - all agents now use novelty-based fitness."""
        if generation == 0 or len(fitness_history) == 0:
            return "No previous fitness scores (first generation)"

        if self.config.get("text_only_novelty", False):
            return f"""Previous fitness scores:
Fitness: {fitness_history[-1]:.2f} (Novelty-based fitness)
Combined Novelty: {novelty_history[-1]:.2f}"""
        else:
            return f"""Previous fitness scores:
Fitness: {fitness_history[-1]:.2f} (Novelty-based fitness)
Combined Novelty: {novelty_history[-1]:.2f}
Text Novelty: {text_novelty_history[-1]:.2f}
Image Novelty: {image_novelty_history[-1]:.2f}"""

    def get_optimization_goal(self) -> str:
        return "novelty (fitness is based purely on novelty scores)"

    def build_generation_zero_prompt(self, initial_concepts: List[str]) -> str:
        """Build the first generation prompt with initial concepts.

        Args:
            initial_concepts: Initial concepts from config

        Returns:
            Formatted prompt for generation 0
        """
        preserve_original_str = (
            f"Original concepts (MUST be included in concepts_used): {initial_concepts}"
            if self.config.get("preserve_original") else ""
        )

        return f"""Generation 0 (First generation)
Initial concepts to use: {initial_concepts}
{preserve_original_str}

This is the first generation. Please create your initial artwork using the provided concepts.

Instructions:
- Use the provided initial concepts: {initial_concepts}
- Create a compelling artistic vision by combining these concepts
- Focus on maximizing {self.get_optimization_goal()}
- This is your first creation, so aim for a creative and interesting combination of the given concepts"""

    def build_subsequent_generation_prompt(self, generation: int,
                                          current_concepts: List[str],
                                          original_concepts: List[str],
                                          selected_concepts: List[str],
                                          expired_concepts: List[str],
                                          last_generation_data: Optional[Dict[str, Any]]) -> str:
        """Build prompt for subsequent generations (generation > 0).

        Args:
            generation: Current generation number
            current_concepts: Current concept pool
            original_concepts: Original concepts
            selected_concepts: Newly selected concepts
            expired_concepts: Expired concepts (if concept expiry enabled)
            last_generation_data: Data from the previous generation

        Returns:
            Formatted prompt for the generation
        """
        # Format expired concepts if concept expiry is enabled
        expired_concepts_str = ""
        if self.config.get("concept_expiry") and expired_concepts:
            expired_concepts_str = f"\nExpired concepts (cannot be used): {expired_concepts}"

        # Format the reminder about original concepts
        preserve_original_str = (
            f"Original concepts (MUST be included): {original_concepts}"
            if self.config.get("preserve_original") else ""
        )

        # Add selected concepts to prompt
        selected_concepts_str = f"\nNewly added concepts: {selected_concepts}"

        # Add previous generation information for better context
        previous_generation_info = ""
        if last_generation_data:
            previous_concepts_used = last_generation_data.get("concepts_used", [])
            previous_fitness = last_generation_data.get("fitness_score", 0.0)
            previous_novelty = last_generation_data.get("combined_novelty", 0.0)
            previous_text_novelty = last_generation_data.get("text_novelty", 0.0)
            previous_image_novelty = last_generation_data.get("image_novelty", 0.0)
            previous_generation_info = f"""
PREVIOUS GENERATION CONTEXT:
Previous generation concepts used: {previous_concepts_used}
Previous generation fitness: {previous_fitness:.2f}
Previous generation novelty: {previous_novelty:.2f}
Previous generation text novelty: {previous_text_novelty:.2f}
Previous generation image novelty: {previous_image_novelty:.2f}"""

        # Build the user prompt
        return f"""Generation {generation}
Current concept pool: {current_concepts}
{preserve_original_str}
{expired_concepts_str}{selected_concepts_str}
{previous_generation_info}

New concept(s) have been added to your concept pool. Create the next artwork. Create an artwork using your selected concepts from the concept pool. You may combine as many concepts from the pool as you like, but be strategic, in some cases, using too many may result in vague or uninteresting outcomes, while using too few might limit creative depth. Aim for novel, unprecedented and interesting combinations. The provided concept pool is designed to support this process and encourage serendipitous discoveries, so take advantage of it to discover new connections between concepts.
"""
