import random
import sys
from typing import List, Optional, Dict, Any, Tuple
import json
import re
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class ConceptSuggestionStrategy(ABC):
    """Abstract base class for concept suggestion strategies."""
    
    @abstractmethod
    def suggest_concepts(self, input_concepts: List[str], num_concepts: int, 
                        generation: int, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate concept suggestions based on strategy.
        
        Args:
            input_concepts: Input concepts to base suggestions on
            num_concepts: Number of concepts to suggest
            generation: Current generation number
            context: Additional context from the agent
            
        Returns:
            Dictionary with AI inspiration metadata
        """
        pass


class GPTStrategy(ConceptSuggestionStrategy):
    """Strategy for GPT-based concept generation."""

    def __init__(self, meaningful_concepts: List[str] = None, unconstrained: bool = False,
                 text_only_novelty: bool = False, low_budget_mode: bool = False,
                 llm_service=None, max_retries: int = 3):
        self.meaningful_concepts = meaningful_concepts or []
        self.unconstrained = unconstrained
        self.text_only_novelty = text_only_novelty
        self.low_budget_mode = low_budget_mode
        self.max_retries = max_retries
        self.prompt_builder = GPTSuggestionPromptBuilder()

        # Use provided LLM service or create a new one
        if llm_service is not None:
            self.llm_service = llm_service
        else:
            from .services import LLMService
            self.llm_service = LLMService(
                model="gpt-4.1",
                low_budget_mode=low_budget_mode
            )
    
    def suggest_concepts(self, input_concepts: List[str], num_concepts: int,
                        generation: int, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate concept suggestions using GPT with retry mechanism for invalid concepts."""
        if len(self.llm_service.messages) == 0:
            system_prompt = self.prompt_builder.build_system_prompt(
                self.meaningful_concepts, unconstrained=self.unconstrained
            )
            self.llm_service.set_system_prompt(system_prompt)

        for attempt in range(self.max_retries):
            try:
                user_prompt = self.prompt_builder.build_user_prompt(
                    input_concepts, num_concepts, generation, context, self.unconstrained, self.text_only_novelty
                )

                self.llm_service.add_message("user", user_prompt)
                messages_to_send = self.llm_service.get_messages(trimmed=True)

                result = self.llm_service.chat_completion_json(
                    messages=messages_to_send,
                    temperature=1.0,
                    max_tokens=2048
                )

                if not result['success']:
                    logger.error(f"LLM call failed (attempt {attempt + 1}/{self.max_retries}): {result.get('error', 'Unknown error')}")
                    if attempt == self.max_retries - 1:
                        return self._empty_response("gpt_fallback")
                    continue

                self.llm_service.messages.append(result['message'])

                try:
                    response_json = result['data']
                    raw_suggestions = response_json.get("suggested_concepts", [])

                    if not raw_suggestions:
                        logger.warning(f"GPT returned no concepts (attempt {attempt + 1}/{self.max_retries})")
                        if attempt == self.max_retries - 1:
                            return self._empty_response("gpt_fallback")
                        continue

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse GPT JSON response (attempt {attempt + 1}/{self.max_retries}): {e}")
                    if attempt == self.max_retries - 1:
                        return self._empty_response("gpt_fallback")
                    continue

                final_concepts = raw_suggestions[:num_concepts]

                if not self.unconstrained:
                    invalid_concepts = [c for c in final_concepts if c not in self.meaningful_concepts]

                    if invalid_concepts:
                        logger.warning(f"GPT suggested invalid concepts (attempt {attempt + 1}/{self.max_retries}): {invalid_concepts}")

                        if attempt < self.max_retries - 1:
                            error_message = (
                                f"ERROR: The following concepts are not in the allowed vocabulary: {invalid_concepts}. "
                                f"You MUST choose ONLY from the provided vocabulary list. Please try again."
                            )
                            self.llm_service.add_message("user", error_message)
                            continue
                        else:
                            logger.error(f"All {self.max_retries} attempts failed. Falling back to random valid concepts.")
                            final_concepts = random.sample(self.meaningful_concepts, min(num_concepts, len(self.meaningful_concepts)))

                logger.info(f"GPT suggested: {final_concepts}")

                return {
                    "source": "gpt",
                    "suggestions": final_concepts,
                    "gpt_response": response_json,
                    "retry_attempts": attempt + 1
                }

            except Exception as e:
                logger.error(f"Error generating GPT inspiration (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt == self.max_retries - 1:
                    return self._empty_response("gpt_fallback")

        # Should never reach here
        return self._empty_response("gpt_fallback")

    def _empty_response(self, source: str) -> Dict[str, Any]:
        return {
            "source": source,
            "suggestions": []
        }


class RandomStrategy(ConceptSuggestionStrategy):
    """Strategy for random concept generation."""

    def __init__(self, meaningful_concepts: List[str]):
        self.meaningful_concepts = meaningful_concepts

    def suggest_concepts(self, input_concepts: List[str], num_concepts: int,
                        generation: int, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate random concept suggestions from the meaningful concepts pool."""
        if not self.meaningful_concepts:
            raise ValueError("No meaningful concepts available for random inspiration")

        if num_concepts > len(self.meaningful_concepts):
            raise ValueError(f"Cannot sample {num_concepts} concepts from pool of {len(self.meaningful_concepts)} concepts")

        suggested = random.sample(self.meaningful_concepts, num_concepts)
        logger.info(f"Random inspiration sampled {num_concepts} concepts: {suggested}")

        return {
            "source": "random",
            "suggestions": suggested
        }

class GPTSuggestionPromptBuilder:
    """Helper class for building GPT prompts."""
    
    def build_system_prompt(self, meaningful_concepts: List[str], unconstrained: bool = False) -> str:
        """Build system prompt for concept inspiration."""
        vocabulary_str = ", ".join(meaningful_concepts) if meaningful_concepts else "no concepts available"

        if unconstrained:
            vocabulary_constraint = "VOCABULARY FREEDOM:\nYou can suggest ANY concepts you deem most appropriate for maximizing novelty. You are not restricted to a predefined vocabulary."
        else:
            vocabulary_constraint = f"ALLOWED VOCABULARY:\nYou MUST select concepts ONLY from this list: {vocabulary_str}"

        if unconstrained:
            final_instruction = "IMPORTANT: Use your best judgment to suggest concepts that will maximize novelty and create interesting combinations."
        else:
            final_instruction = "IMPORTANT: Your suggestions MUST be concepts from the ALLOWED VOCABULARY list above. Suggesting a concept that is not in this vocabulary is FORBIDDEN."
        
        return f"""You are an AI Concept Inspiration Agent participating in a creative experiment. Your specialized role is to serve as the NOVELTY INTRODUCTOR for an artistic evolution system.

Your mission is to analyze the current state of an artistic evolution and suggest NEW concepts that will maximize novelty when combined with existing concepts, that is, you need to suggest a concept that has never been combined with the original concepts, and also different to the rest of the concept pool.

UNDERSTANDING YOUR ROLE:
- You are the novelty introductor - your suggestions directly influence the creative trajectory
- The main artist agent will receive your concept suggestion and recombine this concept with some other concepts of the concept pool, including always the original concepts.
- Your suggestions should push the evolution into unexplored creative territories, enabling unprecedented connection of concepts that are also interesting.

NOVELTY OPTIMIZATION PRINCIPLES:
- Novelty is measured using CLIP embeddings comparing text and image similarities to previous generations
- Higher novelty scores indicate greater difference from previous creations
- Text Novelty: How different the prompt text is from previous prompts
- Image Novelty: How different the generated image is from previous images
- Combined Novelty: Weighted combination of text and image novelty

CONCEPT SUGGESTION STRATEGY:
- Analyze the current concept pool to identify unexplored directions
- Consider both semantic relationships and visual possibilities. You can also think about which concepts could have never been combined because they did not coexist in time, culture or space.
- Suggest concepts that create unexpected but meaningful connections
- Focus on concepts that haven't been explored before in this evolution
- Think about how your suggestions will interact with existing concepts, mainly the original ones.

{vocabulary_constraint}

JSON RESPONSE FORMAT:
{{{{
    "analysis": "Your deep analysis of the current evolution state, concept pool, and novelty opportunities. Explain your reasoning for the suggested concepts and how they will maximize novelty.",
    "reasoning": "Detailed explanation of why these specific concepts will create novel combinations and push the evolution in new directions.",
    "suggested_concepts": ["concept1", "concept2", ...]
}}}}

{final_instruction}"""

    def build_user_prompt(self, input_concepts: List[str], num_concepts: int, 
                         generation: int, context: Optional[Dict[str, Any]], unconstrained: bool = False, 
                         text_only_novelty: bool = False) -> str:
        """Build user prompt with context for concept inspiration."""
        sections = [
            f"CONCEPT INSPIRATION REQUEST - Generation {generation}",
            self._build_concept_pool_section(input_concepts, context),
            self._build_performance_section(generation, context, text_only_novelty),
            self._build_task_section(input_concepts, num_concepts, context, unconstrained)
        ]
        prompt = "\n\n".join(sections)
        return prompt
    
    def _build_concept_pool_section(self, input_concepts: List[str], context: Optional[Dict[str, Any]]) -> str:
        """Build the concept pool information section."""
        if context is None:
            context = {}
        
        concept_pool_str = ", ".join(input_concepts) if input_concepts else "no concepts yet"
        original_concepts = context.get("original_concepts", [])
        expired_concepts = context.get("expired_concepts", [])
        last_artwork_info = context.get("last_artwork_info", {})
        
        sections = [f"CURRENT CONCEPT POOL (concepts used in previous generations):\n{concept_pool_str}"]
        
        if original_concepts:
            sections.append(f"Original concepts: {original_concepts}")
        
        if expired_concepts:
            sections.append(f"Expired concepts (avoid these): {expired_concepts}")
        
        if last_artwork_info:
            sections.append(f"Last artwork: \"{last_artwork_info.get('name', 'Unknown')}\"\nLast concepts used: {last_artwork_info.get('concepts_used', [])}")
        
        return "\n".join(sections)
    
    def _build_performance_section(self, generation: int, context: Optional[Dict[str, Any]],
                                 text_only_novelty: bool = False) -> str:
        """Build the performance history section."""
        if context is None:
            context = {}

        fitness_history = context.get("fitness_history", [])
        novelty_history = context.get("novelty_history", [])
        text_novelty_history = context.get("text_novelty_history", [])
        image_novelty_history = context.get("image_novelty_history", [])

        if generation == 0 or not fitness_history:
            return "PERFORMANCE HISTORY:\nNo previous fitness scores (first generation)"

        trend = self._analyze_novelty_trend(novelty_history)
        
        if text_only_novelty:
            return f"""PERFORMANCE HISTORY:
Previous Performance:
Fitness (Novelty): {fitness_history[-1]:.2f}
Combined Novelty: {novelty_history[-1]:.2f}

Previous novelty trend: {trend}"""
        else:
            return f"""PERFORMANCE HISTORY:
Previous Performance:
Fitness (Novelty): {fitness_history[-1]:.2f}
Combined Novelty: {novelty_history[-1]:.2f}
Text Novelty: {text_novelty_history[-1]:.2f}
Image Novelty: {image_novelty_history[-1]:.2f}

Previous novelty trend: {trend}"""
    

    
    def _build_task_section(self, input_concepts: List[str], num_concepts: int,
                           context: Optional[Dict[str, Any]], unconstrained: bool = False) -> str:
        """Build the task instructions section."""
        concept_word = "concept" if num_concepts == 1 else "concepts"
        concept_word_plural = "concepts" if num_concepts > 1 else "it"

        if unconstrained:
            vocab_instruction = "any concepts you deem most appropriate"
            constraints_text = f"""CONSTRAINTS:
- Select {num_concepts} {concept_word} that will maximize novelty
- Do NOT select any concepts that are already in the concept pool
- Do NOT select any expired concepts
- Focus on maximizing novelty (difference from previous generations)
- Ensure your selection can create meaningful artistic combinations with the concept pool"""
        else:
            vocab_instruction = "the allowed vocabulary"
            constraints_text = f"""CONSTRAINTS:
- Select {num_concepts} {concept_word} ONLY from the allowed vocabulary (defined in the beginning)
- Do NOT select any concepts that are already in the concept pool
- Do NOT select any expired concepts
- Focus on maximizing novelty (difference from previous generations)
- Ensure your selection can create meaningful artistic combinations with the concept pool"""
        
        return f"""INSPIRATION TASK:
Analyze the current concept pool and select {num_concepts} NEW {concept_word} from {vocab_instruction} that will maximize novelty when combined with the existing concept pool.

ANALYSIS REQUIREMENTS:
1. Analyze the current concept pool to understand what combinations have been tried
2. Identify what types of concepts are missing or underexplored
3. Consider artistic styles, mediums, visual elements that could increase novelty
4. Think about how your selected {concept_word} will create novel combinations with the concept pool
5. Focus on concepts that will push the evolution into unexplored creative territories

{constraints_text}

Your goal is to serve as the novelty introductor by selecting {concept_word} that will enable the artist agent to create the most novel and creative artworks possible when combined with the existing concept pool."""
    
    def _analyze_novelty_trend(self, novelty_history: List[float]) -> str:
        """Analyze the trend in novelty scores."""
        if len(novelty_history) < 2:
            return "insufficient data"
        
        recent_scores = novelty_history[-3:] if len(novelty_history) >= 3 else novelty_history
        
        if len(recent_scores) >= 2:
            if recent_scores[-1] > recent_scores[-2]:
                return "increasing (good)"
            elif recent_scores[-1] < recent_scores[-2]:
                return "decreasing (need more novelty)"
            else:
                return "stable"
        
        return "insufficient data"


class InspirationProvider:
    """Provides concept inspiration for simulation-based experiments.

    Two-step process:
    1. AI Inspiration: Generate concept suggestions based on condition
    2. Auto/LLM Selection: Automatically select or use LLM to simulate selection of concepts to add to the pool

    Conditions (simulation-only):
    - gpt: GPT suggests concepts, LLM/auto selects concepts
    - random: Random selection suggests concepts, LLM/auto selects concepts
    """

    def __init__(self, condition: str, meaningful_concepts_path: str = "assets/concepts/meaningful_concepts.txt",
                 unconstrained_inspiration_gpt: bool = False, text_only_novelty: bool = False,
                 low_budget_mode: bool = False):
        """Initialize the inspiration provider.

        Args:
            condition: Experimental condition ("gpt", "random")
            meaningful_concepts_path: Path to meaningful concepts file (fallback)
            unconstrained_inspiration_gpt: Whether GPT inspiration should be unconstrained (no vocabulary limitation)
            text_only_novelty: Whether to only include combined novelty in GPT calls (no separate text/image novelty)
            low_budget_mode: Whether to limit conversation history to last 15 messages (plus system prompt) to reduce token usage
        """
        self.condition = condition
        self.meaningful_concepts = []
        self.meaningful_concepts_path = meaningful_concepts_path
        self.unconstrained_inspiration_gpt = unconstrained_inspiration_gpt
        self.text_only_novelty = text_only_novelty
        self.low_budget_mode = low_budget_mode

        self._load_meaningful_concepts()
        self.strategy = self._create_strategy()

    def _create_strategy(self) -> ConceptSuggestionStrategy:
        if self.condition == "gpt":
            return GPTStrategy(
                meaningful_concepts=self.meaningful_concepts,
                unconstrained=self.unconstrained_inspiration_gpt,
                text_only_novelty=self.text_only_novelty,
                low_budget_mode=self.low_budget_mode,
                max_retries=3
            )
        elif self.condition == "random":
            return RandomStrategy(self.meaningful_concepts)
        else:
            raise ValueError(f"Unknown condition: {self.condition}. Valid conditions: gpt, random")
    
    def _load_meaningful_concepts(self) -> None:
        """Load meaningful concepts from file."""
        try:
            with open(self.meaningful_concepts_path, 'r') as f:
                self.meaningful_concepts = [line.strip() for line in f if line.strip()]
            logger.info(f"Loaded {len(self.meaningful_concepts)} meaningful concepts for inspiration")
        except Exception as e:
            logger.error(f"Error loading meaningful concepts: {e}")
            self.meaningful_concepts = []
    
    def generate_ai_inspiration(self, input_concepts: List[str], generation: int, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate AI concept inspiration based on condition.
        
        Args:
            input_concepts: Concepts to use as input for AI inspiration generation
                           For gpt: All current concepts (original + previously selected)
            generation: Current generation number (0 for first)
            context: Additional context from the agent (fitness history, novelty history, etc.)
            
        Returns:
            Dictionary with AI inspiration metadata:
            {
                "source": "gpt" | "random",
                "suggestions": [...]
            }
        """
        num_concepts = 2 if generation == 0 else 1
        
        return self.strategy.suggest_concepts(input_concepts, num_concepts, generation, context)
    
    def cleanup(self) -> None:
        """Clean up resources."""
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the inspiration provider."""
        return {
            "condition": self.condition,
            "total_meaningful_concepts": len(self.meaningful_concepts),
            "concepts_path": self.meaningful_concepts_path,
            "sample_concepts": self.meaningful_concepts[:10] if self.meaningful_concepts else []
        }