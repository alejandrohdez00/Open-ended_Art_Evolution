import os
import time
import sys
import json
import numpy as np
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

from .core.metrics import evaluate_open_novelty
from .base_agent import ArtEvolutionBaseAgent

from .config import get_condition_config, validate_condition, API_MAX_RETRY, API_RETRY_SLEEP, GPT_MODEL
from .inspiration_provider import InspirationProvider
from .llm_human_simulator import LLMHumanSimulator
from .services import LLMService, ImageService, EmbeddingService
from .prompt_formatter import PromptFormatter
from .metadata_builder import ArtworkFormatter


class ArtEvolutionAgent(ArtEvolutionBaseAgent):
    """Art Evolution Agent with unified architecture for different experimental conditions.

    Experimental conditions:
    - gpt: GPT suggests, LLM/auto selects
    - random: Random suggests, LLM/auto selects
    """

    def __init__(self, condition: str):
        """Initialize the unified agent.

        Args:
            condition: Experimental condition ('gpt', 'random')
        """
        if not validate_condition(condition):
            raise ValueError(f"Invalid condition: {condition}")

        super().__init__()

        self.condition = condition
        self.condition_config = get_condition_config(condition)

        self.inspiration_provider = None

        self.llm_human_simulator = None

        self.llm_service = None
        self.image_service = None
        self.embedding_service = None

        self.prompt_formatter = None
        self.artwork_formatter = None

        self.current_artwork_path = None
        self.current_prompt_text = None
        self.current_concepts_used = None

        self.selected_concepts = None

        self.current_ai_inspiration_metadata = None
        self.current_concept_selection_analysis = None
        self.current_llm_decision_metadata = None
    
    def initialize(self, config: Dict[str, Any]) -> None:
        """Initialize the agent with configuration."""
        self.low_budget_mode = config.get("low_budget_mode", False)

        # Initialize services
        self.llm_service = LLMService(
            model=self._get_gpt_model(),
            max_retry=self._get_api_max_retry(),
            retry_sleep=self._get_api_retry_sleep(),
            low_budget_mode=self.low_budget_mode
        )

        self.image_service = ImageService(
            use_stable_diffusion=config.get("use_stable_diffusion", False),
            img_size=config.get("img_size", "1024x1024")
        )

        self.embedding_service = EmbeddingService()

        super().initialize(config)

        self.prompt_formatter = PromptFormatter(self.condition, self.config)
        self.artwork_formatter = ArtworkFormatter(self.config)

        meaningful_concepts_path = config.get("meaningful_concepts_path", "assets/concepts/meaningful_concepts.txt")

        # Initialize inspiration provider
        self.inspiration_provider = InspirationProvider(
            condition=self.condition,
            meaningful_concepts_path=meaningful_concepts_path,
            unconstrained_inspiration_gpt=config.get("unconstrained_inspiration_gpt", False),
            text_only_novelty=config.get("text_only_novelty", False),
            low_budget_mode=config.get("low_budget_mode", False)
        )
        
        # Initialize LLM human simulator if needed
        if config.get("llm_as_human", False):

            # Get vocabulary from inspiration provider for constrained mode
            vocabulary = getattr(self.inspiration_provider, 'meaningful_concepts', [])
            unconstrained = config.get("unconstrained", False)
            
            self.llm_human_simulator = LLMHumanSimulator(
                gpt_model=self._get_gpt_model(),
                vocabulary=vocabulary,
                unconstrained=unconstrained,
                text_only_novelty=config.get("text_only_novelty", False)
            )
            
            constraint_mode = "UNCONSTRAINED" if unconstrained else "CONSTRAINED"
            logger.info(f"LLM human simulator initialized in {constraint_mode} mode")
            if not unconstrained:
                logger.info(f"Vocabulary size: {len(vocabulary)} concepts")
    
    def _get_system_prompt(self):
        """Get the appropriate system prompt based on condition."""
        return self.prompt_formatter.get_system_prompt()

    def _get_first_prompt(self):
        """Get the first prompt to send to the LLM."""
        return self.prompt_formatter.get_first_prompt(self.config["concepts"])
    
    def _get_api_max_retry(self) -> int:
        return API_MAX_RETRY
        
    def _get_api_retry_sleep(self) -> float:
        return API_RETRY_SLEEP
        
    def _get_gpt_model(self) -> str:
        return GPT_MODEL
    
    def _format_fitness_info(self, generation: int) -> str:
        """Format fitness information for prompts."""
        return self.prompt_formatter.format_fitness_info(
            generation, self.fitness_history, self.novelty_history,
            self.text_novelty_history, self.image_novelty_history
        )

    def _get_optimization_goal(self) -> str:
        """Get the optimization goal (novelty)"""
        return self.prompt_formatter.get_optimization_goal()
    
    def generate_ai_inspiration(self, generation: int) -> List[str]:
        """Generate concept suggestions using AI.
        
        Args:
            generation: Current generation number
            
        Returns:
            List of AI-suggested concepts
        """
        input_concepts = self.novelty_pool.get_concepts()
        context = self._build_inspiration_context(generation)
        
        ai_inspiration_metadata = self.inspiration_provider.generate_ai_inspiration(input_concepts, generation, context)
        
        self.current_ai_inspiration_metadata = ai_inspiration_metadata
        return ai_inspiration_metadata.get("suggestions", [])
    
    def _build_inspiration_context(self, generation: int) -> Dict[str, Any]:
        """Build rich context information for the inspiration provider."""
        context = {}
        
        context["fitness_history"] = self.fitness_history.copy()
        context["novelty_history"] = self.novelty_history.copy()
        context["text_novelty_history"] = self.text_novelty_history.copy()
        context["image_novelty_history"] = self.image_novelty_history.copy()
        
        context["original_concepts"] = self.novelty_pool.get_original_concepts()
        context["current_concepts"] = self.novelty_pool.get_concepts()
        
        if self.config.get("concept_expiry"):
            context["expired_concepts"] = self.novelty_pool.get_expired_concepts()
        else:
            context["expired_concepts"] = []
        
        # Get the last generation's data
        if generation > 0 and self.history_recorder:
            try:
                last_data = self.history_recorder.get_last_generation_data()
                if last_data:
                    context["last_artwork_info"] = {
                        "name": "Previous artwork",
                        "concepts_used": last_data.get("concepts_used", []),
                        "fitness": last_data.get("fitness_score", 0.0),
                        "combined_novelty": last_data.get("combined_novelty", 0.0),
                        "text_novelty": last_data.get("text_novelty", 0.0),
                        "image_novelty": last_data.get("image_novelty", 0.0)
                    }
            except Exception as e:
                logger.warning(f"Could not get last artwork info: {e}")
                context["last_artwork_info"] = {}
        else:
            context["last_artwork_info"] = {}
        
        context["condition"] = self.condition
        context["concept_expiry_enabled"] = self.config.get("concept_expiry", False)
        context["preserve_original_enabled"] = self.config.get("preserve_original", False)
        context["text_only_novelty"] = self.config.get("text_only_novelty", False)

        return context
    
    def _analyze_concept_selection(self, selected_concepts: List[str], generation: int) -> None:
        """Analyze auto/LLM concept selection vs AI suggestions and store metadata.

        Args:
            selected_concepts: Concepts selected by auto-selection or LLM simulator
            generation: Current generation number
        """
        ai_metadata = self.current_ai_inspiration_metadata or {}

        ai_suggestions = ai_metadata.get("suggestions", [])
        ai_source = ai_metadata.get("source", "none")

        selected_normalized = [c.strip().lower() for c in selected_concepts]
        ai_normalized = [c.strip().lower() for c in ai_suggestions]

        used_ai_suggestion = False
        selection_method = "auto_selection"

        if ai_source != "none" and ai_suggestions:
            if any(concept in ai_normalized for concept in selected_normalized):
                used_ai_suggestion = True
                if len(selected_concepts) > 1:
                    ai_count = sum(1 for concept in selected_normalized if concept in ai_normalized)
                    if ai_count == len(selected_concepts):
                        selection_method = "ai_suggestion"
                    else:
                        selection_method = "mixed"
                else:
                    selection_method = "ai_suggestion"

        # Override selection method if LLM human simulator was used
        if self.llm_human_simulator is not None:
            selection_method = "llm_simulated"

        self.current_concept_selection_analysis = {
            "selected_concepts": selected_concepts,
            "used_ai_suggestion": used_ai_suggestion,
            "selection_method": selection_method,
            "ai_source": ai_source,
            "generation": generation
        }
    
    def generate(self, generation: int) -> Dict[str, Any]:
        """Generate content for the current generation using inspiration provider."""
        if generation > 0:
            self.current_ai_inspiration_metadata = None
            self.current_concept_selection_analysis = None
            self.current_llm_decision_metadata = None

        # For generation 0, ensure no selected concepts from previous runs
        if generation == 0:
            self.selected_concepts = None

        # For subsequent generations, automatically select concepts
        if generation > 0 and self.selected_concepts is None:
            if self.current_ai_inspiration_metadata is None:
                ai_suggestions = self.generate_ai_inspiration(generation)

            if self.llm_human_simulator is not None:
                ai_suggestions = []
                if self.current_ai_inspiration_metadata:
                    ai_suggestions = self.current_ai_inspiration_metadata.get("suggestions", [])

                if ai_suggestions:
                    context = self._build_inspiration_context(generation)

                    decision = self.llm_human_simulator.make_decision(
                        ai_suggestions,
                        self.current_ai_inspiration_metadata,
                        context,
                        generation
                    )

                    self.selected_concepts = decision["selected_concepts"]
                    self.current_llm_decision_metadata = decision
                    self._analyze_concept_selection(self.selected_concepts, generation)
                else:
                    raise ValueError("No AI suggestions available")
            else:
                ai_suggestions = []
                if self.current_ai_inspiration_metadata:
                    ai_suggestions = self.current_ai_inspiration_metadata.get("suggestions", [])

                if ai_suggestions:
                    self.selected_concepts = ai_suggestions
                    self._analyze_concept_selection(self.selected_concepts, generation)
                else:
                    logger.warning("[WARNING] No AI suggestions available, using fallback concepts")
                    raise ValueError("No AI suggestions available")
        
        # Handle generation 0 differently - use the initial concepts directly
        if generation == 0 and len(self.messages) == 0:
            system_prompt = self._get_system_prompt()
            self.messages.append({"role": "system", "content": system_prompt})

            initial_concepts = self.config["concepts"]

            first_prompt = self.prompt_formatter.build_generation_zero_prompt(initial_concepts)

            self.messages.append({"role": "user", "content": first_prompt})

            logger.info(f"Generating for generation {generation} using {self.condition} condition (first generation)...")
            logger.info(f"Using initial concepts: {initial_concepts}")
        else:
            # For subsequent generations, build prompt with current state
            current_concepts = self.novelty_pool.get_concepts()
            original_concepts = self.novelty_pool.get_original_concepts()

            # Get expired concepts if concept expiry is enabled
            expired_concepts = []
            if self.config.get("concept_expiry"):
                expired_concepts = self.novelty_pool.get_expired_concepts()

            # Get previous generation information for better context
            last_generation_data = None
            if generation > 0 and self.history_recorder:
                try:
                    last_data = self.history_recorder.get_last_generation_data()
                    if last_data and last_data.get("concepts_used"):
                        last_generation_data = last_data
                except Exception as e:
                    logger.warning(f"Could not get previous generation info: {e}")

            prompt = self.prompt_formatter.build_subsequent_generation_prompt(
                generation,
                current_concepts,
                original_concepts,
                self.selected_concepts,
                expired_concepts,
                last_generation_data
            )

            logger.info(f"Generating for generation {generation} using {self.condition} condition...")
            logger.info(f"Current concept pool: {current_concepts}")
            logger.info(f"Newly added concepts: {self.selected_concepts}")

            # Add the user message to the conversation history
            self.messages.append({"role": "user", "content": prompt})
        
        t_start = time.time()

        # Get messages to send (trimmed if in low budget mode)
        messages_to_send = self.llm_service.trim_messages(self.messages)

        result = self.llm_service.chat_completion_json(
            messages=messages_to_send,
            temperature=1.0,
            max_tokens=2048,
            seed=42
        )

        t_completion = time.time()

        if not result['success']:
            return {"error": result.get('error', 'Unknown LLM error')}

        # Add the response to the conversation history
        self.messages.append(result['message'])

        response_json = result['data']
        
        required_fields = ["name", "prompt", "concepts_used"]
        missing_fields = [field for field in required_fields if field not in response_json]
        if missing_fields:
            logger.error(f"Missing required fields in response: {missing_fields}")
            return {"error": f"Missing required fields in response: {missing_fields}"}

        try:
            # For generation 0, only perform recombination (initial concepts already in pool)
            # For subsequent generations, add selected concepts then recombine
            if generation == 0:
                # Only perform recombination for generation 0
                self.novelty_pool.recombine_concepts(response_json["concepts_used"], generation)
            else:
                self._handle_concept_addition_and_recombination(response_json, generation)
        except Exception as e:
            logger.error(f"Error handling concept addition: {e}")
            return {"error": f"Error handling concept addition: {e}"}

        logger.info(f"Generated artwork idea: {response_json['name']}")
        logger.info(f"Concepts used in combination: {self.selected_concepts}")

        response_json["completion_time"] = t_completion - t_start
        self.selected_concepts = None

        return response_json
    
    def _handle_concept_addition_and_recombination(self, response_json: Dict[str, Any], generation: int) -> None:
        """Add selected concepts to pool and perform recombination."""
        
        # Add selected concepts to the pool
        if len(self.selected_concepts) == 1:
            self.novelty_pool.add_concept(self.selected_concepts[0], generation)
        else:
            self.novelty_pool.add_multiple_concepts(self.selected_concepts, generation)
        
        # Perform recombination
        self.novelty_pool.recombine_concepts(response_json["concepts_used"], generation)
        
        # Check for concept expiry if enabled
        if self.config.get("concept_expiry"):
            newly_expired = self.novelty_pool.check_concept_expiry()
            if newly_expired:
                logger.info(f"Newly expired concepts after generation {generation}: {newly_expired}")
    
    def evaluate(self, generation: int, artifact: Dict[str, Any]) -> Dict[str, float]:
        """Evaluate the generated artifact based on agent type."""
        if "error" in artifact:
            return {"error": artifact["error"]}

        # Check if we have the required fields for evaluation
        required_fields = ["prompt", "name"]
        missing_fields = [field for field in required_fields if field not in artifact]
        if missing_fields:
            return {"error": f"Cannot evaluate artifact: missing required fields {missing_fields}"}

        # GENERATE ARTWORK (skip if text-only mode)
        artwork_path = None
        if self.config.get("text_only_novelty", False):
            logger.info("Skipping artwork generation (text-only mode enabled)")
            t_gen_start = time.time()
            t_gen_end = time.time()
        else:
            t_gen_start = time.time()
            logger.info("Generating artwork...")

            output_dir = self.config.get("images_dir") or self.config.get("save_dir")
            output_path = os.path.join(output_dir, f"image_gen{generation}.png")

            artwork_path = self.image_service.generate(
                prompt=artifact["prompt"],
                output_path=output_path
            )

            if not artwork_path:
                error_msg = "Artwork generation failed"
                logger.error(f"{error_msg}")
                return {"error": error_msg}

            t_gen_end = time.time()
            logger.info(f"Artwork generated and saved to: {artwork_path}")

        # EVALUATE NOVELTY
        logger.info("Calculating automatic novelty scores...")

        prompt_text = artifact["prompt"]
        novelty_result = evaluate_open_novelty(
            prompt_text=prompt_text,
            image_path=artwork_path,
            history_recorder=self.history_recorder,
            text_only=self.config.get("text_only_novelty", False),
            embedding_service=self.embedding_service
        )

        if not novelty_result["success"]:
            logger.error(f"Automatic novelty evaluation failed: {novelty_result.get('error', 'Unknown error')}")
            auto_combined_novelty = 0.0
            auto_text_novelty = 0.0
            auto_image_novelty = 0.0
            text_embedding = np.zeros(512, dtype=np.float32)
            image_embedding = np.zeros(512, dtype=np.float32)
        else:
            auto_combined_novelty = novelty_result["combined_novelty"]
            auto_text_novelty = novelty_result["text_novelty"]
            auto_image_novelty = novelty_result["image_novelty"]
            text_embedding = novelty_result["text_embedding"]
            image_embedding = novelty_result["image_embedding"]

            # Handle text-only mode where image_embedding might be None
            if image_embedding is None:
                image_embedding = np.zeros(512, dtype=np.float32)

            logger.info(f"Automatic novelty scores - Combined: {auto_combined_novelty:.2f}, Text: {auto_text_novelty:.2f}, Image: {auto_image_novelty:.2f}")

        # Store embeddings
        if novelty_result["success"]:
            self.text_embeddings.append(text_embedding)
            if image_embedding is not None:
                self.image_embeddings.append(image_embedding)
            else:
                # For text-only mode, store a zero embedding to maintain list alignment
                self.image_embeddings.append(np.zeros(512, dtype=np.float32))

        self.novelty_history.append(auto_combined_novelty)
        self.text_novelty_history.append(auto_text_novelty)
        self.image_novelty_history.append(auto_image_novelty)

        t_eval_end = time.time()

        self.current_artwork_path = artwork_path
        self.current_prompt_text = prompt_text
        self.current_concepts_used = artifact["concepts_used"]

        self.record_generation_fitness()

        return {
            "artwork_path": artwork_path,
            "generation_time": t_gen_end - t_gen_start,
            "evaluation_time": t_eval_end - t_gen_end,
            "fitness": float(auto_combined_novelty),
            "auto_combined_novelty": float(auto_combined_novelty),
            "auto_text_novelty": float(auto_text_novelty),
            "auto_image_novelty": float(auto_image_novelty),
            "display_info": self._create_display_info(artifact)
        }
    
    def _create_display_info(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        """Create display info dictionary for the artifact."""
        return self.artwork_formatter.create_display_info(artifact)
    
    def record_generation_fitness(self) -> Dict[str, float]:
        """Record fitness score for the current generation (simulation mode only)."""

        if len(self.novelty_history) > len(self.fitness_history):
            generation = len(self.novelty_history) - 1  # -1 because we want 0-based index
        else:
            generation = len(self.fitness_history)  # Standard case

        auto_combined_novelty = self.novelty_history[-1] if self.novelty_history else 0.0
        auto_text_novelty = self.text_novelty_history[-1] if self.text_novelty_history else 0.0
        auto_image_novelty = self.image_novelty_history[-1] if self.image_novelty_history else 0.0

        self.fitness_history.append(auto_combined_novelty)

        try:
            if len(self.history_recorder.get_fitness_history()) <= generation:
                fitness_score = auto_combined_novelty

                if len(self.text_embeddings) > 0 and len(self.image_embeddings) > 0:
                    text_embedding = self.text_embeddings[-1]  # Most recent text embedding
                    image_embedding = self.image_embeddings[-1]  # Most recent image embedding
                else:
                    raise ValueError(f"Missing embeddings for generation {generation}. Text: {len(self.text_embeddings)}, Image: {len(self.image_embeddings)}")

                self.history_recorder.record_generation(
                    generation=generation,
                    prompt_text=self.current_prompt_text,
                    image_path=self.current_artwork_path,
                    fitness_score=fitness_score,
                    combined_novelty=auto_combined_novelty,
                    text_novelty=auto_text_novelty,
                    image_novelty=auto_image_novelty,
                    text_embedding=text_embedding,
                    image_embedding=image_embedding,
                    concepts_used=self.current_concepts_used or []
                )
        except Exception as e:
            logger.error(f"Error recording generation: {e}")

        result = {
            "combined_novelty": auto_combined_novelty,
            "text_novelty": auto_text_novelty,
            "image_novelty": auto_image_novelty,
            "artwork_path": self.current_artwork_path,
            "fitness": auto_combined_novelty
        }

        return result
    
    def update(self, generation: int, evaluation: Dict[str, float]) -> None:
        """Update the agent's state based on evaluation results."""
        if "error" in evaluation:
            return

        # Determine if fitness improved compared to previous generation
        improved_fitness = False
        if generation > 0 and len(self.fitness_history) > 1:
            previous_fitness = self.fitness_history[-2]
            current_fitness = self.fitness_history[-1]
            improved_fitness = current_fitness > previous_fitness
            
            # Handle concept expiry if enabled
            if self.config.get("concept_expiry"):
                # Get the concepts used from the last recorded generation
                concepts_used = self.history_recorder.get_concepts_used()[-1]
                
                # Update the concept usage statistics after we know if fitness improved
                self.novelty_pool.recombine_concepts(concepts_used, generation, improved_fitness)
                
                # Check if any concepts expired after this update
                newly_expired = self.novelty_pool.check_concept_expiry()
                if newly_expired:
                    logger.info(f"Newly expired concepts: {newly_expired}")
    
    def _create_artwork_info(self, last_gen, response_json, last_gen_data, concepts_used, improved_fitness, save_dir):
        """Create the artwork info dictionary for this agent type."""
        return self.artwork_formatter.create_artwork_info(
            generation=last_gen,
            response_json=response_json,
            image_path=last_gen_data.get("image_path"),
            concepts_used=concepts_used,
            improved_fitness=improved_fitness,
            fitness_score=self.fitness_history[-1],
            combined_novelty=self.novelty_history[-1],
            text_novelty=self.text_novelty_history[-1],
            image_novelty=self.image_novelty_history[-1],
            save_dir=save_dir,
            ai_inspiration_metadata=self.current_ai_inspiration_metadata,
            concept_selection_analysis=self.current_concept_selection_analysis,
            llm_decision_metadata=self.current_llm_decision_metadata
        )
    def cleanup(self) -> None:
        """Clean up resources, especially for alien model API."""
        if hasattr(self, 'recommendation_system') and self.recommendation_system:
            self.recommendation_system.cleanup()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.cleanup() 