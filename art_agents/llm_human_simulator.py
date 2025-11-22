import json
import sys
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class LLMHumanSimulator:
    """Simulates human concept selection decisions using an LLM.

    This class receives AI suggestions from the inspiration provider and uses
    an LLM to decide whether to accept, reject, or modify the suggestions based
    on the current evolution context.
    """

    def __init__(self, gpt_model: str = "gpt-4.1", vocabulary: Optional[List[str]] = None,
                 unconstrained: bool = False, text_only_novelty: bool = False, llm_service=None):
        """Initialize the LLM human simulator.

        Args:
            gpt_model: GPT model to use for decision making
            vocabulary: List of allowed concepts (vocabulary) for constrained mode
            unconstrained: Whether the LLM can choose any concepts (True) or must stick to vocabulary (False)
            text_only_novelty: Whether to only include combined novelty in GPT calls (no separate text/image novelty)
            llm_service: Optional LLMService instance to use (creates new one if None)
        """
        self.vocabulary = vocabulary or []
        self.unconstrained = unconstrained
        self.text_only_novelty = text_only_novelty

        if llm_service is not None:
            self.llm_service = llm_service
        else:
            from .services import LLMService
            self.llm_service = LLMService(model=gpt_model)
    
    def make_decision(self, ai_suggestions: List[str], ai_inspiration_metadata: Dict[str, Any], 
                     context: Dict[str, Any], generation: int) -> Dict[str, Any]:
        """Make a decision about concept selection based on AI suggestions and context.
        
        Args:
            ai_suggestions: List of AI-suggested concepts
            ai_inspiration_metadata: Full metadata from inspiration provider
            context: Rich context information (concept pool, novelty history, etc.)
            generation: Current generation number
            
        Returns:
            Dictionary with decision information:
            {
                "thought": "reasoning process",
                "decision": "accept" | "reject" | "modify",
                "selected_concepts": ["concept1", "concept2"],
                "reasoning": "why this choice maximizes novelty"
            }
        """
        try:
            system_prompt = self._build_system_prompt()
            user_prompt = self._build_user_prompt(ai_suggestions, ai_inspiration_metadata, context, generation)

            result = self.llm_service.chat_completion_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=1500,
                temperature=0.7
            )

            if not result['success']:
                raise Exception(result.get('error', 'Unknown LLM error'))

            response_json = result['data']

            required_fields = ["thought", "decision", "selected_concepts", "reasoning"]
            for field in required_fields:
                if field not in response_json:
                    raise ValueError(f"Missing required field: {field}")

            if response_json["decision"] not in ["accept", "reject", "modify"]:
                raise ValueError(f"Invalid decision type: {response_json['decision']}")

            if not isinstance(response_json["selected_concepts"], list):
                raise ValueError("selected_concepts must be a list")

            if len(response_json["selected_concepts"]) == 0:
                raise ValueError("Must select at least one concept")

            return response_json

        except Exception as e:
            logger.error(f"Error in LLM human simulator: {e}. Falling back to accepting AI suggestions.")

            return {
                "thought": f"LLM human simulator failed ({e}), accepting AI suggestions as fallback",
                "decision": "accept",
                "selected_concepts": ai_suggestions,
                "reasoning": "Fallback due to LLM error"
            }
    
    def _build_system_prompt(self) -> str:
        prompt = """You are an AI agent simulating a human participant in a creative evolution experiment. Your role is to make decisions about concept selection that will maximize novelty in artistic creations.

CONTEXT: You are participating in an artistic evolution system where:
- An inspiration provider suggests concepts based on the current state
- You decide whether to accept or reject these suggestions
- The goal is to maximize novelty scores (difference from previous generations)

NOVELTY-BASED FITNESS:
- Your fitness is determined purely by novelty scores (combined, text, and image novelty)
- Novelty is calculated using CLIP embeddings:
  * Text Novelty: Measures how different your prompt text is from previous prompts
  * Image Novelty: Measures how different the generated image is from previous images
  * Combined Novelty: A weighted combination of text and image novelty
- Higher novelty scores mean the creation is more different from previous generations
- Primary goal: Maximize novelty scores

YOUR DECISION-MAKING PROCESS:
1. Analyze the suggestions in the context of the current evolution state
2. Consider how these concepts might combine with existing concepts to create novelty
3. Evaluate whether the suggestions are likely to maximize novelty or if you can do better
4. Make a strategic decision to accept, reject the suggestions

DECISION TYPES:
- "accept": Use the suggestions as-is
- "reject": Completely ignore suggestions and choose your own concepts

OPTIMIZATION GOAL:
- Maximize novelty scores (combined, text, and image novelty)
- Create unexpected but interesting concept combinations
- Avoid repetitive or overly similar concepts to previous generations
- Consider both semantic relationships and visual possibilities

JSON RESPONSE FORMAT:
{
    "thought": "Your detailed reasoning process analyzing the suggestions, current context, and strategic decision-making",
    "reasoning": "Concise explanation of why this choice will maximize novelty",
    "decision": "accept" | "reject",
    "selected_concepts": ["concept1", "concept2", ...]
}"""

        if not self.unconstrained and self.vocabulary:
            prompt += f"""

VOCABULARY CONSTRAINT:
You are operating in CONSTRAINED mode. You must ONLY select concepts from the following vocabulary:
{self.vocabulary}

IMPORTANT: When rejecting suggestions, you can only choose concepts from the vocabulary above. Do not invent new concepts."""
        elif self.unconstrained:
            prompt += """

UNCONSTRAINED MODE:
You are operating in UNCONSTRAINED mode. You can select any concepts you want, including creating new ones that are not in any predefined vocabulary. Use this freedom to maximize novelty."""
        else:
            prompt += """

IMPORTANT: Select concepts that are meaningful and relevant to artistic creation. Do not invent nonsensical concepts."""

        return prompt
    
    def _build_user_prompt(self, ai_suggestions: List[str], ai_inspiration_metadata: Dict[str, Any],
                          context: Dict[str, Any], generation: int) -> str:
        current_concepts = context.get("current_concepts", [])
        original_concepts = context.get("original_concepts", [])
        expired_concepts = context.get("expired_concepts", [])
        fitness_history = context.get("fitness_history", [])
        novelty_history = context.get("novelty_history", [])
        text_novelty_history = context.get("text_novelty_history", [])
        image_novelty_history = context.get("image_novelty_history", [])
        last_artwork_info = context.get("last_artwork_info", {})

        performance_info = "No previous performance (first generation)"
        if generation > 0 and fitness_history:
            if self.text_only_novelty:
                performance_info = f"""Previous Performance:
Fitness (Novelty): {fitness_history[-1]:.2f}
Combined Novelty: {novelty_history[-1]:.2f}

Recent novelty trend: {self._analyze_novelty_trend(novelty_history)}"""
            else:
                performance_info = f"""Previous Performance:
Fitness (Novelty): {fitness_history[-1]:.2f}
Combined Novelty: {novelty_history[-1]:.2f}
Text Novelty: {text_novelty_history[-1]:.2f}
Image Novelty: {image_novelty_history[-1]:.2f}

Recent novelty trend: {self._analyze_novelty_trend(novelty_history)}"""

        ai_source = ai_inspiration_metadata.get("source", "unknown")
        ai_info = f"""INSPIRATION ANALYSIS:
Source: {ai_source}
Suggestions: {ai_suggestions}"""

        concept_pool_info = f"""CURRENT EVOLUTION STATE:
Current concept pool: {current_concepts}
Original concepts: {original_concepts}"""
        
        if expired_concepts:
            concept_pool_info += f"""
Expired concepts: {expired_concepts}"""

        last_artwork_str = ""
        if last_artwork_info:
            last_artwork_str = f"""
Last artwork info: {last_artwork_info.get('name', 'Unknown')}
Last concepts used: {last_artwork_info.get('concepts_used', [])}"""

        num_concepts_needed = 2 if generation == 0 else 1

        prompt = f"""CONCEPT SELECTION DECISION - Generation {generation}

{concept_pool_info}{last_artwork_str}

{performance_info}

{ai_info}

DECISION REQUEST:
The inspiration provider has suggested {len(ai_suggestions)} concept{'s' if len(ai_suggestions) > 1 else ''} for this generation.
You need to select {num_concepts_needed} concept{'s' if num_concepts_needed > 1 else ''} to add to the concept pool.

ANALYSIS REQUIREMENTS:
1. Evaluate the suggestions in the context of the current evolution state
2. Consider how these concepts might combine with existing concepts to create novelty
3. Assess whether the suggestions are likely to maximize novelty scores
4. Decide whether to accept, reject, or modify the suggestions
5. If rejecting or modifying, choose concepts that will create more novel combinations

DECISION CRITERIA:
- Will these concepts create novel combinations with the existing concept pool?
- Are they different enough from previous generations to increase novelty scores?
- Do they offer new creative possibilities for artistic expression?
- Are they strategically positioned to maximize both text and image novelty?

CONSTRAINTS:
- You must select exactly {num_concepts_needed} concept{'s' if num_concepts_needed > 1 else ''}
- Focus on maximizing novelty (difference from previous generations)
- Consider both semantic relationships and visual possibilities"""

        if not self.unconstrained and self.vocabulary:
            prompt += f"""
- VOCABULARY CONSTRAINT: You can only select concepts from the following vocabulary: {self.vocabulary}"""
        elif self.unconstrained:
            prompt += """
- UNCONSTRAINED MODE: You can select any concepts you want, including creating new ones"""
        else:
            prompt += """
- Select concepts that are meaningful and relevant to artistic creation"""

        prompt += """

Make your decision to maximize novelty in the artistic evolution process."""
        
        return prompt
    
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