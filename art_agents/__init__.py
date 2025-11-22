# Art Agents - Unified agent architecture for open-ended evolution

from .config import (
    API_MAX_RETRY,
    API_RETRY_SLEEP,
    GPT_MODEL,
    EXPERIMENTAL_CONDITIONS,
    get_condition_config,
    validate_condition,
    get_available_conditions,
)

from .inspiration_provider import InspirationProvider
from .base_agent import ArtEvolutionBaseAgent
from .art_evolution_agent import ArtEvolutionAgent


def create_agent(condition: str) -> ArtEvolutionAgent:
    """Create an art evolution agent for the specified experimental condition.

    Args:
        condition: One of 'gpt', 'random'

    Returns:
        ArtEvolutionAgent configured for the specified condition
    """
    return ArtEvolutionAgent(condition)


__version__ = "2.0.0"
__all__ = [
    "ArtEvolutionBaseAgent",
    "ArtEvolutionAgent",
    "InspirationProvider",
    "create_agent",
    "get_condition_config",
    "validate_condition",
    "get_available_conditions",
    "API_MAX_RETRY",
    "API_RETRY_SLEEP",
    "GPT_MODEL",
    "EXPERIMENTAL_CONDITIONS",
]
