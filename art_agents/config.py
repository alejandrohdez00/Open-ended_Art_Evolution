# Unified configuration for all agent types
from typing import Dict, Any

# Common API settings
API_MAX_RETRY = 3
API_RETRY_SLEEP = 5.0
GPT_MODEL = "gpt-4.1"

# Experimental conditions configuration
EXPERIMENTAL_CONDITIONS = {
    "gpt": {"uses_ai_inspiration": True, "ai_inspiration_source": "gpt"},
    "random": {"uses_ai_inspiration": True, "ai_inspiration_source": "random"},
}


def get_condition_config(condition: str) -> Dict[str, Any]:
    """Get the configuration for a specific experimental condition."""
    if condition not in EXPERIMENTAL_CONDITIONS:
        raise ValueError(
            f"Invalid condition: {condition}. "
            f"Valid conditions: {list(EXPERIMENTAL_CONDITIONS.keys())}"
        )

    return EXPERIMENTAL_CONDITIONS[condition].copy()


def validate_condition(condition: str) -> bool:
    """Validate if a condition is valid."""
    return condition in EXPERIMENTAL_CONDITIONS


def get_available_conditions() -> list:
    """Get list of all available experimental conditions."""
    return list(EXPERIMENTAL_CONDITIONS.keys())
