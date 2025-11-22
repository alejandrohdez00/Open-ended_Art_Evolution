"""Service for LLM (GPT) interactions."""
import json
import time
import logging
from typing import List, Dict, Any, Optional
import openai

logger = logging.getLogger(__name__)


class LLMService:
    """Handles all OpenAI API interactions with conversation management."""

    def __init__(self, model: str = "gpt-4.1", max_retry: int = 3, retry_sleep: float = 5.0, low_budget_mode: bool = False):
        self.client = openai.OpenAI()
        self.model = model
        self.max_retry = max_retry
        self.retry_sleep = retry_sleep
        self.low_budget_mode = low_budget_mode
        self.messages = []  # Conversation history

    def chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int = 2048,
        response_format: Optional[Dict[str, str]] = None,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Make a chat completion request with retry logic.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            response_format: Optional response format (e.g., {"type": "json_object"})
            seed: Optional seed for reproducibility

        Returns:
            Dict with 'success', 'content', 'error' keys
        """
        for attempt in range(self.max_retry):
            try:
                kwargs = {
                    'model': self.model,
                    'messages': messages,
                    'temperature': temperature,
                    'max_tokens': max_tokens,
                    'n': 1,
                }

                if response_format:
                    kwargs['response_format'] = response_format

                if seed is not None:
                    kwargs['seed'] = seed

                completion = self.client.chat.completions.create(**kwargs)
                response = completion.choices[0]

                return {
                    'success': True,
                    'content': response.message.content,
                    'message': response.message.to_dict(),
                    'finish_reason': response.finish_reason
                }

            except Exception as e:
                logger.warning(
                    f"LLM request failed (attempt {attempt+1}/{self.max_retry}): {e}"
                )
                if attempt < self.max_retry - 1:
                    time.sleep(self.retry_sleep)
                else:
                    return {
                        'success': False,
                        'error': str(e)
                    }

        return {
            'success': False,
            'error': f'Failed after {self.max_retry} attempts'
        }

    def chat_completion_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 1.0,
        max_tokens: int = 2048,
        seed: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Make a chat completion request expecting JSON response.

        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            seed: Optional seed for reproducibility

        Returns:
            Dict with 'success', 'data' (parsed JSON), 'error' keys
        """
        result = self.chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            seed=seed
        )

        if not result['success']:
            return result

        try:
            parsed = json.loads(result['content'])
            return {
                'success': True,
                'data': parsed,
                'message': result['message']
            }
        except json.JSONDecodeError as e:
            return {
                'success': False,
                'error': f'Failed to parse JSON response: {e}',
                'raw_content': result['content']
            }

    def trim_messages(self, messages: Optional[List[Dict[str, str]]] = None, keep_last: int = 15) -> List[Dict[str, str]]:
        """
        Trim conversation history for low budget mode.

        Args:
            messages: Messages to trim (uses self.messages if None)
            keep_last: Number of recent messages to keep (default: 15)

        Returns:
            Trimmed message list with system prompt + last N messages
        """
        msg_list = messages if messages is not None else self.messages

        if not self.low_budget_mode or len(msg_list) <= keep_last + 1:  # +1 for system prompt
            return msg_list

        # Always keep the system prompt (first message) and last N messages
        system_prompt = msg_list[0] if msg_list and msg_list[0]["role"] == "system" else None
        recent_messages = msg_list[-keep_last:]

        if system_prompt:
            trimmed = [system_prompt] + recent_messages
        else:
            trimmed = recent_messages

        logger.info(f"Trimmed conversation from {len(msg_list)} to {len(trimmed)} messages (low budget mode)")
        return trimmed

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the conversation history."""
        self.messages.append({"role": role, "content": content})

    def get_messages(self, trimmed: bool = True) -> List[Dict[str, str]]:
        """
        Get conversation messages.

        Args:
            trimmed: Whether to apply low-budget mode trimming

        Returns:
            List of message dicts
        """
        if trimmed and self.low_budget_mode:
            return self.trim_messages()
        return self.messages

    def clear_messages(self) -> None:
        """Clear conversation history."""
        self.messages = []

    def set_system_prompt(self, content: str) -> None:
        """Set or replace the system prompt (first message)."""
        if self.messages and self.messages[0]["role"] == "system":
            self.messages[0] = {"role": "system", "content": content}
        else:
            self.messages.insert(0, {"role": "system", "content": content})
