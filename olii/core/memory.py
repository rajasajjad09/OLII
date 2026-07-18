import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class MemoryManager:
    """Manages conversational context, execution logs, and performs summary pruning."""

    def __init__(self, max_context_len: int = 20, summarizer_client = None):
        self.history: List[Dict[str, str]] = []
        self.max_context_len = max_context_len
        self.summarizer_client = summarizer_client
        self.summary_prefix: str = ""

    def add_message(self, role: str, content: str):
        """Add message to short-term memory history."""
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_context_len:
            self.prune()

    def get_messages(self) -> List[Dict[str, str]]:
        """Retrieve conversational history including any active summary prefixes."""
        msgs = []
        if self.summary_prefix:
            msgs.append({"role": "system", "content": f"Summary of past interactions: {self.summary_prefix}"})
        msgs.extend(self.history)
        return msgs

    def prune(self):
        """Summarize and compress historical logs to preserve token boundaries."""
        if not self.history:
            return

        prune_count = len(self.history) // 2
        to_summarize = self.history[:prune_count]
        self.history = self.history[prune_count:]

        text_to_summarize = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in to_summarize])

        # Prioritize key keywords (diff, error, patch, test) inside logs
        if self.summarizer_client:
            prompt = [{"role": "user", "content": f"Summarize the following interaction history concisely for an AI assistant. Focus heavily on code files, error logs, and git diff details:\n{text_to_summarize}"}]
            try:
                summary = self.summarizer_client.generate(prompt)
                self.summary_prefix = f"{self.summary_prefix} | {summary}".strip(" | ")
            except Exception as e:
                logger.warning(f"Error during context summarization: {e}")
                self.summary_prefix = f"{self.summary_prefix} | [Compressed past interaction]".strip(" | ")
        else:
            self.summary_prefix = f"{self.summary_prefix} | [Compressed past interaction]".strip(" | ")

    def clear(self):
        """Resets both short-term history and active summary prefixes."""
        self.history = []
        self.summary_prefix = ""
