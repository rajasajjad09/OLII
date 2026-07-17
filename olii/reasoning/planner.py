import json
import logging
from typing import List, Dict, Any, Optional
from olii.core.llm import LLMClient

logger = logging.getLogger(__name__)

class GoalPlanner:
    """Decomposes a complex objective into highly detailed, verifiable tasks."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    def generate_checklist(self, objective: str) -> List[Dict[str, Any]]:
        """Given a high-level goal, outputs a structured plan with status markers."""
        prompt = [
            {"role": "system", "content": "You are a detailed planning sub-module. Decompose the objective into a list of 2-5 explicit, verifiable steps. Return ONLY a valid JSON object matching this schema: {\"checklist\": [{\"id\": 1, \"task\": \"string description\", \"status\": \"pending\"}]}. Absolutely no extra text."},
            {"role": "user", "content": f"Decompose this objective: {objective}"}
        ]

        try:
            raw_response = self.llm_client.generate(prompt)
            # Find and parse JSON from response
            start_idx = raw_response.find("{")
            end_idx = raw_response.rfind("}") + 1
            if start_idx != -1 and end_idx != 0:
                data = json.loads(raw_response[start_idx:end_idx])
                if "checklist" in data:
                    return data["checklist"]
        except Exception as e:
            logger.error(f"Failed to generate structured plan: {e}")

        # Robust fallback planner in case of schema validation failures
        return [
            {"id": 1, "task": f"Decompose objective: {objective}", "status": "pending"},
            {"id": 2, "task": "Implement code solutions", "status": "pending"},
            {"id": 3, "task": "Run tests and verify success", "status": "pending"}
        ]
