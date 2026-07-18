import re
import logging
from typing import Dict, Any, Optional
from olii.core.llm import LLMClient

logger = logging.getLogger(__name__)

class SelfCritique:
    """Provides high-fidelity code reflection and self-correction by parsing terminal/compiler outputs."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    def analyze_failure(self, code: str, stderr: str, exit_code: int) -> Dict[str, Any]:
        """Examines failure logs, syntax/compiler errors, and constructs constructive edits."""
        logger.info(f"Analyzing execution failure with exit code: {exit_code}")

        prompt = [
            {"role": "system", "content": "You are a compiler/interpreter debugging expert. Analyze the code failure logs and output a detailed critique explaining what went wrong and how to fix it."},
            {"role": "user", "content": f"Failed Code:\n{code}\n\nStderr Logs:\n{stderr}\n\nExit Code: {exit_code}"}
        ]

        critique = self.llm_client.generate(prompt)

        # Simple extraction of a potential suggested replacement block
        suggested_fix = ""
        code_blocks = re.findall(r"```(?:python)?\n(.*?)\n```", critique, re.DOTALL)
        if code_blocks:
            suggested_fix = code_blocks[0]

        return {
            "critique": critique,
            "suggested_fix": suggested_fix,
            "needs_retry": True
        }

    def verify_solution(self, test_output: str) -> bool:
        """Determines if the test execution logs verify full correctness (100% pass)."""
        # Look for negative/failure keywords in logs
        fail_patterns = ["FAIL", "FAILED", "ERROR", "Exception", "Traceback", "AssertionError"]
        for pattern in fail_patterns:
            if pattern in test_output:
                return False
        return True
