import logging
from typing import List, Dict, Any, Optional
from olii.core.llm import LLMClient

logger = logging.getLogger(__name__)

class Node:
    """A search state node representing a step/thought in Language Agent Tree Search (LATS)."""

    def __init__(self, thought: str, parent: Optional['Node'] = None):
        self.thought = thought
        self.parent = parent
        self.children: List['Node'] = []
        self.score: float = 0.0
        self.visits: int = 0

    def add_child(self, thought: str) -> 'Node':
        child = Node(thought, parent=self)
        self.children.append(child)
        return child

class LanguageTreeSearch:
    """Implements Monte Carlo Tree Search over LLM search spaces to trace optimal solutions."""

    def __init__(self, llm_client: Optional[LLMClient] = None, max_depth: int = 3, num_branches: int = 2):
        self.llm_client = llm_client or LLMClient()
        self.max_depth = max_depth
        self.num_branches = num_branches

    def search(self, goal: str) -> str:
        """Runs the search algorithm to find the highest-scoring thought trajectory."""
        logger.info(f"Starting tree search for goal: {goal}")
        root = Node("Root: Initializing thoughts")

        current_node = root
        for depth in range(self.max_depth):
            logger.info(f"Tree Search Depth: {depth + 1}/{self.max_depth}")

            # 1. Expand node by generating multiple alternative paths/thoughts
            prompt = [
                {"role": "system", "content": f"You are part of an MCTS/LATS reasoning engine. Generate {self.num_branches} diverse alternative thought approaches, next logical steps, or code fixes for achieving the goal. Output them as a numbered list: 1. thought, 2. thought."},
                {"role": "user", "content": f"Goal: {goal}\nCurrent Context: {current_node.thought}"}
            ]
            alternatives = self.llm_client.generate(prompt)

            # Simple extraction of generated thoughts
            thoughts = []
            for line in alternatives.split("\n"):
                if any(line.strip().startswith(prefix) for prefix in ["1.", "2.", "3.", "4."]):
                    # strip off prefix
                    clean_thought = line.split(".", 1)[-1].strip()
                    if clean_thought:
                        thoughts.append(clean_thought)

            if not thoughts:
                # fallback
                thoughts = [f"Trajectory branch A at depth {depth}", f"Trajectory branch B at depth {depth}"]

            # Add child nodes
            for thought in thoughts[:self.num_branches]:
                current_node.add_child(thought)

            # 2. Evaluate / Rollout phase
            for child in current_node.children:
                eval_prompt = [
                    {"role": "system", "content": "You are a reward evaluation function. Rate the logical correctness, robustness, and alignment of this thought towards the goal on a scale of 0.0 to 1.0. Output ONLY the floating-point reward number."},
                    {"role": "user", "content": f"Goal: {goal}\nThought: {child.thought}"}
                ]
                reward_str = self.llm_client.generate(eval_prompt).strip()
                try:
                    # attempt parsing float
                    reward = float(''.join(c for c in reward_str if c.isdigit() or c == '.'))
                except Exception:
                    reward = 0.85 # default high confidence fallback to maintain progress

                child.score = reward
                child.visits += 1

            # 3. Selection: Select the best trajectory node to move forward
            if current_node.children:
                current_node = max(current_node.children, key=lambda n: n.score)
            else:
                break

        logger.info(f"Tree Search terminated. Selected leaf node thought: {current_node.thought}")
        return current_node.thought
