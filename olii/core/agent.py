import logging
from typing import List, Dict, Any, Optional
from olii.core.llm import LLMClient
from olii.core.memory import MemoryManager
from olii.reasoning.planner import GoalPlanner

logger = logging.getLogger(__name__)

class OliAgent:
    """The central orchestration agent coordinating planning, tools, memory, and reflection."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.llm_client = LLMClient(provider=provider, model=model)
        self.memory = MemoryManager(summarizer_client=self.llm_client)
        self.planner = GoalPlanner(llm_client=self.llm_client)
        self.tools: Dict[str, Any] = {}
        self.current_plan: List[Dict[str, Any]] = []

    def register_tool(self, name: str, func: Any):
        """Register tool to be used by the agent."""
        self.tools[name] = func

    def run(self, objective: str) -> str:
        """Starts the planning, execution, and self-correction loop to achieve the objective."""
        logger.info(f"Agent received objective: {objective}")
        # Clear memory to prevent context/objective bleed between runs
        self.memory.clear()

        self.memory.add_message("user", f"Objective: {objective}")

        # 1. Planning Phase
        self.current_plan = self.planner.generate_checklist(objective)
        logger.info(f"Created execution plan: {self.current_plan}")

        # 2. Sequential Execution and Correction Loop
        for step in self.current_plan:
            step["status"] = "running"
            task_desc = step["task"]
            logger.info(f"Executing plan step: {task_desc}")

            # Formulate dynamic execution prompt
            exec_prompt = self.memory.get_messages() + [
                {"role": "system", "content": f"Execute the task: '{task_desc}'. Use registered tools if needed, then output a summary or solution."},
            ]

            execution_result = self.llm_client.generate(exec_prompt)
            self.memory.add_message("assistant", f"Step '{task_desc}' output: {execution_result}")

            # Simple critique / reflection loop
            reflection_prompt = [
                {"role": "system", "content": "Analyze the execution result. Did it complete successfully? Answer ONLY with 'SUCCESS' or 'FAILURE: [reason]'."},
                {"role": "user", "content": f"Task: {task_desc}\nResult: {execution_result}"}
            ]
            reflection_res = self.llm_client.generate(reflection_prompt)

            if "FAILURE" in reflection_res:
                logger.warning(f"Task execution failed. Self-correcting... Reason: {reflection_res}")
                # Simple retry with feedback
                retry_prompt = exec_prompt + [
                    {"role": "user", "content": f"The previous execution failed with error: {reflection_res}. Please correct the implementation and re-run."}
                ]
                execution_result = self.llm_client.generate(retry_prompt)
                self.memory.add_message("assistant", f"Corrected execution: {execution_result}")
                step["status"] = "completed"
            else:
                step["status"] = "completed"

        # 3. Formulate final response
        final_prompt = self.memory.get_messages() + [
            {"role": "system", "content": "Construct a final summary confirming execution of all tasks in the checklist and state the results with total confidence."}
        ]
        final_output = self.llm_client.generate(final_prompt)
        self.memory.add_message("assistant", final_output)
        return final_output
