import subprocess
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

def execute_bash(command: str, timeout: int = 60) -> Dict[str, Any]:
    """Executes bash commands in a subprocess with timeouts to prevent hangs."""
    try:
        logger.info(f"Executing sandbox command: {command}")
        res = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return {
            "stdout": res.stdout,
            "stderr": res.stderr,
            "exit_code": res.returncode,
            "success": res.returncode == 0
        }
    except subprocess.TimeoutExpired:
        logger.warning(f"Command timed out after {timeout}s: {command}")
        return {
            "stdout": "",
            "stderr": f"Error: Command timed out after {timeout} seconds.",
            "exit_code": -1,
            "success": False
        }
    except Exception as e:
        logger.error(f"Command execution error: {e}")
        return {
            "stdout": "",
            "stderr": f"Error running command: {str(e)}",
            "exit_code": -1,
            "success": False
        }
