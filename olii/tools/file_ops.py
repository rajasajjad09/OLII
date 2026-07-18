import os
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def read_file_tool(filepath: str) -> str:
    """Reads the contents of the file at the specified path."""
    try:
        if not os.path.exists(filepath):
            return f"Error: File '{filepath}' does not exist."
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error reading file {filepath}: {e}")
        return f"Error reading file: {str(e)}"

def write_file_tool(filepath: str, content: str) -> str:
    """Writes or overwrites content to the file at the specified path."""
    try:
        dir_name = os.path.dirname(filepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Success: File '{filepath}' written successfully."
    except Exception as e:
        logger.error(f"Error writing file {filepath}: {e}")
        return f"Error writing file: {str(e)}"

def patch_file_tool(filepath: str, search: str, replace: str) -> str:
    """Replaces occurrences of search block with replace block in the file."""
    try:
        if not os.path.exists(filepath):
            return f"Error: File '{filepath}' does not exist."

        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        if search not in content:
            return f"Error: Search block not found in '{filepath}'."

        new_content = content.replace(search, replace, 1)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(new_content)
        return f"Success: File '{filepath}' patched successfully."
    except Exception as e:
        logger.error(f"Error patching file {filepath}: {e}")
        return f"Error patching file: {str(e)}"
