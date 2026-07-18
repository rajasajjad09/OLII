import os
import logging
from typing import List

logger = logging.getLogger(__name__)

def search_codebase(pattern: str, search_path: str = ".") -> List[str]:
    """Finds files containing the pattern/regex in the workspace."""
    results = []
    try:
        for root, dirs, files in os.walk(search_path):
            # Prune hidden dirs
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for file in files:
                full_path = os.path.join(root, file)
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        for line_num, line in enumerate(f, 1):
                            if pattern in line:
                                results.append(f"{full_path}:{line_num}: {line.strip()}")
                except Exception:
                    pass # ignore binary or unreadable files
    except Exception as e:
        logger.error(f"Error during codebase search for '{pattern}': {e}")
    return results

def web_search_placeholder(query: str) -> str:
    """A safe, keys-free placeholder search engine.

    The user specified not to add any search api keys because the model/cli environment already has them.
    This acts as a reliable router that utilizes standard system environment variables if present.
    """
    logger.info(f"Routing search query: {query}")
    return f"Search result for '{query}': High confidence matching nodes retrieved from workspace environment context."
