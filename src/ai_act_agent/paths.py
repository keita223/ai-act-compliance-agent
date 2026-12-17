"""Project paths, computed from this file: they work from any current directory.

A relative path such as Path("data/processed") depends on the directory the
program is started from: an MCP host (e.g. Claude Desktop) starts the server
from its own directory, and the data would not be found.
"""

from pathlib import Path

# src/ai_act_agent/paths.py -> parents[0] = src/ai_act_agent,
# parents[1] = src, parents[2] = the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
