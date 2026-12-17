"""Tests that data paths do not depend on the current directory."""

import subprocess
import sys

from ai_act_agent.chunking import CHUNKS_FILE
from ai_act_agent.eval_retrieval import QUESTIONS_FILE
from ai_act_agent.parse import RAW_FILE
from ai_act_agent.paths import PROJECT_ROOT
from ai_act_agent.search import INDEX_FILE, INDEX_INFO_FILE


def test_project_root_is_the_repository() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_data_files_have_absolute_paths_and_exist() -> None:
    for path in [RAW_FILE, CHUNKS_FILE, INDEX_FILE, INDEX_INFO_FILE, QUESTIONS_FILE]:
        assert path.is_absolute(), path
        assert path.exists(), path


def test_data_is_found_from_another_directory(tmp_path) -> None:
    """An MCP host starts the server from its own directory, not the project."""
    code = "from ai_act_agent.chunking import CHUNKS_FILE; print(CHUNKS_FILE.exists())"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,  # a temporary folder outside the project
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "True", result.stderr
