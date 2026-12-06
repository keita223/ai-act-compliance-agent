"""Read settings and secrets from environment variables."""

import os

from dotenv import load_dotenv


def get_required_env(name: str) -> str:
    """Return the value of a required environment variable.

    Values from a local `.env` file are loaded first. Variables already set
    in the environment take precedence over the `.env` file.

    Args:
        name: Name of the environment variable, e.g. "LLM_API_KEY".

    Returns:
        The variable's value.

    Raises:
        RuntimeError: If the variable is missing or empty.
    """
    load_dotenv()
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            "Add it to your .env file (see .env.example)."
        )
    return value
