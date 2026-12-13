import os
from collections.abc import Callable, Mapping

from streamlit.errors import StreamlitSecretNotFoundError


RUNTIME_SECRET_KEYS = (
    "NEO4J_URI",
    "NEO4J_USERNAME",
    "NEO4J_PASSWORD",
    "NEO4J_DATABASE",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_MODEL",
    "CLINICAL_API_URL",
    "EXPLORER_EMBED_URL",
)


def _read_streamlit_secrets() -> Mapping[str, object]:
    import streamlit as st

    return dict(st.secrets)


def load_runtime_secrets(
    secrets_loader: Callable[[], Mapping[str, object]] = _read_streamlit_secrets,
) -> None:
    try:
        secrets = secrets_loader()
    except StreamlitSecretNotFoundError:
        return

    for key in RUNTIME_SECRET_KEYS:
        if key in os.environ or key not in secrets:
            continue
        value = secrets[key]
        if value is None:
            continue
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"Streamlit secret {key} must be a scalar value.")
        os.environ[key] = str(value)
