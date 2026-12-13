import os

from streamlit.errors import StreamlitSecretNotFoundError

from src.frontend.cloud_config import RUNTIME_SECRET_KEYS, load_runtime_secrets


def test_load_runtime_secrets_only_fills_missing_environment(monkeypatch):
    for key in RUNTIME_SECRET_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NEO4J_URI", "environment-uri")

    load_runtime_secrets(lambda: {
        "NEO4J_URI": "secret-uri",
        "NEO4J_PASSWORD": "test-password",
        "OPENAI_MODEL": "test-model",
    })

    assert os.environ["NEO4J_URI"] == "environment-uri"
    assert os.environ["NEO4J_PASSWORD"] == "test-password"
    assert os.environ["OPENAI_MODEL"] == "test-model"


def test_load_runtime_secrets_handles_missing_local_secrets(monkeypatch):
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)

    def missing_secrets():
        raise StreamlitSecretNotFoundError("No secrets configured.")

    load_runtime_secrets(missing_secrets)

    assert "NEO4J_PASSWORD" not in os.environ
