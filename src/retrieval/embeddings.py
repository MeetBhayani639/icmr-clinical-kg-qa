from functools import lru_cache
import os


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384
ENCODING_BATCH_SIZE = 64


@lru_cache(maxsize=1)
def load_sentence_transformer(allow_download: bool = False):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Install sentence-transformers from requirements.txt before indexing or retrieval."
        ) from exc

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("The sentence-transformers PyTorch dependency is unavailable.") from exc

    torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=not allow_download,
    )
