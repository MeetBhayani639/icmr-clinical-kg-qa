import shutil
from pathlib import Path


DEFAULT_EXPLORER_URL = (
    "https://meetbhayani639.github.io/icmr-clinical-kg-qa/?embed=1&view=graph"
)
LOCAL_EXPLORER_URL = "/app/static/explorer/index.html?embed=1&view=graph"


def explorer_embed_url(configured_url: str, local_assets_ready: bool) -> str:
    if configured_url:
        return configured_url
    if local_assets_ready:
        return LOCAL_EXPLORER_URL
    return DEFAULT_EXPLORER_URL


def sync_static_directory(source: Path, destination: Path) -> Path:
    if not source.is_dir():
        raise FileNotFoundError(f"Static asset source directory does not exist: {source}")
    if not (source / "index.html").is_file():
        raise FileNotFoundError(f"Static explorer entry point is missing from {source}")

    for source_file in sorted(source.rglob("*")):
        if not source_file.is_file() or source_file.name.endswith(".tmp"):
            continue
        destination_file = destination / source_file.relative_to(source)
        source_stat = source_file.stat()
        destination_exists = destination_file.is_file()
        if destination_exists:
            destination_stat = destination_file.stat()
            if (
                source_stat.st_mtime_ns <= destination_stat.st_mtime_ns
                and source_stat.st_size == destination_stat.st_size
            ):
                continue
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination_file)
    return destination
