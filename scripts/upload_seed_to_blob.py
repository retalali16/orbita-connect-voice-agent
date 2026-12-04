"""Archive the SYNTHETIC seed datasets in Azure Blob Storage (container BLOB_CONTAINER_SEED).

    python -m scripts.upload_seed_to_blob                 # policies + historical tickets
    python -m scripts.upload_seed_to_blob --only policies

Credentials: BLOB_ACCOUNT_URL + Azure identity (az login locally / managed identity), or
BLOB_CONNECTION_STRING for Azurite. Blob paths come from each dataset's manifest.json
(``blob_archive_path``), e.g. ``seed-data/historical-tickets/1.0.0/tickets.jsonl``. Uploads are
verified (size + MD5) by the application's BlobStore; re-running overwrites identical content.

Archiving is *not* activation:
* the policy PDF becomes searchable only through ``POST /admin/kb/files`` (index ingestion);
* tickets become visible to the agent only through ``python -m scripts.seed_historical_tickets``
  (SQL import), because the agent reads tickets from SQL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "policies": ROOT / "data" / "seed" / "policies",
    "historical_tickets": ROOT / "data" / "seed" / "historical_tickets",
}
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".csv": "text/csv; charset=utf-8",
}


def plan(only: list[str] | None, container: str) -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for name, directory in DATASETS.items():
        if only and name not in only:
            continue
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        prefix = ""
        for entry in manifest["files"]:
            path = entry["blob_archive_path"]
            if not path.startswith("seed-data/"):
                raise ValueError(f"unexpected archive path {path}")
            blob_name = path.removeprefix("seed-data/")
            prefix = blob_name.rsplit("/", 1)[0]
            items.append((directory / entry["file"], blob_name))
        items.append((directory / "manifest.json", f"{prefix}/manifest.json"))
        if (directory / "README.md").exists():
            items.append((directory / "README.md", f"{prefix}/README.md"))
    return items


async def run(only: list[str] | None) -> int:
    from app.core.config import get_settings
    from app.storage.blob_client import BlobStore

    settings = get_settings()
    if not (settings.blob.account_url or settings.blob.connection_string):
        print("set BLOB_ACCOUNT_URL (with az login / managed identity) or BLOB_CONNECTION_STRING", file=sys.stderr)
        return 2
    credential = None
    if settings.blob.connection_string is None:
        from azure.identity.aio import DefaultAzureCredential

        credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    store = BlobStore(settings.blob, credential)
    container = settings.blob.container_seed
    uploaded = []
    try:
        await store.ensure_container(container)
        for path, blob_name in plan(only, container):
            data = path.read_bytes()
            url = await store.put_latest(
                container,
                blob_name,
                data,
                CONTENT_TYPES.get(path.suffix, "application/octet-stream"),
                {"synthetic": "true", "source": path.relative_to(ROOT).as_posix()},
            )
            uploaded.append({"blob": f"{container}/{blob_name}", "bytes": len(data), "url": url.split("?")[0]})
    finally:
        await store.close()
        if credential is not None:
            await credential.close()
    print(json.dumps({"container": container, "uploaded": uploaded}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", choices=sorted(DATASETS))
    return asyncio.run(run(parser.parse_args().only))


if __name__ == "__main__":
    sys.exit(main())
