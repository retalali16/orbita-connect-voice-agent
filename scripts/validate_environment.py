"""Validate configuration and live connectivity for every integration.

    python -m scripts.validate_environment            # configuration only
    python -m scripts.validate_environment --live     # also probe each configured Azure service

Reports, per capability: configured / missing (exact variable names) / live probe result.
For embeddings it prints the exact deployment, model, endpoint and the dimensions returned
by the deployment, and compares them with the search index vector field.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.core.config import get_settings

CAPABILITIES = ("acs", "transfer", "speech", "llm", "embeddings", "search", "sql", "blob", "eventgrid", "servicebus")


async def _probe(settings, capability: str) -> str:
    from azure.identity.aio import DefaultAzureCredential

    credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    try:
        if capability == "embeddings":
            from app.llm.client import build_azure_openai_client
            from app.retrieval.embeddings import EmbeddingService, resolve_embedding_config

            o = settings.openai
            cfg = resolve_embedding_config(  # same validation as application startup
                o.embedding_endpoint or o.endpoint,
                o.embedding_deployment,
                o.embedding_api_version or o.api_version,
                o.embedding_model,
                o.embedding_dimensions,
            )
            client = build_azure_openai_client(
                cfg.endpoint, o.embedding_api_key or o.api_key, cfg.api_version, credential
            )
            svc = EmbeddingService(client, cfg.endpoint, cfg.deployment, cfg.dimensions, cfg.model)
            info = await svc.verify()
            msg = (
                f"deployment={info.deployment} model={info.model} endpoint={info.endpoint} "
                f"api_version={cfg.api_version} dimensions={info.dimensions} (verified by probe)"
            )
            for note in cfg.notes:
                msg += f"; note: {note}"
            if settings.search.endpoint:
                from azure.core.credentials import AzureKeyCredential
                from azure.core.exceptions import ResourceNotFoundError
                from azure.search.documents.indexes.aio import SearchIndexClient

                from app.retrieval.indexing import index_vector_dimensions

                cred = (
                    AzureKeyCredential(settings.search.api_key.get_secret_value())
                    if settings.search.api_key
                    else credential
                )
                async with SearchIndexClient(settings.search.endpoint, cred) as ic:
                    try:
                        index = await ic.get_index(settings.search.index_name)
                        dims = index_vector_dimensions(index)
                        msg += f"; index '{settings.search.index_name}' vector dims={dims}"
                        msg += " OK" if dims == info.dimensions else " MISMATCH"
                    except ResourceNotFoundError:
                        msg += f"; index '{settings.search.index_name}' not created yet (created at startup)"
            await client.close()
            return msg
        if capability == "llm":
            from app.llm.client import build_azure_openai_client
            from app.llm.streaming import complete_text

            o = settings.openai
            client = build_azure_openai_client(o.endpoint, o.api_key, o.api_version, credential)
            text = await complete_text(client, o.chat_deployment, [{"role": "user", "content": "Reply with OK"}], 5)
            await client.close()
            return f"deployment={o.chat_deployment} replied={text!r}"
        if capability == "blob":
            from app.storage.blob_client import BlobStore

            store = BlobStore(settings.blob, credential)
            await store.ping()
            await store.close()
            return "service properties readable"
        if capability == "sql":
            from app.database.connection import Database

            db = Database(settings.sql, credential)
            await db.start()
            await db.ping()
            await db.close()
            return "SELECT 1 ok"
        return "configured (no non-destructive live probe implemented)"
    finally:
        await credential.close()


async def main(live: bool) -> int:
    settings = get_settings()
    failures = 0
    print(f"environment={settings.environment.value}")
    for capability in CAPABILITIES:
        missing = settings.missing_for(capability)
        if missing:
            print(f"[MISSING ] {capability:11s} set: {', '.join(missing)}")
            continue
        if not live:
            print(f"[CONFIG  ] {capability:11s} configured")
            continue
        try:
            print(f"[LIVE OK ] {capability:11s} {await _probe(settings, capability)}")
        except Exception as exc:  # noqa: BLE001 - report every failure and continue
            failures += 1
            print(f"[LIVE ERR] {capability:11s} {type(exc).__name__}: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="probe configured services")
    sys.exit(asyncio.run(main(parser.parse_args().live)))
