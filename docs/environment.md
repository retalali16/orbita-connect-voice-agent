# Environment and configuration

All settings are environment variables (see `.env.example` for the full annotated list). When
`KEY_VAULT_URL` is set, these secrets are loaded from Key Vault at startup (environment values win):

| Key Vault secret | Setting |
|---|---|
| `acs-connection-string` | `ACS_CONNECTION_STRING` |
| `speech-key` | `SPEECH_KEY` |
| `azure-openai-api-key` | `AZURE_OPENAI_API_KEY` |
| `azure-openai-embedding-api-key` | `AZURE_OPENAI_EMBEDDING_API_KEY` |
| `search-api-key` | `SEARCH_API_KEY` |
| `redis-password` | `REDIS_PASSWORD` |
| `eventgrid-topic-key` | `MESSAGING_EVENTGRID_TOPIC_KEY` |
| `servicebus-connection-string` | `MESSAGING_SERVICEBUS_CONNECTION_STRING` |
| `url-signing-key` | `SECURITY_URL_SIGNING_KEY` |
| `phone-hash-pepper` | `SECURITY_PHONE_HASH_PEPPER` |
| `pii-encryption-key` | `SECURITY_PII_ENCRYPTION_KEY` (AES-256 key, base64 of 32 random bytes; encrypts the contact phone / address of customers registered by the agent - losing it makes them unreadable) |
| `admin-api-key` | `SECURITY_ADMIN_API_KEY` |
| `eventgrid-webhook-key` | `SECURITY_EVENTGRID_WEBHOOK_KEY` |
| `applicationinsights-connection-string` | `APPLICATIONINSIGHTS_CONNECTION_STRING` |

With Managed Identity, the key settings stay empty: Speech (needs `SPEECH_ENDPOINT` custom
domain), Azure OpenAI, Search, Blob, SQL (`SQL_USE_MANAGED_IDENTITY=true`), Redis
(`REDIS_USE_ENTRA_ID=true` + `REDIS_ENTRA_PRINCIPAL_ID`), Service Bus and Event Grid all
authenticate with the identity in `MANAGED_IDENTITY_CLIENT_ID`.

## Environments

| `ENVIRONMENT` | Behaviour |
|---|---|
| `development` | SQLite allowed (`create_all` for convenience), Azurite connection string allowed |
| `testing` | as development; used by the test suite |
| `staging` / `production` | requires `SECURITY_URL_SIGNING_KEY`, `SECURITY_PHONE_HASH_PEPPER` and `SECURITY_PII_ENCRYPTION_KEY`; forbids disabling ACS JWT validation; forbids Blob connection strings; webhook auth mandatory |

## Embedding model (Azure AI Search)

Azure AI Speech does **not** provide text embeddings. Configure an embedding-model deployment on
an Azure OpenAI endpoint – either an Azure OpenAI resource or the Azure OpenAI endpoint of an
**Azure AI Foundry** resource:

| Variable | Meaning |
|---|---|
| `AZURE_OPENAI_EMBEDDING_ENDPOINT` | resource endpoint (`https://<res>.openai.azure.com` or `https://<res>.cognitiveservices.azure.com`), **or** the deployment *Target URI* copied from Foundry (`.../openai/deployments/<name>/embeddings?api-version=...`). Defaults to `AZURE_OPENAI_ENDPOINT`. A Foundry *project* endpoint (`.../api/projects/...`) is rejected with an explanation |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | the **deployment name** you chose in Foundry – never assumed to equal the model name. If a Target URI is given, its deployment segment must match this value |
| `AZURE_OPENAI_EMBEDDING_API_VERSION` | defaults to `AZURE_OPENAI_API_VERSION`; an `api-version` in a Target URI takes precedence (logged) |
| `AZURE_OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` (native 3072), `text-embedding-3-small` (1536) or `text-embedding-ada-002` (1536). Controls whether the `dimensions` parameter is sent (`-3-` models only) and the dimension limits checked at startup |
| `AZURE_OPENAI_EMBEDDING_DIMENSIONS` | vector size; must equal the index field `content_vector`. Allowed: 1..3072 for `-3-large`, 1..1536 for `-3-small`, exactly 1536 for `ada-002` |
| `AZURE_OPENAI_EMBEDDING_API_KEY` | optional; omit to use the managed identity (role *Cognitive Services OpenAI User* on the resource) |
| `AZURE_OPENAI_EMBEDDING_TIMEOUT_S` / `_QUERY_TIMEOUT_S` | per-attempt timeout for ingestion batches (10 s) / live-call query embeddings (1.5 s) |
| `AZURE_OPENAI_EMBEDDING_MAX_ATTEMPTS` | ingestion retries (4, exponential backoff honouring `Retry-After`); live queries use 2 attempts and then fall back to keyword-only search |

Two typical Foundry setups:

```bash
# text-embedding-3-large, full size
AZURE_OPENAI_EMBEDDING_ENDPOINT=https://<resource>.openai.azure.com
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<your-deployment-name>      # e.g. kb-embeddings-large
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-large
AZURE_OPENAI_EMBEDDING_DIMENSIONS=3072

# text-embedding-3-small, configured through the Target URI
AZURE_OPENAI_EMBEDDING_ENDPOINT=https://<resource>.openai.azure.com/openai/deployments/<name>/embeddings?api-version=<version>
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<name>
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-small
AZURE_OPENAI_EMBEDDING_DIMENSIONS=1536
```

Startup validation, in order: (1) the combination above is checked without any network call
(`resolve_embedding_config`); an invalid value puts `embeddings: FAILED: <variable to fix>` in
`/health/ready`; (2) the live deployment is probed – *deployment not found*, *authentication /
RBAC failure* and *dimension mismatch* produce distinct messages; (3) the index vector field is
compared with the probed dimensions.

## Azure AI Search (hybrid retrieval)

| Variable | Default | Meaning |
|---|---|---|
| `SEARCH_ENDPOINT`, `SEARCH_API_KEY` | – | service; omit the key to use the managed identity |
| `SEARCH_INDEX_NAME` | `kb-chunks` | created at startup; older indexes are upgraded in place (fields added) |
| `SEARCH_TOP_K` | 4 | final passages handed to the LLM (3–5) |
| `SEARCH_CANDIDATES` | 50 | hybrid (RRF-fused) results requested; the semantic ranker re-scores up to 50 |
| `SEARCH_KNN` | 50 | nearest neighbours contributed by the vector query |
| `SEARCH_SEMANTIC_CONFIGURATION` | unset | e.g. `kb-semantic`; created in the index; requests use `semantic_error_mode=partial` |
| `SEARCH_SEMANTIC_MAX_WAIT_MS` | 800 | bound on the reranker on the live-call path (Azure requires > 750) |
| `SEARCH_MIN_RERANKER_SCORE` / `_HYBRID_SCORE` / `_VECTOR_SCORE` | 1.8 / 0.02 / 0.80 | confidence gates (reranked / RRF / vector-only) |
| `SEARCH_ARABIC_ANALYZER` / `SEARCH_ENGLISH_ANALYZER` | `ar.microsoft` / `en.microsoft` | analyzers of `content_ar` / `content_en`; verified at startup with the Analyze API |
| `SEARCH_MAX_UPLOAD_MB` | 20 | limit for `POST /admin/kb/files` |
| `BLOB_CONTAINER_SEED` | `seed-data` | archive container used by `scripts/upload_seed_to_blob.py` |

`SEARCH_KNN` changed from 20 to 50 and `SEARCH_CANDIDATES` is new (previously the service was
asked for `SEARCH_TOP_K` results only). The values are justified by the semantic ranker's input
size, not yet by live measurements – see `docs/verification-report.md`.

The same `EmbeddingService` instance embeds documents and queries. At startup the deployment is
probed and the returned vector length is compared with the configured dimensions and with the
existing index; a mismatch fails readiness with an explicit message (create a new index name and
re-ingest – Azure AI Search cannot change a vector field's dimensions in place). Every chunk is
stored with `embedding_model = "<model>:<dims>"` and queries filter on it, so vectors from a
different model are never mixed.

**Status in this delivery:** no Azure configuration was available in the working environment
(no `.env`, no Azure environment variables). The embedding deployment, model, endpoint and
dimensions of your Foundry deployment are therefore **not** filled in anywhere and were **not**
probed. Run `python -m scripts.validate_environment --live` once they are configured; it prints
the deployment, model, endpoint, probed dimensions and the index comparison.

## Optional TTS provider

| Variable | Default | Notes |
|---|---|---|
| `SPEECH_TTS_PROVIDER` | `azure` | `elevenlabs` speaks the agent's sentences with ElevenLabs (`app/speech/tts_elevenlabs.py`); recognition stays on Azure Speech. Falls back to Azure, with a warning, when the ElevenLabs key or voice is missing. Production use needs approval: sentences (may include the caller's first name) leave Azure. |
| `ELEVENLABS_API_KEY` | - | secret (Key Vault `elevenlabs-api-key`) |
| `ELEVENLABS_VOICE_ID` | - | voice id from the ElevenLabs voice page |
| `ELEVENLABS_MODEL_ID` | `eleven_flash_v2_5` | low-latency multilingual model |
| `ELEVENLABS_FORCE_LANGUAGE` | `true` | sends `language_code` (ar/en) so mixed sentences stay in the call language |
