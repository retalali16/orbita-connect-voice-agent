"""Typed application configuration.

All configuration comes from environment variables (optionally a ``.env`` file in development)
and, when ``KEY_VAULT_URL`` is set, secrets are resolved from Azure Key Vault at startup.

Nothing in this module contains a default credential, endpoint or deployment name for a real
Azure resource: those must be supplied by the environment. ``Settings.missing_for(...)`` reports
exactly which variables are absent for a given capability so readiness checks and
``scripts/validate_environment.py`` can explain what is blocking a live integration.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    STAGING = "staging"
    PRODUCTION = "production"


class AudioSettings(BaseSettings):
    """Telephony audio + VAD + endpointing parameters."""

    model_config = SettingsConfigDict(env_prefix="AUDIO_", extra="ignore")

    # ACS bidirectional streaming supports PCM 16 kHz and 24 kHz mono, 16-bit little endian.
    sample_rate: Literal[16000, 24000] = 16000
    frame_ms: int = Field(20, ge=10, le=60)  # ACS delivers 20 ms frames
    # Outbound playback: how far ahead of real time we let ACS buffer. Bounds the amount of
    # audio that can still play after a barge-in if StopAudio were lost.
    playback_lead_ms: int = Field(200, ge=40, le=2000)
    playback_queue_frames: int = Field(500, ge=50)  # 10 s at 20 ms
    inbound_queue_frames: int = Field(250, ge=25)  # 5 s at 20 ms

    # --- VAD ---
    vad_onset_frames: int = Field(3, ge=1)  # consecutive speech frames to declare speech start
    vad_offset_frames: int = Field(8, ge=1)  # hangover frames before declaring silence
    vad_threshold: float = Field(0.6, gt=0, lt=1)
    vad_min_snr_db: float = 9.0
    vad_absolute_floor_dbfs: float = -55.0

    # --- Endpointing (adaptive) ---
    endpoint_base_silence_ms: int = 550
    endpoint_min_silence_ms: int = 300  # complete sentence, high confidence
    endpoint_max_silence_ms: int = 1400  # incomplete sentence ("... and", "عشان")
    endpoint_short_ack_silence_ms: int = 350
    # Start the LLM after this much silence when the utterance looks complete; audio is held
    # until the end of turn is confirmed (0 disables speculative generation).
    speculative_after_ms: int = Field(250, ge=0)
    min_utterance_ms: int = 160  # shorter speech bursts are noise (cough, click)
    max_utterance_ms: int = 30000  # force end-of-turn after 30 s monologue
    stt_final_grace_ms: int = 350  # wait this long for STT final after endpoint
    no_input_timeout_ms: int = 8000  # silence after AI finished -> reprompt
    no_input_max_reprompts: int = 2

    # --- Barge-in ---
    barge_in_enabled: bool = True
    barge_in_min_speech_ms: int = 320  # voice before recognised words can interrupt (echo / clicks are shorter)
    # Voice with no recognised words that interrupts anyway; "آه" / "تمام" / coughs never interrupt.
    # 700: live ACS call 2026-11-09 - the longest "آه"/"تمام" measured 540 ms of voice.
    barge_in_confirm_speech_ms: int = Field(700, ge=320, le=3000)
    barge_in_threshold_boost: float = 0.1  # extra VAD probability needed while AI speaks


class AcsSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ACS_", extra="ignore")

    connection_string: SecretStr | None = None
    endpoint: str | None = None  # used with Managed Identity instead of connection string
    callback_base_url: str | None = None  # public https base, e.g. https://agent.example.com
    websocket_base_url: str | None = None  # public wss base; defaults to callback base
    # Human-agent destination. "phone": E.164 number - PSTN, or a SIP extension / PBX call queue
    # reached through Direct Routing (the SBC routes the number). "acs_user": "8:acs:..." id.
    # "teams_app": Teams resource-account app id of a Call Queue / Auto Attendant.
    transfer_target: str | None = None
    transfer_target_type: Literal["phone", "acs_user", "teams_app"] = "phone"
    # mixed: one stream for the call. unmixed: per-participant frames (filtered to the caller).
    audio_channel: Literal["mixed", "unmixed"] = "mixed"
    transfer_source_caller_id: str | None = None  # ACS number shown to target (PSTN)
    transfer_timeout_s: float = 45.0
    cognitive_services_endpoint: str | None = None  # optional, for ACS-hosted media features
    recording_enabled: bool = False  # requires legal consent configuration
    recording_consent_prompt: bool = True
    media_token_ttl_s: int = 3600
    # Outbound media JSON casing. "pascal" matches the literal JSON in Microsoft's Python
    # quickstart; switch to "camel" only if a live test shows ACS rejects PascalCase.
    outbound_json_casing: Literal["pascal", "camel"] = "pascal"
    validate_callback_jwt: bool = True
    # ACS callbacks are signed with a JWT whose audience is the ACS resource immutable id.
    resource_id: str | None = None


class SpeechSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SPEECH_", extra="ignore")

    key: SecretStr | None = None
    region: str | None = None
    endpoint: str | None = None  # custom domain endpoint; required for Entra ID auth
    resource_id: str | None = None  # full ARM id; required for Entra ID token auth
    languages: list[str] = Field(default_factory=lambda: ["ar-EG", "en-US"])
    voice_ar: str = "ar-EG-SalmaNeural"
    voice_en: str = "en-US-AvaMultilingualNeural"
    segmentation_silence_ms: int = 300
    initial_silence_timeout_ms: int = 15000
    profanity: Literal["masked", "removed", "raw"] = "masked"
    tts_rate: str = "+5%"
    stt_queue_size: int = 256
    # Who speaks the agent's sentences. "elevenlabs" uses the ELEVENLABS_* settings; speech
    # recognition (what the caller says) stays on Azure Speech either way.
    tts_provider: Literal["azure", "elevenlabs"] = "azure"


class ElevenLabsSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ELEVENLABS_", extra="ignore")

    api_key: SecretStr | None = None
    voice_id: str | None = None
    # Flash v2.5: the low-latency multilingual model (supports language_code, Arabic included).
    model_id: str = "eleven_flash_v2_5"
    force_language: bool = True  # send language_code so short or mixed sentences stay Arabic
    timeout_s: float = 10.0

    @field_validator("api_key", "voice_id", mode="before")
    @classmethod
    def _blank_is_missing(cls, v: Any) -> Any:
        # "ELEVENLABS_API_KEY=" (empty line in .env) means "not configured", not an empty key.
        return None if isinstance(v, str) and not v.strip() else v


class OpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AZURE_OPENAI_", extra="ignore")

    endpoint: str | None = None
    api_key: SecretStr | None = None  # omit to use Managed Identity / Entra ID
    api_version: str = "2024-10-21"
    chat_deployment: str | None = None
    chat_model: str | None = None  # informational, used for cost table lookups
    summary_deployment: str | None = None  # defaults to chat deployment
    temperature: float = 0.3
    max_output_tokens: int = 300
    first_token_timeout_s: float = 4.0
    stream_idle_timeout_s: float = 6.0
    max_retries_before_first_token: int = 2
    context_token_budget: int = 6000
    keep_recent_turns: int = 8

    # --- Embeddings (may live on a different Azure OpenAI / AI Foundry resource) ---
    # The *deployment* name is whatever was chosen when deploying the model in Azure AI Foundry;
    # it is not assumed to equal the model name. ``embedding_endpoint`` may be the resource
    # endpoint (https://<res>.openai.azure.com or https://<res>.cognitiveservices.azure.com) or
    # the full "Target URI" copied from the Foundry deployment page; the latter is parsed and
    # cross-checked against the deployment name and API version (see retrieval/embeddings.py).
    embedding_endpoint: str | None = None  # defaults to ``endpoint``
    embedding_api_key: SecretStr | None = None  # defaults to ``api_key``
    embedding_api_version: str | None = None  # defaults to ``api_version``
    embedding_deployment: str | None = None
    embedding_model: str | None = None  # text-embedding-3-large (3072) | text-embedding-3-small (1536) | ada-002
    embedding_dimensions: int | None = Field(None, ge=1, le=4096)
    embedding_batch_size: int = Field(16, ge=1, le=2048)
    embedding_query_cache_ttl_s: int = 86400
    embedding_timeout_s: float = Field(10.0, gt=0)  # per attempt, document batches (ingestion)
    embedding_query_timeout_s: float = Field(1.5, gt=0)  # per attempt, live-call query embedding
    embedding_max_attempts: int = Field(4, ge=1, le=10)  # ingestion; queries use 2 (latency-bound)


class SearchSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="ignore")

    endpoint: str | None = None
    api_key: SecretStr | None = None  # omit to use Managed Identity
    index_name: str = "kb-chunks"
    # Final passages handed to the LLM (3-5). Candidates: how many hybrid (RRF-fused) results are
    # requested; the semantic ranker re-scores at most the top 50 of them, so 50 lets it see
    # the whole candidate set. knn: nearest neighbours contributed by the vector query.
    top_k: int = Field(4, ge=1, le=10)
    candidates: int = Field(50, ge=1, le=200)
    knn: int = Field(50, ge=1, le=200)
    semantic_configuration: str | None = None  # set to enable semantic reranker
    # Bound on the reranker on the live-call path. Azure AI Search rejects values <= 750
    # (InvalidRequestParameter, observed live) and the query then falls back to plain hybrid.
    semantic_max_wait_ms: int = Field(800, ge=751, le=5000)
    min_reranker_score: float = 1.8  # semantic reranker scale 0..4
    min_hybrid_score: float = 0.02  # RRF fused score scale
    min_vector_score: float = 0.80  # vector-only mode (evaluation / diagnostics)
    # Analyzers of the language-specific BM25 fields. Verified against the service at startup
    # (Analyze API); an unsupported analyzer fails index creation and readiness.
    arabic_analyzer: str = "ar.microsoft"
    english_analyzer: str = "en.microsoft"
    chunk_chars: int = 1200
    chunk_overlap_chars: int = 150
    timeout_s: float = 2.5
    max_upload_mb: int = Field(20, ge=1, le=100)  # KB file uploads (PDF / DOCX / TXT)


class RedisSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REDIS_", extra="ignore")

    url: str = "redis://localhost:6379/0"
    password: SecretStr | None = None
    use_entra_id: bool = False  # Azure Cache for Redis with Entra ID auth
    entra_principal_id: str | None = None  # object id of the managed identity (Redis access-policy user)
    session_ttl_s: int = 6 * 3600
    memory_ttl_s: int = 90 * 86400
    socket_timeout_s: float = 1.0
    max_connections: int = 200


class SqlSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SQL_", extra="ignore")

    # e.g. "mssql+aioodbc://@server.database.windows.net:1433/db?driver=ODBC+Driver+18+for+SQL+Server"
    # or "sqlite+aiosqlite:///./local.db" for development.
    url: str | None = None
    use_managed_identity: bool = False
    pool_size: int = 10
    max_overflow: int = 10
    command_timeout_s: float = 5.0


class BlobSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BLOB_", extra="ignore")

    account_url: str | None = None  # https://<acct>.blob.core.windows.net (Managed Identity)
    connection_string: SecretStr | None = None  # Azurite / dev only
    container_recordings: str = "call-recordings"
    container_transcripts: str = "transcripts"
    container_summaries: str = "call-summaries"
    container_events: str = "conversation-events"
    container_attachments: str = "customer-attachments"
    container_knowledge: str = "knowledge-documents"
    # Archive of seed/source datasets (data/seed/*) uploaded by scripts/upload_seed_to_blob.py. Not
    # read by the live call path: tickets become queryable only after the SQL import.
    container_seed: str = "seed-data"
    writer_queue_size: int = 2000
    writer_concurrency: int = 4
    max_single_put_mb: int = 8


class MessagingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MESSAGING_", extra="ignore")

    eventgrid_topic_endpoint: str | None = None
    eventgrid_topic_key: SecretStr | None = None  # omit for Managed Identity
    servicebus_namespace: str | None = None  # <ns>.servicebus.windows.net (Managed Identity)
    servicebus_connection_string: SecretStr | None = None
    post_call_queue: str = "post-call"
    event_source: str = "/call-center-agent/orchestrator"


class SecuritySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SECURITY_", extra="ignore")

    # HMAC key used to sign per-call callback / media WebSocket URLs.
    url_signing_key: SecretStr | None = None
    admin_api_key: SecretStr | None = None
    eventgrid_webhook_key: SecretStr | None = None  # ?key= on the Event Grid subscription URL
    # Pepper for HMAC-hashing caller phone numbers (customer lookup key). Rotating it orphans
    # existing customer records, so treat it as a long-lived secret.
    phone_hash_pepper: SecretStr | None = None
    # AES-256-GCM key (base64, 32 bytes) for the contact phone / address of customers registered
    # by the agent (app/core/pii_crypto.py). Losing it makes those fields unreadable.
    pii_encryption_key: SecretStr | None = None
    redact_logs: bool = True

    @field_validator("pii_encryption_key")
    @classmethod
    def _valid_pii_key(cls, v: SecretStr | None) -> SecretStr | None:
        from app.core.pii_crypto import PiiCipher

        PiiCipher.from_secret(v)  # fail at startup, not on the first registration
        return v


_SECTIONS: dict[str, type[BaseSettings]] = {
    "audio": AudioSettings,
    "acs": AcsSettings,
    "speech": SpeechSettings,
    "elevenlabs": ElevenLabsSettings,
    "openai": OpenAISettings,
    "search": SearchSettings,
    "redis": RedisSettings,
    "sql": SqlSettings,
    "blob": BlobSettings,
    "messaging": MessagingSettings,
    "security": SecuritySettings,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: Environment = Environment.DEVELOPMENT
    service_name: str = "call-center-agent"
    log_level: str = "INFO"
    log_json: bool = True
    key_vault_url: str | None = None
    applicationinsights_connection_string: SecretStr | None = None
    managed_identity_client_id: str | None = None  # user-assigned MI, optional

    company_name: str = "Contoso"
    default_language: Literal["ar-EG", "en-US"] = "ar-EG"
    greeting_ar: str = "أهلاً بحضرتك، معاك المساعد الذكي. أقدر أساعدك إزاي؟"
    greeting_en: str = "Hello, you're speaking with the virtual assistant. How can I help you?"
    max_concurrent_calls_per_replica: int = 20

    # Public demo web-call page (/call). Off unless DEMO_WEBCALL_ENABLED=true.
    demo_webcall_enabled: bool = False
    demo_max_calls_per_day: int = 100  # answered calls from the demo page per UTC day
    demo_token_rate_per_min: int = 5  # tokens per client IP per minute
    max_call_duration_s: int = 0  # 0 = no limit; applies to demo-page calls only

    audio: AudioSettings = Field(default_factory=AudioSettings)
    acs: AcsSettings = Field(default_factory=AcsSettings)
    speech: SpeechSettings = Field(default_factory=SpeechSettings)
    elevenlabs: ElevenLabsSettings = Field(default_factory=ElevenLabsSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    sql: SqlSettings = Field(default_factory=SqlSettings)
    blob: BlobSettings = Field(default_factory=BlobSettings)
    messaging: MessagingSettings = Field(default_factory=MessagingSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)

    def __init__(self, **values: Any) -> None:
        # Sections are separate BaseSettings classes: without this they would read only the process
        # environment, never the .env file. They follow the parent's ``_env_file`` so that
        # ``Settings(_env_file=None)`` (tests) stays isolated from a developer's .env.
        env_file = values.get("_env_file", type(self).model_config.get("env_file"))
        for name, section in _SECTIONS.items():
            if name not in values:
                values[name] = section(_env_file=env_file, _env_file_encoding="utf-8")
        super().__init__(**values)

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def _production_guards(self) -> Settings:
        if self.environment is Environment.PRODUCTION:
            if self.security.url_signing_key is None:
                raise ValueError("SECURITY_URL_SIGNING_KEY is required in production")
            if self.security.phone_hash_pepper is None:
                raise ValueError("SECURITY_PHONE_HASH_PEPPER is required in production")
            if self.security.pii_encryption_key is None:
                raise ValueError("SECURITY_PII_ENCRYPTION_KEY is required in production")
            if not self.acs.validate_callback_jwt:
                raise ValueError("ACS callback JWT validation cannot be disabled in production")
            if self.blob.connection_string is not None:
                raise ValueError("Use BLOB_ACCOUNT_URL with Managed Identity in production")
        return self

    @property
    def is_production(self) -> bool:
        return self.environment in (Environment.PRODUCTION, Environment.STAGING)

    @property
    def frame_bytes(self) -> int:
        return self.audio.sample_rate * 2 * self.audio.frame_ms // 1000

    def missing_for(self, capability: str) -> list[str]:
        """Names of environment variables that must be set for ``capability`` to work live."""
        checks: dict[str, list[tuple[str, Any]]] = {
            "acs": [
                ("ACS_CONNECTION_STRING or ACS_ENDPOINT", self.acs.connection_string or self.acs.endpoint),
                ("ACS_CALLBACK_BASE_URL", self.acs.callback_base_url),
            ],
            "transfer": [("ACS_TRANSFER_TARGET", self.acs.transfer_target)],
            "speech": [
                ("SPEECH_REGION or SPEECH_ENDPOINT", self.speech.region or self.speech.endpoint),
                (
                    "SPEECH_KEY or SPEECH_RESOURCE_ID (Entra ID)",
                    self.speech.key or self.speech.resource_id,
                ),
            ],
            "llm": [
                ("AZURE_OPENAI_ENDPOINT", self.openai.endpoint),
                ("AZURE_OPENAI_CHAT_DEPLOYMENT", self.openai.chat_deployment),
            ],
            "embeddings": [
                (
                    "AZURE_OPENAI_EMBEDDING_ENDPOINT or AZURE_OPENAI_ENDPOINT",
                    self.openai.embedding_endpoint or self.openai.endpoint,
                ),
                ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", self.openai.embedding_deployment),
                ("AZURE_OPENAI_EMBEDDING_DIMENSIONS", self.openai.embedding_dimensions),
            ],
            "search": [("SEARCH_ENDPOINT", self.search.endpoint)],
            "sql": [("SQL_URL", self.sql.url)],
            "blob": [
                (
                    "BLOB_ACCOUNT_URL or BLOB_CONNECTION_STRING",
                    self.blob.account_url or self.blob.connection_string,
                )
            ],
            "eventgrid": [("MESSAGING_EVENTGRID_TOPIC_ENDPOINT", self.messaging.eventgrid_topic_endpoint)],
            "servicebus": [
                (
                    "MESSAGING_SERVICEBUS_NAMESPACE or MESSAGING_SERVICEBUS_CONNECTION_STRING",
                    self.messaging.servicebus_namespace or self.messaging.servicebus_connection_string,
                )
            ],
        }
        if capability not in checks:
            raise KeyError(capability)
        return [name for name, value in checks[capability] if not value]


# Map of Key Vault secret name -> (settings group attribute, field name). Secret names use the
# Key Vault naming rules (alphanumerics and dashes).
_KEY_VAULT_SECRETS: dict[str, tuple[str | None, str]] = {
    "acs-connection-string": ("acs", "connection_string"),
    "speech-key": ("speech", "key"),
    "azure-openai-api-key": ("openai", "api_key"),
    "azure-openai-embedding-api-key": ("openai", "embedding_api_key"),
    "search-api-key": ("search", "api_key"),
    "redis-password": ("redis", "password"),
    "eventgrid-topic-key": ("messaging", "eventgrid_topic_key"),
    "servicebus-connection-string": ("messaging", "servicebus_connection_string"),
    "url-signing-key": ("security", "url_signing_key"),
    "admin-api-key": ("security", "admin_api_key"),
    "eventgrid-webhook-key": ("security", "eventgrid_webhook_key"),
    "phone-hash-pepper": ("security", "phone_hash_pepper"),
    "pii-encryption-key": ("security", "pii_encryption_key"),
    "elevenlabs-api-key": ("elevenlabs", "api_key"),
    "applicationinsights-connection-string": (None, "applicationinsights_connection_string"),
}


def _apply_key_vault(settings: Settings) -> None:
    """Resolve secrets from Key Vault. Only fills fields not already set by the environment."""
    from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    assert settings.key_vault_url is not None
    credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    client = SecretClient(vault_url=settings.key_vault_url, credential=credential)
    try:
        for secret_name, (group, field) in _KEY_VAULT_SECRETS.items():
            target: Any = settings if group is None else getattr(settings, group)
            if getattr(target, field) is not None:
                continue
            try:
                value = client.get_secret(secret_name).value
            except ResourceNotFoundError:
                continue
            except HttpResponseError as exc:
                raise RuntimeError(f"Key Vault read failed for secret '{secret_name}': {exc.message}") from exc
            if value:
                setattr(target, field, SecretStr(value))
                logger.info("loaded secret from key vault", extra={"secret_name": secret_name})
    finally:
        client.close()
        credential.close()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    if settings.key_vault_url:
        _apply_key_vault(settings)
    return settings
