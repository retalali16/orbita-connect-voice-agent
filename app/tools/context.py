"""Per-call dependencies and state available to tool handlers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.core.security import SecureVault
from app.intelligence.escalation import EscalationPolicy
from app.llm.output_validator import OutputValidator

if TYPE_CHECKING:
    from app.database.models import Customer
    from app.database.repositories.calls import CustomerRepository
    from app.database.repositories.tickets import TicketRepository, TicketView
    from app.retrieval.embeddings import EmbeddingService
    from app.retrieval.retriever import KnowledgeRetriever

HandoffRequest = Callable[[str, str], Awaitable[dict[str, Any]]]
IdentifiedCallback = Callable[["Customer", str], Awaitable[list["TicketView"]]]

MAX_VERIFY_ATTEMPTS = 3


@dataclass
class ToolContext:
    call_id: str
    customer_id: str | None
    language: str
    vault: SecureVault
    validator: OutputValidator
    escalation: EscalationPolicy
    retriever: KnowledgeRetriever | None
    tickets: TicketRepository | None
    embeddings: EmbeddingService | None
    request_handoff: HandoffRequest
    known_tickets: list[TicketView] = field(default_factory=list)  # open + recent resolved (after verification)
    created_tickets: list[TicketView] = field(default_factory=list)  # created during this call
    ticket_vectors: dict[str, list[float]] = field(default_factory=dict)  # ticket_ref -> summary embedding
    current_question: str | None = None  # redacted caller turn being answered (KB-miss dedupe key)

    # --- caller identity -------------------------------------------------------------------
    # identity_required: the customer database is available, so account-specific actions
    # (ticket lookup / creation) wait for verify_customer or register_customer. When the database
    # is down the agent still helps (policy answers, tickets without a customer link).
    identity_required: bool = False
    identity_verified: bool = False
    identity_method: str | None = None  # caller_id+account_last4 | account_number | registered_phone | new
    caller_record: Customer | None = None  # customer matched by caller ID - a hint, NOT verified
    caller_phone_hash: str | None = None  # caller ID hash (registration key for new customers)
    caller_phone_masked: str | None = None
    caller_phone_enc: str | None = None  # caller ID encrypted at answer time (contact number on registration)
    verify_attempts: int = 0
    # An account number was given and did not match: the caller has (or claims) an account, so
    # they are an existing customer to confirm by a colleague, never a "new customer" to register.
    account_number_tried: bool = False
    pending_registration: str | None = None  # fingerprint of details read back, awaiting the caller's "yes"
    pending_resolution: str | None = None  # ticket_ref the caller was asked to confirm as solved
    callback_ticket_ref: str | None = None  # call-back already logged in this call (request_callback)
    # The number the caller dictated, parsed by code from their own words (pieces across turns joined).
    # In-process only, like the vault. verify_customer uses it instead of digits re-typed by the model.
    heard_number: str | None = None
    last_caller_text: str | None = None  # redacted latest caller turn (set before each tool call)
    customers: CustomerRepository | None = None
    hash_phone: Callable[[str], str] | None = None  # pepper-keyed hash for a phone number said aloud
    encrypt_pii: Callable[[str, str], str] | None = None  # (plaintext, field) -> ciphertext; None = no key
    on_identified: IdentifiedCallback | None = None  # engine: load tickets / memory into the context

    def identity_gate(self) -> dict[str, Any] | None:
        """Result to return instead of acting on the caller's own account, or None to proceed."""
        if not self.identity_required or self.identity_verified:
            return None
        if self.caller_record is not None:
            ask = "Ask for the last 4 digits of their account number, then call verify_customer."
        else:
            ask = (
                "Ask for their account number (or the mobile number registered with us), then call "
                "verify_customer. If they are not a customer yet, collect the registration details and call "
                "register_customer."
            )
        return {"status": "identity_required", "instruction": "The caller is not identified yet. " + ask}
