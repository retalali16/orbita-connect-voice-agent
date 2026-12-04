"""verify_customer / register_customer: identify the caller before account-specific actions.

Verification rules (enforced here, not left to the model):

* Caller ID matches a customer record -> the caller confirms the **last 4 digits** of that
  customer's account number (something they have: the phone; something they know: the account).
* Unknown caller ID (or the caller ID record did not match) -> the **full account number**
  (7 digits) or the **mobile number registered** with us, said aloud. The number used is the one
  the caller said, parsed by code (``ToolContext.heard_number``), not digits re-typed by the model;
  a number of the wrong length is read back and asked again without using an attempt.
* At most ``MAX_VERIFY_ATTEMPTS`` attempts per call; then the agent stops asking and offers a
  colleague (no brute force by voice).

Registration (``register_customer``) is only for callers who are **not customers yet** (new
subscription, device purchase, coverage enquiry):

* An existing customer who cannot be verified is never registered again (that would create a
  second, empty account): a caller whose account number did not match, or whose number is
  already on a record, is offered a colleague instead.
* Required: full name (first and last), governorate, area, the request, the contact mobile
  (the caller ID, or a valid mobile said aloud) and, for home internet or a device delivery, the
  address. National ID and card details are never collected by phone.
* Two steps: ``confirmed=false`` returns the details to read back; only a second call with the
  **same** details and ``confirmed=true`` writes the record. The model cannot skip the read-back.
* Contact phone and address are stored encrypted (AES-GCM, app/core/pii_crypto.py).

On success the engine loads the caller's tickets into the call context and this tool returns the
open ones, so the model's next sentence can refer to them.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.security import neutralize_untrusted, redact_pii
from app.database.repositories.calls import mask_phone, only_digits, spoken_name
from app.tools.context import MAX_VERIFY_ATTEMPTS, ToolContext
from app.tools.registry import ToolSpec

RequestType = Literal["home_internet", "mobile_line", "device_purchase", "other"]
# Billing account numbers are OC-ACC- + 7 digits (every record in the data; e.g. OC-ACC-9000028).
ACCOUNT_NUMBER_DIGITS = 7
_NEEDS_ADDRESS = ("home_internet", "device_purchase")


def normalize_mobile(spoken: str) -> str | None:
    """E.164 form of a mobile number said aloud, or None if it is not a valid mobile.

    Egyptian mobiles (010/011/012/015 + 8 digits, with or without +20 / 0020) become
    ``+201XXXXXXXXX`` so they hash like the ACS caller ID. ``+999`` + 9 digits is the synthetic
    test range used by the demo data.
    """
    d = only_digits(spoken)
    if d.startswith("00"):
        d = d[2:]
    if len(d) == 11 and d.startswith("01") and d[2] in "0125":
        return "+20" + d[1:]
    if len(d) == 12 and d.startswith("201") and d[3] in "0125":
        return "+" + d
    if len(d) == 12 and d.startswith("999"):
        return "+" + d
    return None


class VerifyCustomerParams(BaseModel):
    account_digits: str | None = Field(
        None,
        max_length=40,
        description="Digits of the account number exactly as the caller said them: the last 4 digits, or the "
        "full number. Convert spoken Arabic or English number words to digits (e.g. 'صفر صفر ستة' -> '006').",
    )
    use_spoken_phone: bool = Field(
        False, description="true when the caller just said the mobile number registered with us"
    )


class RegisterCustomerParams(BaseModel):
    full_name: str = Field(..., min_length=3, max_length=80, description="First and last name as the caller said it")
    governorate: str = Field(..., min_length=2, max_length=40, description="Governorate, e.g. القاهرة, الجيزة")
    area: str = Field(..., min_length=2, max_length=60, description="City / district, e.g. مدينة نصر")
    request: RequestType = Field(..., description="What the caller wants")
    address: str | None = Field(
        None,
        max_length=200,
        description="Street, building and floor. Required for home_internet (installation) and device_purchase "
        "(delivery); omit otherwise.",
    )
    phone_source: Literal["caller_id", "spoken"] = Field(
        "caller_id",
        description="caller_id: register the number they are calling from (after they agree). spoken: they said "
        "a different mobile number in this call.",
    )
    confirmed: bool = Field(
        False,
        description="false: get the details to read back. true: only after the caller said the read-back is correct.",
    )


def _ticket_brief(ctx: ToolContext, tickets: list[Any]) -> list[dict[str, Any]]:
    brief = []
    for t in tickets:
        if t.status in ("open", "in_progress"):
            ctx.validator.register_ticket(t.ticket_ref)  # now speakable
            brief.append(
                {
                    "ticket_ref": t.ticket_ref,
                    "status": t.status,
                    "category": t.category,
                    "summary": neutralize_untrusted(redact_pii(t.summary), 240),
                    "last_updated": t.updated_at.date().isoformat(),
                }
            )
    return brief


async def _verified(ctx: ToolContext, customer: Any, method: str) -> dict[str, Any]:
    ctx.identity_verified, ctx.identity_method = True, method
    ctx.customer_id = customer.id
    tickets = await ctx.on_identified(customer, method) if ctx.on_identified else []
    open_tickets = _ticket_brief(ctx, tickets)
    result: dict[str, Any] = {
        "status": "verified",
        "customer_name": spoken_name(customer.display_name),
        "open_tickets": open_tickets,
    }
    if open_tickets:
        result["instruction"] = (
            "Thank the caller by name. If their request is about one of open_tickets, say you can see that "
            "request and give its status and details; do not open a new ticket for the same issue."
        )
    else:
        result["instruction"] = "Thank the caller by name and continue with their request."
    return result


_COLLEAGUE = (
    "This caller already has an account with us that could not be confirmed. Do not register them as a new "
    "customer. Say a colleague can confirm the account and offer to transfer them."
)


async def verify_customer(params: VerifyCustomerParams, ctx: ToolContext) -> dict[str, Any]:
    if not ctx.identity_required or ctx.customers is None:
        return {"status": "not_required", "instruction": "Continue; identity checks are not available."}
    if ctx.identity_verified:
        return {"status": "already_verified"}
    if ctx.verify_attempts >= MAX_VERIFY_ATTEMPTS:
        return {
            "status": "locked",
            "instruction": "Do not ask for identification again. Offer to transfer the caller to a colleague.",
        }
    digits = only_digits(params.account_digits or "")
    phone = ctx.vault.latest("PHONE_NUMBER") if params.use_spoken_phone else None
    heard = ctx.heard_number or ""
    if not phone and ctx.caller_record is None and len(heard) >= 4:
        # Live 2026-11-09: the code had parsed "9,000,000. و28" as 9000028, and the model then sent only
        # "0028" (a last-4 check that does not apply without a caller ID) - two attempts wasted. The
        # number the CALLER said, parsed by code, wins over digits re-typed by the model.
        digits = heard
    if digits and not phone and normalize_mobile(digits):
        phone, digits = digits, ""  # they said their registered mobile, not an account number
    if not digits and not phone:
        return {"status": "need_input", "instruction": "Ask the caller for the number first."}
    if digits and not phone and ctx.caller_record is None and len(digits) != ACCOUNT_NUMBER_DIGITS:
        # A misheard / partial number is not an attempt (live: "94028" for 9000028 used the last one).
        return {
            "status": "wrong_length",
            "digits_heard": len(digits),
            "number_heard": digits if len(digits) <= ACCOUNT_NUMBER_DIGITS else None,
            "instruction": f"Account numbers have {ACCOUNT_NUMBER_DIGITS} digits; {len(digits)} were heard. Say "
            "briefly what you heard (number_heard, if given) and ask them to say the whole account number again. "
            "This does not count as an attempt.",
        }
    if digits and not phone and len(digits) < 4:
        # Speech recognition split or dropped digits ("00" ... "ستة"): not an attempt, ask again.
        return {
            "status": "incomplete_number",
            "digits_heard": len(digits),
            "instruction": "Only part of the number was heard. Ask them to say all the digits again, slowly, one "
            "by one. This does not count as an attempt.",
        }
    ctx.verify_attempts += 1

    record = ctx.caller_record
    if (
        record is not None
        and record.account_number
        and len(digits) >= 4
        and only_digits(record.account_number).endswith(digits)
    ):
        return await _verified(ctx, record, "caller_id+account_last4")
    if len(digits) == ACCOUNT_NUMBER_DIGITS:
        found = await ctx.customers.find_by_account_digits(digits)
        if found is not None:
            return await _verified(ctx, found, "account_number")
    if phone and ctx.hash_phone is not None:
        found = await ctx.customers.find_by_phone_hash(ctx.hash_phone(normalize_mobile(phone) or phone))
        if found is not None:
            return await _verified(ctx, found, "registered_phone")
    if digits:
        ctx.account_number_tried = True

    left = MAX_VERIFY_ATTEMPTS - ctx.verify_attempts
    if left <= 0:
        ctx.escalation.observe_tool_failure()
        return {
            "status": "not_matched",
            "attempts_left": 0,
            "instruction": "Say you could not confirm the account, do not ask again, and offer a colleague.",
        }
    if record is not None:
        hint = "Ask them to repeat the last 4 digits of the account number."
    elif digits:
        hint = (
            f"Say the number you checked ({digits}) is not found, and ask them to say the account number again. "
            "They have an account with us: never offer to register them as a new customer."
        )
    else:
        hint = (
            "That mobile number is not registered with us. Ask whether they already have an account with us: if "
            "yes, ask for the account number; if they are not a customer yet, collect the registration details "
            "and call register_customer."
        )
    return {"status": "not_matched", "attempts_left": left, "instruction": hint}


def _clean(text: str | None, limit: int) -> str:
    return neutralize_untrusted(redact_pii(" ".join((text or "").split())), limit)


async def register_customer(params: RegisterCustomerParams, ctx: ToolContext) -> dict[str, Any]:
    if not ctx.identity_required or ctx.customers is None:
        return {"status": "not_required", "instruction": "Continue; registration is not available."}
    if ctx.identity_verified:
        return {"status": "already_verified"}
    if ctx.account_number_tried:
        return {"status": "existing_customer_unverified", "instruction": _COLLEAGUE}
    if ctx.caller_record is not None and params.phone_source == "caller_id":
        return {
            "status": "number_belongs_to_customer",
            "instruction": "The number they are calling from is already registered to a customer. Verify with the "
            "last 4 digits of the account number instead; if they cannot, offer a colleague.",
        }

    name = _clean(params.full_name, 80)
    if len(name.split()) < 2:
        return {"status": "need_full_name", "instruction": "Ask for their full name (first and last name)."}
    governorate, area = _clean(params.governorate, 40), _clean(params.area, 60)
    address = _clean(params.address, 200) or None
    if params.request in _NEEDS_ADDRESS and not address:
        return {
            "status": "need_address",
            "instruction": "Ask for the address (street, building, floor): it is needed for the installation or "
            "the delivery. Then call register_customer again with confirmed=false.",
        }

    # Contact number: the caller ID, or a valid mobile said aloud in this call.
    phone_plain: str | None = None
    if params.phone_source == "spoken" or not ctx.caller_phone_hash:
        spoken = ctx.vault.latest("PHONE_NUMBER")
        phone_plain = normalize_mobile(spoken) if spoken else None
        if phone_plain is None or ctx.hash_phone is None:
            return {
                "status": "need_phone",
                "instruction": "Ask for a mobile number we can reach them on (11 digits starting with 01), digit by "
                "digit, then call register_customer again with phone_source='spoken' and confirmed=false.",
            }
        phone_hash, masked = ctx.hash_phone(phone_plain), mask_phone(phone_plain)
        if await ctx.customers.find_by_phone_hash(phone_hash) is not None:
            return {
                "status": "number_belongs_to_customer",
                "instruction": "That mobile number is already registered to a customer. Verify with it "
                "(verify_customer with use_spoken_phone=true) instead of registering.",
            }
    else:
        phone_hash, masked = ctx.caller_phone_hash, ctx.caller_phone_masked or "***"
    phone_ending = only_digits(masked)[-4:]

    details = {
        "full_name": name,
        "governorate": governorate,
        "area": area,
        "request": params.request,
        "address": address,
        "phone_ending": phone_ending,
    }
    fingerprint = hashlib.sha256(json.dumps([details, phone_hash], ensure_ascii=False).encode()).hexdigest()
    if not params.confirmed or ctx.pending_registration != fingerprint:
        first_time = ctx.pending_registration is None or not params.confirmed
        ctx.pending_registration = fingerprint
        return {
            "status": "confirm_details" if first_time else "details_changed_confirm_again",
            "read_back": details,
            "instruction": "Read these details back in ONE short sentence (the phone as 'the number ending in "
            "<phone_ending>') and ask if they are correct. Only after the caller says yes, call register_customer "
            "again with exactly the same values and confirmed=true. If something is wrong, correct it and call "
            "again with confirmed=false.",
        }

    encrypt = ctx.encrypt_pii
    if params.phone_source == "caller_id" and ctx.caller_phone_hash:
        contact_enc = ctx.caller_phone_enc
    else:
        contact_enc = encrypt(phone_plain, "contact_phone") if encrypt and phone_plain else None
    address_enc = encrypt(address, "address") if encrypt and address else None
    customer, created = await ctx.customers.register(
        phone_hash,
        masked,
        name,
        ctx.language,
        contact_phone_enc=contact_enc,
        address_enc=address_enc,
        governorate=governorate,
        area=area,
    )
    ctx.pending_registration = None
    if not created:
        return {
            "status": "number_belongs_to_customer",
            "instruction": "This phone number is already registered. Verify with the account number instead.",
        }
    result = await _verified(ctx, customer, "new")
    result["status"] = "registered"
    result["instruction"] = (
        "Welcome the new customer by name. Then call create_ticket with category 'account' and an Arabic "
        "issue_summary of the request and the area (e.g. 'طلب اشتراك نت منزلي جديد - مدينة نصر، القاهرة') so the "
        "sales team calls them back, and give them the reference."
    )
    return result


VERIFY_SPEC = ToolSpec(
    name="verify_customer",
    description="Verify the caller's identity before discussing their own account, bills or tickets: the last 4 "
    "digits of the account number (caller ID recognised) or the full account number / registered mobile number.",
    params=VerifyCustomerParams,
    handler=verify_customer,  # type: ignore[arg-type]
    timeout_s=3.0,
)

REGISTER_SPEC = ToolSpec(
    name="register_customer",
    description="Register a caller who is NOT a customer yet (new subscription, device purchase). Never for an "
    "existing customer who could not be verified. Call with confirmed=false first, read the details back, then "
    "call again with confirmed=true after the caller agrees.",
    params=RegisterCustomerParams,
    handler=register_customer,  # type: ignore[arg-type]
    timeout_s=3.0,
    side_effect=True,
)
