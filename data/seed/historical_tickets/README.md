# Synthetic historical tickets

> **SYNTHETIC DEMO DATA – fictional customers and tickets of a fictional telecom operator
> ("Orbita Connect"), not real records.** Every id starts with `SYN-`, every record has
> `"synthetic": true`, names are "Synthetic Customer NNNN (...)", and test phone numbers use the
> unassigned country code **+999** (they cannot belong to a real subscriber).

| File | Records | Maps to |
|---|---|---|
| `customers.jsonl` | 60 | table `customers` (8 with no tickets, 14 with one, 38 with several); `account_number` and `home_package` are file-only |
| `calls.jsonl` | 158 | table `calls` (tickets reference `calls.id` by foreign key) |
| `tickets.jsonl` | 145 | table `tickets`, plus analytics metadata and the ticket's `facts` |
| `tickets.csv` | 145 | flat view for inspection (UTF-8 with BOM for Excel) |
| `customer_ticket_map.csv` | 60 | customer → account number → test phone → package → ticket refs |
| `manifest.json` | – | counts per status/category/scenario, field mapping, allowed values, sha256, Blob paths |

**Business scope:** 26 scenarios covering both sides of the business – home internet
(outages, slow speed, quota used up, faulty router, installation delay, technician no-show,
moving, coverage), billing (late payment and suspension, invoice disputes, failed payments,
duplicate charges), subscriptions (upgrade, downgrade, cancellation with early termination fee,
cooling-off cancellation), lines (SIM replacement, ownership transfer) and devices (refund
delay, early defect, warranty repair, delivery delay, not received, order cancellation), plus
escalations and complaints. Every scenario appears at least once; outages, speed, router and
billing issues are the most frequent.

**No logic errors (checked by tests):** each ticket cites its governing policies
(`related_policy_ids`); every figure in a ticket comes from those policies or from the ticket's
own `facts`; derived values follow the policy rules – outage credit = full 24 h periods × package
price / 30 (none below 24 h), early termination fee = EGP 50 × remaining months (max EGP 500),
early defects < 14 days, late refunds > 10 + 3 business days, installation delays > 7 business
days, upgrades go to a more expensive package and downgrades to a cheaper one, slow-speed
measurements are below 50 % of the package speed, warranty repairs are inside 12 months.

**Language:** all ticket text is **Arabic**; enum values (`status`, `category`, `priority`,
`subcategory`, tags) stay in English because the code uses them. The LLM writes `issue_summary`
in Arabic too. `match_ticket` normalizes Arabic clitics and telecom synonyms (نت/إنترنت/internet,
قاطع/انقطاع, بطيء/بطء, راوتر/router, اتخصم/خصم...). Measured: "النت عندي قاطع خالص من امبارح"
and "انقطاع خدمة الإنترنت المنزلي" both resume the open outage ticket (`high`), "النت بطيء جدا"
matches the slow-speed ticket, a different issue is `grey` (agent asks) or `none`.

Regenerate deterministically with `python -m scripts.generate_ticket_dataset`.

## How the agent uses these tickets (and why Blob upload is not enough)

On an incoming call the agent hashes the caller's number with `SECURITY_PHONE_HASH_PEPPER`
(`hash_phone`), finds the customer by `customers.phone_hash`, loads open + recently resolved
tickets from SQL (`TicketRepository.for_customer`), shows them to the LLM inside `<ticket>`
(status, priority, summary, *last action* from `tickets.notes`) and lets `match_ticket` compare
the caller's issue with them. **The agent never reads Blob Storage for tickets.** Therefore:

1. Blob upload = archive of the source files (optional).
2. SQL import = what makes tickets visible to the agent (required).

### Field mapping

`ticket_ref, customer_id, call_id, last_call_id, issue_fingerprint, category, summary, status,
priority, created_at, updated_at, resolved_at` go to the columns of the same name; agent actions
and the resolution go to `tickets.notes` (one `[SYNTHETIC] <date> agent: ...` line each, newest
last). `subject, subcategory, customer_request, related_order_id, related_policy_ids, channel,
language, assigned_team, escalation_status, reopened_count, tags, last_activity_at` stay in the
files (no columns exist for them; no parallel schema was introduced). `issue_fingerprint` is
computed with the application's own function, so idempotent ticket creation keeps working.

## Import into SQL

```bash
python -m scripts.seed_historical_tickets --validate-only      # schema + integrity checks, no DB

# local
SQL_URL=sqlite+aiosqlite:///./local.db SECURITY_PHONE_HASH_PEPPER=<dev pepper> \
  python -m scripts.seed_historical_tickets --shift-dates-to today

# Azure SQL (staging): same pepper as the deployed app (Key Vault secret phone-hash-pepper)
SQL_URL="mssql+aioodbc://@<server>.database.windows.net:1433/<db>?driver=ODBC+Driver+18+for+SQL+Server&Encrypt=yes" \
SQL_USE_MANAGED_IDENTITY=true SECURITY_PHONE_HASH_PEPPER=<value> \
  python -m scripts.seed_historical_tickets --shift-dates-to today --allow-production
```

* Idempotent: a second run reports everything `unchanged`; edited records are `updated`.
* Only `SYN-` rows are written; a customer whose computed hash already belongs to a
  non-synthetic customer is skipped and reported, never modified.
* `--shift-dates-to today` moves every timestamp by the same offset (dataset anchor 2026-11-01),
  so "recently resolved" stays recent.
* `--purge` deletes `SYN-` tickets, calls and customers again (calls still referenced by real
  tickets are kept).
* Production/staging requires `--allow-production`. Prefer a dedicated test database.

### Testing with a real phone

`+999...` numbers cannot place calls. To be recognised as a synthetic customer on a live test
call, bind your own phone at import time – it is only hashed, never written to files or logs:

```bash
python -m scripts.seed_historical_tickets --bind-test-phone SYN-CUST-0003=+2010XXXXXXXX
```

Hashes depend on the pepper, so the import must run with the **same pepper** as the app you call.
Hashes computed with any other pepper will not match – which is also why no hashes are shipped.

### Importing real customers in production (not done here)

Real records must come from the system of record through a controlled pipeline: export with
phone numbers in E.164, hash them inside the trusted environment with the production pepper
(read from Key Vault, never written to disk), insert only `phone_hash` + `phone_masked`, redact
PII in summaries/notes with `app.core.security.redact_pii`, and keep the raw export out of Blob
Storage and logs. Do not reuse this script's `SYN-` conventions for real data.

## Archive in Blob Storage (optional)

```bash
python -m scripts.upload_seed_to_blob --only historical_tickets
# -> seed-data/historical-tickets/2.0.0/{customers.jsonl, calls.jsonl, tickets.jsonl, tickets.csv,
#                                         customer_ticket_map.csv, manifest.json, README.md}
```
