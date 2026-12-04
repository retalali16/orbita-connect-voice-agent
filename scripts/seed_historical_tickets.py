"""Validate and import the SYNTHETIC historical tickets into the application database.

    python -m scripts.seed_historical_tickets --validate-only
    python -m scripts.seed_historical_tickets                       # import (idempotent upsert)
    python -m scripts.seed_historical_tickets --shift-dates-to today
    python -m scripts.seed_historical_tickets --bind-test-phone SYN-CUST-0003=+2010XXXXXXXX
    python -m scripts.seed_historical_tickets --purge               # delete SYN- rows only

Uses the same settings as the app: SQL_URL (+ SQL_USE_MANAGED_IDENTITY for Azure SQL) and
SECURITY_PHONE_HASH_PEPPER - the pepper must be the one the target app uses, otherwise callers
are not matched. ``--bind-test-phone`` maps a real tester's phone to a synthetic customer so a
live test call from that phone is recognised; the number is only hashed, never written anywhere.
Production/staging requires --allow-production (synthetic rows are still SYN- prefixed).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "data" / "seed" / "historical_tickets"


async def run(args: argparse.Namespace) -> int:
    from app.core.config import get_settings
    from app.database.seed_import import Dataset, import_dataset, purge_synthetic, validate

    data_dir = Path(args.data_dir)
    ds = Dataset.load(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.shift_dates_to:
        target = datetime.now(UTC) if args.shift_dates_to == "today" else datetime.fromisoformat(args.shift_dates_to)
        anchor = datetime.fromisoformat(manifest["anchor_date"].replace("Z", "+00:00"))
        ds = ds.shifted((target if target.tzinfo else target.replace(tzinfo=UTC)) - anchor)
    problems = validate(ds)
    summary = {"customers": len(ds.customers), "calls": len(ds.calls), "tickets": len(ds.tickets)}
    if problems:
        print(json.dumps({"valid": False, "problems": problems[:50], **summary}, indent=2))
        return 1
    if args.validate_only:
        print(json.dumps({"valid": True, **summary}, indent=2))
        return 0

    settings = get_settings()
    if not settings.sql.url:
        print("SQL_URL is not set", file=sys.stderr)
        return 2
    pepper = settings.security.phone_hash_pepper
    if pepper is None and not args.purge:
        print("SECURITY_PHONE_HASH_PEPPER is not set (must equal the target app's pepper)", file=sys.stderr)
        return 2
    bind: dict[str, str] = {}
    for item in args.bind_test_phone or []:
        cid, _, phone = item.partition("=")
        if not cid or not phone:
            print(f"invalid --bind-test-phone '{item}' (expected SYN-CUST-NNNN=+E164)", file=sys.stderr)
            return 2
        bind[cid] = phone

    from app.database.connection import Database

    credential = None
    if settings.sql.use_managed_identity:
        from azure.identity.aio import DefaultAzureCredential

        credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    db = Database(settings.sql, credential)
    await db.start()
    try:
        if settings.sql.url.startswith("sqlite"):
            await db.create_all()  # local development only; Azure SQL uses `alembic upgrade head`
        if args.purge:
            print(json.dumps({"purged": await purge_synthetic(db)}, indent=2))
            return 0
        assert pepper is not None
        report = await import_dataset(
            db,
            ds,
            pepper.get_secret_value().encode(),
            bind_phones=bind,
            allow_production=args.allow_production,
            is_production=settings.is_production,
        )
    finally:
        await db.close()
        if credential is not None:
            await credential.close()
    print(json.dumps({"valid": True, **summary, **report.as_dict()}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--shift-dates-to", help="'today' or an ISO date; moves all timestamps by the same offset")
    parser.add_argument("--bind-test-phone", action="append", metavar="SYN-CUST-NNNN=+E164")
    parser.add_argument("--allow-production", action="store_true")
    parser.add_argument("--purge", action="store_true", help="delete synthetic (SYN-) rows and exit")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
