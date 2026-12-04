"""Generated seed data (data/seed): manifests, logical consistency of policies and tickets, and the
evaluation set. "Consistency" is checked mechanically:

* every figure in a ticket comes from the policies the ticket cites or from its recorded facts;
* derived figures follow the policy rules (outage credit, early termination fee, time windows);
* every fee mentioned by a policy that refers to the fee table (POL-PRC-002) appears in it;
* every FAQ answer and the Arabic summary use the same figures as the policy they cite.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.database.repositories.tickets import TICKET_CATEGORIES, issue_fingerprint
from app.database.seed_import import Dataset, validate
from app.llm.grounding import extract_numbers

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "data" / "seed" / "policies"
TICKETS = ROOT / "data" / "seed" / "historical_tickets"
EVAL = ROOT / "data" / "seed" / "evaluation" / "retrieval_eval.jsonl"
POLICY_ID = re.compile(r"POL-[A-Z]{2,6}-\d{2,4}")

pytestmark = pytest.mark.skipif(not (TICKETS / "tickets.jsonl").exists(), reason="seed data not generated")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def ds() -> Dataset:
    return Dataset.load(TICKETS)


@pytest.fixture(scope="module")
def policies() -> dict[str, dict[str, Any]]:
    source = json.loads((POLICIES / "source" / "policies.json").read_text(encoding="utf-8"))
    return {p["id"]: p for c in source["categories"] for p in c["policies"]}


def _policy_text(p: dict[str, Any]) -> str:
    parts: list[str] = [p["title"], p["scope"]]
    for key in (
        "eligibility",
        "required_information",
        "steps",
        "time_limits",
        "fees",
        "exceptions",
        "supporting_documents",
        "escalation",
    ):
        parts.extend(p[key])
    return "\n".join(parts)


def _numbers(text: str) -> set[str]:
    """Figures in text, ignoring policy ids, order/account/ticket references and dates."""
    text = POLICY_ID.sub(" ", text)
    text = re.sub(r"\b(?:SYN-[A-Z]+|OC-[A-Z]+)-\d+\b", " ", text)
    text = re.sub(r"\d{4}-\d{2}-\d{2}", " ", text)
    return extract_numbers(text)


# --------------------------------------------------------------------------------- policies


def test_policy_manifest_matches_files_and_verification() -> None:
    manifest = json.loads((POLICIES / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] and "NOT REAL COMPANY POLICY" in manifest["notice"]
    for entry in manifest["files"]:
        path = POLICIES / entry["file"]
        assert path.exists() and _sha(path) == entry["sha256"], entry["file"]
    assert manifest["policies"] == len(manifest["policy_ids"]) >= 60 and manifest["categories"] == 20
    assert manifest["verification"]["ok"] and not manifest["verification"]["policy_ids_missing_in_text"]
    ar = next(e for e in manifest["files"] if e["file"] == "synthetic_policy_summary_ar.txt")
    assert ar["language"] == "ar" and not ar["policy_ids_not_in_english_document"]


def test_policy_ids_unique_and_references_resolve(policies: dict[str, dict[str, Any]]) -> None:
    source = json.loads((POLICIES / "source" / "policies.json").read_text(encoding="utf-8"))
    ids = [p["id"] for c in source["categories"] for p in c["policies"]]
    assert len(ids) == len(set(ids))
    for pid, p in policies.items():
        cited = set(p["related"]) | set(POLICY_ID.findall(_policy_text(p)))
        assert cited - {pid} <= set(policies), (pid, cited - set(policies))
        assert p["examples_en"] and p["examples_ar"] and p["version"] and p["effective_date"], pid


def test_fees_referring_to_the_fee_table_match_it(policies: dict[str, dict[str, Any]]) -> None:
    table = _numbers(_policy_text(policies["POL-PRC-002"]))
    for pid, p in policies.items():
        if pid == "POL-PRC-002":
            continue
        for line in p["fees"] + p["steps"]:
            if "POL-PRC-002" in line:
                for amount in re.findall(r"EGP ([\d,]+)", line):
                    assert amount.replace(",", "") in table, (pid, line)


def test_faq_answers_use_the_figures_of_the_cited_policy(policies: dict[str, dict[str, Any]]) -> None:
    for step in policies["POL-FAQ-001"]["steps"]:
        cited = POLICY_ID.findall(step)
        assert len(cited) == 1, step
        assert _numbers(step) <= _numbers(_policy_text(policies[cited[0]])), step


def test_arabic_summary_uses_the_same_figures_as_the_english_policies(policies: dict[str, dict[str, Any]]) -> None:
    text = (POLICIES / "source" / "policy_summary_ar.md").read_text(encoding="utf-8")
    sections = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
    assert len(sections) >= 10
    for section in sections:
        pid = POLICY_ID.findall(section.splitlines()[0])[0]
        cited = {pid, *POLICY_ID.findall(section)}
        allowed = set().union(*(_numbers(_policy_text(policies[c])) for c in cited))
        extra = _numbers(section) - allowed
        assert not extra, (pid, extra)


# ---------------------------------------------------------------------------------- tickets


def test_ticket_dataset_is_valid_against_the_application_schema(ds: Dataset) -> None:
    assert validate(ds) == []
    assert 100 <= len(ds.tickets) <= 200 and len(ds.customers) >= 50


def test_ticket_figures_come_from_cited_policies_or_ticket_facts(
    ds: Dataset, policies: dict[str, dict[str, Any]]
) -> None:
    for t in ds.tickets:
        assert set(t["related_policy_ids"]) <= set(policies), t["ticket_ref"]
        allowed = set().union(*(_numbers(_policy_text(policies[p])) for p in t["related_policy_ids"]))
        allowed |= set().union(set(), *(_numbers(str(v)) for v in t["facts"].values()))
        text = "\n".join(
            [t["subject"], t["summary"], t["customer_request"], t["resolution_summary"] or ""]
            + [n["action"] for n in t["previous_agent_notes"]]
        )
        extra = _numbers(text) - allowed
        assert not extra, (t["ticket_ref"], t["subcategory"], extra)


def test_ticket_derived_values_follow_the_policy_rules(ds: Dataset) -> None:
    prices = {"Home 140": 260, "Home 250": 420, "Home 400": 610}
    speeds = {"Home 140": 30, "Home 250": 50, "Home 400": 70}
    for t in ds.tickets:
        f, key = t["facts"], t["subcategory"]
        assert prices[f["package"]] == f["price"] and speeds[f["package"]] == f["speed"]
        if key == "internet_outage":
            assert f["hours"] >= 4 and f["comp_days"] == f["hours"] // 24  # POL-OUT-001 / POL-OUT-002
            assert f["comp_amount"] == round(f["price"] / 30 * f["comp_days"], 2)
            if t["resolution_summary"]:
                assert ("مفيش تعويض" in t["resolution_summary"]) == (f["comp_days"] == 0)
        elif key == "cancellation_etf":
            assert f["etf"] == min(50 * f["months_left"], 500) and 1 <= f["months_left"] <= 11  # POL-CAN-002
        elif key == "cooling_off_cancellation":
            assert f["days"] < 14  # POL-CAN-003
            if t["resolution_summary"]:
                assert ("أول شهر" in t["resolution_summary"]) == (f["usage"] <= 5)
        elif key == "slow_speed":
            assert f["measured"] < 0.5 * f["speed"]  # POL-TEC-002
        elif key in ("plan_upgrade", "plan_downgrade"):
            higher = prices[f["new_package"]] > prices[f["package"]]
            assert higher == (key == "plan_upgrade")  # POL-SUB-002
        elif key == "device_defect":
            assert f["days"] < 14  # POL-WAR-002
        elif key == "device_refund_delay":
            assert f["days"] > 10 + 3  # POL-REF-001 maximum + POL-REF-003 grace
        elif key == "installation_delay":
            assert f["days"] > 7  # POL-INS-001
        elif key == "device_warranty":
            assert f["months"] < 12 and f["family"] in ("phone", "laptop", "tablet")  # POL-WAR-001
        elif key == "invoice_dispute":
            assert f["addon_price"] in (60, 110)  # POL-PRC-003
            if t["resolution_summary"]:
                assert ("قبول" in t["resolution_summary"]) == f["accepted"]


def test_ticket_dataset_coverage(ds: Dataset) -> None:
    statuses = Counter(t["status"] for t in ds.tickets)
    assert statuses["open"] and statuses["in_progress"] and statuses["resolved"] and statuses["closed"]
    assert {t["category"] for t in ds.tickets} == set(TICKET_CATEGORIES)
    assert {t["priority"] for t in ds.tickets} == {"normal", "high"}
    per_customer = Counter(t["customer_id"] for t in ds.tickets)
    counts = [per_customer.get(c["id"], 0) for c in ds.customers]
    assert counts.count(0) >= 5 and counts.count(1) >= 5 and sum(n >= 3 for n in counts) >= 10
    tags = Counter(tag for t in ds.tickets for tag in t["tags"])
    assert tags["reopened"] and tags["follow_up_required"] and tags["recently_resolved"] and tags["old_resolved"]
    subcats = {t["subcategory"] for t in ds.tickets}
    for needed in (
        "internet_outage",
        "slow_speed",
        "router_faulty",
        "late_payment_suspension",
        "invoice_dispute",
        "plan_upgrade",
        "cancellation_etf",
        "device_refund_delay",
        "device_defect",
        "device_delivery_delay",
        "escalation_request",
    ):
        assert needed in subcats, needed
    pairs = Counter((t["customer_id"], t["subcategory"]) for t in ds.tickets)
    assert any(n >= 2 for n in pairs.values())  # same customer, similar but distinct issues


def test_tickets_are_traceable_to_app_fingerprints_and_notes(ds: Dataset) -> None:
    for t in ds.tickets:
        assert t["issue_fingerprint"] == issue_fingerprint(t["category"], t["summary"])
        assert t["ticket_ref"].startswith("SYN-TCK-") and t["synthetic"]
        if t["notes"]:
            assert all(line.startswith("[SYNTHETIC]") for line in t["notes"].splitlines())
        if t["status"] in ("resolved", "closed"):
            assert t["resolution_summary"] and "الحل:" in t["notes"]
        assert (t["related_order_id"] is not None) == ("order" in t["facts"])


def test_ticket_text_is_arabic(ds: Dataset) -> None:
    arabic = re.compile("[؀-ۿ]")
    for t in ds.tickets:
        for key in ("subject", "summary", "customer_request", "notes"):
            assert arabic.search(t[key] or ""), (t["ticket_ref"], key)
    raw = (TICKETS / "tickets.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM so Excel renders Arabic


def test_synthetic_identities_cannot_be_real(ds: Dataset) -> None:
    assert all(c["synthetic_test_phone"].startswith("+999") for c in ds.customers)
    assert all(c["display_name"].startswith("Synthetic Customer") for c in ds.customers)
    raw = (TICKETS / "customers.jsonl").read_text(encoding="utf-8")
    assert "phone_hash" not in raw  # computed at import with the deployment's pepper


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda d: d.tickets[0].update(status="pending"), "invalid status"),
        (lambda d: d.tickets[0].update(priority="urgent"), "invalid priority"),
        (lambda d: d.tickets[1].update(ticket_ref=d.tickets[0]["ticket_ref"]), "duplicate ticket ids"),
        (lambda d: d.tickets[0].update(customer_id="SYN-CUST-9999"), "unknown customer"),
        (lambda d: d.tickets[0].update(summary="something else entirely"), "issue_fingerprint"),
        (lambda d: d.tickets[0].update(updated_at="2000-01-01T00:00:00Z"), "updated_at before created_at"),
        (lambda d: d.customers[0].update(id="CUST-1"), "without the SYN- prefix"),
        (lambda d: d.customers[0].update(synthetic_test_phone="+201001234567"), "+999"),
    ],
)
def test_validation_catches_broken_records(ds: Dataset, mutate, problem: str) -> None:
    broken = copy.deepcopy(ds)
    mutate(broken)
    assert any(problem in p for p in validate(broken))


def test_ticket_manifest_counts_and_hashes(ds: Dataset) -> None:
    manifest = json.loads((TICKETS / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] and manifest["statistics"]["tickets"] == len(ds.tickets)
    for entry in manifest["files"]:
        assert _sha(TICKETS / entry["file"]) == entry["sha256"], entry["file"]
        assert entry["blob_archive_path"].startswith("seed-data/historical-tickets/")


# ------------------------------------------------------------------------------ evaluation


def test_evaluation_set_references_existing_policies(policies: dict[str, dict[str, Any]]) -> None:
    queries = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len({q["id"] for q in queries}) == len(queries) >= 70
    for q in queries:
        assert set(q["relevant"]) <= set(policies), q["id"]
    types = Counter(q["type"] for q in queries)
    for needed in (
        "exact_keyword",
        "policy_id",
        "paraphrase",
        "egyptian_arabic",
        "msa_arabic",
        "mixed",
        "ar_to_en",
        "en_to_ar",
        "numeric_condition",
        "ambiguous",
        "not_covered",
        "out_of_domain",
        "orthographic_variant",
    ):
        assert types[needed], needed
