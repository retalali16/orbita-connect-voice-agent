"""Retrieval evaluation: BM25-only vs vector-only vs hybrid RRF vs hybrid + semantic reranker.

    python -m scripts.evaluate_retrieval --backend azure     # LIVE: the configured Azure AI Search index
    python -m scripts.evaluate_retrieval --backend offline   # local BM25 proxy (no Azure)

Queries: ``data/seed/evaluation/retrieval_eval.jsonl`` with graded relevance per policy id
(2 = the governing policy, 1 = a related policy). A retrieved chunk counts as the policy whose
identifier appears in the chunk's *section* heading (the policy the chunk belongs to). Rankings
are de-duplicated by policy id before scoring.

Metrics (cut-off 5): Recall@5 (share of grade-2 policies found; grade >= 1 when a query has no
grade-2 policy), MRR (reciprocal rank of the first relevant policy), nDCG@5 (graded), failures
(no relevant policy in the top 5), plus - for the Azure backend - how often the retriever's
``confident`` gate is open for out-of-domain questions (should be never).

``--backend azure`` runs the production ``KnowledgeRetriever`` in each ``RetrievalMode`` against
the configured index (ingest the seed documents first); nothing is simulated. ``--backend
offline`` is NOT Azure: it is an Okapi BM25 implementation over the same extracted + chunked
seed documents, comparing raw text with ``normalize_for_search`` text. It measures the effect of
chunking and Arabic normalization on lexical retrieval only; it has no vector or semantic
component and does not reproduce the ``ar.microsoft`` / ``en.microsoft`` analyzers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval.indexing import DEFAULT_POLICY_ID, chunk_document  # noqa: E402
from app.retrieval.text_normalization import normalize_for_search  # noqa: E402

EVAL = ROOT / "data" / "seed" / "evaluation" / "retrieval_eval.jsonl"
RESULTS = ROOT / "data" / "seed" / "evaluation" / "results"
POLICIES = ROOT / "data" / "seed" / "policies"
K = 5


# ------------------------------------------------------------------------------------- corpus


@dataclass(frozen=True)
class Chunk:
    document_id: str
    section: str
    content: str

    @property
    def policy_id(self) -> str | None:
        ids = DEFAULT_POLICY_ID.findall(self.section)
        return ids[-1] if ids else None


def load_corpus(chunk_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    from app.retrieval.document_extraction import extract_document

    pdf = POLICIES / "synthetic_policy_kb.pdf"
    english = extract_document(pdf.name, "application/pdf", pdf.read_bytes(), 50 * 1024 * 1024).text
    arabic = (POLICIES / "synthetic_policy_summary_ar.txt").read_text(encoding="utf-8")
    chunks = [Chunk("synthetic-policy-kb", c.section, c.content) for c in chunk_document(english, chunk_chars, overlap)]
    chunks += [
        Chunk("synthetic-policy-kb-ar", c.section, c.content) for c in chunk_document(arabic, chunk_chars, overlap)
    ]
    return chunks


# -------------------------------------------------------------------------------- metrics


def dedupe(policy_ids: list[str | None]) -> list[str]:
    out: list[str] = []
    for pid in policy_ids:
        if pid and pid not in out:
            out.append(pid)
    return out


def score(ranking: list[str], relevant: dict[str, int]) -> dict[str, float]:
    top = ranking[:K]
    primary = {p for p, g in relevant.items() if g >= 2} or set(relevant)
    recall = len(primary & set(top)) / len(primary) if primary else 0.0
    mrr = next((1.0 / (i + 1) for i, p in enumerate(top) if p in relevant), 0.0)
    dcg = sum((2 ** relevant.get(p, 0) - 1) / math.log2(i + 2) for i, p in enumerate(top))
    ideal = sorted(relevant.values(), reverse=True)[:K]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return {"recall@5": recall, "mrr": mrr, "ndcg@5": dcg / idcg if idcg else 0.0, "failure": float(mrr == 0.0)}


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["relevant"]]

    def mean(key: str, subset: list[dict[str, Any]]) -> float:
        return round(sum(r["metrics"][key] for r in subset) / len(subset), 4) if subset else 0.0

    by: dict[str, dict[str, list[dict[str, Any]]]] = {"type": defaultdict(list), "lang": defaultdict(list)}
    for r in scored:
        by["type"][r["type"]].append(r)
        by["lang"][r["lang"]].append(r)
    cross = [r for r in scored if r["type"] in ("ar_to_en", "en_to_ar") or r["lang"] in ("ar", "mixed")]
    summary: dict[str, Any] = {
        "queries_scored": len(scored),
        "recall@5": mean("recall@5", scored),
        "mrr": mean("mrr", scored),
        "ndcg@5": mean("ndcg@5", scored),
        "failures": int(sum(r["metrics"]["failure"] for r in scored)),
        "failed_queries": [r["id"] for r in scored if r["metrics"]["failure"]],
        "cross_language": {k: mean(k, cross) for k in ("recall@5", "mrr", "ndcg@5")} | {"queries": len(cross)},
        "by_type": {
            t: {k: mean(k, v) for k in ("recall@5", "mrr", "ndcg@5")} | {"n": len(v)}
            for t, v in sorted(by["type"].items())
        },
        "by_lang": {
            t: {k: mean(k, v) for k in ("recall@5", "mrr", "ndcg@5")} | {"n": len(v)}
            for t, v in sorted(by["lang"].items())
        },
    }
    ood = [r for r in rows if r["type"] == "out_of_domain"]
    if ood and all("confident" in r for r in ood):
        summary["out_of_domain_confident_rate"] = round(sum(r["confident"] for r in ood) / len(ood), 4)
    answerable = [r for r in rows if r.get("answerable", True) and r["relevant"] and "confident" in r]
    if answerable:
        summary["answerable_confident_rate"] = round(sum(r["confident"] for r in answerable) / len(answerable), 4)
    return summary


# ------------------------------------------------------------------------------- offline BM25


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w\-]+", text.lower())


class Bm25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(1, len(docs))
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf, strict=True):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


def run_offline(queries: list[dict[str, Any]], chunks: list[Chunk]) -> dict[str, Any]:
    variants: dict[str, Callable[[str], str]] = {"bm25_raw": lambda t: t, "bm25_normalized": normalize_for_search}
    results: dict[str, Any] = {}
    for name, norm in variants.items():
        index_by_doc: dict[str | None, tuple[list[Chunk], Bm25]] = {}
        for doc in (None, "synthetic-policy-kb-ar"):
            subset = [c for c in chunks if doc is None or c.document_id == doc]
            index_by_doc[doc] = (subset, Bm25([tokenize(norm(f"{c.section}\n{c.content}")) for c in subset]))
        rows = []
        for q in queries:
            subset, bm25 = index_by_doc[q.get("document_id")]
            s = bm25.scores(tokenize(norm(q["query"])))
            order = sorted(range(len(subset)), key=lambda i: s[i], reverse=True)
            ranking = dedupe([subset[i].policy_id for i in order if s[i] > 0])
            # Same post-processing as KnowledgeRetriever: a policy id named in the question goes first.
            named = [pid for pid in DEFAULT_POLICY_ID.findall(q["query"].upper()) if pid in ranking]
            ranking = named + [p for p in ranking if p not in named]
            rows.append(
                {
                    **q,
                    "ranking": ranking[:K],
                    "top_score": round(s[order[0]], 3) if order else 0.0,
                    "metrics": score(ranking, q["relevant"]),
                }
            )
        results[name] = {"summary": aggregate(rows), "queries": rows}
    return results


# ------------------------------------------------------------------------------------ Azure


async def run_azure(queries: list[dict[str, Any]]) -> dict[str, Any]:
    from azure.core.credentials import AzureKeyCredential
    from azure.identity.aio import DefaultAzureCredential
    from azure.search.documents.aio import SearchClient

    from app.core.config import get_settings
    from app.llm.client import build_azure_openai_client
    from app.retrieval.embeddings import EmbeddingService, resolve_embedding_config
    from app.retrieval.retriever import KnowledgeRetriever, RetrievalMode

    settings = get_settings()
    o, s = settings.openai, settings.search
    if not s.endpoint:
        raise SystemExit("SEARCH_ENDPOINT is not configured: the live evaluation cannot run")
    credential = DefaultAzureCredential(managed_identity_client_id=settings.managed_identity_client_id)
    cfg = resolve_embedding_config(
        o.embedding_endpoint or o.endpoint,
        o.embedding_deployment,
        o.embedding_api_version or o.api_version,
        o.embedding_model,
        o.embedding_dimensions,
    )
    client = build_azure_openai_client(cfg.endpoint, o.embedding_api_key or o.api_key, cfg.api_version, credential)
    embeddings = EmbeddingService(client, cfg.endpoint, cfg.deployment, cfg.dimensions, cfg.model)
    await embeddings.verify()
    search_cred: Any = AzureKeyCredential(s.api_key.get_secret_value()) if s.api_key else credential
    search = SearchClient(s.endpoint, s.index_name, search_cred)
    retriever = KnowledgeRetriever(search, embeddings, s)
    modes = [RetrievalMode.KEYWORD, RetrievalMode.VECTOR, RetrievalMode.HYBRID]
    if s.semantic_configuration:
        modes.append(RetrievalMode.HYBRID_SEMANTIC)
    results: dict[str, Any] = {}
    try:
        for mode in modes:
            rows = []
            for q in queries:
                flt = f"document_id eq '{q['document_id']}'" if q.get("document_id") else None
                r = await retriever.retrieve(q["query"], top=K, mode=mode, filter_expression=flt)
                ranking = dedupe([(DEFAULT_POLICY_ID.findall(p.section) or [None])[-1] for p in r.passages])
                rows.append(
                    {
                        **q,
                        "ranking": ranking,
                        "confident": r.confident,
                        "top_score": round(r.top_score, 4),
                        "semantic_applied": r.semantic_applied,
                        "metrics": score(ranking, q["relevant"]),
                    }
                )
            summary = aggregate(rows)
            if mode is RetrievalMode.HYBRID_SEMANTIC:
                summary["semantic_applied_rate"] = round(sum(r["semantic_applied"] for r in rows) / len(rows), 4)
            results[mode.value] = {"summary": summary, "queries": rows}
        results["_semantic_status"] = retriever.semantic.describe()
    finally:
        await search.close()
        await client.close()
        await credential.close()
    return results


# ------------------------------------------------------------------------------------- main


def write_report(backend: str, results: dict[str, Any], extra: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / f"{backend}_{stamp}.json"
    payload = {"backend": backend, "executed_at": stamp, **extra, "results": results}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (RESULTS / f"latest_{backend}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["offline", "azure"], required=True)
    parser.add_argument(
        "--chunk-chars",
        type=int,
        nargs="*",
        default=[1200],
        help="offline only: chunk sizes to compare (overlap fixed at 150)",
    )
    args = parser.parse_args()
    queries = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.backend == "offline":
        results = {}
        sizes = {}
        for size in args.chunk_chars:
            chunks = load_corpus(size, 150)
            sizes[size] = len(chunks)
            for name, value in run_offline(queries, chunks).items():
                results[name if len(args.chunk_chars) == 1 else f"{name}@{size}"] = value
        extra = {
            "label": "OFFLINE LEXICAL PROXY - not Azure AI Search; no vector, no semantic ranker, no Azure analyzers",
            "corpus_chunks_by_chunk_chars": sizes,
            "queries": len(queries),
        }
    else:
        results = asyncio.run(run_azure(queries))
        extra = {
            "label": "LIVE Azure AI Search via app.retrieval.retriever.KnowledgeRetriever",
            "queries": len(queries),
        }
    path = write_report(args.backend, results, extra)
    table = {
        name: {
            k: v
            for k, v in r["summary"].items()
            if k in ("recall@5", "mrr", "ndcg@5", "failures", "cross_language", "out_of_domain_confident_rate")
        }
        for name, r in results.items()
        if not name.startswith("_")
    }
    print(json.dumps({"report": str(path.relative_to(ROOT)), **extra, "summary": table}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
