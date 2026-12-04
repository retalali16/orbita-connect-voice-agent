# Retrieval evaluation

`retrieval_eval.jsonl` – 78 labelled questions against the synthetic telecom policy documents (v2.0.0), with
graded relevance per policy id (2 = governing policy, 1 = related):

exact keywords · policy ids · English paraphrases · Egyptian Arabic · MSA Arabic · mixed
Arabic-English · Arabic questions against English text (`ar_to_en`) · English questions
restricted to the Arabic summary document (`en_to_ar`) · numeric conditions · ambiguous ·
orthographic variants (no hamza, ى/ي, diacritics, Arabic-Indic digits) · questions the KB
deliberately does not answer (`not_covered`) · out-of-domain questions.

```bash
python -m scripts.evaluate_retrieval --backend azure     # live index: BM25 vs vector vs hybrid vs hybrid+semantic
python -m scripts.evaluate_retrieval --backend offline   # local lexical proxy (no Azure)
python -m scripts.evaluate_retrieval --backend offline --chunk-chars 800 1200 1600
```

Metrics: Recall@5, MRR, nDCG@5, failures, cross-language subset; for Azure also how often the
`confident` gate opens on out-of-domain questions and how often reranker scores were present.
Results are written to `results/` (`latest_<backend>.json` + a timestamped copy).

**`results/*offline*` are not Azure results.** They come from a local Okapi BM25 over the same
extracted + chunked documents and compare raw text with `normalize_for_search`. They have no
vector or semantic component and do not reproduce the `ar.microsoft` / `en.microsoft` analyzers.
No Azure evaluation has been executed yet (no Azure configuration was available).
