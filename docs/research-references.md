# Research References

The papers behind the main design decisions in Orbita Connect. Each entry gives the source, the idea we took from it, and where that idea shows up in the code.

Most entries are from 2024–2026. Older work that the recent papers build on is listed separately under [Foundations](#foundations).

---

## 1. Real-time turn-taking, end-of-turn detection and barge-in

| # | Paper | Venue / Year | Concept used in Orbita Connect | Where in the code |
|---|---|---|---|---|
| 1 | Ok, Yoo, Lee. **Speculative End-Turn Detector for Efficient Speech Chatbot Assistant.** [arXiv:2503.23439](https://arxiv.org/abs/2503.23439) | ACL 2026 | Pause length alone is a weak end-of-turn signal. A cheap detector runs first and a stronger signal confirms it, which is the basis for adaptive end-of-turn thresholds and the provisional/confirmed split. | [`app/audio/endpointing.py`](../app/audio/endpointing.py) |
| 2 | Udupa, Watanabe, Schwarz, Černocký. **Endpoint Anticipation for Low-Latency Spoken Dialogue.** [arXiv:2606.13450](https://arxiv.org/abs/2606.13450) | arXiv 2026 | Forecast the end of turn and start the response pipeline speculatively. This matches our `PROVISIONAL_END`: start the LLM and TTS early, hold the audio, and release it on confirmation. | [`app/audio/endpointing.py`](../app/audio/endpointing.py), [`app/orchestrator/conversation_manager.py`](../app/orchestrator/conversation_manager.py) |
| 3 | Wang, Chen, et al. **Turn-taking and Backchannel Prediction with Acoustic and Large Language Model Fusion.** [arXiv:2401.14717](https://arxiv.org/abs/2401.14717) | ICASSP 2024 | Separating *continue*, *backchannel* and *take the turn* as three distinct outcomes, and using lexical content (not only acoustics) to decide between them. | Backchannel lexicon and barge-in qualification in [`app/audio/endpointing.py`](../app/audio/endpointing.py), [`app/intelligence/lexicon.py`](../app/intelligence/lexicon.py) |
| 4 | Lin, Lian, Li, Wang, Anumanchipalli, Liu, Lee. **Full-Duplex-Bench: A Benchmark to Evaluate Full-Duplex Spoken Dialogue Models on Turn-taking Capabilities.** [arXiv:2503.04721](https://arxiv.org/abs/2503.04721) | ASRU 2025 | The four behaviours to test: pause handling, backchanneling, smooth turn-taking and user interruption. Our E2E and barge-in tests follow the same breakdown. | [`tests/e2e/test_realtime_conversation.py`](../tests/e2e/test_realtime_conversation.py), [`tests/unit/test_audio.py`](../tests/unit/test_audio.py) |
| 5 | Chen, Yu. **From Turn-Taking to Synchronous Dialogue: A Survey of Full-Duplex Spoken Language Models.** [arXiv:2509.14515](https://arxiv.org/abs/2509.14515) | arXiv 2025 | Its taxonomy of *engineered* vs *learned* synchronisation and half-duplex vs pseudo-full-duplex systems. Orbita Connect is an engineered, cascaded pseudo-full-duplex system. | Architecture ([`docs/architecture.md`](architecture.md)) |
| 6 | Ji et al. **WavChat: A Survey of Spoken Dialogue Models.** [arXiv:2411.13577](https://arxiv.org/abs/2411.13577) | arXiv 2024 | The trade-offs of a cascaded ASR → LLM → TTS design compared with end-to-end speech models, including streaming and duplex interaction. | Overall pipeline ([`docs/pipeline.md`](pipeline.md)) |
| 7 | Bai, Gu, Likhomanenko, Jaitly. **SpeakStream: Streaming Text-to-Speech with Interleaved Data.** [arXiv:2505.19206](https://arxiv.org/abs/2505.19206) | arXiv 2025 | Waiting for a complete LLM response before TTS adds latency, so text is streamed into TTS incrementally. We do this at the sentence and clause level. | [`app/llm/response_chunker.py`](../app/llm/response_chunker.py), [`app/speech/tts.py`](../app/speech/tts.py) |

## 2. Egyptian Arabic speech and code-switching

| # | Paper | Venue / Year | Concept used in Orbita Connect | Where in the code |
|---|---|---|---|---|
| 8 | Heakl, Zaghloul, Ali, Hossam, Gomaa. **ArzEn-LLM: Code-Switched Egyptian Arabic-English Translation and Speech Recognition Using LLMs.** [arXiv:2406.18120](https://arxiv.org/abs/2406.18120) | ACLing 2024 | Egyptian callers mix Arabic and English within a sentence. Language handling therefore cannot assume one language per utterance. | [`app/intelligence/language_detector.py`](../app/intelligence/language_detector.py), [`app/intelligence/spoken_numbers.py`](../app/intelligence/spoken_numbers.py) |
| 9 | Wang, Alhmoud, Alqurishi. **Open Universal Arabic ASR Leaderboard.** [arXiv:2412.13788](https://arxiv.org/abs/2412.13788) | Interspeech 2025 | ASR accuracy varies a lot across Arabic dialects, so the recogniser is pinned to `ar-EG` and we tolerate the orthographic variation it produces downstream. | [`app/speech/stt.py`](../app/speech/stt.py), [`app/retrieval/text_normalization.py`](../app/retrieval/text_normalization.py) |

## 3. Retrieval-augmented generation and hybrid search

| # | Paper | Venue / Year | Concept used in Orbita Connect | Where in the code |
|---|---|---|---|---|
| 10 | Gao et al. **Retrieval-Augmented Generation for Large Language Models: A Survey.** [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) | arXiv 2023–24 | The overall RAG pipeline: indexing, retrieval, post-retrieval filtering and generation. | [`app/retrieval/`](../app/retrieval/) |
| 11 | Bruch, Gai, Ingber. **An Analysis of Fusion Functions for Hybrid Retrieval.** [arXiv:2210.11934](https://arxiv.org/abs/2210.11934) | ACM TOIS 2024 | The trade-offs between Reciprocal Rank Fusion and convex score combination when merging BM25 and vector results. | [`app/retrieval/retriever.py`](../app/retrieval/retriever.py) |
| 12 | Sawarkar, Mangal, Solanki. **Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers.** [arXiv:2404.07220](https://arxiv.org/abs/2404.07220) | IEEE MIPR 2024 | Combining keyword, dense-vector and semantic signals in one hybrid query does better than any single retriever. | [`app/retrieval/retriever.py`](../app/retrieval/retriever.py), [`app/retrieval/indexing.py`](../app/retrieval/indexing.py) |
| 13 | Chen, Xiao, et al. **M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.** [arXiv:2402.03216](https://arxiv.org/abs/2402.03216) | arXiv 2024 | Multilingual embeddings that serve dense and sparse retrieval and work across languages, which we need for Arabic questions over English text and the reverse. | [`app/retrieval/embeddings.py`](../app/retrieval/embeddings.py) |
| 14 | Chen et al. **Dense X Retrieval: What Retrieval Granularity Should We Use?** [ACL Anthology](https://aclanthology.org/2024.emnlp-main.845) · [arXiv:2312.06648](https://arxiv.org/abs/2312.06648) | EMNLP 2024 | The size of the retrieval unit changes retrieval quality, which led us to the chunk-size comparison experiment. | [`scripts/evaluate_retrieval.py`](../scripts/evaluate_retrieval.py) (`--chunk-chars`) |
| 15 | El-Beltagy, Abdallah. **Exploring Retrieval Augmented Generation in Arabic.** [arXiv:2408.07425](https://arxiv.org/abs/2408.07425) | ACLing 2024 | Egyptian-dialect queries against MSA documents, and which embedding families (E5, BGE) handle that mismatch. | Evaluation set categories `egyptian_arabic`, `msa_arabic` in [`data/seed/evaluation/`](../data/seed/evaluation/) |
| 16 | Alsubhi et al. **Optimizing RAG Pipelines for Arabic: A Systematic Analysis of Core Components.** [arXiv:2506.06339](https://arxiv.org/abs/2506.06339) | arXiv 2025 | Sentence-aware chunking does best for Arabic, BGE-M3 and multilingual-E5 lead among embedding models, and a reranker improves faithfulness. | [`app/retrieval/indexing.py`](../app/retrieval/indexing.py), semantic reranker |
| 17 | Liu et al. **Lost in the Middle: How Language Models Use Long Contexts.** [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) | TACL 2024 | Models make less use of evidence placed in the middle of a long context, so we pass a small, ranked set of 3–5 passages. | [`app/retrieval/retriever.py`](../app/retrieval/retriever.py), [`app/tools/search_kb.py`](../app/tools/search_kb.py) |
| 18 | Es, James, Espinosa-Anke, Schockaert. **RAGAS: Automated Evaluation of Retrieval Augmented Generation.** [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) | EACL 2024 (Demo) | Faithfulness and context-relevance as evaluation targets alongside Recall@k, MRR and nDCG. | Planned extension of [`scripts/evaluate_retrieval.py`](../scripts/evaluate_retrieval.py) |

## 4. Grounding, hallucination and prompt-injection defence

| # | Paper | Venue / Year | Concept used in Orbita Connect | Where in the code |
|---|---|---|---|---|
| 19 | Huang et al. **A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions.** [arXiv:2311.05232](https://arxiv.org/abs/2311.05232) | ACM TOIS 2025 | Unsupported facts, especially numbers and identifiers, are the most harmful kind of hallucination in customer support, so they are checked against retrieved evidence before speech. | [`app/llm/grounding.py`](../app/llm/grounding.py), [`app/llm/output_validator.py`](../app/llm/output_validator.py) |
| 20 | Greshake et al. **Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.** [arXiv:2302.12173](https://arxiv.org/abs/2302.12173) | AISec 2023 | The threat model: uploaded documents and retrieved tickets are untrusted input that can carry instructions. | [`app/retrieval/indexing.py`](../app/retrieval/indexing.py) (`flagged_chunks`) |
| 21 | Hines et al. **Defending Against Indirect Prompt Injection Attacks With Spotlighting.** [arXiv:2403.14720](https://arxiv.org/abs/2403.14720) | CAMLIS 2024 | Delimiting and marking untrusted content so the model can tell data from instructions. We wrap KB passages and tickets as tagged data and neutralise role markers. | [`app/llm/prompts.py`](../app/llm/prompts.py), [`app/llm/grounding.py`](../app/llm/grounding.py) |

## 5. Tool-using customer-service agents

| # | Paper | Venue / Year | Concept used in Orbita Connect | Where in the code |
|---|---|---|---|---|
| 22 | Yao, Shinn, Razavi, Narasimhan. **τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.** [arXiv:2406.12045](https://arxiv.org/abs/2406.12045) | ICLR 2025 | A support agent has to use tools *and* follow domain policy rules reliably across repeated attempts (pass^k). Success is judged by the final database state, not the wording of the reply. | [`app/tools/`](../app/tools/), [`app/intelligence/escalation.py`](../app/intelligence/escalation.py) |
| 23 | Barres, Dong, Ray, Si, Narasimhan. **τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment.** [arXiv:2506.07982](https://arxiv.org/abs/2506.07982) | ICML 2026 | A **telecom** support domain where the agent has to guide the customer through actions, not only act alone. This is the setting closest to Orbita Connect. | Ticket and callback workflows in [`app/tools/`](../app/tools/) |

---

## Foundations

Older work the papers above build on. These are the original sources for algorithms the system uses directly.

| Paper | Venue / Year | Used for |
|---|---|---|
| Robertson, Zaragoza. **The Probabilistic Relevance Framework: BM25 and Beyond.** | Foundations and Trends in IR, 2009 | BM25 lexical retrieval |
| Cormack, Clarke, Büttcher. **Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.** | SIGIR 2009 | RRF in hybrid search |
| Lewis et al. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.** [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | NeurIPS 2020 | The original RAG formulation |
| Järvelin, Kekäläinen. **Cumulated Gain-Based Evaluation of IR Techniques.** | ACM TOIS, 2002 | nDCG@k in the retrieval evaluation |
| Yao et al. **ReAct: Synergizing Reasoning and Acting in Language Models.** [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) | ICLR 2023 | The reason → call tool → observe loop |
| Skantze. **Turn-taking in Conversational Systems and Human-Robot Interaction: A Review.** | Computer Speech & Language, 2021 | Turn-taking cues and terminology |
| Ekstedt, Skantze. **Voice Activity Projection: Self-supervised Learning of Turn-taking Events.** [arXiv:2205.09812](https://arxiv.org/abs/2205.09812) | Interspeech 2022 | Predictive (rather than reactive) turn-taking |
| de Cheveigné, Kawahara. **YIN, a Fundamental Frequency Estimator for Speech and Music.** | JASA, 2002 | Autocorrelation-based harmonicity in the VAD |
