# Week 13 Course-Material Corpus

## Provenance & Inspection Note
Prior to creating this corpus, the existing `GEN AI EXPERIMENTS` workspace (`Week 1` through `Week 12`) was inspected for lecture notes, PDFs, or text corpora. The existing folders contained Python practical scripts, FastAPI demos, and evaluation QA JSON files (`Week 6/golden_set.json`, `Week 12/dataset.json`), rather than raw multi-paragraph lecture-note documents.

To keep all evaluation grounded in this B.Tech Generative AI practical sequence, this corpus provides **18 clearly documented, lecture-note-style course documents** (`doc_01` through `doc_18`) aligned directly with the topics covered across **Weeks 1–13** of the course, plus a labeled benchmark query set (`queries.json`) with ground-truth relevant document IDs.

## Files in `corpus/`
- `doc_01_local_llm_deployment.txt` — Local LLM Inference & Hardware Trade-offs (Week 1, Week 12)
- `doc_02_llm_provider_abstraction.txt` — Unified LLM Client & Monitoring Architecture (Week 2, Week 3)
- `doc_03_tokenization_subwords.txt` — Tokenization & Subword Algorithms (Week 4, Week 6)
- `doc_04_token_economics_budgets.txt` — Token Economics, Pricing & Rate Limits (Week 3, Week 5)
- `doc_05_autoregressive_decoding.txt` — Autoregressive Generation & Decoding Strategies (Week 6, Week 7)
- `doc_06_embeddings_vector_space.txt` — Dense Embeddings & Vector Similarity (Week 6, Week 13)
- `doc_07_positional_encodings.txt` — Positional Encodings & RoPE (Week 6)
- `doc_08_scaled_dot_product_attention.txt` — Scaled Dot-Product & Multi-Head Attention (Week 8)
- `doc_09_attention_mechanisms_bert_gpt2.txt` — Bidirectional vs Causal Attention & Attention Sinks (Week 9)
- `doc_10_transformer_architectures.txt` — Encoder, Decoder & Encoder-Decoder Transformers (Week 10)
- `doc_11_prompt_engineering_evaluation.txt` — Golden Question Sets & Prompt Evaluation (Week 6, Week 12)
- `doc_12_lexical_retrieval_tfidf.txt` — Sparse Retrieval with TF-IDF (Week 13)
- `doc_13_probabilistic_retrieval_bm25.txt` — Okapi BM25 Ranking Model (Week 13)
- `doc_14_sentence_transformers_biencoders.txt` — Sentence Transformers & Bi-Encoder Retrieval (Week 13)
- `doc_15_rag_architecture.txt` — Retrieval-Augmented Generation (RAG) Pipelines (Week 13)
- `doc_16_retrieval_evaluation_metrics.txt` — Information Retrieval Metrics: P@K, R@K, MRR (Week 13)
- `doc_17_data_structures_algorithms_tutor.txt` — Core Data Structures & Algorithms Reference (Week 10)
- `doc_18_fine_tuning_vs_rag.txt` — Fine-Tuning vs Retrieval-Augmented Generation (Week 13)
- `queries.json` — 15 labeled evaluation queries across keyword, semantic-paraphrase, and multi-document categories.
