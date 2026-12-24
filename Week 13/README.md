# Week 13 — Embeddings Lab: Sentence Transformers vs TF-IDF vs BM25 on Course-Material Queries

## 1. Aim
To implement, benchmark, and compare **dense semantic retrieval** (Sentence Transformers) against **sparse lexical retrieval** (TF-IDF and Okapi BM25) on identical B.Tech Generative AI course-material documents and queries, evaluating retrieval accuracy, ranking behavior, and runtime efficiency on local Apple Silicon hardware (MacBook Air M4, 16 GB RAM).

---

## 2. Objectives
1. Inspect the existing `GEN AI EXPERIMENTS` workspace (`Week 1`–`Week 12`) and construct a clearly documented course-material corpus aligned with the course syllabus.
2. Implement three retrieval pipelines over the **exact same documents and queries**:
   - **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`, 384-d L2-normalized dense embeddings on CPU)
   - **TF-IDF** (`TfidfVectorizer` with English stopword removal, unigrams + bigrams, sublinear TF, cosine similarity)
   - **Okapi BM25** (`rank_bm25.BM25Okapi` with $k_1 = 1.5$, $b = 0.75$, matched lowercase + stopword-filtered tokens)
3. Evaluate retrieval quality using **Precision@K** ($K \in \{1, 3, 5\}$), **Recall@K** ($K \in \{1, 3, 5\}$), **Mean Reciprocal Rank (MRR)**, pairwise **ranking agreement** (Top-1 agreement rate and Top-3 Jaccard overlap), and **indexing / query latency**.
4. Generate reproducible CSV reports and matplotlib comparison charts under `results/`.
5. Provide an interactive Python CLI (`main.py`) where users enter any course query and inspect side-by-side results from all three retrievers.

---

## 3. Workspace Inspection & Corpus Design
Prior to creating the corpus, `Week 1` through `Week 12` in `GEN AI EXPERIMENTS` were inspected. Those folders contain practical Python scripts, FastAPI apps, and JSON QA benchmarks (`Week 6/golden_set.json`, `Week 12/dataset.json`), rather than raw multi-paragraph lecture-note documents.

Accordingly, `corpus/` contains **18 clearly documented, lecture-note-style course documents** (`doc_01` through `doc_18`) grounded directly in the topics covered across Weeks 1–13 of this course (Local LLMs & Ollama, LLM Client Abstraction, Subword Tokenization, Token Economics, Autoregressive Decoding, Embeddings, Positional Encodings & RoPE, Scaled Dot-Product Attention, BERT vs GPT-2 Attention Sinks, Transformer Architectures, Prompt Evaluation, TF-IDF, BM25, Sentence Transformers, RAG Pipelines, IR Evaluation Metrics, DSA Tutor Concepts, and Fine-Tuning vs RAG). See `corpus/README.md` for full document provenance.

The benchmark query set (`corpus/queries.json`) contains **15 labeled queries** across three archetypes:
- **Exact Keyword (`Q01`–`Q05`)**: technical acronyms and terminology (e.g., `Okapi BM25 k1 saturation and document length normalization b`).
- **Semantic Paraphrase (`Q06`–`Q11`)**: student-style conceptual questions phrased with synonyms/descriptions (e.g., `Why do Transformers put unusually high focus on the opening token even when it lacks meaning?`).
- **Multi-Document (`Q12`–`Q15`)**: cross-topic queries mapped to 2 relevant documents each to evaluate multi-hit Precision@3 and Recall@3.

---

## 4. Methodology
1. **Shared Corpus & Preprocessing (`retrievers.py`)**: All three retrievers load the exact same 18 `.txt` documents from `corpus/`.
   - **Sentence Transformers**: Encodes documents offline into unit-length 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2` on CPU and scores queries via dot product (cosine similarity).
   - **TF-IDF**: Builds a sparse unigram+bigram matrix (`sublinear_tf=True`, `stop_words="english"`) and scores queries via cosine similarity.
   - **Okapi BM25**: Tokenizes documents via regex `[a-z0-9]+` with `ENGLISH_STOP_WORDS` removed and computes probabilistic BM25 scores ($k_1 = 1.5, b = 0.75$).
2. **Evaluation Metrics (`benchmark.py`)**:
   - **Precision@K**: $\frac{|\text{Retrieved}_{1:K} \cap \text{Relevant}|}{K}$. Note that for single-relevant-document queries, the theoretical upper bound for Precision@3 is $1/3 \approx 0.3333$ and for Precision@5 is $1/5 = 0.2000$.
   - **Recall@K**: $\frac{|\text{Retrieved}_{1:K} \cap \text{Relevant}|}{|\text{Relevant}|}$.
   - **MRR**: $\frac{1}{|Q|}\sum_{q \in Q} \frac{1}{\text{rank}_{\text{first}}(q)}$.
   - **Ranking Comparison**: Pairwise Top-1 agreement rate and mean Top-3 Jaccard set similarity across all 15 queries.

---

## 5. Results

### 5.1 Overall Benchmark Metrics (`results/comparison.csv`)
| Method | Queries | P@1 | P@3 | P@5 | R@1 | R@3 | R@5 | MRR | Avg First Rank | Avg Query Latency (ms) | Index / Load Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sentence Transformers** | 15 | 0.8000 | 0.3778 | 0.2400 | 0.6667 | 0.8667 | 0.9333 | 0.8562 | 1.73 | 20.980 | 3173.95 |
| **TF-IDF** | 15 | 0.9333 | 0.4000 | 0.2400 | 0.8000 | 0.9333 | 0.9333 | 0.9429 | 1.40 | 2.109 | 15.94 |
| **BM25** | 15 | 0.9333 | 0.3778 | 0.2400 | 0.8000 | 0.9000 | 0.9333 | 0.9429 | 1.40 | 0.208 | 2.12 |

### 5.2 Breakdown by Query Archetype (`results/category_breakdown.csv`)
| Category | Method | Queries | P@1 | P@3 | R@3 | MRR | Avg Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `exact_keyword` | Sentence Transformers | 5 | 1.0000 | 0.3333 | 1.0000 | 1.0000 | 17.980 |
| `exact_keyword` | TF-IDF | 5 | 1.0000 | 0.3333 | 1.0000 | 1.0000 | 2.395 |
| `exact_keyword` | BM25 | 5 | 1.0000 | 0.3333 | 1.0000 | 1.0000 | 0.178 |
| `multi_document` | Sentence Transformers | 4 | 1.0000 | 0.6667 | 1.0000 | 1.0000 | 25.801 |
| `multi_document` | TF-IDF | 4 | 1.0000 | 0.6667 | 1.0000 | 1.0000 | 1.651 |
| `multi_document` | BM25 | 4 | 1.0000 | 0.5833 | 0.8750 | 1.0000 | 0.276 |
| `semantic_paraphrase` | Sentence Transformers | 6 | 0.5000 | 0.2222 | 0.6667 | 0.6405 | 20.267 |
| `semantic_paraphrase` | TF-IDF | 6 | 0.8333 | 0.2778 | 0.8333 | 0.8572 | 2.177 |
| `semantic_paraphrase` | BM25 | 6 | 0.8333 | 0.2778 | 0.8333 | 0.8572 | 0.189 |

### 5.3 Pairwise Ranking Agreement
- **TF-IDF vs BM25**: Top-1 agreement `0.9333` (14/15 queries), Mean Top-3 Jaccard overlap `0.7467`
- **Sentence Transformers vs TF-IDF**: Top-1 agreement `0.6667` (10/15 queries), Mean Top-3 Jaccard overlap `0.4467`
- **Sentence Transformers vs BM25**: Top-1 agreement `0.6000` (9/15 queries), Mean Top-3 Jaccard overlap `0.4267`

### 5.4 Visual Comparisons
![Overall Retrieval Metrics](results/charts/metrics_comparison.png)
![MRR by Query Category](results/charts/category_mrr_comparison.png)
![Latency vs MRR Trade-off](results/charts/latency_vs_mrr_tradeoff.png)
![First Relevant Rank Heatmap](results/charts/rank_heatmap_comparison.png)

---

## 6. Key Observations & Conclusion
1. **Lexical Baselines Excel on Terminology-Rich Course Notes**: Both **TF-IDF** and **BM25** achieved `MRR = 0.9429` and `P@1 = 0.9333`. Even on several paraphrased queries (`Q08`, `Q09`, `Q11`), incidental keyword overlap (`"facts"`, `"notes"`, `"word"`, `"order"`, `"synonyms"`) enabled sparse retrievers to rank the target document `#1`.
2. **Dense Embeddings Bridge Pure Conceptual Gaps**: On `Q07` (*"Why do Transformers put unusually high focus on the opening token even when it lacks meaning?"*), where the target document (`doc_09_attention_mechanisms_bert_gpt2.txt`) discusses `"first sequence token"` and `"attention sinks"` without matching `"opening"`, `"focus"`, or `"lacks"`, **Sentence Transformers ranked it `#1` (`RR = 1.0`)**, whereas both TF-IDF and BM25 dropped it to `#7` (`RR = 0.1429`).
3. **Failure Modes of Compact Bi-Encoders**: On short queries with broad domain terms (`Q08`, `Q09`), the 22M-parameter `all-MiniLM-L6-v2` occasionally preferred topically adjacent lectures (`doc_11` prompt evaluation or `doc_08` attention math) over the exact target (`#7` and `#5`).
4. **Latency & Resource Efficiency on M4 MacBook Air**:
   - **BM25** is ~100× faster per query (`0.208 ms`) than Sentence Transformers (`20.980 ms`) and ~1,500× faster to initialize (`2.12 ms` vs `3,173.95 ms`).
   - **Sentence Transformers (`all-MiniLM-L6-v2`)** still runs comfortably in ~21 ms/query on CPU without GPU acceleration, making it practical on 16 GB laptops.
5. **Conclusion**: Neither paradigm dominates every query type. Lexical methods (BM25/TF-IDF) provide unmatched speed and exact-term precision, while Sentence Transformers capture non-overlapping semantic paraphrases (`Q07`) and surface complementary top-3 candidates (only `0.427`–`0.447` Top-3 Jaccard overlap with lexical search). In production course-assistant RAG pipelines, **hybrid retrieval** combining BM25 and dense embeddings is the ideal design.

---

## 7. Directory Structure
```text
Week 13/
├── README.md
├── main.py
├── benchmark.py
├── retrievers.py
├── requirements.txt
├── terminal_output.txt
├── corpus/
│   ├── README.md
│   ├── doc_01_local_llm_deployment.txt
│   ├── ...
│   ├── doc_18_fine_tuning_vs_rag.txt
│   └── queries.json
└── results/
    ├── comparison.csv
    ├── per_query_results.csv
    ├── category_breakdown.csv
    └── charts/
        ├── metrics_comparison.png
        ├── category_mrr_comparison.png
        ├── latency_vs_mrr_tradeoff.png
        └── rank_heatmap_comparison.png
```

---

## 8. Execution Instructions
From inside `GEN AI EXPERIMENTS/Week 13`:

```bash
# Activate the virtual environment (or create one and install requirements.txt)
source .venv/bin/activate

# 1. Run full benchmark (generates CSVs and charts under results/)
python benchmark.py

# 2. Run the interactive query demonstration
python main.py

# 3. Optional single-query or preset demo modes
python main.py --query "How does temperature scaling affect token probabilities?" --top-k 3
python main.py --demo
```
