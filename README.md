# DocuMind AI V2

Document question answering with retrieval-augmented generation, source passages, page citations and comparative chunking evaluation.

[Live browser demo](https://ahmadmuntaja975-ops.github.io/DocuMind-Ai/) | [Evaluation dashboard](https://ahmadmuntaja975-ops.github.io/DocuMind-Ai/evaluation.html)

## Corpus and methodology
Two official NIST PDFs are included in `corpus/`: [AI RMF 1.0](https://doi.org/10.6028/NIST.AI.100-1) and [Generative AI Profile](https://doi.org/10.6028/NIST.AI.600-1). The benchmark indexed 112 pages using each strategy. The same 50 questions (40 answerable, 10 unanswerable) were evaluated with both strategies, using Qwen2.5:1.5b, nomic-embed-text, cosine threshold 0.20 and top-k 4.

| Configuration | Fixed | Recursive |
|---|---:|---:|
| Chunk size | 180 words | 1100 characters |
| Overlap | 40 words | Up to 240 characters |
| Indexed chunks | 293 | 345 |
| Indexing time | 175.47 s | 263.02 s |

## Evaluation results
| Metric | Fixed | Recursive |
|---|---:|---:|
| Retrieval precision | 28.75% | 31.04% |
| Retrieval recall | 87.50% | 85.00% |
| Retrieval F1 | 42.83% | 44.33% |
| Keyword accuracy | 55.00% | 58.75% |
| Citation precision | 41.67% | 53.12% |
| Citation recall | 45.00% | 57.50% |
| Abstention rate | 60.00% | 50.00% |
| Unsupported answer risk (proxy) | 0.00% | 0.00% |
| Mean total response time | 31.51 s | 48.99 s |

**Winner: Recursive character chunking**, based on mean page-level retrieval F1 (44.33% versus 42.83%). Its higher precision and citation scores are consistent with a benefit from boundary-aware splitting, but this experiment does not isolate the causal effect of boundaries from chunk size and overlap. Fixed chunking had better recall, abstention and latency.

### Limitations
Reference pages are not exhaustive; correct alternate pages may be scored as misses. Keyword matching is not semantic correctness. Citation IDs do not prove entailment. The zero unsupported-answer risk proxy only measures cited answers to unanswerable questions, not all hallucinations. Abstention measures the explicit not-found response. Sequential timings may be affected by model warm-up and hardware. Results apply to the tested local models, not the browser demo.

## Run locally (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Ollama must be running. Strategy selection is available via `/docs` (Swagger API), using POST `/api/strategy` before indexing or with explicit workspace reset confirmation.

## Reproduce evaluation
```powershell
.\venv\Scripts\python.exe -m evaluation.verify_corpus
.\venv\Scripts\python.exe -m unittest evaluation.test_chunking -v
.\venv\Scripts\python.exe -m evaluation.compare_chunking
.\venv\Scripts\python.exe -m evaluation.benchmark
```
Evidence: [JSON report](reports/retrieval_benchmark.json), [CSV report](reports/retrieval_benchmark.csv), [structural comparison](reports/chunking_comparison.json), [question dataset](datasets/benchmark.json).

## Deployment and demo
The GitHub Pages browser demo is independent of the local Python server. The evaluation dashboard displays saved local benchmark results, not a live browser benchmark. Browser inference may require WebGPU and initial model downloads.

Demo video: pending recording and link.
