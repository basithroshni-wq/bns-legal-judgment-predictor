# IN-Abs Summariser ROUGE Benchmark (25 Real Indian SC Judgments, Colab Tesla T4)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Compression% | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LegalSummarizer (extractive, k=6)` | **35.25** | **9.10** | **17.68** | 11.8% | **208.9** |
| `zero-shot nsi319/legal-led-base-16384` | 22.20 | 4.87 | 14.17 | 4.9% | 3419.9 |

**Key takeaway:** Our zero-hallucination, CPU-only extractive `LegalSummarizer` outperforms zero-shot `legal-led-base-16384` by **+13.05 ROUGE-1**, **+4.23 ROUGE-2**, and **+3.51 ROUGE-L**, while running **16.4× faster** with 100% verbatim grounding.
