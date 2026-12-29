# IN-Abs Summariser ROUGE Benchmark (25 Real Indian SC Judgments)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Compression% | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LegalSummarizer (extractive, k=6)` | **35.25** | **9.10** | **17.68** | 11.8% | **177.6** |
| `zero-shot nsi319/legal-led-base-16384` | 22.20 | 4.87 | 14.17 | 4.9% | 3419.9 |
| `fine-tuned legal-led-base-16384 (1k IN-Abs, 2ep)` | 24.37 | 6.22 | 15.37 | 5.3% | 2187.8 |
