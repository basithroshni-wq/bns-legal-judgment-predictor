# BNS-Aware, Statute-Constrained, Explainable Legal Judgement Prediction for Indian Criminal Law

M.Tech Project Plan | Draft v1

## 1. Title and One-Line Summary

**Title:** A BNS-Aware, Statute-Constrained and Explainable Sentencing Predictor with Calibrated Uncertainty for Indian Criminal Cases.

**Summary:** The system accepts a case document (PDF or DOCX), extracts the facts, and outputs the applicable charges (IPC and BNS), imprisonment range, fine bucket, cognizability, bailability and trial-court tier, along with confidence, counterfactual explanations and similar precedents.

## 2. Problem Statement

Indian courts face a large backlog, and legal practitioners and researchers spend significant time identifying applicable sections and estimating likely sentences. Existing legal AI work mostly predicts binary outcomes (allowed/dismissed) or only the applicable sections. Four gaps remain:

- Sentence prediction (years, fine) is rarely modelled, and when it is, outputs often violate statutory limits.
- The shift from IPC, CrPC and Evidence Act to BNS, BNSS and BSA (effective 1 July 2024) is not handled by existing models, which are trained on IPC-era data.
- Predictions are point estimates with no uncertainty, and explanations are limited to attention heatmaps.
- Most work covers only English and ignores multilingual inputs.

## 3. Objectives

1. Build a pipeline that converts case PDFs/DOCX into structured facts.
2. Predict applicable sections (multi-label) with high micro-F1 on frequent sections.
3. Predict imprisonment and fine as ordinal buckets that always respect statutory limits.
4. Transfer predictions from IPC to BNS using a mapping and section-agnostic features.
5. Provide calibrated sentence ranges with a coverage guarantee, and abstain when uncertain.
6. Provide counterfactual explanations and similar-case evidence.
7. Deliver a working web application and a rigorous evaluation with ablations.

## 4. Scope and Assumptions

**In scope:** Criminal cases under IPC/BNS (top 30-50 sections), trial and High Court level, English first.

**Out of scope (initially):** Civil and tax matters, bail prediction, appeal outcome prediction, full Hindi/regional support (optional extension).

**Assumptions:**

- The input is a FIR, chargesheet or facts section, not a final verdict.
- Output is decision support for research and education, not legal advice.

## 5. Novelty and Contributions

| # | Contribution | Why it matters |
| --- | --- | --- |
| 1 | IPC to BNS transfer prediction | Timely; very few studies address the BNS changeover |
| 2 | Neuro-symbolic statute constraints (legal knowledge graph) | Guarantees zero statutory violations |
| 3 | Counterfactual explanations over extracted legal factors | More actionable than attention maps |
| 4 | Conformal prediction for sentence ranges | Statistical coverage guarantee plus abstention |
| 5 (optional) | Sentencing disparity audit | Fairness analysis across courts and regions |
| 6 (optional) | Hindi/multilingual input | Broader real-world applicability |

## 6. System Architecture

**Pipeline stages:**

1. **Ingestion:** PDF/DOCX to clean text.
2. **Segmentation:** facts vs. reasoning vs. verdict; keep facts only.
3. **Fact extraction:** LLM converts text into structured JSON.
4. **Charge prediction:** transformer classifier plus retrieval fusion.
5. **IPC/BNS mapping:** via the knowledge graph.
6. **Constrained sentencing:** ordinal heads with graph-based masking.
7. **Conformal layer:** calibrated ranges and abstention.
8. **Explanation module:** counterfactuals and similar cases.
9. **Output and UI:** report with disclaimer.

## 7. Detailed Methodology

### 7.1 Data Collection

- **Sources:** ILDC (Supreme Court), ILSI (statute identification), Indian Kanoon, eCourts and High Court portals, plus any public chargesheet or FIR corpora.
- **Time split:** train on older cases (e.g., up to 2021), validate on 2022-2023, test on later and BNS-era cases (post July 2024).
- **Label extraction:** regex rules plus an LLM-assisted pass to pull sections convicted under, imprisonment term, fine and sentence type from the verdict text. Manually verify a sample of 300-500 cases to measure label noise.
- **Licensing and ethics:** use only public records, anonymise personal details, and document scraping terms and robots rules.

### 7.2 Preprocessing

- Text extraction with PyMuPDF or pdfplumber, Tesseract OCR for scans, python-docx for Word.
- Cleaning: remove headers, page numbers, citations and boilerplate.
- **Leakage control:** split facts from verdict and drop the verdict, the final order and sentencing paragraphs from model input. Verify by training a verdict-only model and confirming it is not leaking.
- Normalise section mentions (e.g., "Sec. 302 IPC", "S.302").

### 7.3 Legal Knowledge Graph

- **Nodes:** IPC sections, BNS sections, procedural attributes.
- **Edges and attributes:** minimum and maximum imprisonment, fine range, enhancement rules (repeat offender, Sec 34/149 common intention), cognizable/non-cognizable, bailable/non-bailable, trial court, compoundability, and the BNS community service provision.
- **IPC to BNS mapping:** one-to-one, merged, split, new and deleted sections, built from the official correspondence tables and verified by hand.
- **Storage:** JSON or Neo4j; keep it small enough to hand-verify.

### 7.4 Structured Fact Extraction

- Schema example: weapon used, injury severity, death caused, victim age and gender, intent, premeditation, number of accused, prior record, value of property, plea, delay in reporting.
- Approach: LoRA-tuned Llama or Qwen, or an API model for silver labels followed by distillation. Validate against 200 manual annotations.
- Metrics: field-level F1 and exact-match rate.

### 7.5 Charge (Section) Prediction

- **Models:** InLegalBERT and Legal-Longformer (or hierarchical chunking with attention pooling for long text).
- **Head:** multi-label with focal loss or class-balanced loss; top 30-50 sections.
- **Co-occurrence:** add a label-correlation layer or classifier chains (e.g., 302 with 34, 376 with 506).
- **Retrieval:** BM25 plus dense embeddings (legal sentence encoders) for top-k similar cases, with weighted voting fused into the final probabilities.
- **BNS transfer:** train on offence-description embeddings (section text rather than section ID) so that unseen BNS sections can be scored zero-shot, then map through the graph.

### 7.6 Statute-Constrained Sentencing

- **Inputs:** BERT embedding, extracted facts and predicted sections.
- **Outputs:** ordinal buckets for imprisonment (e.g., fine-only/community service, <1, 1-3, 3-7, 7-10, 10+, life, death) and fine buckets.
- **Constraints:**
  - Mask buckets outside the legal range for the predicted sections at inference.
  - Add a violation penalty to the training loss.
  - Apply enhancements automatically from the graph.
- **Multiple sections:** combine using the rule that the principal (highest) offence drives the range, and note concurrent vs. consecutive sentencing as a limitation.
- **Baselines for the head:** XGBoost or LightGBM on embeddings plus facts; compare with the neural ordinal head.

### 7.7 Conformal Prediction

- Split conformal prediction on a held-out calibration set to produce a bucket set or interval with 90% target coverage.
- Abstain ("needs human review") when the interval is wider than a threshold.
- Calibrate probabilities with temperature scaling and report reliability diagrams.

### 7.8 Explainability

- **Counterfactuals:** flip one extracted factor at a time (weapon, prior record, plea, victim age) and re-run the model; report the sentence change.
- Check counterfactuals for legal plausibility via the knowledge graph.
- **Evidence:** show the top-k similar precedents and highlight supporting sentences (SHAP or integrated gradients as a secondary view).

### 7.9 Fairness Audit (optional)

- Compare predicted vs. actual sentences across courts, regions and available demographic proxies for matched facts. Report disparities, not causal claims.

### 7.10 Output Layer and Application

Output report contains:

- Predicted charges (IPC and BNS equivalents)
- Imprisonment range and fine bucket
- Cognizable/bailable/court tier
- Confidence and abstain flag
- Counterfactuals and similar cases
- Disclaimer

**Stack:** Python, PyTorch, HuggingFace Transformers, scikit-learn, XGBoost, FAISS, FastAPI backend, Streamlit or React frontend.

## 8. Evaluation Plan

| Component | Metrics |
| --- | --- |
| Fact extraction | Field-level F1, exact match |
| Section prediction | Micro/macro F1, precision@k, Hamming loss |
| Sentencing | Bucket accuracy, within +/-1 bucket, MAE (years), fine bucket accuracy |
| Constraints | Statutory violation rate (target 0%) |
| Conformal | Empirical coverage, mean interval width, abstention rate |
| BNS transfer | Zero-shot F1 on BNS-era cases vs. IPC-trained baseline |
| Explanations | Counterfactual plausibility (expert or rubric), faithfulness check |
| System | End-to-end latency, user study with a few law students or lawyers |

**Experimental protocol:**

- Temporal split, with several random seeds and mean +/- standard deviation.
- **Ablation ladder:** TF-IDF+SVM, then BERT, then InLegalBERT, then +LLM facts, then +retrieval, then +constraints, then +conformal.
- Error analysis by section frequency (head vs. tail classes).

## 9. Timeline (24 Weeks, adjust to your semester)

| Weeks | Phase | Deliverables |
| --- | --- | --- |
| 1-3 | Literature review and scoping | Survey table, finalised problem statement, section shortlist |
| 4-7 | Data collection and cleaning | Raw corpus, OCR pipeline, facts/verdict splitter, leakage checks |
| 8-9 | Knowledge graph and IPC-BNS map | Verified graph (JSON/Neo4j) |
| 10-12 | Fact extraction module | Schema, annotated sample, extractor with F1 report |
| 13-15 | Charge prediction + retrieval | Baselines, InLegalBERT model, fusion results |
| 16-18 | Constrained sentencing + BNS transfer | Ordinal model, constraint masking, zero-shot results |
| 19-20 | Conformal + explainability | Calibrated ranges, counterfactual engine |
| 21-22 | Application and integration | Upload-to-report web app |
| 23 | Full evaluation and ablations | Result tables and plots |
| 24 | Thesis writing, demo, viva prep | Thesis, slides, demo video |

Write thesis chapters alongside each phase rather than at the end.

## 10. Resources

- **Compute:** a single GPU (16-24 GB) is enough with LoRA and mixed precision; use Colab Pro, Kaggle or institute servers.
- **Tools:** HuggingFace, PyTorch, Weights & Biases or MLflow for tracking, DVC or Git for data and code versioning.
- **People:** your guide plus a law student or advocate for label and explanation validation.

## 11. Risks and Mitigation

| Risk | Mitigation |
| --- | --- |
| Noisy or scarce sentence labels | Manual verification sample, restrict to common sections, report label-noise estimate |
| Label leakage inflating scores | Facts-only input, verdict-only sanity test |
| Few BNS-era cases | Treat as a small test set; report with confidence intervals; add synthetic BNS-mapped evaluation |
| Class imbalance | Focal loss, top-k section restriction, report macro-F1 honestly |
| Compute limits | LoRA, smaller backbones, truncated or hierarchical inputs |
| Scraping and legal restrictions | Use public datasets first; anonymise; follow site terms |
| Scope creep | Treat fairness audit and multilingual support as optional extensions |

## 12. Ethical and Legal Considerations

- Position the system strictly as decision support, never as a replacement for judicial reasoning.
- Anonymise names, addresses and other identifiers; avoid using protected attributes as features.
- Document dataset provenance, known biases and failure modes (a short model card).
- Show uncertainty and abstain on low-confidence cases.
- Add a visible disclaimer: not legal advice.

## 13. Expected Outcomes

- A working PDF/DOCX-to-judgement-report system.
- Section prediction with strong micro-F1 on frequent sections, and an honest macro-F1.
- Sentence ranges with measured coverage and zero statutory violations.
- A first-of-its-kind IPC to BNS transfer evaluation.
- A thesis, a demo, and a possible conference or workshop paper.

## 14. Suggested Thesis Structure

1. Introduction and motivation
2. Literature review (legal judgement prediction, Indian legal NLP, conformal prediction, neuro-symbolic methods)
3. Dataset and knowledge graph construction
4. Methodology
5. Implementation
6. Results and analysis (ablations, error analysis)
7. Ethics, limitations and future work
8. Conclusion

## 15. Key Resources to Review

ILDC and ILSI datasets, InLegalBERT, Legal-Longformer, the official IPC-BNS correspondence tables, and the CaseHOLD, ECtHR and Chinese-law (CAIL) legal judgement prediction benchmarks for method comparison.

## 16. Immediate Next Steps (This Week)

1. Get your guide's approval on scope (top 30-50 sections, English first).
2. Download ILDC and ILSI and set up the repository.
3. Start the IPC-BNS mapping table.
4. Build the PDF-to-text and facts/verdict splitter on 50 sample cases.
