from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from src.pipeline import LegalJudgementPredictorPipeline
from src.core.document_reader import DocumentReader
from src.core.schema import LegalIngredients, JudgmentPredictionReport

app = FastAPI(
    title="BNS-Aware Statute-Constrained Legal Judgment Predictor API",
    description="REST backend implementing non-cosine topological graph retrieval, IPC-to-BNS alignment, and zero-violation sentencing constraints.",
    version="1.0.0"
)

pipeline = LegalJudgementPredictorPipeline()

class FIRRequest(BaseModel):
    fir_text: str
    query_date: Optional[str] = "2024-08-01"
    top_k: Optional[int] = 4
    custom_ingredients: Optional[LegalIngredients] = None

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "bns_legal_predictor",
        "sections_loaded": len(pipeline.aligner.by_ipc),
        "precedents_loaded": len(pipeline.case_base.raw_cases),
        "precedent_sources": pipeline.case_base.source_counts,
        "inlegalbert_active": pipeline.neural_head.available,
        "inlegalbert_threshold": pipeline.neural_head.threshold,
        "inlegalbert_temperature": pipeline.neural_head.temperature,
        "decoded_ipc_count": len(pipeline.neural_head.label_map_ipc),
        "bns_zero_shot_source": pipeline.bns_zero_shot.source,
        "bns_zero_shot_count": len(pipeline.bns_zero_shot.entries),
        "conformal_calibrated": pipeline.conformal.is_calibrated,
        "conformal_target": pipeline.conformal.target_coverage,
    }

@app.post("/api/extract", response_model=LegalIngredients)
def extract_facts(request: FIRRequest):
    if not request.fir_text.strip():
        raise HTTPException(status_code=400, detail="FIR text cannot be empty.")
    raw = pipeline.extractor.extract(request.fir_text)
    sanitized, _ = pipeline.validator.validate(request.fir_text, raw)
    return sanitized

@app.post("/api/predict", response_model=JudgmentPredictionReport)
def predict_judgment(request: FIRRequest):
    if not request.fir_text.strip():
        raise HTTPException(status_code=400, detail="FIR text cannot be empty.")
    report = pipeline.predict(
        fir_text=request.fir_text,
        query_date=request.query_date or "2024-08-01",
        user_ingredients=request.custom_ingredients,
        top_k=request.top_k or 4
    )
    return report

@app.post("/api/predict-pdf", response_model=JudgmentPredictionReport)
async def predict_judgment_pdf(
    file: UploadFile = File(...),
    query_date: str = Form("2024-08-01"),
    top_k: int = Form(4),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    data = await file.read()
    try:
        fir_text = DocumentReader.extract_text_from_pdf(data)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to extract text from PDF: {exc}")
    return pipeline.predict(fir_text=fir_text, query_date=query_date, top_k=top_k)


@app.post("/api/predict-file", response_model=JudgmentPredictionReport)
async def predict_judgment_file(
    file: UploadFile = File(...),
    query_date: str = Form("2024-08-01"),
    top_k: int = Form(4),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    data = await file.read()
    try:
        text = DocumentReader.extract_text(data, filename=file.filename)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to extract text: {exc}")
    return pipeline.predict(fir_text=text, query_date=query_date, top_k=top_k)


@app.post("/api/summarize")
def summarize_case(request: FIRRequest):
    if not request.fir_text.strip():
        raise HTTPException(status_code=400, detail="FIR text cannot be empty.")
    report = pipeline.predict(
        fir_text=request.fir_text,
        query_date=request.query_date or "2024-08-01",
        user_ingredients=request.custom_ingredients,
        top_k=request.top_k or 4,
    )
    return {
        "summary_mode": report.summary_mode,
        "case_summary": report.case_summary,
        "key_sentences": report.key_sentences,
        "executive_brief": report.executive_brief,
        "markdown_report": report.markdown_report,
        "verdict_text_stripped": report.verdict_text_stripped,
        "summary_audit_logs": report.summary_audit_logs,
    }


@app.post("/api/counterfactuals")
def get_counterfactuals(request: FIRRequest):
    if not request.fir_text.strip():
        raise HTTPException(status_code=400, detail="FIR text cannot be empty.")
    report = pipeline.predict(
        fir_text=request.fir_text,
        query_date=request.query_date or "2024-08-01",
        user_ingredients=request.custom_ingredients,
        top_k=request.top_k or 4,
    )
    return {
        "ipc_charges": report.ipc_charges,
        "bns_charges": report.bns_charges,
        "imprisonment_bucket": report.imprisonment_bucket,
        "sentence_prediction_set": report.sentence_prediction_set,
        "what_if_counterfactuals": report.what_if_counterfactuals,
        "nearest_miss": report.nearest_miss.model_dump() if report.nearest_miss else None,
    }


@app.get("/api/bns-zero-shot")
def bns_zero_shot(q: str, top_k: int = 3):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query text `q` cannot be empty.")
    matches = pipeline.bns_zero_shot.match(q, top_k=max(1, min(10, top_k)))
    return {
        "source": pipeline.bns_zero_shot.source,
        "catalog_size": len(pipeline.bns_zero_shot.entries),
        "matches": matches,
    }


@app.get("/api/sections")
def get_sections():
    sections = []
    for s in pipeline.aligner.by_ipc.values():
        sections.append({
            "ipc": s.ipc,
            "bns": s.bns,
            "title": s.title,
            "category": s.category,
            "min_years": s.min_years,
            "max_years": s.max_years,
            "bailable": s.bailable,
            "cognizable": s.cognizable
        })
    return {"count": len(sections), "sections": sections}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
