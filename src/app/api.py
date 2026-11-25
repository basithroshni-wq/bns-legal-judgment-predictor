from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from src.pipeline import LegalJudgementPredictorPipeline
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
    return {"status": "healthy", "service": "bns_legal_predictor", "sections_loaded": len(pipeline.aligner.by_ipc)}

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
