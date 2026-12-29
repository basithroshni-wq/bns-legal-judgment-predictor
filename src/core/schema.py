"""
Core schema definitions for the BNS-Aware Statute-Constrained Legal Judgment Predictor.
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

class LegalIngredients(BaseModel):
    """Structured crime ingredients extracted from pre-verdict FIR/chargesheet."""
    weapon_type: str = Field(default="none", description="Canonical weapon type, e.g. sharp_axe, wooden_lathi, firearm_pistol, knife, blunt_heavy, poison_toxic, ligature, none")
    weapon_category: str = Field(default="none", description="Coarse weapon group: sharp, firearm, blunt, vehicle, chemical, fire, ligature, other, none")
    weapon_raw: Optional[str] = Field(default=None, description="Original weapon phrase extracted from FIR text")
    injury_severity: str = Field(default="none", description="Canonical injury subtype, e.g. fatal_brain_damage, fatal_burns, fatal_gunshot, fatal_asphyxia, fatal_poisoning, bone_fracture_grievous, critical_penetrating, burn_nonfatal, minor_superficial, none")
    injury_raw: Optional[str] = Field(default=None, description="Original injury phrase extracted from FIR text")
    death_caused: bool = Field(default=False, description="Whether the victim died as a consequence")
    victim_age: Optional[int] = Field(default=None, description="Age of the primary victim")
    victim_gender: str = Field(default="unknown", description="male, female, other, unknown")
    intent_premeditated: bool = Field(default=False, description="Whether evidence points to prior planning/malice aforethought")
    num_accused: int = Field(default=1, description="Number of co-accused involved in the crime")
    prior_convictions: int = Field(default=0, description="Past criminal history of the primary accused")
    plea_entered: str = Field(default="not_guilty", description="guilty or not_guilty")
    delay_days: int = Field(default=0, description="Delay in lodging FIR in days")
    property_value: float = Field(default=0.0, description="Estimated value of property looted, damaged or cheated")
    intoxicated: bool = Field(default=False, description="Whether the accused was under the influence of alcohol/drugs")
    offence_tags: List[str] = Field(default_factory=list, description="Non-violent and contextual offence signals, e.g. fraud_deception, forgery, dowry_cruelty, theft_snatching")
    evidence_spans: Dict[str, str] = Field(default_factory=dict, description="Verbatim source FIR snippets backing extracted fields")
    extraction_confidence: Dict[str, float] = Field(default_factory=dict, description="Per-field extraction confidence scores in [0, 1]")

class StatuteInfo(BaseModel):
    """Metadata for an IPC section and its BNS canonical equivalent."""
    ipc: str
    bns: str
    title: str
    category: str
    min_years: int
    max_years: int
    fine_allowed: bool
    cognizable: bool
    bailable: bool
    court_tier: str
    community_service: bool
    death_penalty: bool = False

class PrecedentCase(BaseModel):
    """Case-base legal historical record with masked outcome."""
    case_id: str
    title: str
    decision_date: str
    facts_text: str
    ingredients: LegalIngredients
    ground_truth: Dict[str, Any]

class NearestMissReport(BaseModel):
    """Explainability: Nearest-miss precedent with same facts but differing outcome."""
    precedent_id: str
    precedent_title: str
    precedent_outcome: Dict[str, Any]
    similarity_score: float
    fact_diff: Dict[str, Any]
    legal_rationale: str

class JudgmentPredictionReport(BaseModel):
    """Final unified decision-support output report."""
    ipc_charges: List[str]
    bns_charges: List[str]
    charge_titles: List[str]
    imprisonment_bucket: str
    imprisonment_years_range: str
    fine_bucket: str
    cognizable: bool
    bailable: bool
    court_tier: str
    community_service_eligible: bool
    confidence_score: float
    abstain: bool
    abstain_reason: Optional[str] = None
    case_summary: str
    judicial_rationale: str
    key_sentences: List[str] = Field(default_factory=list)
    executive_brief: Optional[Dict[str, Any]] = None
    markdown_report: Optional[str] = None
    summary_mode: str = "extractive_offline"
    summary_audit_logs: List[str] = Field(default_factory=list)
    verdict_text_stripped: bool = False
    sentence_prediction_set: List[str] = Field(default_factory=list)
    conformal_coverage_target: Optional[float] = None
    what_if_counterfactuals: List[Dict[str, Any]] = Field(default_factory=list)
    zero_shot_bns_matches: List[Dict[str, Any]] = Field(default_factory=list)
    neural_charge_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    nearest_miss: Optional[NearestMissReport] = None
    retrieved_precedents: List[Dict[str, Any]] = []
    extractor_used: str = "rule_based_offline"
    validation_logs: List[str] = []
    extracted_ingredients: Optional[Dict[str, Any]] = None
    disclaimer: str = (
        "DECISION SUPPORT ONLY: This system is designed for academic, educational, and legal research "
        "purposes under the Indian Criminal Law framework. It does not constitute formal legal counsel."
    )
