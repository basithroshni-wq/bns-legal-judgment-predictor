from typing import List, Dict, Tuple, Any, Optional
from src.core.schema import NearestMissReport, LegalIngredients
from src.stage2_graph.case_base_kg import CaseBaseLegalKG

class NearestMissFinder:
    """
    Stage 4 Novel Component: Identifies the 'Nearest-Miss' historical precedent—a case
    sharing nearly identical crime facts but resulting in a different legal verdict.
    Computes the decisive 'Fact Diff' to generate legally actionable causal explanations.
    """
    def __init__(self, case_base: CaseBaseLegalKG):
        self.case_base = case_base

    def find_nearest_miss(
        self,
        query_ingredients: LegalIngredients,
        retrieved_ranked: List[Tuple[str, float]],
        predicted_primary_charge: str
    ) -> Optional[NearestMissReport]:
        """
        Finds the closest counterfactual precedent with an alternative outcome and computes fact diff.
        """
        q_dict = query_ingredients.model_dump()
        
        for cid, sim_score in retrieved_ranked:
            outcome = self.case_base.reveal_outcome(cid)
            prec_charges = outcome.get("ipc_charges", [])
            primary_prec = prec_charges[0] if prec_charges else ""

            # Check if this precedent reached a different legal conclusion
            if primary_prec != predicted_primary_charge and sim_score >= 0.30:
                meta = self.case_base.case_metadata.get(cid, {})
                prec_ing = meta.get("ingredients", {})

                # Compute attribute diff
                fact_diff = {}
                for k, q_val in q_dict.items():
                    p_val = prec_ing.get(k)
                    if q_val != p_val and k in ["weapon_type", "intent_premeditated", "death_caused", "num_accused", "injury_severity"]:
                        fact_diff[k] = {"query_case": q_val, "precedent_case": p_val}

                # Construct legal explanation
                rationale_parts = []
                if "intent_premeditated" in fact_diff:
                    q_pre = fact_diff["intent_premeditated"]["query_case"]
                    p_pre = fact_diff["intent_premeditated"]["precedent_case"]
                    if q_pre and not p_pre:
                        rationale_parts.append("Premeditated planning was present here but absent in the precedent (which arose from a sudden quarrel).")
                    elif not q_pre and p_pre:
                        rationale_parts.append("Absence of prior premeditation mitigates the offence compared to the precedent.")

                if "weapon_type" in fact_diff:
                    rationale_parts.append(
                        f"Weapon difference: Query case used '{fact_diff['weapon_type']['query_case']}' "
                        f"whereas precedent used '{fact_diff['weapon_type']['precedent_case']}'."
                    )

                if not rationale_parts:
                    rationale_parts.append(f"Outcome diverged to {primary_prec} due to contextual mitigating circumstances in precedent record.")

                return NearestMissReport(
                    precedent_id=cid,
                    precedent_title=meta.get("title", cid),
                    precedent_outcome=outcome,
                    similarity_score=float(sim_score),
                    fact_diff=fact_diff,
                    legal_rationale=" ".join(rationale_parts)
                )

        return None
