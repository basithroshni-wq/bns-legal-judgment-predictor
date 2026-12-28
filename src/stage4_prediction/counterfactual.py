from typing import Any, Dict, List
from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.core.schema import LegalIngredients
from src.stage2_graph.graph_builder import GraphBuilder
from src.stage3_retrieval.pagerank_similarity import PersonalizedPageRankSimilarity
from src.stage3_retrieval.wl_kernel import WeisfeilerLehmanGraphKernel
from src.stage3_retrieval.optimal_transport import OptimalTransportGraphSimilarity
from src.stage3_retrieval.rank_fusion import LearnedRankFusion
from src.stage4_prediction.label_propagation import LabelPropagation
from src.stage4_prediction.statute_mask import StatuteConstraintMasker


class CounterfactualEngine:
    """
    Stage 4 Explainability Extension: Perturbs one legal ingredient at a time
    (e.g., removing premeditation, switching weapon, victim surviving, solo vs gang)
    and re-runs Stages 2-4 to show legally plausible "What-If" charge & sentence shifts.
    """

    def __init__(
        self,
        aligner: IPC_BNS_Aligner,
        builder: GraphBuilder,
        ppr: PersonalizedPageRankSimilarity,
        wl_kernel: WeisfeilerLehmanGraphKernel,
        ot: OptimalTransportGraphSimilarity,
        fusion: LearnedRankFusion,
        label_prop: LabelPropagation,
        masker: StatuteConstraintMasker,
    ):
        self.aligner = aligner
        self.builder = builder
        self.ppr = ppr
        self.wl_kernel = wl_kernel
        self.ot = ot
        self.fusion = fusion
        self.label_prop = label_prop
        self.masker = masker

    @staticmethod
    def _candidate_perturbations(ing: LegalIngredients) -> List[Dict[str, Any]]:
        """Generates legally meaningful single-factor flips for the given case."""
        flips: List[Dict[str, Any]] = []

        # 1. Premeditation toggle (302 murder <-> 304 culpable homicide)
        flips.append({
            "factor": "intent_premeditated",
            "description": (
                "Remove prior premeditation (treat as sudden quarrel)"
                if ing.intent_premeditated
                else "Add prior premeditation / planning"
            ),
            "changes": {"intent_premeditated": not ing.intent_premeditated},
        })

        # 2. Victim survival (fatal -> non-fatal attempt / grievous hurt)
        if ing.death_caused:
            flips.append({
                "factor": "death_caused",
                "description": "Victim survives (change fatal outcome to critical injury)",
                "changes": {"death_caused": False, "injury_severity": "critical_penetrating"},
            })

        # 3. Weapon downgrade / removal
        if ing.weapon_type in {"sharp_axe", "sharp_sword_dagger", "firearm_pistol"}:
            flips.append({
                "factor": "weapon_type",
                "description": f"Replace lethal weapon '{ing.weapon_type}' with 'wooden_lathi'",
                "changes": {"weapon_type": "wooden_lathi", "weapon_category": "blunt", "weapon_raw": "wooden lathi"},
            })
        elif ing.weapon_type != "none":
            flips.append({
                "factor": "weapon_type",
                "description": f"Remove weapon '{ing.weapon_type}' (unarmed incident)",
                "changes": {"weapon_type": "none", "weapon_category": "none", "weapon_raw": None},
            })

        # 4. Group size (dacoity/unlawful assembly vs solo actor)
        if ing.num_accused >= 5:
            flips.append({
                "factor": "num_accused",
                "description": f"Reduce accused count from {ing.num_accused} to 1 (solo offender)",
                "changes": {"num_accused": 1},
            })
        elif ing.num_accused == 1 and ing.property_value > 0:
            flips.append({
                "factor": "num_accused",
                "description": "Increase accused count from 1 to 5 (dacoity/gang threshold)",
                "changes": {"num_accused": 5},
            })

        # 5. Prior convictions / guilty plea
        if ing.prior_convictions > 0:
            flips.append({
                "factor": "prior_convictions",
                "description": "Remove prior criminal convictions (first-time offender)",
                "changes": {"prior_convictions": 0},
            })
        if ing.plea_entered != "guilty":
            flips.append({
                "factor": "plea_entered",
                "description": "Change plea from not_guilty to guilty",
                "changes": {"plea_entered": "guilty"},
            })

        return flips

    def generate(
        self,
        base_ingredients: LegalIngredients,
        base_ipc: List[str],
        base_bucket: str,
        admissible_precedents: list,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Runs each single-factor perturbation and returns legally valid outcome deltas."""
        if not admissible_precedents:
            return []

        results: List[Dict[str, Any]] = []
        base_ipc_set = set(base_ipc)

        for flip in self._candidate_perturbations(base_ingredients):
            perturbed = base_ingredients.model_copy(update=flip["changes"])
            p_graph = self.builder.build_query_graph(perturbed)

            sp = self.ppr.compute_similarity(perturbed.model_dump(), admissible_precedents)
            sw = self.wl_kernel.compute_similarity(p_graph, admissible_precedents)
            so = self.ot.compute_similarity(p_graph, admissible_precedents)
            fused = self.fusion.fuse_rankings(sp, sw, so, top_k=top_k)
            cal = self.fusion.compute_raw_support(fused, sp, sw, so)
            prop = self.label_prop.propagate_outcomes(cal)
            stat = self.masker.mask_and_constrain(prop["predicted_ipc"], prop["sentence_bucket"])

            new_ipc = prop["predicted_ipc"]
            new_bns = stat["bns_charges"]
            new_bucket = stat["final_imprisonment_bucket"]
            changed = (set(new_ipc) != base_ipc_set) or (new_bucket != base_bucket)

            if changed:
                # Verify legal plausibility: new bucket is strictly within allowed bounds
                allowed = self.aligner.get_allowed_imprisonment_buckets(new_ipc)
                if new_bucket in allowed:
                    results.append({
                        "factor": flip["factor"],
                        "change_description": flip["description"],
                        "original_ipc": base_ipc,
                        "counterfactual_ipc": new_ipc,
                        "counterfactual_bns": new_bns,
                        "original_bucket": base_bucket,
                        "counterfactual_bucket": new_bucket,
                        "court_tier": stat["court_tier"],
                        "bailable": stat["bailable"],
                        "plausible": True,
                    })

        return results
