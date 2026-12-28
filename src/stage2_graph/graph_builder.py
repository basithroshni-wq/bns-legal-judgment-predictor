import networkx as nx
from typing import Dict, Any, Optional
from src.core.schema import LegalIngredients


class GraphBuilder:
    """
    Stage 2 Component: Builds a typed directed graph representation of the query case facts.
    Encodes entities (Accused, Victim, Weapon, Injury, Intent, Property, Offence Signals)
    as typed nodes and relationships as edges.
    """
    def __init__(self):
        pass

    def build_query_graph(self, ingredients: LegalIngredients, case_id: str = "QUERY_CASE") -> nx.DiGraph:
        """
        Constructs a structured fact graph for the query FIR.
        """
        G = nx.DiGraph(case_id=case_id)

        # 1. Root Incident Node
        G.add_node("INCIDENT", type="Event", label="Incident", features=[1.0, float(ingredients.num_accused), float(len(ingredients.offence_tags))])

        # 2. Accused Node(s)
        accused_feat = [
            float(ingredients.num_accused),
            float(ingredients.prior_convictions),
            1.0 if ingredients.intent_premeditated else 0.0
        ]
        G.add_node("ACCUSED", type="AccusedGroup", label=f"Accused(n={ingredients.num_accused})", features=accused_feat)
        G.add_edge("INCIDENT", "ACCUSED", relation="INVOLVES")

        # 3. Victim Node
        victim_feat = [
            float(ingredients.victim_age) if ingredients.victim_age is not None else 35.0,
            1.0 if ingredients.victim_gender == "female" else 0.0,
            1.0 if ingredients.death_caused else 0.0
        ]
        G.add_node("VICTIM", type="Victim", label=f"Victim({ingredients.victim_gender})", features=victim_feat)
        G.add_edge("INCIDENT", "VICTIM", relation="AFFECTS")

        # 4. Weapon Node (includes coarse weapon_category for partial topological matching)
        has_weapon = 1.0 if ingredients.weapon_type != "none" else 0.0
        lethal_cat = 1.0 if ingredients.weapon_category in {"sharp", "firearm", "chemical", "fire", "ligature"} else 0.0
        weapon_feat = [has_weapon, lethal_cat, 1.0 if ingredients.weapon_category == "blunt" else 0.0]
        w_label = f"{ingredients.weapon_type}:{ingredients.weapon_category}"
        G.add_node("WEAPON", type="Weapon", label=w_label, features=weapon_feat)
        G.add_edge("ACCUSED", "WEAPON", relation="WIELDED")

        # 5. Harm / Injury Node
        injury_feat = [
            1.0 if ingredients.death_caused else 0.0,
            1.0 if "fatal" in ingredients.injury_severity or "grievous" in ingredients.injury_severity else 0.0,
            1.0 if ingredients.injury_severity != "none" else 0.0,
        ]
        G.add_node("INJURY", type="Injury", label=ingredients.injury_severity, features=injury_feat)
        G.add_edge("WEAPON", "INJURY", relation="INFLICTED")
        G.add_edge("INJURY", "VICTIM", relation="SUFFERED_BY")

        # 6. Intent Node
        intent_type = "Premeditated_Malice" if ingredients.intent_premeditated else "Sudden_Spontaneous"
        G.add_node(
            "INTENT",
            type="MentalElement",
            label=intent_type,
            features=[1.0 if ingredients.intent_premeditated else 0.0, 1.0 if ingredients.intoxicated else 0.0, 0.0],
        )
        G.add_edge("ACCUSED", "INTENT", relation="HARBOURED")

        # 7. Property / Monetary Node (if theft/extortion/cheating)
        if ingredients.property_value > 0:
            val_log = min(10.0, float(ingredients.property_value) / 100000.0)
            G.add_node("PROPERTY", type="Property", label=f"Val_{int(ingredients.property_value)}", features=[val_log, 1.0, 0.0])
            G.add_edge("ACCUSED", "PROPERTY", relation="TARGETED_PROPERTY")

        # 8. Offence Signal Nodes (distinguishes non-violent crimes: fraud, forgery, dowry, theft, etc.)
        for idx, tag in enumerate(ingredients.offence_tags):
            node_id = f"TAG_{idx}_{tag.upper()}"
            G.add_node(node_id, type="OffenceSignal", label=tag, features=[1.0, 0.0, 1.0])
            G.add_edge("INCIDENT", node_id, relation="EXHIBITS_SIGNAL")

        return G
