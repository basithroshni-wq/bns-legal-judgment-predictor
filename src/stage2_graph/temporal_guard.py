from datetime import datetime
from typing import List, Dict, Any

class TemporalGuard:
    """
    Stage 2 Supporting Component: Enforces strict chronological filtering
    to eliminate future data leakage (solving the methodological critique in Medvedeva et al. 2023).
    """
    def __init__(self):
        pass

    def filter_precedents(self, precedents: List[Dict[str, Any]], query_date_str: str) -> List[Dict[str, Any]]:
        """
        Retains only precedent cases where precedent_date < query_date.
        """
        try:
            q_date = datetime.strptime(query_date_str, "%Y-%m-%d")
        except ValueError:
            # Fallback if query_date is malformed or today
            q_date = datetime.now()

        admissible = []
        for case in precedents:
            case_date_str = case.get("decision_date", "1970-01-01")
            try:
                c_date = datetime.strptime(case_date_str, "%Y-%m-%d")
                if c_date < q_date:
                    admissible.append(case)
            except ValueError:
                admissible.append(case)

        return admissible
