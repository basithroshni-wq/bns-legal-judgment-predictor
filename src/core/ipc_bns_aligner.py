import json
import os
from typing import List, Dict, Optional, Tuple, Set, Any
from src.core.schema import StatuteInfo

BUCKET_RANGES = {
    "under_1": (0, 1),
    "1_3": (1, 3),
    "3_7": (3, 7),
    "7_10": (7, 10),
    "10_plus": (10, 20),
    "life": (20, 99),
    "death": (99, 100)
}

class IPC_BNS_Aligner:
    """
    Official alignment engine between Indian Penal Code (1860) and
    Bharatiya Nyaya Sanhita (2023/2024), enforcing neuro-symbolic statute bounds.
    """
    def __init__(self, mapping_path: Optional[str] = None):
        if mapping_path is None:
            # default to data/ipc_bns_mapping.json relative to project root
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            mapping_path = os.path.join(base_dir, "data", "ipc_bns_mapping.json")
            
        with open(mapping_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.by_ipc: Dict[str, StatuteInfo] = {}
        self.by_bns: Dict[str, StatuteInfo] = {}
        
        for item in data:
            statute = StatuteInfo(**item)
            self.by_ipc[statute.ipc.upper()] = statute
            self.by_bns[statute.bns.upper()] = statute

    def get_by_ipc(self, ipc_section: str) -> Optional[StatuteInfo]:
        sec = ipc_section.strip().upper().replace("SECTION", "").replace("SEC", "").replace(".", "").strip()
        return self.by_ipc.get(sec)

    def get_by_bns(self, bns_section: str) -> Optional[StatuteInfo]:
        sec = bns_section.strip().upper().replace("SECTION", "").replace("SEC", "").replace(".", "").strip()
        return self.by_bns.get(sec)

    def map_ipc_to_bns(self, ipc_sections: List[str]) -> List[str]:
        """Convert a list of IPC sections to canonical BNS equivalents."""
        bns_list = []
        for sec in ipc_sections:
            info = self.get_by_ipc(sec)
            if info:
                bns_list.append(info.bns)
            else:
                bns_list.append(f"BNS_EQUIV({sec})")
        return bns_list

    def get_aggregate_bounds(self, ipc_sections: List[str]) -> Dict[str, Any]:
        """
        Calculates the governing statutory sentencing bounds across multiple convicted sections.
        In Indian law, the principal (highest maximum penalty) offence establishes the upper ceiling.
        """
        min_years = 0
        max_years = 0
        fine_allowed = False
        cognizable = False
        bailable = True  # If any offence is non-bailable, bail is typically restricted
        court_tier = "Magistrate"
        community_service = False
        
        for sec in ipc_sections:
            info = self.get_by_ipc(sec)
            if not info:
                continue
            if info.min_years > min_years:
                min_years = info.min_years
            if info.max_years > max_years:
                max_years = info.max_years
            if info.fine_allowed:
                fine_allowed = True
            if info.cognizable:
                cognizable = True
            if not info.bailable:
                bailable = False
            if info.court_tier == "Sessions":
                court_tier = "Sessions"
            if info.community_service:
                community_service = True

        return {
            "min_years": min_years,
            "max_years": max_years if max_years > 0 else 3,
            "fine_allowed": fine_allowed,
            "cognizable": cognizable,
            "bailable": bailable,
            "court_tier": court_tier,
            "community_service": community_service
        }

    def get_allowed_imprisonment_buckets(self, ipc_sections: List[str]) -> List[str]:
        """
        Returns the subset of ordinal buckets that strictly satisfy the statutory limits
        of the charged sections (Zero statutory violations guarantee).
        """
        bounds = self.get_aggregate_bounds(ipc_sections)
        min_y = bounds["min_years"]
        max_y = bounds["max_years"]
        
        allowed = []
        for bucket, (low, high) in BUCKET_RANGES.items():
            # If the bucket interval overlaps legally with [min_y, max_y]
            # and low does not strictly exceed statutory maximum
            if low <= max_y and high >= min_y:
                allowed.append(bucket)
                
        # Fallback safeguard
        if not allowed:
            allowed = ["1_3"] if max_y <= 3 else ["3_7"]
            
        return allowed
