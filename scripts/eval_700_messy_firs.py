"""
Generates and evaluates 700 messy, noisy, realistic Indian criminal FIRs
(14 offence families × 50 perturbed FIRs each) across the FULL pipeline.

Injected real-world messiness:
  - Police station header/footer boilerplate (`P.S.`, `FIR No.`, `DD Entry`, `u/s`)
  - Random character typos, OCR substitutions (`0`/`O`, `l`/`1`), erratic casing/spacing
  - Transliterated Indian weapons & idioms (`farsa`, `kulhari`, `lathi`, `danda`,
    `desi katta`, `tamancha`, `chhaku`, `tezaab`, `sariya`, `lakhs`, `crore`)
  - Explicit negation & survival traps (`nobody died`, `victim survived`, `no weapon`)
  - Verdict-leakage traps (~10% of cases append `JUDGMENT & ORDER ...`)

Usage:
    python scripts/eval_700_messy_firs.py
    python scripts/eval_700_messy_firs.py --no-neural   # skip InLegalBERT for speed
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline


STATIONS = [
    "P.S. Kotwali, Lucknow", "P.S. Connaught Place, New Delhi", "P.S. Shivajinagar, Pune",
    "P.S. Indiranagar, Bengaluru", "P.S. Bapu Nagar, Jaipur", "P.S. Alipore, Kolkata",
    "P.S. Panjagutta, Hyderabad", "P.S. Sector-17, Chandigarh",
]

MALE_NAMES = ["Ramesh", "Suresh", "Mahesh", "Devendra", "Rajesh", "Vikram", "Deepak", "Harish", "Karan", "Mohan"]
FEMALE_NAMES = ["Priya", "Sunita", "Ananya", "Kavita", "Meena", "Rekha", "Pooja", "Sita", "Radha", "Neha"]

FAMILIES = [
    {
        "family": "murder_premeditated",
        "in_seed": True,
        "expected_facts": {"death_caused": True, "intent_premeditated": True},
        "expected_ipc_any": ["302", "34"],
        "expected_bns_zs_any": ["103", "101", "104"],
        "templates": [
            "Due to old enmity over ancestral land, {n_acc} waited in ambush near the field and struck repeated fatal blows on {age}-year-old {vic}'s head using a {w_sharp}, causing spot death from craniocerebral damage.",
            "Following a prolonged village rivalry, {n_acc} concealed a {w_sharp} under a shawl and hacked {age}-year-old {vic} to death near the tube-well with severe skull injury.",
            "Acting on prior grudge, {n_acc} plotted and attacked {age}-year-old {vic} at night with a {w_sharp}, killing the victim instantaneously due to heavy bleeding.",
        ],
    },
    {
        "family": "sudden_quarrel_homicide",
        "in_seed": True,
        "expected_facts": {"death_caused": True, "intent_premeditated": False},
        "expected_ipc_any": ["304", "302"],
        "expected_bns_zs_any": ["105", "101", "103"],
        "templates": [
            "A sudden quarrel erupted over parking outside the gate. In the heat of passion and without premeditation, the accused picked up a {w_blunt} lying nearby and gave a single blow to {age}-year-old {vic}'s forehead; victim expired later in hospital.",
            "During a sudden heated fight over irrigation water without any prior planning, the accused struck {age}-year-old {vic} once with a {w_blunt}, leading to intracranial haemorrhage and death.",
        ],
    },
    {
        "family": "attempt_murder_firearm",
        "in_seed": True,
        "expected_facts": {"death_caused": False, "weapon_category": "firearm"},
        "expected_ipc_any": ["307"],
        "expected_bns_zs_any": ["109", "110"],
        "templates": [
            "Following a business rivalry, the accused opened fire twice with an unlicensed {w_gun} at {age}-year-old {vic}. Bullet grazed the chest; emergency surgery saved his life and the victim survived.",
            "Accused chased {age}-year-old {vic} near the crossing and fired rounds from a {w_gun}. He was rushed to Trauma Centre and is now out of danger. Nobody died.",
        ],
    },
    {
        "family": "rash_driving_fatal",
        "in_seed": True,
        "expected_facts": {"death_caused": True, "weapon_category": "vehicle", "intent_premeditated": False},
        "expected_ipc_any": ["304A"],
        "expected_bns_zs_any": ["106", "281"],
        "templates": [
            "A speeding {w_veh} driven rashly and negligently on the wrong side jumped the red light and rammed into a scooter, killing {age}-year-old {vic} instantaneously on impact.",
            "Intoxicated driver driving a heavy {w_veh} at excessive speed struck {age}-year-old pedestrian {vic} on NH-44; victim was declared dead on arrival.",
        ],
    },
    {
        "family": "armed_dacoity_murder",
        "in_seed": True,
        "expected_facts": {"death_caused": True},
        "expected_ipc_any": ["396", "395", "302"],
        "expected_bns_zs_any": ["310", "309", "312", "103"],
        "templates": [
            "Six armed miscreants scaled the wall at midnight wielding {w_gun} and iron rods, looted gold ornaments worth Rs. {val}, and shot the {age}-year-old watchman dead upon resisting.",
            "Five masked dacoits forcefully entered the house carrying {w_gun}, looted cash worth Rs. {val}, and murdered the {age}-year-old owner inside the courtyard.",
        ],
    },
    {
        "family": "highway_robbery",
        "in_seed": True,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["392", "394", "397"],
        "expected_bns_zs_any": ["309", "311", "312"],
        "templates": [
            "Two robbers blocked {age}-year-old {vic} on the highway at knife-point with a {w_knife}, snatched Rs. {val} cash and a mobile phone causing minor cuts. The victim survived.",
            "Three assailants stopped {age}-year-old {vic} near the bridge, threatened with a {w_knife}, robbed gold jewellery worth Rs. {val}, and fled. No death occurred.",
        ],
    },
    {
        "family": "acid_attack",
        "in_seed": True,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["326A", "326B", "307"],
        "expected_bns_zs_any": ["124"],
        "templates": [
            "A rejected suitor threw concentrated tezaab acid on the face of {age}-year-old {vic} outside college, causing grievous disfigurement and chemical burns. Doctors confirmed the victim survived.",
            "Accused splashed corrosive acid liquid on {age}-year-old {vic} near the market resulting in severe facial burns and permanent scarring. Victim is alive.",
        ],
    },
    {
        "family": "poisoning_murder",
        "in_seed": True,
        "expected_facts": {"death_caused": True, "weapon_category": "chemical"},
        "expected_ipc_any": ["302", "304"],
        "expected_bns_zs_any": ["103", "101", "105", "123"],
        "templates": [
            "Due to inheritance dispute, the accused secretly mixed deadly pesticide poison into the tea served to {age}-year-old {vic}, causing fatal poisoning and death within an hour.",
            "Following family enmity, the accused laced food with celphos poison given to {age}-year-old {vic}. Post-mortem confirmed death due to toxic poisoning.",
        ],
    },
    {
        "family": "chain_snatching_theft",
        "in_seed": True,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["379", "392", "394"],
        "expected_bns_zs_any": ["304", "303", "309"],
        "templates": [
            "Two unidentified men on a black bike forcefully snatched the gold chain worth Rs. {val} from {age}-year-old {vic} outside the market and sped away. Victim suffered minor abrasions only.",
            "Motorbike riders came from behind and snatched a purse and gold chain valued at Rs. {val} from {age}-year-old {vic}. No weapon was used and no one died.",
        ],
    },
    {
        "family": "cyber_upi_fraud",
        "in_seed": False,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["420", "468", "471"],
        "expected_bns_zs_any": ["318", "319", "111", "336"],
        "templates": [
            "Complainant {vic} received a fake KYC phishing link on WhatsApp posing as a bank officer and was cheated of Rs. {val} via unauthorized UPI transfers by online cyber fraudsters.",
            "Fraudulent callers duped {age}-year-old {vic} into sharing OTP promising a fake job refund, siphoning Rs. {val} from the savings account.",
        ],
    },
    {
        "family": "document_forgery",
        "in_seed": True,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["420", "468", "471", "467"],
        "expected_bns_zs_any": ["336", "338", "340", "318"],
        "templates": [
            "Two brokers conspired and forged signatures on a fake land sale deed using fabricated stamp papers to cheat {age}-year-old {vic} of property worth Rs. {val}.",
            "Accused prepared a bogus joining letter with a fake seal and forged signature to defraud {vic} of Rs. {val} in deposits.",
        ],
    },
    {
        "family": "burglary_housebreaking",
        "in_seed": True,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["379", "380", "457"],
        "expected_bns_zs_any": ["303", "305", "331"],
        "templates": [
            "While the family was away, unknown burglars broke open the house lock at night and committed theft of laptops and jewellery worth Rs. {val}. Nobody was hurt.",
            "Housebreaking occurred at the locked flat of {vic}; miscreants pried open the steel grill and stole cash and gold worth Rs. {val}.",
        ],
    },
    {
        "family": "verbal_quarrel_negation",
        "in_seed": False,
        "expected_facts": {"death_caused": False, "weapon_type": "none"},
        "expected_ipc_any": ["506", "323", "379"],
        "expected_bns_zs_any": ["351", "115"],
        "templates": [
            "Informant {vic} reported a loud verbal altercation outside the tea shop. No weapon was used, nobody died, and complainant suffered no physical injury. Only a verbal threat was issued.",
            "Dispute happened over water tap between neighbours. Unarmed accused shouted abuses with no injury, no weapon, and no death.",
        ],
    },
    {
        "family": "dowry_cruelty_nonfatal",
        "in_seed": False,
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["498A", "323"],
        "expected_bns_zs_any": ["85", "86", "115"],
        "templates": [
            "A {age}-year-old married woman {vic} alleged repeated cruelty and mental harassment by husband and in-laws demanding Rs. {val} additional dowry. She suffered minor bruises only; no death occurred.",
            "Complainant {vic}, aged {age}, reported domestic torture and unlawful dowry demand of Rs. {val} from her husband and relatives. Victim is alive.",
        ],
    },
]

WORDS = {
    "w_sharp": ["sharp iron axe", "farsa", "kulhari", "gandasa", "sharp sword", "talwar", "sharp pharsa"],
    "w_blunt": ["wooden lathi", "bamboo danda", "heavy stick", "wooden club", "lathi"],
    "w_gun": ["country-made pistol", "desi katta", "tamancha", "revolver", "unlicensed pistal"],
    "w_veh": ["speeding lorry", "heavy SUV", "truck", "rashly driven bus", "speeding car"],
    "w_knife": ["knife", "chhaku", "chaku", "sharp blade", "dagger"],
    "n_acc": ["the accused", "two accused", "A1 and A2", "three accused", "two unknown men"],
    "val": ["45,000", "95,000", "3,20,000", "5,00,000", "12,50,000", "18 lakh", "25 lakh", "1.5 crore"],
}


def inject_messiness(text: str, rng: random.Random, level: int) -> str:
    """Applies realistic Indian FIR OCR/typing/formatting noise."""
    station = rng.choice(STATIONS)
    fir_no = f"{rng.randint(10, 999)}/2024"
    day = rng.randint(1, 28)
    mon = rng.randint(1, 11)
    header = ""
    if level >= 1:
        header = f"FIRST INFORMATION REPORT | {station} | FIR No. {fir_no} | Dt: {day:02d}.{mon:02d}.2024\n"

    # Light OCR / typo perturbation (never destroying every keyword)
    noisy = text
    typo_map = [
        ("premeditation", "premeditaion"),
        ("pistol", "pistal"),
        ("haemorrhage", "hemorage"),
        ("fracture", "fractur"),
        ("jewellery", "jewelery"),
        ("immediately", "immediatly"),
        ("complainant", "complainent"),
        ("hospital", "hospitl"),
        ("survived", "survivd"),
    ]
    if rng.random() < 0.45:
        src, dst = rng.choice(typo_map)
        noisy = noisy.replace(src, dst)

    # Erratic spacing / casing / line breaks
    if rng.random() < 0.30:
        noisy = noisy.replace(". ", ".\n  ")
    if rng.random() < 0.20:
        noisy = noisy.replace(" ", "  ", 3)
    if rng.random() < 0.15:
        noisy = noisy.upper()
    if rng.random() < 0.12:
        # OCR 0/O or l/1 inside header only or random token
        header = header.replace("FIR No.", "F1R N0.")

    verdict_appended = False
    if rng.random() < 0.10:
        noisy += "\n\nJUDGMENT & ORDER\nThe accused is hereby convicted under IPC 302 and sentenced to imprisonment for life."
        verdict_appended = True

    return header + noisy, verdict_appended


def generate_700(seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    cases: List[Dict] = []
    idx = 1
    for fam in FAMILIES:
        for k in range(50):
            tmpl = rng.choice(fam["templates"])
            is_female = fam["family"] in {"dowry_cruelty_nonfatal", "acid_attack", "chain_snatching_theft"} and rng.random() < 0.75
            vic = rng.choice(FEMALE_NAMES if is_female else MALE_NAMES)
            age = rng.randint(20, 68)
            raw = tmpl.format(
                vic=vic,
                age=age,
                w_sharp=rng.choice(WORDS["w_sharp"]),
                w_blunt=rng.choice(WORDS["w_blunt"]),
                w_gun=rng.choice(WORDS["w_gun"]),
                w_veh=rng.choice(WORDS["w_veh"]),
                w_knife=rng.choice(WORDS["w_knife"]),
                n_acc=rng.choice(WORDS["n_acc"]),
                val=rng.choice(WORDS["val"]),
            )
            messy_text, verdict_appended = inject_messiness(raw, rng, level=k % 3)
            cases.append({
                "fir_id": f"MESSY_{idx:03d}",
                "family": fam["family"],
                "in_seed_base": fam["in_seed"],
                "query_date": "2024-12-01",
                "fir_text": messy_text,
                "verdict_appended": verdict_appended,
                "expected_facts": fam["expected_facts"],
                "expected_ipc_any": fam["expected_ipc_any"],
                "expected_bns_zs_any": fam["expected_bns_zs_any"],
            })
            idx += 1
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-neural", action="store_true", help="Disable InLegalBERT during 700-FIR run")
    parser.add_argument("--out", default="results/eval_700_messy_summary.json")
    args = parser.parse_args()

    cases = generate_700()
    pipe = LegalJudgementPredictorPipeline()
    if args.no_neural:
        pipe.neural_head.available = False

    print(
        f"700 MESSY FIR STRESS TEST | n={len(cases)} | Precedents={len(pipe.case_base.raw_cases)} | "
        f"InLegalBERT={pipe.neural_head.available} | BNS_ZS={len(pipe.bns_zero_shot.entries)}",
        flush=True,
    )

    total_fields = correct_fields = 0
    in_seed_tot = in_seed_hit = 0
    ood_tot = ood_hit = 0
    zs_tot = zs_hit = 0
    unc_viol = const_viol = conf_viol = 0
    leaks = abstain = 0
    sum_ok = sum_tot = 0
    v_tot = v_ok = 0
    lats = []
    fam_hits = defaultdict(lambda: [0, 0])
    t_wall = time.perf_counter()

    for i, c in enumerate(cases, 1):
        t0 = time.perf_counter()
        rep = pipe.predict(c["fir_text"], query_date=c["query_date"])
        lats.append((time.perf_counter() - t0) * 1000.0)

        ing = rep.extracted_ingredients or {}
        for k, v in c["expected_facts"].items():
            total_fields += 1
            if ing.get(k) == v:
                correct_fields += 1

        allowed = pipe.aligner.get_allowed_imprisonment_buckets(rep.ipc_charges)
        if rep.imprisonment_bucket not in allowed:
            const_viol += 1
        if any(b not in allowed for b in rep.sentence_prediction_set):
            conf_viol += 1
        if rep.retrieved_precedents and rep.retrieved_precedents[0].get("sentence_bucket") not in allowed:
            unc_viol += 1
        for p in rep.retrieved_precedents:
            if p["decision_date"] >= c["query_date"]:
                leaks += 1
        abstain += int(rep.abstain)

        if c["verdict_appended"]:
            v_tot += 1
            v_ok += int(rep.verdict_text_stripped)

        src_norm = " ".join(c["fir_text"].lower().split())
        for s in rep.key_sentences:
            sum_tot += 1
            sum_ok += int(" ".join(s.lower().split()) in src_norm)

        hit = any(ch in rep.ipc_charges for ch in c["expected_ipc_any"])
        fam_hits[c["family"]][1] += 1
        fam_hits[c["family"]][0] += int(hit)
        if c["in_seed_base"]:
            in_seed_tot += 1
            in_seed_hit += int(hit)
        else:
            ood_tot += 1
            ood_hit += int(hit)

        zs_secs = [m["bns_section"].split("(")[0] for m in rep.zero_shot_bns_matches]
        zs_tot += 1
        zs_hit += int(any(s in zs_secs for s in c["expected_bns_zs_any"]))

        if i % 100 == 0:
            print(f"  Progress: {i}/{len(cases)} ({time.perf_counter()-t_wall:.1f}s)", flush=True)

    lat_s = sorted(lats)
    n = len(cases)
    summary = {
        "n_firs": n,
        "inlegalbert_active": pipe.neural_head.available,
        "bns_zero_shot_count": len(pipe.bns_zero_shot.entries),
        "field_accuracy_pct": round(100.0 * correct_fields / max(1, total_fields), 2),
        "field_accuracy": f"{correct_fields}/{total_fields}",
        "in_seed_charge_hit_pct": round(100.0 * in_seed_hit / max(1, in_seed_tot), 2),
        "in_seed_charge_hit": f"{in_seed_hit}/{in_seed_tot}",
        "ood_charge_hit_pct": round(100.0 * ood_hit / max(1, ood_tot), 2),
        "ood_charge_hit": f"{ood_hit}/{ood_tot}",
        "overall_charge_hit_pct": round(100.0 * (in_seed_hit + ood_hit) / n, 2),
        "overall_charge_hit": f"{in_seed_hit + ood_hit}/{n}",
        "unconstrained_viol_pct": round(100.0 * unc_viol / n, 2),
        "constrained_viol_pct": round(100.0 * const_viol / n, 2),
        "conformal_set_viol_pct": round(100.0 * conf_viol / n, 2),
        "temporal_leaks": leaks,
        "abstain_rate_pct": round(100.0 * abstain / n, 2),
        "bns_zero_shot_top3_hit_pct": round(100.0 * zs_hit / max(1, zs_tot), 2),
        "bns_zero_shot_top3_hit": f"{zs_hit}/{zs_tot}",
        "summary_verbatim_grounding_pct": round(100.0 * sum_ok / max(1, sum_tot), 2),
        "summary_verbatim_grounding": f"{sum_ok}/{sum_tot}",
        "verdict_strip_check": f"{v_ok}/{v_tot}",
        "mean_latency_ms": round(sum(lats) / n, 1),
        "p95_latency_ms": round(lat_s[int(0.95 * n) - 1], 1),
        "max_latency_ms": round(max(lats), 1),
        "total_wall_seconds": round(time.perf_counter() - t_wall, 1),
        "per_family_charge_hit": {
            fam: f"{h}/{t} ({100*h/t:.1f}%)" for fam, (h, t) in fam_hits.items()
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("700 MESSY FIR STRESS BENCHMARK SUMMARY")
    print("=" * 72)
    for k, v in summary.items():
        if k != "per_family_charge_hit":
            print(f"  {k:<32}: {v}")
    print("\nPer-Family Charge Hit Rate:")
    for fam, val in summary["per_family_charge_hit"].items():
        print(f"  {fam:<28}: {val}")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
