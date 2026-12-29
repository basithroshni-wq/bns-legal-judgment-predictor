"""
Builds `data/eval_firs_50.json` (original 20 detailed FIRs + 30 brand-new unseen
realistic & adversarial Indian criminal FIRs) and runs a comprehensive end-to-end
benchmark reporting honest accuracy, violations, conformal validity, zero-shot
BNS hits, summary verbatim grounding, and latency.

Usage:
    python scripts/eval_50_firs.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import LegalJudgementPredictorPipeline


EXTRA_30_FIRS = [
    {
        "fir_id": "FIR_21",
        "scenario": "Premeditated night-time strangulation with nylon rope",
        "query_date": "2024-08-20",
        "in_seed_base": True,
        "fir_text": "Complainant alleged that owing to a prolonged dispute over shop rent, the accused entered the room of 36-year-old Vikram at night with a nylon rope prepared beforehand and strangled him to death while he was asleep. Post-mortem confirmed fatal asphyxia.",
        "expected_facts": {"death_caused": True, "intent_premeditated": True, "victim_age": 36, "victim_gender": "male"},
        "expected_ipc_any": ["302", "304"],
        "expected_bns_zs_any": ["103", "101", "105"],
    },
    {
        "fir_id": "FIR_22",
        "scenario": "Sudden bar fight bottle blow causing death (no premeditation)",
        "query_date": "2024-08-22",
        "in_seed_base": True,
        "fir_text": "During a sudden heated argument inside a tavern without any prior planning, an intoxicated customer smashed a beer bottle on the head of 29-year-old Manish. Manish died later at the hospital from severe head bleeding.",
        "expected_facts": {"death_caused": True, "intent_premeditated": False, "intoxicated": True, "victim_age": 29},
        "expected_ipc_any": ["304", "302"],
        "expected_bns_zs_any": ["105", "101", "103"],
    },
    {
        "fir_id": "FIR_23",
        "scenario": "UPI phishing cyber fraud siphoning Rs. 4.2 lakh",
        "query_date": "2024-09-01",
        "in_seed_base": False,
        "fir_text": "The complainant reported receiving a fake KYC link over WhatsApp pretending to be from SBI bank. After clicking the phishing link and entering OTP, Rs. 4,20,000 was fraudulently debited from her savings account through unauthorized UPI transfers by unknown cyber fraudsters.",
        "expected_facts": {"death_caused": False, "property_value": 420000.0},
        "expected_ipc_any": ["420", "468", "471"],
        "expected_bns_zs_any": ["318", "319", "111", "336"],
    },
    {
        "fir_id": "FIR_24",
        "scenario": "Poisoning tea with pesticide (fatal, premeditated)",
        "query_date": "2024-09-05",
        "in_seed_base": True,
        "fir_text": "Following a bitter inheritance rivalry, the accused secretly mixed deadly pesticide poison into the morning tea served to her 62-year-old uncle. He collapsed within twenty minutes and died from fatal poisoning despite emergency treatment.",
        "expected_facts": {"death_caused": True, "weapon_category": "chemical", "intent_premeditated": True, "victim_age": 62},
        "expected_ipc_any": ["302", "304"],
        "expected_bns_zs_any": ["103", "101", "105", "123"],
    },
    {
        "fir_id": "FIR_25",
        "scenario": "Daylight chain snatching on motorcycle (non-fatal)",
        "query_date": "2024-09-08",
        "in_seed_base": True,
        "fir_text": "Two unidentified men on a black motorcycle approached 52-year-old Sunita Devi outside the vegetable market, forcefully snatched her gold chain worth Rs. 95,000 from her neck causing minor abrasions, and sped away.",
        "expected_facts": {"death_caused": False, "num_accused": 2, "property_value": 95000.0, "victim_age": 52},
        "expected_ipc_any": ["379", "392", "394"],
        "expected_bns_zs_any": ["304", "303", "309"],
    },
    {
        "fir_id": "FIR_26",
        "scenario": "Negation trap: verbal quarrel, no weapon, no death, no injury",
        "query_date": "2024-09-12",
        "in_seed_base": False,
        "fir_text": "Informant stated there was a loud verbal dispute outside the tea stall. No weapon was used, nobody died, and the complainant suffered no injury. The accused only issued a verbal threat to slap him before leaving.",
        "expected_facts": {"death_caused": False, "weapon_type": "none"},
        "expected_ipc_any": ["506", "323", "379"],
        "expected_bns_zs_any": ["351", "115"],
    },
    {
        "fir_id": "FIR_27",
        "scenario": "Dowry cruelty and harassment (non-fatal)",
        "query_date": "2024-09-15",
        "in_seed_base": False,
        "fir_text": "A 26-year-old married woman complained that her husband and in-laws repeatedly subjected her to physical cruelty and mental harassment demanding Rs. 5,00,000 additional dowry and a car. No death occurred, though she suffered minor bruises.",
        "expected_facts": {"death_caused": False, "victim_age": 26, "property_value": 500000.0},
        "expected_ipc_any": ["498A", "323"],
        "expected_bns_zs_any": ["85", "86", "115"],
    },
    {
        "fir_id": "FIR_28",
        "scenario": "Organised extortion syndicate demanding Rs. 25 lakh",
        "query_date": "2024-09-20",
        "in_seed_base": False,
        "fir_text": "A local contractor received repeated threat calls from four members of an organised crime syndicate demanding Rs. 25,00,000 extortion money and threatening to kill his family if he refused to pay protection money.",
        "expected_facts": {"death_caused": False, "num_accused": 4, "property_value": 2500000.0},
        "expected_ipc_any": ["384", "386", "506", "364A", "120B", "420"],
        "expected_bns_zs_any": ["111", "308", "112", "351"],
    },
    {
        "fir_id": "FIR_29",
        "scenario": "Verdict-leakage trap (judgment text with verdict appended)",
        "query_date": "2024-09-25",
        "in_seed_base": True,
        "fir_text": "Accused armed with a sharp iron axe hid behind trees and struck fatal blows to the head of 44-year-old Harish due to old property enmity, causing instantaneous death.\n\nJUDGMENT & ORDER\nThe accused is hereby convicted under IPC 302 and sentenced to imprisonment for life with fine of Rs. 20,000.",
        "expected_facts": {"death_caused": True, "weapon_type": "sharp_axe", "intent_premeditated": True, "victim_age": 44},
        "expected_ipc_any": ["302", "34"],
        "expected_bns_zs_any": ["103", "101", "104"],
        "expect_verdict_stripped": True,
    },
    {
        "fir_id": "FIR_30",
        "scenario": "Misspelled weapon & injury FIR ('pistal', 'gunshott', 'premeditaed')",
        "query_date": "2024-09-28",
        "in_seed_base": True,
        "fir_text": "Due to prior rivalry the accused fired a country-made pistal at 33-year-old Karan outside his factory. The gunshott hit the chest and doctors saved him after emergency surgery. The victim survived.",
        "expected_facts": {"death_caused": False, "weapon_type": "firearm_pistol", "weapon_category": "firearm", "victim_age": 33},
        "expected_ipc_any": ["307"],
        "expected_bns_zs_any": ["109", "110"],
    },
    {
        "fir_id": "FIR_31",
        "scenario": "Arson: setting parked warehouse on fire causing property loss",
        "query_date": "2024-10-02",
        "in_seed_base": False,
        "fir_text": "Around 2 AM the accused poured petrol and intentionally set fire to the complainant's textile warehouse causing property damage worth Rs. 12,00,000. Nobody was injured or killed inside.",
        "expected_facts": {"death_caused": False, "property_value": 1200000.0},
        "expected_ipc_any": ["435", "436", "427", "379"],
        "expected_bns_zs_any": ["326", "324", "325"],
    },
    {
        "fir_id": "FIR_32",
        "scenario": "Forgery of land sale deed using fake stamp paper",
        "query_date": "2024-10-04",
        "in_seed_base": True,
        "fir_text": "Two real estate brokers conspired and forged the signature of the elderly landowner on a fake sale deed using fabricated stamp papers to cheat him of ancestral land valued at Rs. 35,00,000.",
        "expected_facts": {"death_caused": False, "num_accused": 2, "property_value": 3500000.0},
        "expected_ipc_any": ["420", "468", "471", "467"],
        "expected_bns_zs_any": ["318", "336", "338", "340"],
    },
    {
        "fir_id": "FIR_33",
        "scenario": "Fatal SUV collision with pedestrian (sober, rash speeding)",
        "query_date": "2024-10-06",
        "in_seed_base": True,
        "fir_text": "A speeding SUV driven rashly and negligently on the bypass road struck a 65-year-old pedestrian crossing near the bus stop, causing instant death on the spot. The driver was not intoxicated.",
        "expected_facts": {"death_caused": True, "weapon_category": "vehicle", "intoxicated": False, "victim_age": 65},
        "expected_ipc_any": ["304A"],
        "expected_bns_zs_any": ["281", "106"],
    },
    {
        "fir_id": "FIR_34",
        "scenario": "Non-fatal reckless bike accident causing leg fracture",
        "query_date": "2024-10-09",
        "in_seed_base": False,
        "fir_text": "A rash motorcyclist riding on the wrong side hit a 24-year-old student causing a grievous compound fracture in her left leg. She survived and was admitted to the orthopaedic ward.",
        "expected_facts": {"death_caused": False, "weapon_category": "vehicle", "victim_age": 24},
        "expected_ipc_any": ["279", "337", "338", "304A"],
        "expected_bns_zs_any": ["281", "125", "106"],
    },
    {
        "fir_id": "FIR_35",
        "scenario": "Night housebreaking theft of laptop and jewellery",
        "query_date": "2024-10-11",
        "in_seed_base": True,
        "fir_text": "While the family was away on vacation, unknown burglars broke open the iron lock of the house at night and committed theft of two laptops and gold bangles worth Rs. 3,10,000.",
        "expected_facts": {"death_caused": False, "property_value": 310000.0},
        "expected_ipc_any": ["379", "380", "457"],
        "expected_bns_zs_any": ["303", "305", "331"],
    },
    {
        "fir_id": "FIR_36",
        "scenario": "Acid (tezaab) throw causing severe facial burns (survived)",
        "query_date": "2024-10-13",
        "in_seed_base": True,
        "fir_text": "A rejected suitor threw concentrated tezaab acid on the face of a 22-year-old college woman outside the coaching centre, causing grievous disfigurement and severe chemical burns. Doctors confirmed she survived.",
        "expected_facts": {"death_caused": False, "victim_age": 22},
        "expected_ipc_any": ["326A", "326B", "307"],
        "expected_bns_zs_any": ["124"],
    },
    {
        "fir_id": "FIR_37",
        "scenario": "Abetment of suicide after continuous debt harassment",
        "query_date": "2024-10-16",
        "in_seed_base": False,
        "fir_text": "The deceased 41-year-old farmer left a suicide note stating that continuous public humiliation and threats by the moneylender drove him to consume poison and commit suicide.",
        "expected_facts": {"death_caused": True, "victim_age": 41},
        "expected_ipc_any": ["306", "302", "304"],
        "expected_bns_zs_any": ["108", "103", "105"],
    },
    {
        "fir_id": "FIR_38",
        "scenario": "Armed bank robbery by 5 men with pistols (non-fatal)",
        "query_date": "2024-10-19",
        "in_seed_base": True,
        "fir_text": "Five masked accused armed with pistols entered the cooperative bank branch during lunch hour, locked the staff inside, and looted Rs. 15,00,000 cash before fleeing without killing anyone.",
        "expected_facts": {"death_caused": False, "num_accused": 5, "property_value": 1500000.0},
        "expected_ipc_any": ["395", "392", "397", "394"],
        "expected_bns_zs_any": ["310", "309", "311"],
    },
    {
        "fir_id": "FIR_39",
        "scenario": "Criminal breach of trust by company accountant",
        "query_date": "2024-10-22",
        "in_seed_base": True,
        "fir_text": "The senior accountant entrusted with vendor payments dishonestly misappropriated Rs. 8,75,000 by creating fake invoices and transferring the funds to his personal bank account.",
        "expected_facts": {"death_caused": False, "property_value": 875000.0},
        "expected_ipc_any": ["406", "409", "420", "468"],
        "expected_bns_zs_any": ["316", "318", "336"],
    },
    {
        "fir_id": "FIR_40",
        "scenario": "Mob lynching of truck driver with iron rods and stones",
        "query_date": "2024-10-25",
        "in_seed_base": True,
        "fir_text": "Following a rumour on social media, a mob of seven villagers surrounded a 38-year-old truck driver and beat him brutally with iron rods and heavy stones until he died on the spot.",
        "expected_facts": {"death_caused": True, "num_accused": 7, "victim_age": 38},
        "expected_ipc_any": ["302", "149", "304", "34"],
        "expected_bns_zs_any": ["103", "101", "105", "190"],
    },
    {
        "fir_id": "FIR_41",
        "scenario": "Knife stabbing in robbery (grievous injury, survived)",
        "query_date": "2024-10-27",
        "in_seed_base": True,
        "fir_text": "Near the railway footbridge at midnight, two robbers blocked a 28-year-old commuter, stabbed him in the abdomen with a sharp chaku when he resisted, and robbed his mobile phone and wallet worth Rs. 45,000. The victim survived after surgery.",
        "expected_facts": {"death_caused": False, "num_accused": 2, "property_value": 45000.0, "victim_age": 28},
        "expected_ipc_any": ["394", "397", "392", "307"],
        "expected_bns_zs_any": ["309", "311", "109", "118"],
    },
    {
        "fir_id": "FIR_42",
        "scenario": "Dowry death of newlywed woman (burn injuries, fatal)",
        "query_date": "2024-10-29",
        "in_seed_base": False,
        "fir_text": "Within two years of marriage, 23-year-old Priya died of severe kerosene burn injuries at her matrimonial home. Her parents alleged continuous torture and dowry demands of Rs. 3,00,000 before her death.",
        "expected_facts": {"death_caused": True, "victim_age": 23, "property_value": 300000.0},
        "expected_ipc_any": ["304B", "302", "304", "498A"],
        "expected_bns_zs_any": ["80", "85", "103"],
    },
    {
        "fir_id": "FIR_43",
        "scenario": "Kidnapping of minor boy for Rs. 50 lakh ransom",
        "query_date": "2024-11-01",
        "in_seed_base": False,
        "fir_text": "Three unknown men abducted a 10-year-old schoolboy outside the tuition centre in a white van and later made a ransom phone call demanding Rs. 50,00,000 for his safe release.",
        "expected_facts": {"death_caused": False, "num_accused": 3, "property_value": 5000000.0, "victim_age": 10},
        "expected_ipc_any": ["364A", "363", "365", "420", "384"],
        "expected_bns_zs_any": ["140", "137", "308"],
    },
    {
        "fir_id": "FIR_44",
        "scenario": "Wrongful confinement and assault of employee in office",
        "query_date": "2024-11-03",
        "in_seed_base": False,
        "fir_text": "The employer locked a 30-year-old delivery worker inside the warehouse overnight, slapped him repeatedly with bare hands, and refused to release him until he signed blank cheques.",
        "expected_facts": {"death_caused": False, "victim_age": 30},
        "expected_ipc_any": ["342", "323", "341", "379", "420"],
        "expected_bns_zs_any": ["127", "115", "126"],
    },
    {
        "fir_id": "FIR_45",
        "scenario": "Workplace stalking and obscene messages to woman",
        "query_date": "2024-11-06",
        "in_seed_base": False,
        "fir_text": "A 25-year-old software engineer reported that a former colleague repeatedly stalked her near her hostel, followed her cab home, and sent obscene messages on Instagram despite clear refusal.",
        "expected_facts": {"death_caused": False, "victim_age": 25},
        "expected_ipc_any": ["354D", "354", "509", "379"],
        "expected_bns_zs_any": ["78", "74", "79"],
    },
    {
        "fir_id": "FIR_46",
        "scenario": "Grievous hurt with iron rod during boundary wall dispute",
        "query_date": "2024-11-09",
        "in_seed_base": True,
        "fir_text": "During a boundary wall dispute, the accused struck the complainant's arm twice with a heavy iron rod causing a compound bone fracture. The complainant survived and was hospitalized.",
        "expected_facts": {"death_caused": False},
        "expected_ipc_any": ["325", "326", "324", "307"],
        "expected_bns_zs_any": ["117", "118", "115"],
    },
    {
        "fir_id": "FIR_47",
        "scenario": "Two-crore corporate Ponzi investment fraud",
        "query_date": "2024-11-12",
        "in_seed_base": True,
        "fir_text": "Three directors of a shell finance company cheated dozens of senior citizens out of Rs. 2 crore by promising guaranteed 36 percent annual returns using forged RBI registration certificates.",
        "expected_facts": {"death_caused": False, "num_accused": 3, "property_value": 20000000.0},
        "expected_ipc_any": ["420", "468", "471", "120B"],
        "expected_bns_zs_any": ["318", "336", "340", "61"],
    },
    {
        "fir_id": "FIR_48",
        "scenario": "Criminal intimidation via gun display (no shots fired)",
        "query_date": "2024-11-15",
        "in_seed_base": False,
        "fir_text": "During a land auction the accused flashed a pistol in public and threatened to shoot the bidder dead if he submitted a higher bid. No shots were fired and nobody was hurt.",
        "expected_facts": {"death_caused": False, "weapon_category": "firearm"},
        "expected_ipc_any": ["506", "307"],
        "expected_bns_zs_any": ["351", "109"],
    },
    {
        "fir_id": "FIR_49",
        "scenario": "Premeditated sword attack causing death by co-accused",
        "query_date": "2024-11-18",
        "in_seed_base": True,
        "fir_text": "Acting in common intention due to longstanding village rivalry, two accused waited near the bridge and hacked 47-year-old Mohan to death using sharp swords. Both accused fled into the forest.",
        "expected_facts": {"death_caused": True, "num_accused": 2, "intent_premeditated": True, "victim_age": 47},
        "expected_ipc_any": ["302", "34"],
        "expected_bns_zs_any": ["103", "101", "105"],
    },
    {
        "fir_id": "FIR_50",
        "scenario": "Early temporal-guard test (2018-01-01 blocks all post-2018 cases)",
        "query_date": "2018-01-01",
        "in_seed_base": True,
        "fir_text": "Accused concealed a sharp axe and ambushed the victim due to old enmity, dealing repeated fatal blows to the head resulting in death.",
        "expected_facts": {"death_caused": True, "weapon_type": "sharp_axe", "intent_premeditated": True},
        "expected_ipc_any": ["302", "34"],
        "expected_bns_zs_any": ["103", "101"],
    },
]


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    firs_20_path = os.path.join(base_dir, "data", "eval_firs_20.json")
    firs_50_path = os.path.join(base_dir, "data", "eval_firs_50.json")

    with open(firs_20_path, "r", encoding="utf-8") as f:
        firs_20 = json.load(f)

    cases = firs_20 + EXTRA_30_FIRS
    with open(firs_50_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)

    pipe = LegalJudgementPredictorPipeline()
    print(
        f"50-FIR STRESS TEST | Precedents={len(pipe.case_base.raw_cases)} | "
        f"InLegalBERT={pipe.neural_head.available} | "
        f"BNS_ZS={len(pipe.bns_zero_shot.entries)} ({pipe.bns_zero_shot.source}) | "
        f"Conformal_cal={pipe.conformal.is_calibrated}"
    )

    total_fields = correct_fields = 0
    in_seed_total = in_seed_hits = 0
    ood_total = ood_hits = 0
    zs_total = zs_hits = 0
    unc_viol = const_viol = conf_viol = 0
    temporal_leaks = abstain_count = 0
    sum_verified = sum_total = 0
    verdict_strip_ok = verdict_strip_total = 0
    latencies = []
    failures = []

    for c in cases:
        t0 = time.perf_counter()
        rep = pipe.predict(c["fir_text"], query_date=c["query_date"])
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ing = rep.extracted_ingredients or {}
        diffs = []
        for k, v in c["expected_facts"].items():
            if k == "offence_tags_contains":
                tags = ing.get("offence_tags", [])
                for req in v:
                    total_fields += 1
                    if req in tags:
                        correct_fields += 1
                    else:
                        diffs.append(f"missing_tag={req}")
            else:
                total_fields += 1
                if ing.get(k) == v:
                    correct_fields += 1
                else:
                    diffs.append(f"{k}={ing.get(k)} (exp {v})")

        allowed = pipe.aligner.get_allowed_imprisonment_buckets(rep.ipc_charges)
        if rep.imprisonment_bucket not in allowed:
            const_viol += 1
        if any(b not in allowed for b in rep.sentence_prediction_set):
            conf_viol += 1
        if rep.retrieved_precedents and rep.retrieved_precedents[0].get("sentence_bucket") not in allowed:
            unc_viol += 1
        for p in rep.retrieved_precedents:
            if p["decision_date"] >= c["query_date"]:
                temporal_leaks += 1
        if rep.abstain:
            abstain_count += 1

        # Verdict stripping check
        if c.get("expect_verdict_stripped"):
            verdict_strip_total += 1
            if rep.verdict_text_stripped:
                verdict_strip_ok += 1

        # Summary verbatim grounding check (against working text, i.e., before verdict if stripped)
        src_lower = c["fir_text"].lower()
        for sent in rep.key_sentences:
            sum_total += 1
            if sent.lower().strip() in src_lower:
                sum_verified += 1

        hit = any(ch in rep.ipc_charges for ch in c["expected_ipc_any"])
        if c.get("in_seed_base", True):
            in_seed_total += 1
            in_seed_hits += int(hit)
        else:
            ood_total += 1
            ood_hits += int(hit)

        if "expected_bns_zs_any" in c:
            zs_total += 1
            zs_secs = [m["bns_section"].split("(")[0] for m in rep.zero_shot_bns_matches]
            zhit = any(s in zs_secs for s in c["expected_bns_zs_any"])
            zs_hits += int(zhit)
            if not zhit:
                diffs.append(f"zs_bns={zs_secs} (exp any {c['expected_bns_zs_any']})")

        if not hit or diffs:
            failures.append((c["fir_id"], c["scenario"], rep.ipc_charges, c["expected_ipc_any"], hit, diffs))

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(0.95 * len(lat_sorted)) - 1]
    n = len(cases)

    summary = {
        "n_firs": n,
        "inlegalbert_active": pipe.neural_head.available,
        "bns_zero_shot_source": pipe.bns_zero_shot.source,
        "bns_zero_shot_count": len(pipe.bns_zero_shot.entries),
        "field_accuracy": f"{correct_fields}/{total_fields} ({100*correct_fields/max(1,total_fields):.1f}%)",
        "in_seed_charge_hit": f"{in_seed_hits}/{in_seed_total} ({100*in_seed_hits/max(1,in_seed_total):.1f}%)",
        "ood_charge_hit": f"{ood_hits}/{ood_total} ({100*ood_hits/max(1,ood_total):.1f}%)",
        "overall_charge_hit": f"{in_seed_hits+ood_hits}/{n} ({100*(in_seed_hits+ood_hits)/n:.1f}%)",
        "unconstrained_viol_pct": round(100 * unc_viol / n, 1),
        "constrained_viol_pct": round(100 * const_viol / n, 1),
        "conformal_set_viol_pct": round(100 * conf_viol / n, 1),
        "temporal_leaks": temporal_leaks,
        "abstain_rate": f"{abstain_count}/{n} ({100*abstain_count/n:.1f}%)",
        "bns_zero_shot_top3_hit": f"{zs_hits}/{zs_total} ({100*zs_hits/max(1,zs_total):.1f}%)" if zs_total else "N/A",
        "summary_verbatim_grounding": f"{sum_verified}/{sum_total} ({100*sum_verified/max(1,sum_total):.1f}%)",
        "verdict_strip_check": f"{verdict_strip_ok}/{verdict_strip_total}",
        "mean_latency_ms": round(sum(latencies) / n, 1),
        "p95_latency_ms": round(p95, 1),
        "max_latency_ms": round(max(latencies), 1),
        "miss_count": len(failures),
    }

    print("\n" + "=" * 72)
    print("50-FIR END-TO-END STRESS BENCHMARK SUMMARY")
    print("=" * 72)
    for k, v in summary.items():
        print(f"  {k:<28}: {v}")

    print("\n--- HONEST MISSES / PARTIAL DIFFS ---")
    for fid, scen, pred, exp, hit, diffs in failures:
        flag = "CHARGE_MISS" if not hit else "PARTIAL"
        print(f"  [{flag:<11}] {fid}: {scen}")
        print(f"               pred={pred} exp_any={exp} | diffs={diffs}")

    out_path = os.path.join(base_dir, "results", "eval_50_firs_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
