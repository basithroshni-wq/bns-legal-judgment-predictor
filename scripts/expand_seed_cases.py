"""
Expands `data/seed_cases.json` from 30 -> 50 balanced illustrative precedents,
strictly dated pre-2024 (2015-2023) and validated against `data/ipc_bns_mapping.json`.
Idempotent: running again does not duplicate existing `case_id` records.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.ipc_bns_aligner import IPC_BNS_Aligner
from src.stage1_understanding.extractor import IngredientExtractor


NEW_20_SEEDS = [
    ("CASE_2019_HC_401", "2019-03-14", "State of Gujarat v. Bharat Patel (Illustrative Seed)",
     "Accused poured petrol and intentionally set fire to a parked textile warehouse at night causing property loss worth Rs. 10,00,000. Nobody was injured or killed inside.",
     ["435", "425"], "3_7", 4, "50k_plus", "Magistrate"),
    ("CASE_2020_HC_402", "2020-07-22", "State of Maharashtra v. Rohit Sawant (Illustrative Seed)",
     "Accused poured kerosene and set ablaze a neighbouring wooden shop following a business quarrel causing heavy property damage worth Rs. 6,00,000 without hurting anyone.",
     ["435", "425"], "1_3", 2, "50k_plus", "Magistrate"),
    ("CASE_2021_MC_403", "2021-01-19", "State of Karnataka v. Arjun Gowda (Illustrative Seed)",
     "A rash motorcyclist riding on the wrong side of the public road hit a 22-year-old student causing a grievous compound fracture in her leg. She survived and was admitted to hospital.",
     ["279", "338"], "1_3", 2, "10k_50k", "Magistrate"),
    ("CASE_2022_MC_404", "2022-04-08", "State of Kerala v. Nikhil Nair (Illustrative Seed)",
     "A speeding car driven negligently jumped the signal on a public road and struck a cyclist causing simple hurt and minor bruises. The cyclist survived.",
     ["279", "337"], "under_1", 0, "under_10k", "Magistrate"),
    ("CASE_2018_SC_405", "2018-09-25", "State of Bihar v. Sanjay Yadav (Illustrative Seed)",
     "Within two years of marriage, a 23-year-old married woman died of severe kerosene burn injuries at her matrimonial home following continuous torture and dowry demands of Rs. 3,00,000.",
     ["304B", "498A"], "10_plus", 10, "10k_50k", "Sessions"),
    ("CASE_2019_HC_406", "2019-11-12", "State of Haryana v. Kapil Sharma (Illustrative Seed)",
     "A 25-year-old married woman reported repeated cruelty and mental harassment by her husband and in-laws demanding Rs. 5,00,000 additional dowry. She suffered minor bruises only; no death occurred.",
     ["498A", "323"], "1_3", 2, "10k_50k", "Magistrate"),
    ("CASE_2021_MC_407", "2021-06-30", "State of Delhi v. Sameer Khan (Illustrative Seed)",
     "A former colleague repeatedly stalked a 24-year-old software engineer near her hostel, followed her cab home, and sent obscene messages despite clear refusal.",
     ["354D"], "1_3", 2, "under_10k", "Magistrate"),
    ("CASE_2020_MC_408", "2020-10-05", "State of Punjab v. Gurpreet Singh (Illustrative Seed)",
     "Accused groped and assaulted a woman inside a crowded bus with intent to outrage her modesty. No weapon was used and no injury occurred.",
     ["354"], "1_3", 2, "10k_50k", "Magistrate"),
    ("CASE_2022_HC_409", "2022-02-17", "State of Rajasthan v. Vikram Rathore (Illustrative Seed)",
     "Members of an organised crime syndicate made repeated threat calls to a contractor demanding Rs. 20,00,000 extortion money and threatening to harm his family.",
     ["384", "506"], "1_3", 3, "50k_plus", "Magistrate"),
    ("CASE_2017_SC_410", "2017-08-19", "State of U.P. v. Dharmendra Kumar (Illustrative Seed)",
     "Three unknown men abducted a 9-year-old boy in a white van outside school and made a ransom phone call demanding Rs. 40,00,000 for his safe release.",
     ["364A", "363"], "life", 20, "50k_plus", "Sessions"),
    ("CASE_2019_MC_411", "2019-05-03", "State of Tamil Nadu v. Karthik Raj (Illustrative Seed)",
     "An employer locked a 30-year-old worker inside a warehouse overnight, slapped him repeatedly with bare hands, and wrongfully confined him until he signed blank cheques.",
     ["342", "323"], "under_1", 1, "under_10k", "Magistrate"),
    ("CASE_2020_MC_412", "2020-12-14", "State of Madhya Pradesh v. Anil Tiwari (Illustrative Seed)",
     "During a loud verbal dispute outside a tea stall with no weapon used and no death or injury, the accused issued verbal threats to slap the complainant and intimidated him.",
     ["506", "503"], "under_1", 1, "under_10k", "Magistrate"),
    ("CASE_2021_MC_413", "2021-09-09", "State of West Bengal v. Subham Das (Illustrative Seed)",
     "Accused published false defamatory posts on social media damaging the reputation of a local doctor with no weapon or physical injury.",
     ["499"], "under_1", 1, "under_10k", "Magistrate"),
    ("CASE_2022_HC_414", "2022-08-22", "State of Telangana v. Srinivas Reddy (Illustrative Seed)",
     "Cyber fraudsters sent a fake KYC phishing link over WhatsApp posing as a bank officer and fraudulently siphoned Rs. 4,00,000 through unauthorized UPI transfers.",
     ["420", "406"], "3_7", 4, "50k_plus", "Magistrate"),
    ("CASE_2018_MC_415", "2018-03-11", "State of Odisha v. Manoj Panda (Illustrative Seed)",
     "During a neighbourly quarrel without any weapon, the accused slapped and punched the complainant causing simple hurt and minor swelling. No death occurred.",
     ["323"], "under_1", 1, "under_10k", "Magistrate"),
    ("CASE_2020_HC_416", "2020-01-27", "State of Assam v. Rajib Baruah (Illustrative Seed)",
     "During a boundary dispute, the accused struck the complainant's arm twice with a heavy iron rod causing a compound bone fracture. The complainant survived.",
     ["325", "324"], "3_7", 5, "10k_50k", "Magistrate"),
    ("CASE_2019_HC_417", "2019-06-18", "State of Jharkhand v. Pappu Oraon (Illustrative Seed)",
     "Two armed accused assaulted a shopkeeper with a sharp knife inflicting deep penetrating cuts on his chest and arms. The victim survived after hospitalization.",
     ["326", "324"], "10_plus", 10, "10k_50k", "Magistrate"),
    ("CASE_2021_MC_418", "2021-11-04", "State of Andhra Pradesh v. Ravi Teja (Illustrative Seed)",
     "An employee entrusted with office funds dishonestly misappropriated Rs. 2,50,000 cash for personal gambling expenses.",
     ["403", "406"], "1_3", 2, "50k_plus", "Magistrate"),
    ("CASE_2022_HC_419", "2022-05-15", "State of Uttar Pradesh v. Nadeem Ali (Illustrative Seed)",
     "Unknown burglars broke open the locked iron gate of a residence at night and committed theft of laptops and gold bangles worth Rs. 3,00,000. Nobody was hurt.",
     ["380", "379"], "3_7", 4, "10k_50k", "Magistrate"),
    ("CASE_2023_MC_420", "2023-03-07", "State of Maharashtra v. Pranav Joshi (Illustrative Seed)",
     "A speeding truck driven rashly and negligently struck a sober pedestrian crossing the bypass road, causing instantaneous death on the spot. Driver was not intoxicated.",
     ["304A"], "1_3", 2, "10k_50k", "Magistrate"),
]


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seed_path = os.path.join(base_dir, "data", "seed_cases.json")
    with open(seed_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    existing_ids = {c["case_id"] for c in cases}
    aligner = IPC_BNS_Aligner()
    ext = IngredientExtractor()

    added = 0
    for cid, ddate, title, facts, ipc_list, bucket, years, fine_b, court in NEW_20_SEEDS:
        if cid in existing_ids:
            continue
        bns_list = []
        for ipc in ipc_list:
            stat = aligner.get_by_ipc(ipc)
            assert stat is not None, f"IPC {ipc} missing from mapping!"
            bns_list.append(stat.bns)
        allowed = aligner.get_allowed_imprisonment_buckets(ipc_list)
        assert bucket in allowed, f"{cid}: bucket {bucket} not in allowed {allowed} for {ipc_list}"

        ing = ext.extract(facts).model_dump()
        ing.pop("evidence_spans", None)
        ing.pop("extraction_confidence", None)

        primary_stat = aligner.get_by_ipc(ipc_list[0])
        cases.append({
            "case_id": cid,
            "source": "illustrative_seed",
            "title": title,
            "decision_date": ddate,
            "facts_text": facts,
            "ingredients": ing,
            "ground_truth": {
                "ipc_charges": ipc_list,
                "bns_charges": bns_list,
                "imprisonment_bucket": bucket,
                "imprisonment_years": years,
                "fine_bucket": fine_b,
                "bailable": bool(primary_stat.bailable),
                "cognizable": bool(primary_stat.cognizable),
                "court_tier": court,
            },
        })
        added += 1

    with open(seed_path, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    print(f"Added {added} curated precedents -> total {len(cases)} cases in {seed_path}")


if __name__ == "__main__":
    main()
