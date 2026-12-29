"""
Generates 6 clean, realistic Indian Police Station-style FIR PDFs inside `demo_pdfs/`
for live drag-and-drop demos during M.Tech presentations and vivas.

Uses `pymupdf` (`fitz`) — already in `requirements.txt`, zero extra dependencies.

Usage:
    python scripts/generate_demo_pdfs.py
"""
import os
import pymupdf as fitz


DEMO_FIRS = [
    {
        "filename": "01_premeditated_farsa_murder.pdf",
        "station": "P.S. Kotwali, District Lucknow (U.P.)",
        "fir_no": "FIR No. 412/2024",
        "date": "12-08-2024",
        "complainant": "Rameshwar Prasad s/o Late Shiv Shankar",
        "subject": "Premeditated Ambush Murder with Sharp Farsa (IPC 302 / BNS 103(1))",
        "body": (
            "Sir,\n\n"
            "It is respectfully submitted that on 12.08.2024 at about 06:15 AM, owing to old enmity "
            "over ancestral agricultural land, three accused namely A1 Mahesh, A2 Suresh and A3 Vinod "
            "waited in ambush behind thick bushes near the tube-well on the village boundary.\n\n"
            "As soon as my 48-year-old brother Devendra arrived on foot to inspect the crop, A1 pulled "
            "out a sharp iron farsa concealed beneath his shawl and struck repeated fatal blows to the "
            "head and neck of Devendra. My brother collapsed immediately and lost his life on the spot "
            "due to severe craniocerebral damage and profuse bleeding.\n\n"
            "It is requested that a First Information Report be registered and strict legal action be "
            "taken against the accused persons."
        ),
    },
    {
        "filename": "02_sudden_quarrel_lathi_homicide.pdf",
        "station": "P.S. Sadar, District Karnal (Haryana)",
        "fir_no": "FIR No. 187/2024",
        "date": "02-09-2024",
        "complainant": "Mahendra Singh s/o Baldev Singh",
        "subject": "Sudden Quarrel Culpable Homicide with Wooden Lathi (IPC 304 / BNS 105)",
        "body": (
            "Sir,\n\n"
            "I hereby report that on 01.09.2024 around 07:30 PM, a sudden heated quarrel broke out "
            "between two neighbouring farmers over parking a tractor near the common gate. In the heat "
            "of passion and without premeditation or any prior planning, the accused picked up a bamboo "
            "danda (wooden lathi) lying beside the drain and delivered a single blow to the forehead of "
            "39-year-old Rajesh Kumar.\n\n"
            "The injured man was immediately rushed to the District Hospital by villagers, where he "
            "expired three hours later due to intracranial haemorrhage. Please register the case and "
            "investigate accordingly."
        ),
    },
    {
        "filename": "03_attempt_murder_desi_katta_survived.pdf",
        "station": "P.S. Civil Lines, District Kanpur (U.P.)",
        "fir_no": "FIR No. 256/2024",
        "date": "10-09-2024",
        "complainant": "Ajay Verma s/o Ashok Verma",
        "subject": "Attempt to Murder with Country-Made Pistol - Victim Survived (IPC 307 / BNS 109)",
        "body": (
            "Sir,\n\n"
            "I, Ajay Verma aged 31 years, submit that following a commercial business rivalry, the "
            "accused chased me near the railway crossing on 09.09.2024 at about 08:40 PM and opened fire "
            "twice using an unlicensed desi katta (country-made pistol).\n\n"
            "One bullet grazed my left chest and punctured the upper shoulder. Passersby rushed me to "
            "the Trauma Centre where emergency surgery saved my life. Doctors have certified that the "
            "victim survived and is now out of danger. Nobody died in the incident.\n\n"
            "Kindly register an FIR and apprehend the assailant."
        ),
    },
    {
        "filename": "04_fatal_drunk_rash_driving.pdf",
        "station": "P.S. Panjagutta, Hyderabad (Telangana)",
        "fir_no": "FIR No. 519/2024",
        "date": "18-09-2024",
        "complainant": "SI Srinivas Rao, Traffic Police",
        "subject": "Fatal Rash & Negligent Driving Under Intoxication (IPC 304A / BNS 106(1))",
        "body": (
            "Sir,\n\n"
            "At around 11:40 PM on 17.09.2024, a speeding heavy SUV driven rashly and negligently on "
            "the wrong side of Outer Ring Road jumped the red traffic signal and rammed into a "
            "stationary motorcycle.\n\n"
            "The 27-year-old rider Deepak suffered fatal impact trauma and died instantaneously on the "
            "spot. Breathalyzer testing at the scene confirmed alcohol intoxication by the driver, who "
            "admitted guilt before the responding patrol team. The vehicle has been seized for mechanical "
            "inspection."
        ),
    },
    {
        "filename": "05_upi_phishing_cyber_fraud_forged_docs.pdf",
        "station": "Cyber Crime P.S., Bengaluru (Karnataka)",
        "fir_no": "FIR No. 084/2024",
        "date": "29-09-2024",
        "complainant": "Ananya Sharma d/o Rajesh Sharma",
        "subject": "Online UPI Phishing Scam & Forged Appointment Letters (IPC 420 / 468 / 471)",
        "body": (
            "Sir,\n\n"
            "I wish to report an online financial fraud and forgery syndicate. On 25.09.2024, I received "
            "a WhatsApp message containing a fake KYC verification link and forged recruitment joining "
            "letters bearing a fake company seal and forged signature.\n\n"
            "After clicking the phishing link and transferring security deposits via UPI, a total of "
            "Rs. 4,20,000/- was fraudulently siphoned from my savings account. No weapon was used, nobody "
            "was injured, and no death occurred. Transaction screenshots and forged PDFs are enclosed."
        ),
    },
    {
        "filename": "06_judgment_with_verdict_leakage_trap.pdf",
        "station": "Sessions Court Record Excerpt (Demo Leakage Guard)",
        "fir_no": "Case Ref. SC-709/2024",
        "date": "25-09-2024",
        "complainant": "State v. Harish & Anr.",
        "subject": "Demo: Pre-Verdict Facts + Appended Verdict (Automatic Leakage Stripping)",
        "body": (
            "PROSECUTION FACTS:\n"
            "Due to longstanding ancestral property enmity, the accused armed with a sharp iron axe "
            "hid behind trees near the farm boundary on 19.09.2024 and struck repeated fatal blows to "
            "the head of 44-year-old Harish, causing instantaneous death from craniocerebral damage.\n\n"
            "JUDGMENT & ORDER\n"
            "After hearing both sides and evaluating eyewitness testimony, the accused is hereby "
            "convicted under IPC 302 and sentenced to undergo imprisonment for life along with a fine "
            "of Rs. 20,000/-. Appeal period notified."
        ),
    },
]


def render_pdf(entry: dict, out_path: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    margin_x = 52
    y = 54

    # Header banner
    page.draw_rect(fitz.Rect(margin_x - 8, y - 10, 595 - margin_x + 8, y + 52), color=(0.12, 0.25, 0.45), fill=(0.93, 0.96, 1.0), width=1.2)
    page.insert_text((margin_x, y + 10), "FIRST INFORMATION REPORT  (DEMO / ACADEMIC PRESENTATION COPY)", fontsize=10.5, fontname="helv", color=(0.08, 0.20, 0.40))
    page.insert_text((margin_x, y + 28), f"{entry['station']}    |    {entry['fir_no']}    |    Date: {entry['date']}", fontsize=9.2, fontname="helv", color=(0.15, 0.15, 0.15))
    page.insert_text((margin_x, y + 43), f"Complainant / Title: {entry['complainant']}", fontsize=9.0, fontname="helv", color=(0.25, 0.25, 0.25))
    y += 80

    # Subject bar
    page.insert_text((margin_x, y), "Subject:", fontsize=10, fontname="helv", color=(0.08, 0.20, 0.40))
    page.insert_text((margin_x + 48, y), entry["subject"], fontsize=10, fontname="helv", color=(0.05, 0.05, 0.05))
    y += 14
    page.draw_line((margin_x, y), (595 - margin_x, y), color=(0.7, 0.7, 0.7), width=0.8)
    y += 22

    # Body textbox
    rect = fitz.Rect(margin_x, y, 595 - margin_x, 760)
    page.insert_textbox(rect, entry["body"], fontsize=11, fontname="helv", lineheight=1.45, color=(0.1, 0.1, 0.1))

    # Footer disclaimer
    page.draw_line((margin_x, 785), (595 - margin_x, 785), color=(0.8, 0.8, 0.8), width=0.6)
    page.insert_text(
        (margin_x, 802),
        "Synthetic academic demonstration FIR generated for M.Tech project presentation — BNS Legal Judgment Predictor.",
        fontsize=8,
        fontname="helv",
        color=(0.45, 0.45, 0.45),
    )

    doc.save(out_path)
    doc.close()


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "demo_pdfs")
    os.makedirs(out_dir, exist_ok=True)
    for entry in DEMO_FIRS:
        out_path = os.path.join(out_dir, entry["filename"])
        render_pdf(entry, out_path)
        print(f"Created {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
