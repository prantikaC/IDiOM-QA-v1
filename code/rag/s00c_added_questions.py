"""batch3_added: 21 questions added by the user on 2026-12-16 (11 hard answerable H-01..H-11, 10 hard
unanswerable U-01..U-10), copied as given. Flags:
  date_asked_default: no date given; set to 2026-12-16 so every OM is retrievable.
  gold_missing / gold_partial: gold answer left blank or incomplete by the user; fill before judging.
  2026-12-16 later: golds of H-01/02/03/05/11 drafted from the OMs; H-03 and H-11 reworded to match the evidence;
  H-04 gold rewritten to the corpus cancellation notice scan0005 (the user's WhatsApp notice is not in the corpus).
Unanswerable gold = refusal plus the user's 'why unanswerable' note. Evidence pages = all pages of the named OMs.
"""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
pages = [json.loads(l) for l in open(ROOT / "work/pages.jsonl")]
info = {}
for p in pages:
    i = info.setdefault(p["om"], {"pdf": p["pdf"], "issue_date": p.get("issue_date") or "", "n": 0})
    i["n"] = max(i["n"], p["page"])
DEF = "2026-12-16"

def ev(*oms):
    return [{"om": o, "pdf": info[o]["pdf"], "issue_date": info[o]["issue_date"], "pages": list(range(1, info[o]["n"] + 1))}
            for o in oms if o in info]

H = [
 ("H-01", "What is the mean time between the date of issue of advertisement and the interview date in Dr. Paltu Dhal's projects at JU?",
  "The mean gap is 20 days. Dr. Paltu Kumar Dhal has two notices at JU: the ICMR-funded project notice was issued on 27.02.2025 with the walk-in interview on 20.03.2025 (21 days), and the WBDST (DSTBT, Govt. of West Bengal)-funded AGPS-IMO project notice was issued on 17.04.2025 with the interview on 06.05.2025 (19 days).",
  None, ["fscan0015", "scan0021"], ["date_asked_default", "gold_drafted_2026_12_16"]),
 ("H-02", "How many project positions have been published by Dr. Paltu Kumar Dhal between 2024 and 2026?",
  "Two positions: one Project Research Scientist-I (Non-Medical) in the ICMR-funded project on the metal-induced environmental antimicrobial resistome (notice dated 27.02.2025), and one Junior Research Fellow in the WBDST (DSTBT, Govt. of West Bengal)-funded AGPS-IMO project (notice dated 17.04.2025).",
  None, ["fscan0015", "scan0021"], ["date_asked_default", "gold_drafted_2026_12_16"]),
 ("H-03", "Have professors at IACS advertised positions in industry-funded projects?",
  "Yes. Prof. Suhrit Ghosh (School of Applied and Interdisciplinary Sciences) advertised a Research Associate post in the industrial project WACKER-IACS 2021/04 funded by Wacker Metroark Chemical Pvt. Ltd. (Adv. SG/SAIS/018 dated 26.03.2021 and Adv. SG/SAIS/017 dated 15.03.2022), and Prof. Asim Bhaumik (School of Materials Sciences) advertised a Research Associate (RA-I) post in a project sponsored by Greenitio Pte Ltd, Singapore (Advt. SMS/AB/024 dated 10.12.2021).",
  None, ["Rac_22-03-239117", "Rac_23-06-237657", "Rac_21-03-236581"], ["date_asked_default", "gold_drafted_2026_12_16", "question_reworded_2026_12_16"]),
 ("H-04", "I think there are instances of interview dates at JU being cancelled even one day before the interview. Can you find any?",
  "Yes. By a notice dated 12.02.2025, Jadavpur University cancelled until further notice the walk-in interview scheduled for 13 February 2025 at 3.00 PM for one Junior Research Fellow in the DBT-sponsored scheme on post-transcriptional regulation of SKS1 mRNA in Saccharomyces cerevisiae (BT/PR52607/BSA/33/151/2024) under Prof. Biswadip Das, Department of Life Science and Biotechnology, because the Government of West Bengal suddenly declared 13 February 2025 a public holiday.",
  "2025-05-05", ["scan0005"], ["gold_rewritten_2026_12_16_original_evidence_not_in_corpus"]),
 ("H-05", "Who are the main sponsoring agencies for extramural projects in computer science at JU and IACS?",
  "At JU, projects in the Department of Computer Science and Engineering are funded by SERB (Prof. Subhadip Basu, 4dSpAn), CSIR-ASPIRE (Prof. Sarbani Roy, AI techniques for air pollutants and climatic factors) and DRDO (Dr. Dipankar Das, claim detection and verification using deep NLP). At IACS, the School of Mathematical and Computational Sciences has a SERB-sponsored project (Dr. Debarshi Kumar Sanyal, extraction, organization and query of scholarly information).",
  None, ["4D analysis of dendritic spine plasticity from high-resolution microscopic images", "Developing AI Techniques to stud Climate Factors", "scan0003-1", "notice_22-05-244773"], ["date_asked_default", "gold_drafted_2026_12_16"]),
 ("H-06", "One of my friends thought of teaching as a guest faculty for Economics Minor to Science UG students at JU. What's the average honorarium over a semester? I think there'll be around 50 lectures in the whole semester.",
  "Rs. 500*50 = Rs. 25000", "2025-02-08", ["IMG-20250206-WA0006"], []),
 ("H-07", "I think I had seen project positions in the ETCE department at JU in 2025 that allowed candidates with BE in CSE/IT BE to apply. Is it true?", "True", None, ["scan0031"], ["date_asked_default"]),
 ("H-08", "Is there any open position in any RESPOND project at JU?",
  "Yes. Jadavpur University has advertised one Junior Research Fellow (JRF) position funded by the RESPOND project “Development of Combustion Instability Model for LOX-Methane Engine\". The selected JRF will work under the supervision of Prof. Achintya Mukhopadhyay, Principal Investigator, Department of Mechanical Engineering, Jadavpur University.",
  "2025-06-01", ["scan0029"], []),
 ("H-09", "What are some of the funding agencies for extramural projects in the mechanical engineering department at JU?", "ANRF, RESPOND", None, ["scan0027", "scan0029"], ["date_asked_default"]),
 ("H-10", "I just completed ME in Aerospace Engineering. I heard there is an opening in an ANRF project in the mechanical engineering department at JU. Am I eligible to apply?",
  "Yes. The ANRF-funded research project titled “Electroless Nickel Coatings on 3D-Printed ABS Parts: A Sustainability Approach\" (File NoANRF/IRG/2024/000536/ENS) under the supervision of Prof. (Dr.) Tapan Kr. Barman, Professor and Principal Investigator, Department of Mechanical Engineering, Jadavpur University, specifically mentions ME in Aerospace Engineering as one of the eligible qualifications.",
  "2025-05-25", ["scan0027"], []),
 ("H-11", "Dr. Paltu Dhal at JU has advertised project positions with very different salaries. How does the salary vary with funding agency?",
  "The WBDST (DSTBT, Govt. of West Bengal)-funded JRF post pays Rs. 25,000 per month for the first two years and Rs. 30,000 per month in the third year (notice dated 17.04.2025). The ICMR-funded Project Research Scientist-I (Non-Medical) post pays Rs. 56,000 + 30% HRA (Rs. 72,800 per month) with a 3% increment in the third year, as per ICMR guidelines (notice dated 27.02.2025).",
  None, ["scan0021", "fscan0015"], ["date_asked_default", "gold_drafted_2026_12_16", "question_reworded_2026_12_16"]),
]
U = [
 ("U-01", "A candidate appointed to a Technical Assistant post at a CSIR laboratory resigns three months after joining. The original selection panel is still valid. Can the laboratory offer the vacant post to the next candidate on the same panel without conducting a fresh recruitment exercise?", "2025-05-25",
  "The clarification dated 16 May 2025 permits offering the post to the next candidate if the first candidate does not report or accept the appointment. It does not address resignation after joining.",
  ["csir_lt_dt_16.05.2025-csir_service_rules_1994_clarification_on_operation_of_panel"]),
 ("U-02", "A CSIR research fellow submits an application for transfer of fellowship seven months before the end of the tenure. By the time CSIR processes the application, only five months of the tenure remain. Is the six-month restriction on transfer applied with reference to the date of application or the date of approval?", "2024-03-15",
  "The OM prohibits transfer during the last six months of tenure but does not specify which date determines eligibility when an application is pending.",
  ["20240305152001611Transfer_of_fellowship_OM_05April2024"]),
 ("U-03", "A CSIR laboratory collects application fees of Rs. 4 lakh for a recruitment examination and incurs expenditure of Rs. 3 lakh. After completing the recruitment process, under which budget head should the unspent balance of Rs. 1 lakh be accounted for when closing the corresponding GDA project?", "2025-05-20",
  "The accounting methodology specifies separate GDA projects, budget heads for receipts and payments, and how excess expenditure should be met. It does not specify the treatment of surplus funds when a project is closed.",
  ["accounting_methodology_for_recruit"]),
 ("U-04", "A CSIR research fellow has an unspent contingency balance from 2020–21 but has already left the host institution. If the balance is to be recovered from a pending contingency claim for 2021–22, who is responsible for settling any outstanding amount when the pending claim is insufficient to cover the recovery?", "2024-03-25",
  "The relevant notices specify direct reimbursement to fellows, the return of unspent balances and deductions from pending bills. They do not allocate responsibility for a residual recovery in this particular situation.",
  ["Disbursement_of_Contingency_grant_to_fellows_20230119133304217", "20240321153848815Contigency_Claim_2021_2022_21March2024"]),
 ("U-05", "A grant sanction approved by the competent authority in 2017–18 remains pending for payment on 31 March 2018. During revalidation, the proposed amount is reduced but the beneficiary remains unchanged. Can FD-III obtain fresh IFD concurrence and issue a revised sanction without referring the case back to the original sanctioning authority?", "2018-04-20",
  "The revalidation OM specifies the procedure when the proposed amount and beneficiary remain unchanged. It does not establish the procedure or delegation of authority when the proposed amount changes.",
  ["5321945_Office-Memorandum-Revalidation-of-sanctions-Pertaining"]),
 ("U-06", "Following the extension of the permissible expenditure period under the UGC Special Assistance Programme from 31 March 2019 to 31 March 2020, can a department utilise its unspent allocation under one approved expenditure head to meet a shortfall under another approved head without obtaining fresh approval from UGC?", "2019-05-20",
  "The later circular supersedes the earlier circular and extends the expenditure deadline, subject to approved heads and allocation. Neither specifies whether funds can be reappropriated between approved heads without fresh approval.",
  ["8116804_SAP-Circular", "1551638_Circular-SAP-540meeting"]),
 ("U-07", "An expert invited to a UGC Bureau meeting purchases the lowest available economy-class Air India ticket from an authorised source. Air India subsequently cancels the flight, and the expert travels by a private airline to attend the meeting. Which authority can approve relaxation of the Air India travel requirement for reimbursement in this case?", "2015-11-10",
  "The OMs specify authorised booking sources, permitted travel classes and restrictions on private airlines. They do not identify an authority empowered to grant an exception in this situation.",
  ["2004421_order-on-air-travel-within-india", "8597159_AirIndia", "5097518_circular-Air-tickets-booking"]),
 ("U-08", "A candidate joins the RA-I/Bridge Fellowship position in System Verification at IACS on 1 June 2025 after submitting the PhD thesis and is awarded the doctoral degree on 1 September 2025. What is the total fellowship amount, excluding HRA, payable to the candidate over the advertised six-month tenure?", "2025-05-16",
  "The advertisement specifies the tenure and transition from bridge fellowship to full RA-I fellowship. Other advertisements provide RA-I fellowship amounts. However, the precise bridge fellowship rate is needed to calculate the total.",
  ["Rac_01-05-255766", "Rac_10-05-259173"]),
 ("U-09", "A candidate submitted an application and paid the prescribed application fee for the JRF position under WBDST Project STBT-11012(16)/2/2023-ST SEC advertised on 9 April 2025. When the position was advertised again on 27 May 2025, was the earlier application automatically considered for the interview on 10 June 2025, or was a fresh application and payment required?", "2025-06-05",
  "Both advertisements describe the same project, position and application procedure. Neither clarifies whether applications and fees submitted in response to the earlier advertisement remain valid.",
  ["scan0018", "scan0028"]),
 ("U-10", "A candidate with an M.Sc. in Organic Chemistry applied for the JRF position under Prof. Runu Banerjee Roy's CSIR-ASPIRE project in response to the advertisement dated 9 April 2025 but was found ineligible. After the essential qualifications were broadened in the advertisement dated 25 April 2025, was the candidate's earlier application eligible for reconsideration without submitting a fresh application?", "2025-04-27",
  "The two notices establish the change in essential qualifications, but they do not specify whether earlier applications can be reconsidered under the revised eligibility criteria.",
  ["runuscan00", "scan0022"]),
]
rows = []
for qid, q, gold, date, oms, flags in H:
    rows.append({"qid": qid, "question": q, "gold_answer": gold, "answerable": True, "date_asked": date or DEF,
                 "type": "", "answer_type": "", "scope": "Multi-document" if len(oms) > 1 else ("Single-document" if oms else ""),
                 "reasoning": "", "evidence": ev(*oms), "added_2026_12_16": True, "flags": flags})
for qid, q, date, why, oms in U:
    rows.append({"qid": qid, "question": q, "gold_answer": "The answer cannot be found in the available documents. " + why,
                 "answerable": False, "date_asked": date, "type": "Adversarial", "answer_type": "", "scope": "", "reasoning": "",
                 "evidence": [dict(e, pages=[]) for e in ev(*oms)], "added_2026_12_16": True, "flags": [],
                 "why_unanswerable": why})
missing = [(r["qid"], o) for r, (_, _, _, _, oms, *_) in zip(rows, H) for o in oms if o not in info]
assert not missing, missing
with open(ROOT / "rag_batches/batch3_added.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "questions;", sum(1 for r in rows if r["flags"]), "flagged")
