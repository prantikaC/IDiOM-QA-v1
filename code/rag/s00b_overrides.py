"""Edits to batch1_core questions/golds made on 2026-12-16 after the error analysis (user-approved).
The 13 golds that asked for more than their question: 7 questions extended, 4 golds trimmed, C-009 kept;
W-0cf88b30 rewritten so it no longer duplicates H-03 (both were about IACS industry-funded posts).
Each entry: question replacements, gold replacements (old substring -> new; old must be present), optional evidence OMs."""

EXTEND_Q = {
 "N-016": ("before applying, and what proof should I bring if shortlisted?", "before applying, what proof should I bring if shortlisted, and by when must I apply?"),
 "q106": ("What are the research area and the interview schedule details", "What are the research area, the interview schedule and the application deadline"),
 "q390": ("as per the Ministry of Finance's orders?", "as per the Ministry of Finance's orders, and which earlier provisions continue to apply?"),
 "q412": ("under Rule 10 of the CCS (Revised Pay) Rules, 2008?", "under Rule 10 of the CCS (Revised Pay) Rules, 2008, and which employees are eligible for it on that date?"),
 "W-3ee64f56": ("What did each cover, and to whom did they apply?", "What did each cover (mode of education and subjects), to whom did they apply, and when did the distance-education regulations come into force?"),
 "q400": ("Which ministry issued the Office Memorandum regarding the Dearness Allowance revision that the University Grants Commission circulated to its offices?",
          "Which ministry issued the Office Memorandum regarding the Dearness Allowance revision that the University Grants Commission circulated to its offices, and which ministry forwarded it to UGC?"),
}
TRIM_G = {
 "W-6c4de9b5": ("The OM of 16/08/2022 (File No. 61(17)/2022-Gen.Cx) declared the elected Executive Committee, including Shri Mudit Sharma as Vice-President, Shri Ashok Kumar Agarwal as Secretary and Shri Nanak Chand as Joint Secretary. The OM of 3rd October 2025 announced excursion and picnic programmes on 29th November, 13th, 20th and 27th December 2025, asking active members to fill a Google form by 25th October 2025.",
                "The OM of 16/08/2022 (File No. 61(17)/2022-Gen.Cx) declared the elected Executive Committee of the Staff Club. The OM of 3rd October 2025 announced excursion and picnic programmes for November–December 2025, asking active members to fill a Google form by 25th October 2025."),
 "W-f180f7e1": (" Both required a first class or high second-class B.Sc. and M.Sc. in Chemistry and a Ph.D.", ""),
 "W-48d0c254": (" It added that the relaxation notified on 1st March 2024 would end on 31st August 2024.", ""),
 "P-013": (" (JRF-NET/GATE Rs 37,000 for first two years, Rs 42,000 thereafter; RA-I/II/III Rs 58,000/61,000/67,000 respectively)", ""),
 "P-009": (" Apply by 10 May 2025.", ""),
}
REWRITE = {
 "W-0cf88b30": dict(
   question="Prof. Suhrit Ghosh's group at IACS advertised a Research Associate post in the Wacker Metroark-funded industrial project in 2021 and again in 2022. How did the two advertisements differ in tenure, eligibility and preferred research experience?",
   gold_answer="2021 advertisement (SG/SAIS/018, 26.03.2021): the project started on 01-April-2021; the post was offered initially for six months, extendable to the end of the 36-month project tenure; eligibility was a PhD in any branch of Chemical Sciences; preferred experience was polymer synthesis, self-assembly and photophysical properties. 2022 advertisement (SG/SAIS/017, 15.03.2022): initially six months, extendable till the end of the project tenure on 31 March 2024; eligibility was a PhD in any branch of Chemical Sciences, and candidates who had submitted their PhD thesis and were awaiting the degree were also eligible; preferred experience was polymer synthesis, characterization and self-assembly.",
   evidence_oms=["Rac_22-03-239117", "Rac_23-06-237657"],
   labels=dict(answer_type="Factoid", scope="Multi-document", reasoning="Comparative", type="CrossHop")),
}

def apply(q):
    qid = q["qid"]
    if qid in EXTEND_Q:
        old, new = EXTEND_Q[qid]; assert old in q["question"], qid
        q["question"] = q["question"].replace(old, new); q["edited_2026_12_16"] = "question extended to match gold"
    if qid in TRIM_G:
        old, new = TRIM_G[qid]; assert old in q["gold_answer"], qid
        q["gold_answer"] = q["gold_answer"].replace(old, new); q["edited_2026_12_16"] = "gold trimmed to the question"
    if qid in REWRITE:
        w = REWRITE[qid]; q["question"], q["gold_answer"] = w["question"], w["gold_answer"]
        q["evidence"] = [e for e in q["evidence"] if e["om"] in w["evidence_oms"]]
        q.update(w["labels"])
        q["edited_2026_12_16"] = "rewritten (was a near-duplicate of H-03); relabelled Comparative/CrossHop"
    return q
