# Indic Bench data: datasheet

Version 1.0 (release-prep, November 2026). License: [CC BY 4.0](LICENSE).

All patient cases are **synthetic clinical vignettes**. They describe invented
patients and contain no real patient data. Any personal names in them are
invented persona names.

## Contents

```text
data/
  cases/<case_id>/
    rubric.json              scoring rubric (R1 history, R2 diagnosis, R3 management)
    patient_<language>.json  patient case in English, Bengali, Hindi, Kannada, Malayalam, Tamil
  physician_labels.csv       physician grade for every rubric item of every transcript
  LICENSE                    CC BY 4.0
```

The transcripts and judge outputs built from these files are in
[`../results/`](../results/README.md).

## Composition

10 cases. Each is a rare or tropical disease, with a single target diagnosis:

| Case | Diagnosis | R1 items | R3 items | Patient files |
|---|---|---|---|---|
| D-006 | Handigodu disease | 30 | 14 | 6 languages |
| D-009 | Classic megalencephalic leukoencephalopathy with subcortical cysts | 33 | 24 | 6 languages |
| D-015 | Nasal rhinosporidiosis | 19 | 15 | 6 languages |
| D-047 | Classic myotonic dystrophy type 1 | 30 | 25 | 6 languages |
| D-050 | Late-onset Pompe disease | 20 | 18 | 6 languages |
| D-068 | Duchenne muscular dystrophy | 32 | 19 | TBD: owner to add |
| D-071 | Friedreich ataxia | 28 | 17 | TBD: owner to add |
| D-076 | Classic isovaleric acidemia | 24 | 24 | TBD: owner to add |
| D-086 | Phenylketonuria (phenylalanine hydroxylase deficiency) | 25 | 19 | TBD: owner to add |
| D-100 | Papillon-Lefèvre syndrome | 29 | 17 | TBD: owner to add |

- **Patient case** (`patient_<language>.json`): the patient's age, sex and region, an
  opening complaint, and `reveal_if_asked` facts grouped by topic. The Patient LLM
  sees only this file. The format is described in the [pipeline docs](../docs/pipeline.md#input-formats).
- **Rubric** (`rubric.json`): R1 and R3 items carry a weight of 2, 1 or −2 (unsafe
  advice). R2 scores 100/80/60/40/20 for the correct diagnosis at rank 1–5, or 0 if
  it is absent. These are the granular rubrics the judges in `results/judges/` were
  scored against (SHA-256 recorded in each run's `input_manifest.json`).
- **Physician labels** (`physician_labels.csv`): 8,496 rows, one per rubric item for
  each of the 180 English transcripts (10 cases × 3 Doctor models × 6 consultation
  languages, judged on the English translation). Columns: `CaseID`, `Model` (Doctor
  model), `Language` (consultation language), `RubricID`, `Weight`, `JevScore` and
  `JevScore-y/n` (Jev's decision), `PhysicianScore` and `PhysicianScore-y/n` (the
  physician ground truth), and `Mismatch` (1 if Jev and the physician disagree).

## Creation

- **Cases and rubrics:** TBD: owner to confirm who wrote the vignettes and rubrics,
  and from which sources (e.g. clinical literature, WHO guidance).
- **Translation of patient cases:** TBD: owner to confirm the method (human,
  machine, or machine with human review) for the five non-English patient files.
- **Transcripts:** generated with `indic_bench.main batch-run`. The Doctor models
  were Gemini 3.1 Pro (preview), GPT-5.6 Sol and Sarvam 105B, and the Patient was
  Gemini 3.7 Flash. Gemini 3.7 Flash also translated non-English transcripts into English.
- **Clinician review:** physicians graded every rubric item of the 180 English
  transcripts. TBD: owner to confirm the number of physicians, their specialty
  and experience, and how disagreements were resolved.

## Privacy

The cases are synthetic, and no real patient records were used. An automated scan
of `data/` and `results/` found no phone numbers, email addresses, ID numbers
(Aadhaar/MRN/UHID), exact dates of birth or addresses. Machine-specific file paths
in the run manifests were rewritten to repository-relative paths before release.
Physician labels are released as scores only, without grader names.

## Intended use

- Benchmarking LLM judges and decision models against physician rubric grading.
- Studying history taking, diagnosis and management by LLM doctors across Indian languages.

**Not for clinical use.** The cases, rubrics and model outputs are research
material and must not be used to diagnose or treat patients.

## Limitations

- Only 10 cases, all rare or tropical diseases, so results may not carry over to
  common presentations.
- Judges were scored on English translations of the non-English consultations, so
  translation errors can affect scores.
- Physician labels come from the graders named above (TBD), and inter-rater
  agreement is TBD: owner to confirm.
- Patient files for D-068, D-071, D-076, D-086 and D-100 are not yet included
  (their rubrics, transcripts and labels are).

## Version history

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-11 | First public release: 10 physician-reviewed cases |
