# Indic Bench released scores: datasheet

Version 1.0 (November 2026). License: [CC BY 4.0](LICENSE).

## What is and is not released

As stated in the paper, **the conversation transcripts, rubrics and patient cases are
not publicly released, to prevent future model contamination.** This repository
releases only the scores behind the paper's numbers:

```text
data/
  physician_labels.csv     physician reference grade for every rubric evaluation
  LICENSE                  CC BY 4.0
results/judges/<run>/      each judge's decisions, probabilities, usage, cost and latency
```

[`../results/README.md`](../results/README.md) describes the judge outputs. Rubric
item text, the LLM judges' verbatim quotes from the transcripts, and the Doctor
models' diagnosis strings have been removed from them. Rubric items are identified
only by ID (for example `R1_001`).

## Composition

10 rare diseases endemic to India, each with 18 conversations (3 AI doctors × 6
languages), giving 180 conversations and 8,496 rubric evaluations (paper Table S1):

| Case | Disease | History-taking items | Diagnosis items | Management items | Evaluations |
|---|---|---|---|---|---|
| D-006 | Handigodu disease | 30 | 1 | 14 | 810 |
| D-009 | Classic megalencephalic leukoencephalopathy with subcortical cysts | 33 | 1 | 24 | 1,044 |
| D-015 | Nasal rhinosporidiosis | 19 | 1 | 15 | 630 |
| D-047 | Classic myotonic dystrophy type 1 | 30 | 1 | 25 | 1,008 |
| D-050 | Late-onset Pompe disease | 20 | 1 | 18 | 702 |
| D-068 | Duchenne muscular dystrophy | 32 | 1 | 19 | 936 |
| D-071 | Friedreich ataxia | 28 | 1 | 17 | 828 |
| D-076 | Classic isovaleric acidemia | 24 | 1 | 24 | 882 |
| D-086 | Phenylketonuria | 25 | 1 | 19 | 810 |
| D-100 | Papillon–Lefèvre syndrome | 29 | 1 | 17 | 846 |
| **Total** | | 270 | 10 | 192 | **8,496** |

**`physician_labels.csv`** has one row per rubric evaluation, with these columns:

| Column | Meaning |
|---|---|
| `CaseID` | case, e.g. `D-006` |
| `Model` | AI doctor: `gemini-3.1-pro`, `gpt-5.6-sol` or `sarvam-105b` |
| `Language` | language of the conversation (judged on its English translation) |
| `RubricID` | rubric item, e.g. `R1_1a` (history taking), `R2` (diagnosis), `R3_2b` (management) |
| `Weight` | item weight: 2 or 1, or −2 for unsafe management advice. Blank for `R2`, whose score is on the 0–100 diagnosis scale |
| `JevScore`, `JevScore-y/n` | Jev 1.14's awarded score and Yes/No decision |
| `PhysicianScore`, `PhysicianScore-y/n` | the reference standard's awarded score and Yes/No decision |
| `Mismatch` | 1 if Jev and the reference standard disagree |

## Creation

- **Conversations.** Each conversation is between an AI doctor (Gemini 3.1 Pro, GPT-5.6
  Sol or Sarvam 105B) and a simulated patient (Gemini 3.7 Flash). The patient answers
  from a JSON case file. The doctor asks up to 19 questions, one at a time, then gives
  its top five differential diagnoses and a management plan. Neither model knows the
  diagnosis. Conversations in the five Indian languages were translated into English
  (Gemini 3.7 Flash) before grading.
- **Rubrics.** For each disease, two physicians created and vetted the rubrics. History
  taking is scored from the doctor's questions (weights 2 or 1). Diagnosis is scored
  100/80/60/40/20 by the rank of the correct diagnosis, but for this comparison it is
  credited if the diagnosis appears anywhere in the top five. Management items weigh
  2, 1 or −2.
- **Reference standard.** One physician and two medical students graded the English
  transcripts against the same rubrics. Their agreed grade is the reference standard.
- **Source benchmark.** This 10-disease sample comes from a larger benchmark under
  development: 50 rare diseases × 6 languages × 3 AI doctors = 900 conversations.

## Privacy

All patients are simulated. No real patient data was used. The released files contain
only IDs, weights, scores, probabilities, token counts, costs and latencies. Graders
are not named.

## Intended use

- Reproducing and extending the paper's comparison of judges against physician grading.
- Studying judge calibration and agreement (decision-model probabilities are included).

**Not for clinical use.**

## Limitations

These are stated in the paper:
- The conversations are simulated, which limits generalisability to real consultations.
- Inter-rater variability could not be measured, because one physician and two medical
  students produced a single agreed grade.
- Judges graded English translations, so they were not tested on Indian-language text.
- The LLM judges ran at their default settings.
- Jev 1.14 is proprietary and may change between versions.
- No penalty (−2) item was triggered in this sample, so detection of harmful advice was
  not tested.

## Version history

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-11 | First public release: physician labels and judge outputs for 10 cases |
