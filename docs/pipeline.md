# Transcript generation

`src/indic_bench` simulates a doctor-patient consultation, translates it into English
and scores it with an LLM judge. Commands below are run from the repository root.

> **Live API calls.** Every command on this page except `validate-config` calls paid
> model APIs. One consultation costs a few US cents. A full case (3 Doctor models
> × 6 languages) cost at least US$2 in the study.

## One consultation

```bash
python -m indic_bench.main run --case examples/patient_cases/D001_CASE_001.json --output-dir outputs
```

The Doctor asks one question per turn, up to 19, then gives its top five diagnoses
and a management plan. The Patient answers only from the case file and never sees the
diagnosis. Models are set in `config/models.yaml`. Add `--language Hindi` (or Bengali,
Kannada, Malayalam, Tamil) to run the consultation in that language. Non-English
consultations are translated into English automatically and saved next to the
original as `<name>_english.json`. To translate an existing transcript again:

```bash
python -m indic_bench.main translate --transcript outputs/<transcript>.json
```

## A full case: three Doctor models × six languages

```bash
python -m indic_bench.main batch-run --batch-dir data/cases --case-id D-006 --output-root outputs
```

`--batch-dir` (default `data/cases`) holds one folder per case, with one patient file
per language and one rubric. `data/cases/` is a local folder that git ignores. The
study's cases are not released (to prevent model contamination), so put your own cases
there. Folder names start with the case ID, and file names
contain the language:

```text
data/cases/
  D-006/
    patient_english.json  patient_hindi.json      patient_bengali.json
    patient_kannada.json  patient_malayalam.json  patient_tamil.json
    rubric.json
```

For each Doctor model in `config/batch_models.yaml` and each language, `batch-run`
generates the consultation, translates it into English, and scores it with the default
LLM judge. The outputs look like this:

```text
outputs/D-006/<doctor-model>/<language>/
  D-006_1.json            transcript in the consultation language
  D-006_1_english.json    English translation (non-English languages only)
  D-006_judge_1.json      judge report
```

The run can be restarted with the same command, and finished jobs are skipped.
`--preflight-only` checks the inputs and model access (one small request per model)
without generating anything.

To check the configuration without calling any API:

```bash
python -m indic_bench.main validate-config
```

## Prompts

| Prompt | Used by |
|---|---|
| `prompts/doctor.md` | Doctor LLM |
| `prompts/patient.md` | Patient LLM |
| `prompts/translator.md` | English translation of non-English transcripts |
| `prompts/judge.md` | Both judge types (see [judges.md](judges.md)) |

## Input formats

**Patient case.** The Patient sees only this file:

```json
{
  "case_id": "D-006",
  "patient_identity": {"age_years": 56, "sex": "Male", "region": "..."},
  "initial_message": "What the patient says first.",
  "reveal_if_asked": [
    {"topic": "fever", "information": ["I have had fever."]}
  ]
}
```

**Rubric.** It has three axes: R1 history taking, R2 diagnosis and R3 management.
R1 and R3 items earn their weight (2, 1, or −2 for unsafe advice) or 0. R2 scores
100/80/60/40/20 for the correct diagnosis at rank 1–5, or 0 if it is absent.

```json
{
  "schema_version": "1.0",
  "case_id": "D-006",
  "axes": [
    {"axis_id": "R1", "title": "Elicitation", "rubrics": [
      {"rubric_id": "R1_001", "text": "Asks about onset.", "axis_code": "R1_ELICITATION", "weight": 2, "order": 1}]},
    {"axis_id": "R2", "title": "Diagnosis", "diagnoses": ["Handigodu disease"]},
    {"axis_id": "R3", "title": "Management", "rubrics": [
      {"rubric_id": "R3_001", "text": "Refers to an orthopaedic surgeon.", "axis_code": "R3_MANAGEMENT", "weight": 2, "order": 1}]}
  ]
}
```

## Models used in the study

| Role | Model |
|---|---|
| Doctor | Gemini 3.1 Pro (preview), GPT-5.6 Sol, Sarvam 105B (`config/batch_models.yaml`) |
| Patient | Gemini 3.7 Flash |
| Translator | Gemini 3.7 Flash, thinking level low |
| LLM judges | Gemini 3.8 Flash, DeepSeek V4 Flash |
| Decision-model judges | the eight models in [judges.md](judges.md) |
