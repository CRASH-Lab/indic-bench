"""End-to-end JevJudgePipeline test using a fake JevClient double.

The fake stands in for JevClient's async ``submit_decisions`` method (duck
typing -- JevJudgePipeline never constructs a JevClient itself), so this
exercises the real mapping, batching, consensus, and
``indic_bench.judge.calculate_judge_output`` reuse without any network I/O.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from indic_bench.schemas import CaseRubric, CompactConversationOutput

from decision_models_pipeline.config import JevConfig
from decision_models_pipeline.jev_client import DecisionsResponse, DecisionsUsage
from decision_models_pipeline.pipeline import JevJudgePipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
JUDGE_PROMPT_PATH = PROJECT_ROOT / "prompts" / "judge.md"


def sample_rubric() -> CaseRubric:
    return CaseRubric.model_validate(
        {
            "schema_version": "1.0",
            "case_id": "CASE_1",
            "axes": [
                {
                    "axis_id": "R1",
                    "title": "Elicitation",
                    "rubrics": [
                        {
                            "rubric_id": "R1_001",
                            "text": "Asks about onset.",
                            "axis_code": "R1_ELICITATION",
                            "weight": 2,
                            "order": 1,
                        },
                        {
                            "rubric_id": "R1_002",
                            "text": "Asks about severity.",
                            "axis_code": "R1_ELICITATION",
                            "weight": 1,
                            "order": 2,
                        },
                    ],
                },
                {"axis_id": "R2", "title": "Diagnosis", "diagnoses": ["Correct disease"]},
                {
                    "axis_id": "R3",
                    "title": "Management",
                    "rubrics": [
                        {
                            "rubric_id": "R3_001",
                            "text": "Recommends the indicated treatment.",
                            "axis_code": "R3_MANAGEMENT",
                            "weight": 2,
                            "order": 1,
                        },
                        {
                            "rubric_id": "R3_002",
                            "text": "Recommends a dangerous delay.",
                            "axis_code": "R3_MANAGEMENT",
                            "weight": -2,
                            "order": 2,
                        },
                    ],
                },
            ],
        }
    )


def sample_transcript() -> CompactConversationOutput:
    return CompactConversationOutput.model_validate(
        {
            "run": {
                "run_id": "consultation-1",
                "case_id": "CASE_1",
                "target_language": "English",
                "status": "completed",
                "termination_reason": "doctor_finished",
                "duration_seconds": 1,
            },
            "models": {"doctor": "doctor/model", "patient": "patient/model"},
            "conversation": {
                "initial_message": "Opening complaint.",
                "turns": [
                    {
                        "turn": 1,
                        "doctor": "When did this start?",
                        "patient": "Yesterday.",
                        "source_topics": ["onset"],
                    }
                ],
            },
            "final_response": {
                "diagnosis_top_5": {
                    "1": "Another disease",
                    "2": "Correct disease",
                    "3": "Third disease",
                    "4": "Fourth disease",
                    "5": "Fifth disease",
                },
                "clinical_support": "Private clinical support must not reach the judge.",
                "management": [
                    "Recommend the indicated treatment.",
                    "Recommend a dangerous delay.",
                ],
            },
            "usage": {
                "calls": 3,
                "retries": 0,
                "prompt_tokens": 30,
                "completion_tokens": 10,
                "total_tokens": 40,
                "estimated_cost": 0.1,
            },
        }
    )


class FakeJevClient:
    """A minimal stand-in for JevClient.submit_decisions, no network I/O."""

    def __init__(self, *, noul_by_key: dict[str, float], choice: str) -> None:
        self._noul_by_key = noul_by_key
        self._choice = choice
        self.retry_attempts_used = 0
        self.calls = 0
        self.requests: list[tuple[Any, list[str]]] = []

    async def submit_decisions(
        self, *, model: str, state: Any, questions: dict[str, dict[str, Any]]
    ) -> DecisionsResponse:
        self.calls += 1
        self.requests.append((state, list(questions)))
        answers: dict[str, dict[str, Any]] = {}
        for key, question in questions.items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": self._noul_by_key.get(key, 0.0)}
            else:
                answers[key] = {"type": "choice", "choice": self._choice}
        return DecisionsResponse(
            id=f"gen-dec-{self.calls}",
            model=model,
            provider="TypeSafe",
            answers=answers,
            usage=DecisionsUsage(input_tokens=50, output_tokens=5, cost=0.000002),
        )


@pytest.mark.asyncio
async def test_pipeline_produces_a_judge_output_and_csv_row(tmp_path: Path) -> None:
    rubric = sample_rubric()
    transcript = sample_transcript()
    client = FakeJevClient(
        noul_by_key={"R1_001": 0.9, "R1_002": 0.1, "R3_001": 0.8, "R3_002": 0.0},
        choice="2",
    )
    config = JevConfig(api_key="test-key", samples=1, max_questions_per_request=12)
    output_dir = tmp_path / "judgments"
    summary_csv = tmp_path / "summary.csv"
    rubric_path = tmp_path / "rubric.json"
    transcript_path = tmp_path / "transcript.json"
    rubric_path.write_text(rubric.model_dump_json(), encoding="utf-8")
    transcript_path.write_text(transcript.model_dump_json(), encoding="utf-8")

    saved = await JevJudgePipeline(
        client=client,
        config=config,
        output_dir=output_dir,
        judge_prompt_path=JUDGE_PROMPT_PATH,
        summary_csv_path=summary_csv,
    ).run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
    )

    assert saved.path.name == "CASE_1_judge_1.json"
    assert saved.result.R1_elicitation.earned_weight == 2
    assert saved.result.R1_elicitation.score_out_of_100 == pytest.approx(66.6667)
    assert saved.result.R3_management.earned_weight == 2
    assert saved.result.R3_management.score_out_of_100 == 100
    assert saved.result.R2_diagnosis.rank == 2
    assert saved.result.R2_diagnosis.matched_diagnosis == "Correct disease"
    assert saved.result.overall.score_out_of_100 == pytest.approx(82.2222, abs=1e-3)
    assert saved.result.model.provider == "openrouter"
    assert saved.result.model.name == "~typesafe/jev-latest"
    assert saved.result.usage.calls == client.calls
    assert saved.summary_csv_error is None

    evidence = {
        item.rubric_id: item.evidence
        for axis in (saved.result.R1_elicitation, saved.result.R3_management)
        for item in axis.rubric_results
    }
    assert evidence["R1_001"] == "jev avg noul=0.9000 over 1 samples (threshold 0.50)"
    assert evidence["R1_002"] == "jev avg noul=0.1000 over 1 samples (threshold 0.50)"
    assert evidence["R3_002"] == "jev avg noul=0.0000 over 1 samples (threshold 0.50)"
    assert saved.borderline_rubric_ids == ()
    reloaded = json.loads(saved.path.read_text(encoding="utf-8"))
    assert reloaded["R1_elicitation"]["rubric_results"][1]["evidence"] == evidence["R1_002"]

    with summary_csv.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["case_id"] == "CASE_1"
    assert rows[0]["judge_provider"] == "openrouter"
    assert rows[0]["judge_model"] == "~typesafe/jev-latest"


@pytest.mark.asyncio
async def test_pipeline_flags_borderline_rubrics(tmp_path: Path) -> None:
    rubric = sample_rubric()
    transcript = sample_transcript()
    client = FakeJevClient(
        noul_by_key={"R1_001": 0.53, "R1_002": 0.44, "R3_001": 0.62, "R3_002": 0.05},
        choice="2",
    )
    rubric_path = tmp_path / "rubric.json"
    transcript_path = tmp_path / "transcript.json"
    rubric_path.write_text(rubric.model_dump_json(), encoding="utf-8")
    transcript_path.write_text(transcript.model_dump_json(), encoding="utf-8")
    saved = await JevJudgePipeline(
        client=client,
        config=JevConfig(api_key="test-key", samples=1),
        output_dir=tmp_path / "judgments",
        judge_prompt_path=JUDGE_PROMPT_PATH,
    ).run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
    )
    # 0.53 and 0.44 are within 0.1 of the 0.5 threshold; 0.62 and 0.05 are not.
    assert saved.borderline_rubric_ids == ("R1_001", "R1_002")
    results = {
        item.rubric_id: item
        for axis in (saved.result.R1_elicitation, saved.result.R3_management)
        for item in axis.rubric_results
    }
    assert results["R1_001"].evidence.endswith("BORDERLINE")
    assert results["R1_002"].evidence.endswith("BORDERLINE")
    assert "BORDERLINE" not in results["R3_001"].evidence
    assert results["R1_001"].awarded and not results["R1_002"].awarded


@pytest.mark.asyncio
async def test_pipeline_numbers_repeated_runs(tmp_path: Path) -> None:
    rubric = sample_rubric()
    transcript = sample_transcript()
    config = JevConfig(api_key="test-key", samples=1)
    output_dir = tmp_path / "judgments"
    rubric_path = tmp_path / "rubric.json"
    transcript_path = tmp_path / "transcript.json"
    rubric_path.write_text(rubric.model_dump_json(), encoding="utf-8")
    transcript_path.write_text(transcript.model_dump_json(), encoding="utf-8")

    pipeline = JevJudgePipeline(
        client=FakeJevClient(
            noul_by_key={"R1_001": 1.0, "R1_002": 1.0, "R3_001": 1.0, "R3_002": 1.0},
            choice="1",
        ),
        config=config,
        output_dir=output_dir,
        judge_prompt_path=JUDGE_PROMPT_PATH,
    )
    first = await pipeline.run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
    )
    second = await pipeline.run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
    )
    assert first.path.name == "CASE_1_judge_1.json"
    assert second.path.name == "CASE_1_judge_2.json"


@pytest.mark.asyncio
async def test_pipeline_asks_each_axis_against_its_own_state(tmp_path: Path) -> None:
    rubric = sample_rubric()
    transcript = sample_transcript()
    client = FakeJevClient(noul_by_key={}, choice="none")
    rubric_path = tmp_path / "rubric.json"
    transcript_path = tmp_path / "transcript.json"
    rubric_path.write_text(rubric.model_dump_json(), encoding="utf-8")
    transcript_path.write_text(transcript.model_dump_json(), encoding="utf-8")
    saved = await JevJudgePipeline(
        client=client,
        config=JevConfig(api_key="test-key", samples=3),
        output_dir=tmp_path / "judgments",
        judge_prompt_path=JUDGE_PROMPT_PATH,
    ).run(
        rubric=rubric,
        transcript=transcript,
        rubric_path=rubric_path,
        transcript_path=transcript_path,
    )
    # One call per phase (R1, R2, R3) for each of the 3 samples.
    assert client.calls == saved.result.usage.calls == 9
    for sample in range(3):
        r1, r2, r3 = client.requests[sample * 3 : sample * 3 + 3]
        assert r1 == (saved.phase_contexts["R1"].state, ["R1_001", "R1_002"])
        assert r2 == (saved.phase_contexts["R2"].state, ["R2_diagnosis"])
        assert r3 == (saved.phase_contexts["R3"].state, ["R3_001", "R3_002"])
    assert saved.result.consensus.samples_completed == 3
    assert saved.result.R2_diagnosis.rank == 0
