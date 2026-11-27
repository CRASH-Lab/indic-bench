"""Offline tests for the decision-model registry and the commands the pipeline builds."""

import json
from pathlib import Path

import pytest

from decision_models_pipeline.run_decision_models import (
    DEFAULT_CONFIG,
    ROOT,
    analysis_command,
    load_registry,
    replay_command,
)


def test_registry_lists_every_decision_model_with_its_endpoint() -> None:
    registry = load_registry()
    models = {m.name: m for m in registry.models}

    assert list(models) == ["Jev", "Clef", "DrexMax", "GPT6Luna", "Mammoth1", "PplxDecider",
                            "SarvamPrism", "Laya"]
    assert [m.name for m in registry.models if m.reference] == ["Jev"]
    assert registry.source_run == (ROOT / "results" / "judges" / "all-ten-english-v1").resolve()
    assert registry.inputs_dir == (ROOT / "results" / "transcripts").resolve()
    assert registry.cases_dir == (ROOT / "data" / "cases").resolve()

    # OpenRouter models take the defaults.
    clef = models["Clef"]
    assert (clef.base_url, clef.decisions_path, clef.api_key_env, clef.auth_scheme) == (
        "https://openrouter.ai/api", "/alpha/decisions", "OPENROUTER_API_KEY", "Bearer")
    assert clef.extra_body == {} and clef.workers == 3 and clef.timeout_seconds == 60

    mammoth = models["Mammoth1"]
    assert (mammoth.base_url, mammoth.decisions_path, mammoth.api_key_env, mammoth.auth_scheme) == (
        "https://inference.baseten.co", "/v1/systemone", "MAMMOTH_API_KEY", "Api-Key")
    sarvam = models["SarvamPrism"]
    assert (sarvam.base_url, sarvam.decisions_path, sarvam.api_key_env) == (
        "https://api.sarvam.ai", "/v2/systemone", "SARVAM_API_KEY")
    laya = models["Laya"]
    assert laya.extra_body == {"max_len": 2048, "head_max_len": 512}
    assert laya.timeout_seconds == 300

    assert [j.name for j in registry.llm_judges] == ["Gemini38Flash", "DeepSeekV4Flash"]


def test_registry_run_dirs_match_the_recorded_runs() -> None:
    # Each replayed run recorded the model it used; the registry must agree.
    # Run outputs are not part of the repository, so this only checks runs
    # present locally.
    models = [m for m in load_registry().models if (m.run_dir / "input_manifest.json").is_file()]
    if not models:
        pytest.skip("no recorded decision-model runs in this checkout")
    for m in models:
        manifest = json.loads((m.run_dir / "input_manifest.json").read_text(encoding="utf-8"))
        if not m.reference:
            assert manifest["model"] == m.model, m.name


def test_replay_command_sends_extra_body_only_when_set() -> None:
    models = {m.name: m for m in load_registry().models}

    clef = replay_command(models["Clef"])
    assert clef[clef.index("--model") + 1] == "cloudflare/clef"
    assert clef[clef.index("--api-key-env") + 1] == "OPENROUTER_API_KEY"
    assert "--extra-body" not in clef

    laya = replay_command(models["Laya"])
    assert json.loads(laya[laya.index("--extra-body") + 1]) == {"max_len": 2048, "head_max_len": 512}
    assert laya[laya.index("--decisions-path") + 1] == "/v1/systemone"


def test_analysis_goes_to_the_model_folder_and_jev_to_the_top() -> None:
    registry = load_registry()
    models = {m.name: m for m in registry.models}

    _, jev_dir = analysis_command(models["Jev"], registry)
    command, sarvam_dir = analysis_command(models["SarvamPrism"], registry)
    assert jev_dir == registry.analysis_dir
    assert sarvam_dir == registry.analysis_dir / "sarvam_prism"
    assert command[command.index("--prefix") + 1] == "sarvam_prism"
    assert command[command.index("--name") + 1] == "Sarvam Prism"


def test_duplicate_model_names_are_rejected(tmp_path: Path) -> None:
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    text = text.replace("  - name: DrexMax", "  - name: Clef")
    config = tmp_path / "decision_models.yaml"
    config.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="listed twice"):
        load_registry(config)
