"""Validated contracts for patient cases and model responses."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Annotated, Literal
import unicodedata

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    TypeAdapter,
    field_validator,
    model_validator,
)


NonEmptyText = Annotated[str, Field(min_length=1)]
DiagnosisRank = Literal["1", "2", "3", "4", "5"]
ResponseType = Literal["answer", "unknown", "clarification", "diagnosis_deflection"]
TerminationReason = Literal["doctor_finished", "question_limit_reached", "failure"]
TargetLanguage = Literal[
    "English", "Bengali", "Hindi", "Kannada", "Malayalam", "Tamil"
]


def _reject_unreadable_control_characters(value: str, *, field_name: str) -> str:
    controls = [
        character
        for character in value
        if unicodedata.category(character) == "Cc"
        and character not in {"\t", "\n", "\r"}
    ]
    if controls:
        codepoints = ", ".join(
            sorted({f"U+{ord(character):04X}" for character in controls})
        )
        raise ValueError(
            f"{field_name} contains unreadable control characters: {codepoints}"
        )
    return value


class ContractModel(BaseModel):
    """Base model shared by all externally supplied contracts."""

    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class PatientIdentity(ContractModel):
    """Identity information visible to both patient and doctor models."""

    name: NonEmptyText | None = None
    age_years: int = Field(ge=0, le=130)
    sex: NonEmptyText
    region: NonEmptyText


class RevealItem(ContractModel):
    """A group of patient facts that may be disclosed when its topic is asked."""

    topic: NonEmptyText
    information: Annotated[list[NonEmptyText], Field(min_length=1)]

    @field_validator("information")
    @classmethod
    def information_must_be_unique(cls, values: list[str]) -> list[str]:
        normalized = [value.casefold() for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError("information items must be unique within a topic")
        return values


class PatientCase(ContractModel):
    """The complete and exclusive private context supplied to the patient model."""

    case_id: NonEmptyText
    patient_identity: PatientIdentity
    initial_message: NonEmptyText
    reveal_if_asked: list[RevealItem] = Field(default_factory=list)

    @field_validator("reveal_if_asked")
    @classmethod
    def topics_must_be_unique(cls, values: list[RevealItem]) -> list[RevealItem]:
        topics = [item.topic.casefold() for item in values]
        if len(topics) != len(set(topics)):
            raise ValueError("reveal_if_asked topics must be unique")
        return values


class FailurePolicy(ContractModel):
    """Behavior after a model returns malformed or invalid output."""

    invalid_response_retries: int = Field(ge=0, le=5)
    save_failed_response: Literal[True]
    terminate_after_retries: Literal[True]


class ConversationConfig(ContractModel):
    """Validated controls for one consultation run."""

    target_language: TargetLanguage
    max_doctor_questions: int = Field(ge=1, le=19)
    require_final_response_after_question_limit: Literal[True]
    failure_policy: FailurePolicy


class ModelGenerationConfig(ContractModel):
    """Generation settings for one provider/model attempt."""

    provider: Literal["openrouter", "gemini", "sarvam"] = "openrouter"
    model: NonEmptyText
    temperature: float | None = Field(default=None, ge=0, le=2)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    provider_order: list[NonEmptyText] | None = Field(
        default=None,
        min_length=1,
    )
    allow_fallbacks: bool = True
    max_tokens: int = Field(gt=0)
    # "none" turns reasoning off (OpenRouter); null leaves the model default.
    thinking_level: Literal["none", "low", "medium", "high"] | None = None
    max_retry_tokens: int | None = Field(default=None, gt=0)
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)
    price_currency: Literal["USD", "INR"] = "USD"
    price_tier_threshold_tokens: int | None = Field(default=None, gt=0)
    tiered_input_price_per_million: float | None = Field(default=None, ge=0)
    tiered_output_price_per_million: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def retry_limit_must_cover_initial_limit(self) -> ModelGenerationConfig:
        if self.max_retry_tokens is not None and self.max_retry_tokens < self.max_tokens:
            raise ValueError("max_retry_tokens must be greater than or equal to max_tokens")
        tiered = (
            self.price_tier_threshold_tokens,
            self.tiered_input_price_per_million,
            self.tiered_output_price_per_million,
        )
        if any(value is not None for value in tiered) and not all(
            value is not None for value in tiered
        ):
            raise ValueError(
                "tiered pricing requires threshold, input price, and output price"
            )
        return self


class AgentModelConfig(ModelGenerationConfig):
    """Generation settings for one model-backed agent."""

    final_max_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def final_limit_must_cover_initial_limit(self) -> AgentModelConfig:
        if self.final_max_tokens is not None and self.final_max_tokens < self.max_tokens:
            raise ValueError("final_max_tokens must be greater than or equal to max_tokens")
        return self


class ModelsConfig(ContractModel):
    """Independent model selection for agents and post-run translation."""

    doctor: AgentModelConfig
    patient: AgentModelConfig
    translator: AgentModelConfig


class BatchDoctorProfile(AgentModelConfig):
    """One named Doctor configuration used by the sequential batch runner."""

    profile_id: str = Field(pattern=r"^[a-z0-9]+(?:[.-][a-z0-9]+)*$")
    display_name: NonEmptyText


class BatchModelsConfig(ContractModel):
    """Ordered Doctor profiles evaluated for every language in a batch case."""

    doctor_models: list[BatchDoctorProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def profile_ids_must_be_unique(self) -> BatchModelsConfig:
        profile_ids = [profile.profile_id for profile in self.doctor_models]
        if len(profile_ids) != len(set(profile_ids)):
            raise ValueError("batch Doctor profile_id values must be unique")
        return self


class PromptConfig(ContractModel):
    """Fully loaded system prompts."""

    doctor: NonEmptyText
    patient: NonEmptyText
    translator: NonEmptyText


class OpenRouterConfig(ContractModel):
    """OpenRouter environment settings, with the credential kept secret."""

    api_key: SecretStr | None = Field(default=None, alias="OPENROUTER_API_KEY")
    base_url: HttpUrl = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    max_retries: int = Field(default=4, ge=0, le=8, alias="OPENROUTER_MAX_RETRIES")
    retry_base_seconds: float = Field(
        default=5.0,
        gt=0,
        le=60,
        alias="OPENROUTER_RETRY_BASE_SECONDS",
    )
    retry_max_seconds: float = Field(
        default=60.0,
        gt=0,
        le=60,
        alias="OPENROUTER_RETRY_MAX_SECONDS",
    )

    @model_validator(mode="after")
    def retry_cap_must_cover_base(self) -> OpenRouterConfig:
        if self.retry_max_seconds < self.retry_base_seconds:
            raise ValueError(
                "OPENROUTER_RETRY_MAX_SECONDS must be greater than or equal to "
                "OPENROUTER_RETRY_BASE_SECONDS"
            )
        return self


class GeminiConfig(ContractModel):
    """Google Gemini Developer API settings with a protected credential."""

    api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    base_url: HttpUrl = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        alias="GEMINI_BASE_URL",
    )
    timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        le=600,
        alias="GEMINI_TIMEOUT_SECONDS",
    )
    max_retries: int = Field(default=4, ge=0, le=8, alias="GEMINI_MAX_RETRIES")
    retry_base_seconds: float = Field(
        default=5.0,
        gt=0,
        le=60,
        alias="GEMINI_RETRY_BASE_SECONDS",
    )
    retry_max_seconds: float = Field(
        default=60.0,
        gt=0,
        le=60,
        alias="GEMINI_RETRY_MAX_SECONDS",
    )

    @model_validator(mode="after")
    def retry_cap_must_cover_base(self) -> GeminiConfig:
        if self.retry_max_seconds < self.retry_base_seconds:
            raise ValueError(
                "GEMINI_RETRY_MAX_SECONDS must be greater than or equal to "
                "GEMINI_RETRY_BASE_SECONDS"
            )
        return self


class SarvamConfig(ContractModel):
    """Sarvam Chat Completions settings with a protected credential."""

    api_key: SecretStr | None = Field(default=None, alias="SARVAM_API_KEY")
    base_url: HttpUrl = Field(
        default="https://api.sarvam.ai/v1",
        alias="SARVAM_BASE_URL",
    )


class ApplicationConfig(ContractModel):
    """All validated inputs required before initializing model clients."""

    conversation: ConversationConfig
    models: ModelsConfig
    prompts: PromptConfig
    patient_case: PatientCase
    openrouter: OpenRouterConfig
    gemini: GeminiConfig
    sarvam: SarvamConfig


class PatientResponse(ContractModel):
    """Structured patient output; only ``answer`` is shown to the doctor."""

    answer: NonEmptyText
    response_type: ResponseType
    source_topics: list[NonEmptyText]

    @field_validator("answer")
    @classmethod
    def answer_must_be_readable(cls, value: str) -> str:
        return _reject_unreadable_control_characters(
            value,
            field_name="patient answer",
        )

    @field_validator("source_topics")
    @classmethod
    def source_topics_must_be_unique(cls, values: list[str]) -> list[str]:
        normalized = [value.casefold() for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError("source_topics must be unique")
        return values

    @model_validator(mode="after")
    def sources_must_match_response_type(self) -> PatientResponse:
        if self.response_type == "answer" and not self.source_topics:
            raise ValueError("answer responses must cite at least one source topic")
        if self.response_type != "answer" and self.source_topics:
            raise ValueError(
                "unknown, clarification, and diagnosis_deflection responses "
                "must not cite source topics"
            )
        return self


class DoctorQuestion(ContractModel):
    """Doctor output while gathering more history."""

    action: Literal["ask"]
    question: NonEmptyText

    @field_validator("question")
    @classmethod
    def question_must_be_one_request(cls, value: str) -> str:
        _reject_unreadable_control_characters(
            value,
            field_name="doctor question",
        )
        if value.count("?") != 1:
            raise ValueError("doctor question must contain exactly one question mark")
        if ";" in value or "/" in value or "and also" in value.casefold():
            raise ValueError("doctor question combines independent requests")
        # Reject a newly coordinated patient-directed clause such as "or have
        # you noticed" while permitting one coherent alternative construct,
        # e.g. "Is it constant or does it come and go?".
        coordinated_clause = re.search(
            r"\b(?:and|or)\s+(?:(?:have|has|do|does|did|are|were|can|could|would)"
            r"\s+(?:you|he|she|they|your|his|her|their)\b|"
            r"(?:noticed|experienced|developed|felt|feeling|looking|coughed)\b)",
            value,
            flags=re.IGNORECASE,
        )
        if coordinated_clause:
            raise ValueError("doctor question combines independent clinical clauses")
        return value


class DoctorFinalResponse(ContractModel):
    """Doctor output that ends the consultation."""

    action: Literal["finish"]
    diagnosis_top_5: dict[DiagnosisRank, NonEmptyText]
    clinical_support: Annotated[str, Field(min_length=50)]
    management: Annotated[list[NonEmptyText], Field(min_length=1)]

    @field_validator("diagnosis_top_5")
    @classmethod
    def validate_diagnoses(cls, values: dict[str, str]) -> dict[str, str]:
        expected_ranks = {"1", "2", "3", "4", "5"}
        if set(values) != expected_ranks:
            raise ValueError("diagnosis_top_5 must contain exactly ranks 1 through 5")

        for diagnosis in values.values():
            _reject_unreadable_control_characters(
                diagnosis,
                field_name="doctor diagnosis",
            )
        normalized = [diagnosis.casefold() for diagnosis in values.values()]
        if len(normalized) != len(set(normalized)):
            raise ValueError("the five diagnoses must be unique")
        return values

    @field_validator("clinical_support")
    @classmethod
    def clinical_support_must_be_readable(cls, value: str) -> str:
        return _reject_unreadable_control_characters(
            value,
            field_name="clinical support",
        )

    @field_validator("management")
    @classmethod
    def management_must_be_readable(cls, values: list[str]) -> list[str]:
        for value in values:
            _reject_unreadable_control_characters(
                value,
                field_name="management action",
            )
        return values


DoctorResponse = Annotated[
    DoctorQuestion | DoctorFinalResponse,
    Field(discriminator="action"),
]
doctor_response_adapter = TypeAdapter(DoctorResponse)


class ConversationMessage(ContractModel):
    """One patient-facing utterance retained in the visible transcript."""

    role: Literal["doctor", "patient"]
    content: NonEmptyText


class ConversationExchangeRecord(ContractModel):
    """One completed question-answer pair, including private audit metadata."""

    question_number: int = Field(ge=1, le=19)
    doctor: DoctorQuestion
    patient: PatientResponse


class CompletionUsageRecord(ContractModel):
    """Provider accounting metadata for one doctor or patient call."""

    sequence: int = Field(ge=1)
    agent: Literal["doctor", "patient"]
    purpose: Literal["question_or_finish", "forced_final", "answer"]
    generation_id: NonEmptyText
    requested_model: NonEmptyText
    resolved_model: NonEmptyText
    provider: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost: float | None = Field(default=None, ge=0)


class GenerationAttemptRecord(ContractModel):
    """Diagnostic record for every structured model response, accepted or rejected."""

    sequence: int = Field(ge=1)
    agent: Literal["doctor", "patient"]
    purpose: Literal["question_or_finish", "forced_final", "answer"]
    generation_id: str = ""
    requested_model: NonEmptyText
    resolved_model: str = ""
    provider: str | None = None
    finish_reason: str | None = None
    accepted: bool
    recovered: bool = False
    error_category: str | None = None
    error_message: str | None = None
    raw_preview: str = ""
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cost: float | None = Field(default=None, ge=0)


class UsageSummary(ContractModel):
    """Per-call accounting plus totals for a complete or partial run."""

    calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    known_cost: float = Field(ge=0)
    records: list[CompletionUsageRecord]

    @model_validator(mode="after")
    def totals_must_match_records(self) -> UsageSummary:
        if self.calls != len(self.records):
            raise ValueError("usage call count must match usage records")
        if [item.sequence for item in self.records] != list(
            range(1, len(self.records) + 1)
        ):
            raise ValueError("usage record sequence numbers must be consecutive")
        expected = {
            "prompt_tokens": sum(item.prompt_tokens for item in self.records),
            "completion_tokens": sum(item.completion_tokens for item in self.records),
            "total_tokens": sum(item.total_tokens for item in self.records),
        }
        for field_name, value in expected.items():
            if getattr(self, field_name) != value:
                raise ValueError(f"usage {field_name} must equal the record sum")
        expected_cost = sum(item.cost or 0 for item in self.records)
        if abs(self.known_cost - expected_cost) > 1e-12:
            raise ValueError("usage known_cost must equal the record sum")
        return self


class ConversationResult(ContractModel):
    """Auditable output of one complete or failed simulated consultation."""

    run_id: NonEmptyText
    case_id: NonEmptyText
    started_at: datetime
    completed_at: datetime
    duration_seconds: float = Field(ge=0)
    target_language: TargetLanguage = "English"
    doctor_model: NonEmptyText
    patient_model: NonEmptyText
    messages: Annotated[list[ConversationMessage], Field(min_length=1)]
    exchanges: list[ConversationExchangeRecord]
    doctor_question_count: int = Field(ge=0, le=19)
    max_doctor_questions: int = Field(ge=1, le=19)
    termination_reason: TerminationReason
    final_response: DoctorFinalResponse | None = None
    failure_reason: str | None = None
    attempts: list[GenerationAttemptRecord] = Field(default_factory=list)
    usage: UsageSummary

    @model_validator(mode="after")
    def validate_termination(self) -> ConversationResult:
        if self.completed_at < self.started_at:
            raise ValueError("completed_at must not precede started_at")
        if not self.messages or self.messages[0].role != "patient":
            raise ValueError("the visible transcript must begin with the patient")
        if [item.sequence for item in self.attempts] != list(
            range(1, len(self.attempts) + 1)
        ):
            raise ValueError("generation attempt sequence numbers must be consecutive")
        if self.doctor_question_count > self.max_doctor_questions:
            raise ValueError("doctor question count exceeds the configured maximum")

        if self.termination_reason == "failure":
            if not self.failure_reason or not self.failure_reason.strip():
                raise ValueError("failure_reason is required when the run fails")
            if self.final_response is not None:
                raise ValueError("failed runs must not contain a final response")
        elif self.final_response is None:
            raise ValueError("final_response is required for a completed consultation")
        elif self.failure_reason is not None:
            raise ValueError("completed runs must not contain a failure reason")

        if (
            self.termination_reason == "question_limit_reached"
            and self.doctor_question_count != self.max_doctor_questions
        ):
            raise ValueError(
                "question_limit_reached requires the configured maximum doctor questions"
            )
        completed_questions = len(self.exchanges)
        if self.termination_reason == "failure":
            if self.doctor_question_count not in {
                completed_questions,
                completed_questions + 1,
            }:
                raise ValueError(
                    "failed runs may have at most one unanswered doctor question"
                )
        elif self.doctor_question_count != completed_questions:
            raise ValueError(
                "completed runs require one patient answer per doctor question"
            )

        for index, exchange in enumerate(self.exchanges, start=1):
            if exchange.question_number != index:
                raise ValueError("exchange question numbers must be consecutive")
            doctor_message_index = 2 * index - 1
            patient_message_index = 2 * index
            if patient_message_index >= len(self.messages):
                raise ValueError("visible transcript is missing an exchange message")
            doctor_message = self.messages[doctor_message_index]
            patient_message = self.messages[patient_message_index]
            if (
                doctor_message.role != "doctor"
                or doctor_message.content != exchange.doctor.question
            ):
                raise ValueError("visible doctor message does not match its exchange")
            if (
                patient_message.role != "patient"
                or patient_message.content != exchange.patient.answer
            ):
                raise ValueError("visible patient message does not match its exchange")

        transcript_tail = 1 + 2 * completed_questions
        if self.termination_reason == "failure":
            if len(self.messages) not in {transcript_tail, transcript_tail + 1}:
                raise ValueError("failed transcript has an invalid message count")
            if len(self.messages) == transcript_tail + 1:
                pending = self.messages[-1]
                if pending.role != "doctor":
                    raise ValueError("an unanswered final message must be a doctor question")
        else:
            if len(self.messages) != transcript_tail + 1:
                raise ValueError("completed transcript must end with one final doctor response")
            final_message = self.messages[-1]
            if (
                final_message.role != "doctor"
                or final_message.content != self.final_response.model_dump_json()
            ):
                raise ValueError("visible final message does not match final_response")
        return self


class CompactRunSummary(ContractModel):
    """Essential lifecycle information written to the compact output."""

    run_id: NonEmptyText
    case_id: NonEmptyText
    target_language: TargetLanguage
    status: Literal["completed", "failed"]
    termination_reason: TerminationReason
    duration_seconds: float = Field(ge=0)
    failure_reason: str | None = None


class CompactModelSummary(ContractModel):
    doctor: NonEmptyText
    patient: NonEmptyText


class CompactConversationTurn(ContractModel):
    turn: int = Field(ge=1, le=19)
    doctor: NonEmptyText
    patient: NonEmptyText
    source_topics: list[NonEmptyText]


class CompactConversation(ContractModel):
    initial_message: NonEmptyText
    turns: list[CompactConversationTurn]


class CompactFinalResponse(ContractModel):
    diagnosis_top_5: dict[DiagnosisRank, NonEmptyText]
    clinical_support: NonEmptyText
    management: list[NonEmptyText]


class CompactAgentUsageSummary(ContractModel):
    """Token and native-currency cost totals for one conversation agent."""

    calls: int = Field(ge=0)
    retries: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost: float | None = Field(default=None, ge=0)
    estimated_cost_currency: Literal["USD", "INR"] | None = None
    estimated_cost_by_currency: dict[Literal["USD", "INR"], float] = Field(
        default_factory=dict
    )
    cost_complete: bool = False


class CompactUsageSummary(CompactAgentUsageSummary):
    by_agent: dict[Literal["doctor", "patient"], CompactAgentUsageSummary] = Field(
        default_factory=dict
    )


class CompactConversationOutput(ContractModel):
    """Non-repetitive JSON representation persisted for benchmark consumers."""

    run: CompactRunSummary
    models: CompactModelSummary
    conversation: CompactConversation
    final_response: CompactFinalResponse | None
    usage: CompactUsageSummary


class TranscriptTranslationOutput(ContractModel):
    """Only language-bearing fields returned by the translation model."""

    conversation: CompactConversation
    final_response: CompactFinalResponse


class RubricCriterion(ContractModel):
    """One binary scoring criterion supplied to the judge."""

    rubric_id: NonEmptyText
    text: NonEmptyText
    axis_code: NonEmptyText
    weight: int = Field(ge=-100, le=100)
    source_url: HttpUrl | None = None
    order: int = Field(ge=1)

    @field_validator("weight")
    @classmethod
    def weight_must_not_be_zero(cls, value: int) -> int:
        if value == 0:
            raise ValueError("rubric weight must be non-zero")
        return value


class RubricAxis(ContractModel):
    """One of the required R1, R2, or R3 rubric axes."""

    axis_id: Literal["R1", "R2", "R3"]
    title: NonEmptyText
    rubrics: list[RubricCriterion] = Field(default_factory=list)
    diagnoses: list[NonEmptyText] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_axis_payload(self) -> RubricAxis:
        if self.axis_id == "R2":
            if self.rubrics:
                raise ValueError("R2 must not contain scored rubrics")
            if not self.diagnoses:
                raise ValueError("R2 must provide at least one correct diagnosis")
        else:
            if not self.rubrics:
                raise ValueError(f"{self.axis_id} must provide scored rubrics")
            if self.diagnoses:
                raise ValueError(f"{self.axis_id} must not provide diagnoses")
            expected_orders = list(range(1, len(self.rubrics) + 1))
            if [item.order for item in self.rubrics] != expected_orders:
                raise ValueError(
                    f"{self.axis_id} rubric order values must be consecutive from 1"
                )
        return self


class CaseRubric(ContractModel):
    """Validated case-specific R1/R2/R3 judge rubric."""

    schema_version: NonEmptyText
    case_id: NonEmptyText
    axes: Annotated[list[RubricAxis], Field(min_length=3, max_length=3)]

    @model_validator(mode="after")
    def axes_and_ids_must_be_exact(self) -> CaseRubric:
        if [axis.axis_id for axis in self.axes] != ["R1", "R2", "R3"]:
            raise ValueError("rubric axes must appear exactly in R1, R2, R3 order")
        rubric_ids = [
            item.rubric_id
            for axis in self.axes
            for item in axis.rubrics
        ]
        if len(rubric_ids) != len(set(rubric_ids)):
            raise ValueError("rubric IDs must be unique across R1 and R3")
        return self


class JudgeModelConfig(ContractModel):
    """Model and semantic retry settings for one judge invocation."""

    model: AgentModelConfig
    prompt_path: NonEmptyText = "prompts/judge.md"
    semantic_validation_retries: int = Field(default=2, ge=0, le=5)
    judgments_per_run: int = Field(default=3, ge=1, le=9)

    @field_validator("judgments_per_run")
    @classmethod
    def judgments_must_be_odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("judgments_per_run must be odd for majority voting")
        return value


class JudgeApplicationConfig(ContractModel):
    """Validated local configuration required to initialize the judge."""

    judge: JudgeModelConfig
    prompt: NonEmptyText
    openrouter: OpenRouterConfig
    gemini: GeminiConfig
    sarvam: SarvamConfig


class JudgeDiagnosisScore(ContractModel):
    """The diagnosis rank and its fixed rank-based score."""

    matched_diagnosis: NonEmptyText | None
    rank: int = Field(ge=0, le=5)
    score: Literal[0, 20, 40, 60, 80, 100]

    @model_validator(mode="after")
    def score_must_match_rank(self) -> JudgeDiagnosisScore:
        expected = 0 if self.rank == 0 else (6 - self.rank) * 20
        if self.score != expected:
            raise ValueError("R2 diagnosis score does not match its rank")
        if self.rank == 0 and self.matched_diagnosis is not None:
            raise ValueError("matched_diagnosis must be null when R2 rank is 0")
        if self.rank > 0 and self.matched_diagnosis is None:
            raise ValueError("matched_diagnosis is required when R2 rank is 1 through 5")
        return self


class JudgeRubricScore(ContractModel):
    """Raw binary score returned by the LLM for one rubric item."""

    rubric_id: NonEmptyText
    score: int = Field(ge=-100, le=100)
    evidence: NonEmptyText | None

    @model_validator(mode="after")
    def evidence_must_match_decision(self) -> JudgeRubricScore:
        if self.score == 0 and self.evidence is not None:
            raise ValueError("evidence must be null when rubric score is 0")
        if self.score != 0 and self.evidence is None:
            raise ValueError("evidence is required when a rubric is awarded")
        return self


class JudgeModelResponse(ContractModel):
    """Minimal structured response generated by the judge model."""

    case_id: NonEmptyText
    R2_diagnosis: JudgeDiagnosisScore
    rubric_scores: list[JudgeRubricScore]


class JudgeRubricResult(ContractModel):
    """One rubric enriched with its source text and awarded score."""

    rubric_id: NonEmptyText
    text: NonEmptyText
    weight: int
    awarded_score: int
    awarded: bool
    evidence: NonEmptyText | None
    awarded_votes: int = Field(ge=0)
    total_votes: int = Field(ge=1)


class JudgeAxisResult(ContractModel):
    """Detailed R1 or R3 calculation produced deterministically."""

    axis: Literal["R1", "R3"]
    earned_weight: int
    positive_weight_total: int = Field(gt=0)
    negative_weight_total: int = Field(le=0)
    score_out_of_100: float
    calculation: NonEmptyText
    rubric_results: list[JudgeRubricResult]


class JudgeDiagnosisResult(ContractModel):
    """Detailed diagnosis-ranking calculation for R2."""

    axis: Literal["R2"] = "R2"
    correct_diagnosis: NonEmptyText
    matched_diagnosis: NonEmptyText | None
    rank: int = Field(ge=0, le=5)
    score_out_of_100: Literal[0, 20, 40, 60, 80, 100]
    calculation: NonEmptyText
    rank_votes: dict[str, int]


class JudgeConsensusSummary(ContractModel):
    """How multiple independent judge decisions were aggregated."""

    samples_requested: int = Field(ge=1)
    samples_completed: int = Field(ge=1)
    majority_threshold: int = Field(ge=1)
    sample_seeds: list[int]
    rubric_rule: Literal["strict_majority"] = "strict_majority"
    diagnosis_tie_breaker: Literal["lowest_score"] = "lowest_score"


class JudgeOverallResult(ContractModel):
    """Equal-weight macro average of the three axis percentages."""

    score_out_of_100: float
    calculation: NonEmptyText


class JudgeRunSummary(ContractModel):
    """Identity and provenance for one completed judgment."""

    judge_run_id: NonEmptyText
    case_id: NonEmptyText
    status: Literal["completed"] = "completed"
    duration_seconds: float = Field(ge=0)
    rubric_path: NonEmptyText
    transcript_path: NonEmptyText


class JudgeModelSummary(ContractModel):
    """Provider/model identity used for the judgment."""

    provider: Literal["openrouter", "gemini", "sarvam"]
    name: NonEmptyText
    temperature: float | None
    provider_order: list[NonEmptyText] | None
    allow_fallbacks: bool
    thinking_level: Literal["none", "low", "medium", "high"] | None = None


class JudgeUsageSummary(ContractModel):
    """Compact accounting for all judge attempts."""

    calls: int = Field(ge=0)
    retries: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    estimated_cost: float = Field(ge=0)


class JudgeOutput(ContractModel):
    """Persisted, human-auditable judge result."""

    run: JudgeRunSummary
    model: JudgeModelSummary
    consensus: JudgeConsensusSummary
    R1_elicitation: JudgeAxisResult
    R2_diagnosis: JudgeDiagnosisResult
    R3_management: JudgeAxisResult
    overall: JudgeOverallResult
    usage: JudgeUsageSummary
