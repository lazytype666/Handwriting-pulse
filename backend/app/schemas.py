from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


# ============================================================================
# BR-01: Auth & Device Session Schemas
# ============================================================================

class DeviceSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deviceUuid: str = Field(..., min_length=6, max_length=128)


class RefreshTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refreshToken: str = Field(..., min_length=16, max_length=512)


class BindAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deviceUuid: str = Field(..., min_length=6, max_length=128)
    accountIdentifier: str = Field(..., min_length=3, max_length=128)


class AuthTokenResponse(BaseModel):
    userId: str
    accessToken: str
    refreshToken: str
    tokenType: str = "Bearer"
    expiresInSec: int
    isAnonymous: bool = True
    mergedSessions: int = 0


# ============================================================================
# BR-02 / BR-04: Telemetry & Learner Cognitive Twin Schemas (严禁原始坐标!)
# ============================================================================

class WritingHabitMetricsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    avgMomentumM: float = Field(0.5, ge=0.0, le=1.0)
    avgSpeedRatio: float = Field(1.0, ge=0.0, le=5.0)
    pauseMedianMs: float = Field(0.0, ge=0.0)
    pauseP90Ms: float = Field(0.0, ge=0.0)
    pauseZScoreMean: float = Field(0.0, ge=-6.0, le=8.0)
    pauseZScoreP90: float = Field(0.0, ge=-6.0, le=8.0)
    totalEraseCount: int = Field(0, ge=0)
    totalUndoCount: int = Field(0, ge=0)
    erasePerStrokeRatio: float = Field(0.0, ge=0.0, le=5.0)
    fluentDerivationRatio: float = Field(0.0, ge=0.0, le=1.0)
    deepThinkingHoldRatio: float = Field(0.0, ge=0.0, le=1.0)
    stuckCalculationRatio: float = Field(0.0, ge=0.0, le=1.0)
    stuckConceptGapRatio: float = Field(0.0, ge=0.0, le=1.0)
    pitfallDriftRatio: float = Field(0.0, ge=0.0, le=1.0)
    structuralBoundaryPauseRatio: float = Field(0.0, ge=0.0, le=1.0)


class HintFeedbackSummaryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hintsShown: int = Field(0, ge=0)
    acceptedCount: int = Field(0, ge=0)
    dismissedCount: int = Field(0, ge=0)
    topEffectiveStyle: str | None = None
    rewardSum: float = 0.0


class SessionTimelineMilestoneIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tOffsetMs: int = Field(0, ge=0)
    kind: str = Field(..., max_length=64)
    note: str = Field("", max_length=256)
    stepIndex: int | None = None
    score: float | None = None


class SessionLearningTelemetryIn(BaseModel):
    """严格禁止 extra 字段，从协议层杜绝 (x, y, t) 原始笔迹坐标传入常规遥测接口。"""
    model_config = ConfigDict(extra="forbid")
    schemaVersion: Literal["agent-telemetry-v1"] = "agent-telemetry-v1"
    sessionId: str = Field(..., min_length=4, max_length=128)
    capturedAt: int = Field(..., ge=0)
    durationMs: int = Field(0, ge=0)
    problemKey: str = Field(..., max_length=2000)
    knowledgeTags: list[str] = Field(default_factory=list, max_length=16)
    totalStrokes: int = Field(0, ge=0)
    totalStepsExpected: int = Field(1, ge=1)
    maxMatchedStepIndex: int = Field(-1, ge=-1)
    finalStepProgress: float = Field(0.0, ge=0.0, le=1.0)
    finalAnchorGap: float = Field(0.0, ge=0.0, le=1.0)
    meanAlignmentA: float = Field(0.0, ge=-1.0, le=1.0)
    maxPitfallProb: float = Field(0.0, ge=0.0, le=1.0)
    hitPitfalls: list[str] = Field(default_factory=list, max_length=16)
    habits: WritingHabitMetricsIn
    hintFeedbackSummary: HintFeedbackSummaryIn
    representativeEvents: list[SessionTimelineMilestoneIn] = Field(default_factory=list, max_length=32)


class ConceptMasteryStateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tag: str
    label: str
    masteryProb: float = Field(..., ge=0.0, le=1.0)
    attempts: int = Field(0, ge=0)
    pitfallHits: int = Field(0, ge=0)
    lastPracticedAt: int = Field(0, ge=0)
    streak: int = Field(0, ge=0)
    emaAlignment: float = Field(0.0, ge=-1.0, le=1.0)


class WritingHabitProfileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sessionsCount: int = Field(0, ge=0)
    avgMomentum: float = Field(0.58, ge=0.0, le=1.0)
    avgEraseRatio: float = Field(0.12, ge=0.0, le=5.0)
    avgPauseZScore: float = Field(0.0, ge=-6.0, le=8.0)
    structuralPauseRatio: float = Field(0.4, ge=0.0, le=1.0)
    deepThinkingRatio: float = Field(0.15, ge=0.0, le=1.0)
    pitfallFrequency: float = Field(0.0, ge=0.0, le=1.0)
    dominantWeakness: str = "balanced"


class SessionDigestSummaryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sessionId: str
    capturedAt: int
    problemKey: str
    knowledgeTags: list[str] = Field(default_factory=list)
    finalStepProgress: float = Field(0.0, ge=0.0, le=1.0)
    maxPitfallProb: float = Field(0.0, ge=0.0, le=1.0)
    erasePerStrokeRatio: float = Field(0.0, ge=0.0, le=5.0)
    durationMs: int = Field(0, ge=0)


class LearnerCognitiveTwinIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schemaVersion: Literal["twin-v1"] = "twin-v1"
    userId: str = Field(..., min_length=1, max_length=128)
    updatedAt: int = Field(0, ge=0)
    totalSessions: int = Field(0, ge=0)
    totalProblemsSolved: int = Field(0, ge=0)
    conceptMastery: dict[str, ConceptMasteryStateIn] = Field(default_factory=dict)
    habitProfile: WritingHabitProfileIn
    preferredHintStyle: str | None = None
    recentSessions: list[SessionDigestSummaryIn] = Field(default_factory=list, max_length=30)


class TelemetryIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    userId: str | None = Field(default=None, max_length=128)
    telemetry: SessionLearningTelemetryIn
    twin: LearnerCognitiveTwinIn


class TelemetryIngestResponse(BaseModel):
    ok: bool = True
    storedSessionId: str
    duplicate: bool = False
    serverTwinVersion: int


class CoachReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    twin: LearnerCognitiveTwinIn
    latestTelemetry: SessionLearningTelemetryIn | None = None


class CoachReportResponse(BaseModel):
    summary: str
    thinkingDiagnosis: str
    habitDiagnosis: str
    nextActionPlan: list[str]
    sourceMode: str = "agent_backend"
    historySessionsAnalyzed: int = 0
    weeklyDelta: dict[str, float] = Field(default_factory=dict)


# ============================================================================
# BR-03: Hosted Graph Prewarm & VLM Proxy Schemas
# ============================================================================

class GraphPrewarmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    problemText: str | None = Field(default=None, max_length=4000)
    imageDataUrl: str | None = Field(default=None, max_length=6_000_000)


class GraphPrewarmResponse(BaseModel):
    problemHash: str
    cacheHit: bool
    cacheLayer: Literal["redis", "postgres", "generated_llm", "compiled_fallback"]
    hitCount: int
    entry: dict[str, Any]


class VlmRecognizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    imageDataUrl: str = Field(..., min_length=24, max_length=6_000_000)


class VlmRecognizeResponse(BaseModel):
    problemText: str
    confidence: float
    provider: str


# ============================================================================
# BR-05: Opt-in 2.0-annotated Dataset Contribution Schema
# ============================================================================

class DatasetContributionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consentGranted: bool
    snapshot: dict[str, Any]


class DatasetContributionResponse(BaseModel):
    ok: bool
    contributionId: str
    strokeCount: int
    qualityPassed: bool
    payloadObjectKey: str
