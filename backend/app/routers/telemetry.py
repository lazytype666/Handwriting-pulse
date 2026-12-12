from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from ..cache import cache
from ..config import settings
from ..database import get_db
from ..models import LearnerTwinModel, LearningSessionModel, UserModel, utcnow
from ..schemas import TelemetryIngestRequest, TelemetryIngestResponse
from ..security import AuthPrincipal, enforce_rate_limit

router = APIRouter(prefix="/v1/telemetry", tags=["telemetry"])


def _ensure_user_and_twin(db: Session, user_id: str, payload: TelemetryIngestRequest) -> LearnerTwinModel:
    user = db.get(UserModel, user_id)
    if user is None:
        user = UserModel(user_id=user_id, is_anonymous=True)
        db.add(user)
        db.flush()

    twin = db.get(LearnerTwinModel, user_id)
    if twin is None:
        t_in = payload.twin
        twin = LearnerTwinModel(
            user_id=user_id,
            schema_version=t_in.schemaVersion,
            server_twin_version=1,
            total_sessions=0,
            total_solved=0,
            preferred_style=t_in.preferredHintStyle,
            dominant_weakness=t_in.habitProfile.dominantWeakness,
            habit_profile=t_in.habitProfile.model_dump(),
            concept_mastery={k: v.model_dump() for k, v in t_in.conceptMastery.items()},
            recent_sessions=[s.model_dump() for s in t_in.recentSessions[-20:]],
        )
        db.add(twin)
        db.flush()
    return twin


@router.post("/session", response_model=TelemetryIngestResponse)
def ingest_session_telemetry(
    payload: TelemetryIngestRequest,
    principal: AuthPrincipal = Depends(enforce_rate_limit("telemetry", settings.general_rate_limit_per_min)),
    db: Session = Depends(get_db),
) -> TelemetryIngestResponse:
    """
    BR-02：过程性遥测入库与幂等数字孪生更新。
    - Pydantic 强校验 extra='forbid'，物理杜绝任何 (x, y, t) 原始坐标入库；
    - 单事务内按 session_id 执行 ON CONFLICT DO NOTHING 幂等插入；
    - 仅当为新会话时更新 learner_twins 并递增 server_twin_version，同时失效 Redis 读缓存。
    """
    effective_user_id = principal.user_id
    tel = payload.telemetry
    twin_in = payload.twin

    twin_row = _ensure_user_and_twin(db, effective_user_id, payload)
    captured_dt = datetime.fromtimestamp(tel.capturedAt / 1000.0, tz=timezone.utc) if tel.capturedAt > 0 else utcnow()

    row_values = {
        "session_id": tel.sessionId,
        "user_id": effective_user_id,
        "problem_key": tel.problemKey,
        "knowledge_tags": list(tel.knowledgeTags),
        "duration_ms": tel.durationMs,
        "total_strokes": tel.totalStrokes,
        "total_steps_expected": tel.totalStepsExpected,
        "max_matched_step_index": tel.maxMatchedStepIndex,
        "final_step_progress": tel.finalStepProgress,
        "final_anchor_gap": tel.finalAnchorGap,
        "mean_alignment_a": tel.meanAlignmentA,
        "max_pitfall_prob": tel.maxPitfallProb,
        "hit_pitfalls": list(tel.hitPitfalls),
        "habits": tel.habits.model_dump(),
        "hint_summary": tel.hintFeedbackSummary.model_dump(),
        "representative_evts": [e.model_dump() for e in tel.representativeEvents],
        "captured_at": captured_dt,
        "created_at": utcnow(),
    }

    dialect_name = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect_name == "postgresql":
        stmt = (
            pg_insert(LearningSessionModel)
            .values(**row_values)
            .on_conflict_do_nothing(index_elements=["session_id"])
        )
    else:
        stmt = (
            sqlite_insert(LearningSessionModel)
            .values(**row_values)
            .on_conflict_do_nothing(index_elements=["session_id"])
        )

    result = db.execute(stmt)
    inserted_new = bool(result.rowcount and result.rowcount > 0)

    if inserted_new:
        twin_row.total_sessions = max(twin_row.total_sessions + 1, twin_in.totalSessions)
        solved_inc = 1 if tel.finalStepProgress >= 0.72 else 0
        twin_row.total_solved = max(twin_row.total_solved + solved_inc, twin_in.totalProblemsSolved)
        twin_row.preferred_style = twin_in.preferredHintStyle or twin_row.preferred_style
        twin_row.dominant_weakness = twin_in.habitProfile.dominantWeakness
        twin_row.habit_profile = twin_in.habitProfile.model_dump()
        twin_row.concept_mastery = {k: v.model_dump() for k, v in twin_in.conceptMastery.items()}
        twin_row.recent_sessions = [s.model_dump() for s in twin_in.recentSessions[-20:]]
        twin_row.server_twin_version += 1
        twin_row.updated_at = utcnow()
        db.commit()
        cache.delete(f"twin:{effective_user_id}")
    else:
        db.commit()

    return TelemetryIngestResponse(
        ok=True,
        storedSessionId=tel.sessionId,
        duplicate=not inserted_new,
        serverTwinVersion=twin_row.server_twin_version,
    )
