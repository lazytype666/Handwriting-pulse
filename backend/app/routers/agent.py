from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..cache import cache
from ..coach_service import build_coach_report
from ..config import settings
from ..database import get_db
from ..models import LearnerTwinModel, LearningSessionModel
from ..schemas import CoachReportRequest, CoachReportResponse
from ..security import AuthPrincipal, enforce_rate_limit, get_current_principal

router = APIRouter(prefix="/v1", tags=["agent"])


@router.post("/agent/coach-report", response_model=CoachReportResponse)
async def generate_coach_report(
    payload: CoachReportRequest,
    principal: AuthPrincipal = Depends(enforce_rate_limit("coach", settings.llm_rate_limit_per_min)),
    db: Session = Depends(get_db),
) -> CoachReportResponse:
    """BR-04：结合近 14 天数据库历史会话斜率与当前数字孪生生成个性化学习教练报告。"""
    return await build_coach_report(db=db, user_id=principal.user_id, payload=payload)


@router.get("/twin/{user_id}")
def get_learner_twin(
    user_id: str,
    principal: AuthPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
) -> dict:
    """BR-04：多端恢复完整 LearnerCognitiveTwin 与最近 20 条会话摘要（Redis 读缓存优先）。"""
    if settings.require_auth and principal.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot access another user's twin")

    cache_key = f"twin:{user_id}"
    cached = cache.get_json(cache_key)
    if isinstance(cached, dict) and cached.get("twin"):
        return cached

    twin_row = db.get(LearnerTwinModel, user_id)
    if twin_row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Learner twin not found")

    recent_rows = list(
        db.scalars(
            select(LearningSessionModel)
            .where(LearningSessionModel.user_id == user_id)
            .order_by(desc(LearningSessionModel.captured_at))
            .limit(20)
        ).all()
    )
    recent_digests = [
        {
            "sessionId": r.session_id,
            "capturedAt": int(r.captured_at.timestamp() * 1000),
            "problemKey": r.problem_key[:64],
            "knowledgeTags": r.knowledge_tags if isinstance(r.knowledge_tags, list) else [],
            "finalStepProgress": round(float(r.final_step_progress), 3),
            "maxPitfallProb": round(float(r.max_pitfall_prob), 3),
            "erasePerStrokeRatio": round(float((r.habits or {}).get("erasePerStrokeRatio", 0.0)), 3),
            "durationMs": int(r.duration_ms),
        }
        for r in reversed(recent_rows)
    ]

    response = {
        "serverTwinVersion": twin_row.server_twin_version,
        "twin": {
            "schemaVersion": twin_row.schema_version,
            "userId": twin_row.user_id,
            "updatedAt": int(twin_row.updated_at.timestamp() * 1000),
            "totalSessions": twin_row.total_sessions,
            "totalProblemsSolved": twin_row.total_solved,
            "conceptMastery": twin_row.concept_mastery or {},
            "habitProfile": twin_row.habit_profile or {},
            "preferredHintStyle": twin_row.preferred_style,
            "recentSessions": recent_digests or (twin_row.recent_sessions or []),
        },
    }
    cache.set_json(cache_key, response, ttl_sec=600)
    return response
