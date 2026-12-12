from __future__ import annotations

import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..cache import cache
from ..config import settings
from ..database import get_db
from ..models import DeviceSessionModel, LearnerTwinModel, LearningSessionModel, UserModel, utcnow
from ..schemas import (
    AuthTokenResponse,
    BindAccountRequest,
    DeviceSessionRequest,
    RefreshTokenRequest,
)
from ..security import (
    AuthPrincipal,
    create_access_token,
    create_refresh_token,
    get_current_principal,
    hash_token,
)

router = APIRouter(prefix="/v1/auth", tags=["auth"])


def _default_habit_profile() -> dict:
    return {
        "sessionsCount": 0,
        "avgMomentum": 0.58,
        "avgEraseRatio": 0.12,
        "avgPauseZScore": 0.0,
        "structuralPauseRatio": 0.4,
        "deepThinkingRatio": 0.15,
        "pitfallFrequency": 0.0,
        "dominantWeakness": "balanced",
    }


def _ensure_twin_row(db: Session, user_id: str) -> LearnerTwinModel:
    twin = db.get(LearnerTwinModel, user_id)
    if twin is None:
        twin = LearnerTwinModel(
            user_id=user_id,
            schema_version="twin-v1",
            server_twin_version=1,
            total_sessions=0,
            total_solved=0,
            dominant_weakness="balanced",
            habit_profile=_default_habit_profile(),
            concept_mastery={},
            recent_sessions=[],
        )
        db.add(twin)
    return twin


@router.post("/device-session", response_model=AuthTokenResponse)
def create_or_resume_device_session(
    body: DeviceSessionRequest,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """BR-01：基于端侧匿名 device_uuid 初始化或恢复会话，签发短期 JWT 与刷新令牌。"""
    refresh = create_refresh_token()
    refresh_hash = hash_token(refresh)

    device = db.get(DeviceSessionModel, body.deviceUuid)
    if device is None:
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        user = UserModel(user_id=user_id, is_anonymous=True)
        db.add(user)
        db.flush()
        _ensure_twin_row(db, user_id)
        device = DeviceSessionModel(
            device_uuid=body.deviceUuid,
            user_id=user_id,
            refresh_token_hash=refresh_hash,
            last_active_at=utcnow(),
        )
        db.add(device)
        db.commit()
        is_anon = True
    else:
        user = db.get(UserModel, device.user_id)
        if user is None:
            user = UserModel(user_id=device.user_id, is_anonymous=True)
            db.add(user)
            db.flush()
        _ensure_twin_row(db, user.user_id)
        device.refresh_token_hash = refresh_hash
        device.last_active_at = utcnow()
        db.commit()
        user_id = user.user_id
        is_anon = user.is_anonymous

    access = create_access_token(user_id=user_id, device_uuid=body.deviceUuid, is_anonymous=is_anon)
    return AuthTokenResponse(
        userId=user_id,
        accessToken=access,
        refreshToken=refresh,
        expiresInSec=settings.jwt_access_ttl_sec,
        isAnonymous=is_anon,
    )


@router.post("/refresh", response_model=AuthTokenResponse)
def refresh_device_token(
    body: RefreshTokenRequest,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    token_hash = hash_token(body.refreshToken)
    device = db.scalar(
        select(DeviceSessionModel).where(DeviceSessionModel.refresh_token_hash == token_hash)
    )
    if device is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")

    user = db.get(UserModel, device.user_id)
    is_anon = user.is_anonymous if user else True
    new_refresh = create_refresh_token()
    device.refresh_token_hash = hash_token(new_refresh)
    device.last_active_at = utcnow()
    db.commit()

    access = create_access_token(user_id=device.user_id, device_uuid=device.device_uuid, is_anonymous=is_anon)
    return AuthTokenResponse(
        userId=device.user_id,
        accessToken=access,
        refreshToken=new_refresh,
        expiresInSec=settings.jwt_access_ttl_sec,
        isAnonymous=is_anon,
    )


def _merge_twins(target: LearnerTwinModel, source: LearnerTwinModel) -> None:
    """在单事务中按加权会话数合并匿名设备的数字孪生到正式账号。"""
    n_t = max(0, target.total_sessions)
    n_s = max(0, source.total_sessions)
    total_n = n_t + n_s

    merged_mastery = dict(target.concept_mastery or {})
    for tag, s_val in (source.concept_mastery or {}).items():
        if not isinstance(s_val, dict):
            continue
        t_val = merged_mastery.get(tag)
        if not isinstance(t_val, dict):
            merged_mastery[tag] = dict(s_val)
        else:
            t_att = int(t_val.get("attempts", 0))
            s_att = int(s_val.get("attempts", 0))
            denom = max(1, t_att + s_att)
            merged_mastery[tag] = {
                **t_val,
                "masteryProb": round(
                    (float(t_val.get("masteryProb", 0.35)) * t_att + float(s_val.get("masteryProb", 0.35)) * s_att)
                    / denom,
                    4,
                ),
                "attempts": t_att + s_att,
                "pitfallHits": int(t_val.get("pitfallHits", 0)) + int(s_val.get("pitfallHits", 0)),
                "lastPracticedAt": max(int(t_val.get("lastPracticedAt", 0)), int(s_val.get("lastPracticedAt", 0))),
                "streak": max(int(t_val.get("streak", 0)), int(s_val.get("streak", 0))),
            }

    if total_n > 0:
        th = target.habit_profile or _default_habit_profile()
        sh = source.habit_profile or _default_habit_profile()
        merged_habit = dict(th)
        for field in (
            "avgMomentum",
            "avgEraseRatio",
            "avgPauseZScore",
            "structuralPauseRatio",
            "deepThinkingRatio",
            "pitfallFrequency",
        ):
            merged_habit[field] = round(
                (float(th.get(field, 0.0)) * n_t + float(sh.get(field, 0.0)) * n_s) / total_n, 3
            )
        merged_habit["sessionsCount"] = total_n
        target.habit_profile = merged_habit

    seen_ids: set[str] = set()
    combined_recent: list[dict] = []
    for item in list(target.recent_sessions or []) + list(source.recent_sessions or []):
        sid = str(item.get("sessionId", "")) if isinstance(item, dict) else ""
        if sid and sid not in seen_ids:
            seen_ids.add(sid)
            combined_recent.append(item)
    combined_recent.sort(key=lambda x: int(x.get("capturedAt", 0)))

    target.concept_mastery = merged_mastery
    target.total_sessions = total_n
    target.total_solved = target.total_solved + source.total_solved
    target.preferred_style = target.preferred_style or source.preferred_style
    target.recent_sessions = combined_recent[-20:]
    target.server_twin_version += 1
    target.updated_at = utcnow()


@router.post("/bind", response_model=AuthTokenResponse)
def bind_anonymous_device_to_account(
    body: BindAccountRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """BR-01：将匿名设备绑定到手机号/学号等正式账号，并在同一 ACID 事务内迁移合并历史会话与数字孪生。"""
    device = db.get(DeviceSessionModel, body.deviceUuid)
    if device is None or device.user_id != principal.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Device does not match active session")

    current_user = db.get(UserModel, principal.user_id)
    if current_user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    existing_account = db.scalar(
        select(UserModel).where(UserModel.account_identifier == body.accountIdentifier)
    )
    merged_sessions = 0
    target_user = current_user

    if existing_account is None:
        current_user.account_identifier = body.accountIdentifier
        current_user.is_anonymous = False
        current_user.updated_at = utcnow()
    elif existing_account.user_id != current_user.user_id:
        target_user = existing_account
        target_twin = _ensure_twin_row(db, target_user.user_id)
        source_twin = db.get(LearnerTwinModel, current_user.user_id)

        # 1. 原子迁移 learning_sessions 归属
        res = db.execute(
            update(LearningSessionModel)
            .where(LearningSessionModel.user_id == current_user.user_id)
            .values(user_id=target_user.user_id)
        )
        merged_sessions = int(res.rowcount or 0)

        # 2. 合并数字孪生
        if source_twin is not None:
            _merge_twins(target_twin, source_twin)

        # 3. 迁移设备归属并清理旧匿名缓存
        device.user_id = target_user.user_id
        cache.delete(f"twin:{current_user.user_id}")
        cache.delete(f"twin:{target_user.user_id}")

    new_refresh = create_refresh_token()
    device.refresh_token_hash = hash_token(new_refresh)
    device.last_active_at = utcnow()
    db.commit()

    access = create_access_token(
        user_id=target_user.user_id,
        device_uuid=device.device_uuid,
        is_anonymous=False,
    )
    return AuthTokenResponse(
        userId=target_user.user_id,
        accessToken=access,
        refreshToken=new_refresh,
        expiresInSec=settings.jwt_access_ttl_sec,
        isAnonymous=False,
        mergedSessions=merged_sessions,
    )
