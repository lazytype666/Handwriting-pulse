from __future__ import annotations

import hashlib
import re
import secrets
import time
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status

from .cache import cache
from .config import settings


@dataclass
class AuthPrincipal:
    user_id: str
    device_uuid: str
    is_anonymous: bool


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(user_id: str, device_uuid: str, is_anonymous: bool = True) -> str:
    now = int(time.time())
    payload = {
        "sub": user_id,
        "dev": device_uuid,
        "anon": is_anonymous,
        "type": "access",
        "iat": now,
        "exp": now + settings.jwt_access_ttl_sec,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def create_refresh_token() -> str:
    return "rt_" + secrets.token_urlsafe(36)


def decode_access_token(token: str) -> AuthPrincipal:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        if payload.get("type") != "access" or not payload.get("sub"):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")
        return AuthPrincipal(
            user_id=str(payload["sub"]),
            device_uuid=str(payload.get("dev") or "unknown"),
            is_anonymous=bool(payload.get("anon", True)),
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc


def get_current_principal(request: Request) -> AuthPrincipal:
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return decode_access_token(token)

    if settings.require_auth:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization Bearer token",
        )
    # 仅在显式配置 REQUIRE_AUTH=false 的本地联调模式允许匿名回退
    return AuthPrincipal(user_id="default-learner", device_uuid="local-dev", is_anonymous=True)


def enforce_rate_limit(scope: str, limit_per_min: int):
    def _dep(request: Request, principal: AuthPrincipal = Depends(get_current_principal)) -> AuthPrincipal:
        key = f"{scope}:{principal.device_uuid or (request.client.host if request.client else 'anon')}"
        allowed, _ = cache.check_rate_limit(key, limit=limit_per_min, window_sec=60)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded, please retry in a moment",
            )
        return principal

    return _dep


# ============================================================================
# 防剧透与隐私脱敏过滤器（镜像 src/hints/safety.ts 红线）
# ============================================================================

SPOILER_PATTERNS = [
    re.compile(r"(?:最终答案|正确答案|答案是|答案[:：]|所以结果是|原式等于|故\s*=\s*)", re.IGNORECASE),
    re.compile(r"\\boxed\s*\{", re.IGNORECASE),
]

PII_PATTERNS = [
    (re.compile(r"(姓名|名字|学生|学号|班级|学院|学校)[:：]\s*[^\s，。,;；\n]{1,24}"), r"\1:[REDACTED]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE_REDACTED]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL_REDACTED]"),
]


def filter_safe_hint_text(text: str | None, sealed_final_answer: str | None = None) -> str:
    if not text or not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if sealed_final_answer:
        ans = sealed_final_answer.strip()
        if len(ans) >= 2 and ans in cleaned:
            cleaned = cleaned.replace(ans, "（目标结果）")
    for pat in SPOILER_PATTERNS:
        if pat.search(cleaned):
            return "先沿着当前关键条件拆解下一步变换方向，自己核对一下中间系数与边界条件。"
    return cleaned


def redact_pii_text(text: str) -> str:
    out = text
    for pat, repl in PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_dataset_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """剥离 2.0-annotated 样本中可能夹带的个人姓名、学号、班级、手机号与邮箱。"""
    cleaned = dict(snapshot)
    cog = cleaned.get("cognitiveSession")
    if isinstance(cog, dict):
        cog_copy = dict(cog)
        if isinstance(cog_copy.get("problemText"), str):
            cog_copy["problemText"] = redact_pii_text(cog_copy["problemText"])
        cleaned["cognitiveSession"] = cog_copy
    if isinstance(cleaned.get("problemText"), str):
        cleaned["problemText"] = redact_pii_text(cleaned["problemText"])
    return cleaned
