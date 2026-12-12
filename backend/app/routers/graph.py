from __future__ import annotations

import time
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import update
from sqlalchemy.orm import Session

from ..cache import cache
from ..config import settings
from ..database import get_db
from ..graph_compiler import (
    compute_problem_hash,
    generate_solution_graph_via_llm,
    get_problem_flight_lock,
    normalize_problem_key,
    recognize_problem_via_vlm,
)
from ..models import SolutionGraphCacheModel, utcnow
from ..schemas import (
    GraphPrewarmRequest,
    GraphPrewarmResponse,
    VlmRecognizeRequest,
    VlmRecognizeResponse,
)
from ..security import AuthPrincipal, enforce_rate_limit

router = APIRouter(prefix="/v1", tags=["graph-and-vlm"])

GRAPH_REDIS_TTL_SEC = 86400 * 7


def _row_to_entry(row: SolutionGraphCacheModel) -> dict:
    return {
        "problemKey": row.normalized_text,
        "problemText": row.normalized_text,
        "steps": row.steps_json,
        "commonPitfalls": row.pitfalls_json,
        "hintsByStyle": row.hints_by_style,
        "sourceMode": "cloud_prewarm",
        "updatedAt": int(time.time() * 1000),
    }


@router.post("/vlm/recognize", response_model=VlmRecognizeResponse)
async def proxy_vlm_recognize(
    body: VlmRecognizeRequest,
    _principal: AuthPrincipal = Depends(enforce_rate_limit("vlm", settings.llm_rate_limit_per_min)),
) -> VlmRecognizeResponse:
    """BR-03：代理商业 VLM 图片识题，隐藏前端 API Key 并施加单设备滑动窗口限流。"""
    if not body.imageDataUrl.startswith("data:image/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image data URL")
    try:
        problem_text, confidence, provider = await recognize_problem_via_vlm(body.imageDataUrl)
        return VlmRecognizeResponse(problemText=problem_text, confidence=confidence, provider=provider)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/graph/prewarm", response_model=GraphPrewarmResponse)
async def prewarm_solution_graph(
    body: GraphPrewarmRequest,
    _principal: AuthPrincipal = Depends(enforce_rate_limit("graph", settings.llm_rate_limit_per_min)),
    db: Session = Depends(get_db),
) -> GraphPrewarmResponse:
    """
    BR-03：Read-Through + Write-Through 多级解题图谱共享缓存：
    1) Redis 热缓存命中 -> 毫秒级返回；
    2) PostgreSQL solution_graph_cache 命中 -> 原子递增 hit_count + 回填 Redis；
    3) 未命中 -> Single-Flight 防击穿锁 + 商业 LLM/领域编译器生成 -> 写穿 DB 与 Redis。
    """
    problem_text = (body.problemText or "").strip()
    if not problem_text and body.imageDataUrl:
        try:
            problem_text, _, _ = await recognize_problem_via_vlm(body.imageDataUrl)
        except RuntimeError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    if not problem_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="problemText or imageDataUrl is required")

    normalized = normalize_problem_key(problem_text)
    problem_hash = compute_problem_hash(normalized)
    cache_key = f"graph:{problem_hash}"

    # 1. 热缓存命中（Redis / 内存 LRU）
    hot = cache.get_json(cache_key)
    if isinstance(hot, dict) and hot.get("entry"):
        db.execute(
            update(SolutionGraphCacheModel)
            .where(SolutionGraphCacheModel.problem_hash == problem_hash)
            .values(hit_count=SolutionGraphCacheModel.hit_count + 1, updated_at=utcnow())
        )
        db.commit()
        row = db.get(SolutionGraphCacheModel, problem_hash)
        hit_cnt = row.hit_count if row else int(hot.get("hitCount", 1)) + 1
        hot["hitCount"] = hit_cnt
        cache.set_json(cache_key, hot, ttl_sec=GRAPH_REDIS_TTL_SEC)
        return GraphPrewarmResponse(
            problemHash=problem_hash,
            cacheHit=True,
            cacheLayer="redis",
            hitCount=hit_cnt,
            entry=hot["entry"],
        )

    # 2. PostgreSQL / SQLite 持久缓存命中
    row = db.get(SolutionGraphCacheModel, problem_hash)
    if row is not None:
        row.hit_count += 1
        row.updated_at = utcnow()
        db.commit()
        entry = _row_to_entry(row)
        cache.set_json(cache_key, {"entry": entry, "hitCount": row.hit_count}, ttl_sec=GRAPH_REDIS_TTL_SEC)
        return GraphPrewarmResponse(
            problemHash=problem_hash,
            cacheHit=True,
            cacheLayer="postgres",
            hitCount=row.hit_count,
            entry=entry,
        )

    # 3. Single-Flight 生成并写穿缓存
    flight_lock = get_problem_flight_lock(problem_hash)
    with flight_lock:
        # 双检锁，防止并发重复打商业 LLM
        row_again = db.get(SolutionGraphCacheModel, problem_hash)
        if row_again is not None:
            row_again.hit_count += 1
            row_again.updated_at = utcnow()
            db.commit()
            entry = _row_to_entry(row_again)
            cache.set_json(cache_key, {"entry": entry, "hitCount": row_again.hit_count}, ttl_sec=GRAPH_REDIS_TTL_SEC)
            return GraphPrewarmResponse(
                problemHash=problem_hash,
                cacheHit=True,
                cacheLayer="postgres",
                hitCount=row_again.hit_count,
                entry=entry,
            )

        entry, sealed_answer, model_tag = await generate_solution_graph_via_llm(normalized)
        new_row = SolutionGraphCacheModel(
            problem_hash=problem_hash,
            normalized_text=normalized,
            steps_json=entry["steps"],
            pitfalls_json=entry["commonPitfalls"],
            hints_by_style=entry["hintsByStyle"],
            sealed_final_answer=sealed_answer,
            model_tag=model_tag,
            hit_count=1,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        db.add(new_row)
        db.commit()

        cache.set_json(cache_key, {"entry": entry, "hitCount": 1}, ttl_sec=GRAPH_REDIS_TTL_SEC)
        layer = "compiled_fallback" if model_tag.startswith("server-domain-compiler") else "generated_llm"
        return GraphPrewarmResponse(
            problemHash=problem_hash,
            cacheHit=False,
            cacheLayer=layer,
            hitCount=1,
            entry=entry,
        )
