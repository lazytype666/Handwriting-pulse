from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from .config import settings
from .graph_compiler import _extract_json_obj, _resolve_chat_endpoint
from .models import LearningSessionModel
from .schemas import CoachReportRequest, CoachReportResponse
from .security import filter_safe_hint_text

WEAKNESS_LABELS = {
    "concept_gap": "定理切换与起手断链倾向",
    "calculation_carelessness": "符号化简与高涂改复算倾向",
    "boundary_oversight": "临界条件与分式/零点边界漏讨论",
    "pace_instability": "作答节奏波动与长停顿焦虑",
    "balanced": "思维与落笔节奏总体均衡",
}


def compute_14d_history_context(
    db: Session,
    user_id: str,
    target_tags: list[str],
) -> tuple[int, dict[str, float], list[dict[str, Any]]]:
    """
    BR-04 核心数据库聚合分析：
    扫描用户近 14 天历史会话，按“近 7 天 vs 前 7 天”计算涂改率、边界长停比、动量与进度周环比斜率，
    同时筛出同考点（knowledge_tags 交集）的近期表现摘要。
    """
    now = datetime.now(timezone.utc)
    cutoff_14d = now - timedelta(days=14)
    cutoff_7d = now - timedelta(days=7)

    stmt = (
        select(LearningSessionModel)
        .where(
            LearningSessionModel.user_id == user_id,
            LearningSessionModel.captured_at >= cutoff_14d,
        )
        .order_by(desc(LearningSessionModel.captured_at))
        .limit(60)
    )
    rows = list(db.scalars(stmt).all())
    if not rows:
        return 0, {}, []

    tag_set = set(target_tags)
    this_week: list[LearningSessionModel] = []
    prev_week: list[LearningSessionModel] = []
    same_tag_digests: list[dict[str, Any]] = []

    for row in rows:
        cap = row.captured_at
        if cap.tzinfo is None:
            cap = cap.replace(tzinfo=timezone.utc)
        if cap >= cutoff_7d:
            this_week.append(row)
        else:
            prev_week.append(row)

        row_tags = row.knowledge_tags if isinstance(row.knowledge_tags, list) else []
        if not tag_set or tag_set.intersection(row_tags):
            same_tag_digests.append(
                {
                    "problemKey": row.problem_key[:48],
                    "tags": row_tags,
                    "progress": round(float(row.final_step_progress), 2),
                    "pitfallProb": round(float(row.max_pitfall_prob), 2),
                    "eraseRatio": round(float((row.habits or {}).get("erasePerStrokeRatio", 0.0)), 3),
                }
            )

    def _avg_habit(items: list[LearningSessionModel], field: str) -> float:
        if not items:
            return 0.0
        return sum(float((r.habits or {}).get(field, 0.0)) for r in items) / len(items)

    delta: dict[str, float] = {}
    if this_week and prev_week:
        delta = {
            "eraseRatioDelta": round(
                _avg_habit(this_week, "erasePerStrokeRatio") - _avg_habit(prev_week, "erasePerStrokeRatio"), 4
            ),
            "structuralPauseDelta": round(
                _avg_habit(this_week, "structuralBoundaryPauseRatio")
                - _avg_habit(prev_week, "structuralBoundaryPauseRatio"),
                4,
            ),
            "momentumDelta": round(
                _avg_habit(this_week, "avgMomentumM") - _avg_habit(prev_week, "avgMomentumM"), 4
            ),
            "progressDelta": round(
                (sum(r.final_step_progress for r in this_week) / len(this_week))
                - (sum(r.final_step_progress for r in prev_week) / len(prev_week)),
                4,
            ),
        }
    elif this_week:
        delta = {
            "recent7dSessions": float(len(this_week)),
            "recent7dAvgEraseRatio": round(_avg_habit(this_week, "erasePerStrokeRatio"), 4),
            "recent7dAvgMomentum": round(_avg_habit(this_week, "avgMomentumM"), 4),
        }

    return len(rows), delta, same_tag_digests[:8]


async def build_coach_report(
    db: Session,
    user_id: str,
    payload: CoachReportRequest,
) -> CoachReportResponse:
    twin = payload.twin
    latest = payload.latestTelemetry
    target_tags = latest.knowledgeTags if latest else []
    hist_count, weekly_delta, same_tag_digests = compute_14d_history_context(db, user_id, target_tags)

    weak_concepts = sorted(
        twin.conceptMastery.values(),
        key=lambda c: (c.masteryProb, -c.pitfallHits),
    )[:3]

    if settings.llm_base_url and settings.llm_api_key and settings.llm_model:
        endpoint = _resolve_chat_endpoint(settings.llm_base_url)
        prompt = (
            "你是大学数学思维与书写习惯教练，请基于以下脱敏统计输出严格 JSON："
            '{"summary":"50字内总结","thinkingDiagnosis":"思维瓶颈分析","habitDiagnosis":"书写与心算节奏趋势","nextActionPlan":["3条具体建议"]}\n'
            f"主导倾向={WEAKNESS_LABELS.get(twin.habitProfile.dominantWeakness, '均衡')}\n"
            f"当前习惯画像={twin.habitProfile.model_dump()}\n"
            f"近14天历史会话数={hist_count}, 周环比变化={weekly_delta}\n"
            f"薄弱考点={[c.model_dump() for c in weak_concepts]}\n"
            f"同考点历史摘要={same_tag_digests}"
        )
        try:
            async with httpx.AsyncClient(timeout=18.0) as client:
                resp = await client.post(
                    endpoint,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {settings.llm_api_key}",
                    },
                    json={
                        "model": settings.llm_model,
                        "stream": False,
                        "temperature": 0.25,
                        "max_tokens": 700,
                        "messages": [
                            {"role": "system", "content": "只输出合法 JSON，不泄露任何具体题目最终数值答案。"},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
            if resp.status_code == 200:
                raw = str(resp.json().get("choices", [{}])[0].get("message", {}).get("content", ""))
                parsed = _extract_json_obj(raw)
                if parsed and parsed.get("summary") and parsed.get("thinkingDiagnosis") and parsed.get("habitDiagnosis"):
                    plans = parsed.get("nextActionPlan")
                    safe_plans = [
                        filter_safe_hint_text(str(item))
                        for item in (plans if isinstance(plans, list) else [])
                        if str(item).strip()
                    ][:4]
                    return CoachReportResponse(
                        summary=filter_safe_hint_text(str(parsed["summary"])),
                        thinkingDiagnosis=filter_safe_hint_text(str(parsed["thinkingDiagnosis"])),
                        habitDiagnosis=filter_safe_hint_text(str(parsed["habitDiagnosis"])),
                        nextActionPlan=safe_plans,
                        sourceMode="agent_backend",
                        historySessionsAnalyzed=hist_count,
                        weeklyDelta=weekly_delta,
                    )
        except Exception:
            pass

    # 服务端确定性趋势综合引擎（结合 14 天数据库聚合斜率，无上游 LLM Key 时依然给出精准趋势报告）
    hp = twin.habitProfile
    weakness_zh = WEAKNESS_LABELS.get(hp.dominantWeakness, "思维与落笔节奏总体均衡")
    trend_note = ""
    if "eraseRatioDelta" in weekly_delta:
        d_erase = weekly_delta["eraseRatioDelta"]
        trend_note = (
            f"近 7 天涂改率较上周下降 {abs(d_erase)*100:.1f}%，草稿整洁度改善；"
            if d_erase < -0.02
            else (
                f"近 7 天涂改率较上周上升 {d_erase*100:.1f}%，建议化简前先心算符号；"
                if d_erase > 0.02
                else "近两周涂改率总体稳定；"
            )
        )

    top_weak = weak_concepts[0] if weak_concepts else None
    thinking_diag = (
        f"近 14 天共分析 {hist_count} 次历史会话。当前最需巩固「{top_weak.label}」（过程掌握度 "
        f"{round(top_weak.masteryProb * 100)}%，歧路命中 {top_weak.pitfallHits} 次）；"
        f"结构边界长停占比 {round(hp.structuralPauseRatio * 100)}%，建议落笔换元或分类讨论前先用一行写出定理前提。"
        if top_weak
        else f"近 14 天共归档 {hist_count} 次练习会话，结构边界长停占比 {round(hp.structuralPauseRatio * 100)}%。"
    )

    habit_diag = (
        f"{trend_note}平均书写动量 {hp.avgMomentum:.2f}、单笔涂改率 {round(hp.avgEraseRatio * 100)}%、"
        f"深度心算静音占比 {round(hp.deepThinkingRatio * 100)}%，主导改善方向为「{weakness_zh}」。"
    )

    plans: list[str] = []
    if hp.avgEraseRatio >= 0.28:
        plans.append("将繁琐展开移至草稿边角独立验算正负号，减少主推导区擦写中断。")
    if hp.structuralPauseRatio >= 0.52:
        plans.append("在 =、∫ 或行列式大结构后停顿时，先在右上角列出可用定理名与已知边界。")
    if top_weak and top_weak.masteryProb < 0.6:
        plans.append(f"未来 2 题专项练习「{top_weak.label}」，重点核对临界零点与展开阶数。")
    if not plans:
        plans.append("当前推导节奏与心算保护配合良好，建议切换「苏格拉底」模式挑战综合压轴题。")

    return CoachReportResponse(
        summary=f"基于 {max(hist_count, twin.totalSessions)} 题过程轨迹：{weakness_zh}。",
        thinkingDiagnosis=thinking_diag,
        habitDiagnosis=habit_diag,
        nextActionPlan=plans,
        sourceMode="agent_backend",
        historySessionsAnalyzed=hist_count,
        weeklyDelta=weekly_delta,
    )
