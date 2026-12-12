from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any

import httpx

from .config import settings
from .security import filter_safe_hint_text

# 对齐端侧 src/engine/mathVocab.ts 的 125 维数学符号词表子集校验集合
VALID_GEOMETRIC_ROLES = {
    "logical_connector",
    "fraction_bar",
    "equation_rel",
    "calculus_operator",
    "matrix_delimiter",
    "probability_rel",
    "operand",
}

HINT_STYLES = [
    "socratic_question",
    "condition_reminder",
    "algebra_check",
    "concept_recall",
    "sanity_check",
    "step_decomposition",
]

DOMAIN_TEMPLATES = [
    {
        "pattern": re.compile(r"\\?lim\b|极限|泰勒|洛必达|无穷小|未定式", re.IGNORECASE),
        "tokens": ["\\lim", "\\to", "\\frac", "=", "0", "x"],
        "role": "calculus_operator",
        "step_goals": [
            "判定未定式类型并确定分母最低非零阶数",
            "按上下同阶原则展开分子主部或化简关键因子",
            "合并同次幂并消去公因式完成极限收敛检验",
        ],
        "pitfall_trigger": "加减项中误用局部等价无穷小或泰勒截断阶数不足",
        "pitfall_hint": "加减运算里不能直接局部替换等价无穷小，先核对分母的最低非零阶数是几阶？",
        "missing_tokens": {"\\frac": 1.2, "0": 1.0},
    },
    {
        "pattern": re.compile(r"∫|\\i{1,3}nt|积分|极坐标|二重积分|分部积分", re.IGNORECASE),
        "tokens": ["\\int", "=", "d", "x", "r", "\\theta"],
        "role": "calculus_operator",
        "step_goals": [
            "画出积分区域草图并确定坐标系与积分上下限",
            "完成变量代换并补齐面积元或微分因子",
            "按累次积分顺序逐步求原函数并核对边界代入",
        ],
        "pitfall_trigger": "极坐标或换元积分漏乘雅可比因子 r 或忘记同步变换积分限",
        "pitfall_hint": "检查变量代换后积分上下限有没有同步改写，极坐标面积元有没有补乘因子 r？",
        "missing_tokens": {"r": 1.6, "d": 1.0},
    },
    {
        "pattern": re.compile(r"矩阵|行列式|秩|Ax\s*=|方程组|\\det|\|A\|", re.IGNORECASE),
        "tokens": ["|", "=", "0", "\\lambda", "a", "r"],
        "role": "matrix_delimiter",
        "step_goals": [
            "写出系数矩阵或增广矩阵并先计算临界行列式条件",
            "对参数临界点分类讨论，避免行变换中直接除以可能为零的因式",
            "比较系数矩阵与增广矩阵的秩，归纳各情形解的结构",
        ],
        "pitfall_trigger": "未先讨论 |A|=0 临界点或行变换直接同除含参零因式",
        "pitfall_hint": "矩阵含参数时先别急着同除含参表达式，先看看行列式等于 0 对应哪几个临界点？",
        "missing_tokens": {"0": 1.5, "=": 1.0},
    },
    {
        "pattern": re.compile(r"贝叶斯|全概率|条件概率|P\(|随机变量|正态|期望|方差", re.IGNORECASE),
        "tokens": ["P", "(", "|", ")", "\\frac", "\\sum", "="],
        "role": "probability_rel",
        "step_goals": [
            "划分完备事件组并写清各分支的先验概率与条件概率",
            "利用全概率公式汇总分母各项加权和",
            "代入贝叶斯或分布标准化公式核对分子分母对应关系",
        ],
        "pitfall_trigger": "全概率分母漏乘各分支先验权重或条件概率竖杠前后写反",
        "pitfall_hint": "核对条件概率竖杠前后顺序有没有写反，以及全概率分母是否逐项乘了先验概率？",
        "missing_tokens": {"|": 1.4, "\\frac": 1.1},
    },
]

_single_flight_lock = threading.Lock()
_single_flight_events: dict[str, threading.Lock] = {}


def get_problem_flight_lock(problem_hash: str) -> threading.Lock:
    """Single-Flight 锁：防止高并发下同一道新题重复击穿到商业 LLM API。"""
    with _single_flight_lock:
        lock = _single_flight_events.get(problem_hash)
        if lock is None:
            lock = threading.Lock()
            _single_flight_events[problem_hash] = lock
        return lock


def normalize_problem_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def compute_problem_hash(problem_text: str) -> str:
    return hashlib.sha256(normalize_problem_key(problem_text).encode("utf-8")).hexdigest()


def _resolve_chat_endpoint(base: str) -> str:
    clean = base.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return clean + "/chat/completions"
    return clean + "/v1/chat/completions"


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*$", "", cleaned.strip())
    s = cleaned.find("{")
    e = cleaned.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        obj = json.loads(cleaned[s : e + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _sanitize_entry(
    problem_text: str,
    steps: list[dict[str, Any]],
    pitfalls: list[dict[str, Any]],
    hints_by_style: dict[str, Any],
    sealed_answer: str | None,
    source_mode: str = "cloud_prewarm",
) -> dict[str, Any]:
    clean_steps = []
    total = max(1, len(steps))
    for idx, st in enumerate(steps):
        goal = filter_safe_hint_text(str(st.get("goalDescription", "")), sealed_answer)
        if not goal:
            continue
        expected = [str(t) for t in (st.get("expectedTokens") or [])][:8]
        raw_logits = st.get("stepLogits") if isinstance(st.get("stepLogits"), dict) else {}
        token_weights = raw_logits.get("tokenWeights") if isinstance(raw_logits.get("tokenWeights"), dict) else {}
        if not token_weights:
            token_weights = {t: 1.0 for t in expected[:5]}
        role_weights_raw = raw_logits.get("roleWeights") if isinstance(raw_logits.get("roleWeights"), dict) else {}
        role_weights = {k: float(v) for k, v in role_weights_raw.items() if k in VALID_GEOMETRIC_ROLES}
        clean_steps.append(
            {
                "stepIndex": idx,
                "goalDescription": goal,
                "expectedTokens": expected,
                "stepLogits": {
                    "bias": float(raw_logits.get("bias", -0.8)),
                    "progressCenter": float(raw_logits.get("progressCenter", round((idx + 1) / total, 3))),
                    "tokenWeights": {str(k): float(v) for k, v in token_weights.items()},
                    "roleWeights": role_weights or {"equation_rel": 0.8},
                },
            }
        )

    clean_pitfalls = []
    for pf in pitfalls:
        trig = str(pf.get("triggerPattern", "")).strip()
        warn = filter_safe_hint_text(str(pf.get("warningHint", "")), sealed_answer)
        if not trig or not warn:
            continue
        raw_pl = pf.get("pitfallLogits") if isinstance(pf.get("pitfallLogits"), dict) else {}
        role_w_raw = raw_pl.get("roleWeights") if isinstance(raw_pl.get("roleWeights"), dict) else {}
        clean_pitfalls.append(
            {
                "triggerPattern": trig,
                "warningHint": warn,
                "pitfallLogits": {
                    "bias": float(raw_pl.get("bias", -1.4)),
                    "threshold": float(raw_pl.get("threshold", 0.65)),
                    "minLineCount": int(raw_pl.get("minLineCount", 2)),
                    "lineCountWeight": float(raw_pl.get("lineCountWeight", 0.35)),
                    "presentWeights": {
                        str(k): float(v)
                        for k, v in (raw_pl.get("presentWeights") or {}).items()
                    }
                    if isinstance(raw_pl.get("presentWeights"), dict)
                    else {},
                    "missingWeights": {
                        str(k): float(v)
                        for k, v in (raw_pl.get("missingWeights") or {}).items()
                    }
                    if isinstance(raw_pl.get("missingWeights"), dict)
                    else {},
                    "roleWeights": {k: float(v) for k, v in role_w_raw.items() if k in VALID_GEOMETRIC_ROLES},
                },
            }
        )

    safe_hints: dict[str, dict[str, str]] = {}
    first_goal = clean_steps[0]["goalDescription"] if clean_steps else "先明确题设关键条件与主干变换"
    second_goal = clean_steps[1]["goalDescription"] if len(clean_steps) > 1 else first_goal
    first_warn = clean_pitfalls[0]["warningHint"] if clean_pitfalls else "检查每一步的符号、系数与临界边界条件。"

    for style in HINT_STYLES:
        raw_tier = hints_by_style.get(style) if isinstance(hints_by_style.get(style), dict) else {}
        l0 = filter_safe_hint_text(raw_tier.get("l0"), sealed_answer) or "微提醒：核对一下当前这一步的符号与前提条件。"
        l1 = filter_safe_hint_text(raw_tier.get("l1"), sealed_answer) or f"先思考这一步的核心目标：{first_goal}"
        l2 = filter_safe_hint_text(raw_tier.get("l2"), sealed_answer) or f"可以顺着「{second_goal}」拆成两小步完成。"
        l3 = filter_safe_hint_text(raw_tier.get("l3"), sealed_answer) or f"主干方向：{first_goal} → {second_goal}；留意：{first_warn}"
        safe_hints[style] = {"l0": l0, "l1": l1, "l2": l2, "l3": l3}

    return {
        "problemKey": normalize_problem_key(problem_text),
        "problemText": problem_text.strip(),
        "steps": clean_steps,
        "commonPitfalls": clean_pitfalls,
        "hintsByStyle": safe_hints,
        "sourceMode": source_mode,
        "updatedAt": int(time.time() * 1000),
    }


def compile_fallback_solution_graph(problem_text: str) -> tuple[dict[str, Any], str | None, str]:
    """当未配置商业 LLM API 或上游超时时，基于大学数学领域模板在服务端编译标准动态 Logits 图谱。"""
    matched = None
    for tmpl in DOMAIN_TEMPLATES:
        if tmpl["pattern"].search(problem_text):
            matched = tmpl
            break

    if matched:
        tokens = matched["tokens"]
        role = matched["role"]
        steps = [
            {
                "stepIndex": idx,
                "goalDescription": goal,
                "expectedTokens": tokens[:5],
                "stepLogits": {
                    "bias": -0.75,
                    "progressCenter": round((idx + 1) / len(matched["step_goals"]), 3),
                    "tokenWeights": {t: 1.1 for t in tokens[:4]},
                    "roleWeights": {role: 1.2, "equation_rel": 0.6},
                },
            }
            for idx, goal in enumerate(matched["step_goals"])
        ]
        pitfalls = [
            {
                "triggerPattern": matched["pitfall_trigger"],
                "warningHint": matched["pitfall_hint"],
                "pitfallLogits": {
                    "bias": -1.35,
                    "threshold": 0.65,
                    "minLineCount": 2,
                    "lineCountWeight": 0.38,
                    "presentWeights": {},
                    "missingWeights": matched["missing_tokens"],
                    "roleWeights": {role: -0.4},
                },
            }
        ]
    else:
        steps = [
            {
                "stepIndex": 0,
                "goalDescription": "提炼题干中的已知关系式与取值范围边界",
                "expectedTokens": ["=", "x", "0"],
                "stepLogits": {
                    "bias": -0.8,
                    "progressCenter": 0.35,
                    "tokenWeights": {"=": 1.1, "x": 0.9},
                    "roleWeights": {"equation_rel": 1.0},
                },
            },
            {
                "stepIndex": 1,
                "goalDescription": "选取对应核心定理完成等价变形与消元",
                "expectedTokens": ["=", "\\frac", "+"],
                "stepLogits": {
                    "bias": -0.75,
                    "progressCenter": 0.72,
                    "tokenWeights": {"=": 1.2, "\\frac": 0.9},
                    "roleWeights": {"equation_rel": 1.0, "fraction_bar": 0.6},
                },
            },
        ]
        pitfalls = [
            {
                "triggerPattern": "等价变形漏讨论分母为零或忽略题干隐含定义域约束",
                "warningHint": "检查变形时有没有漏掉定义域边界或分母为零的临界情况？",
                "pitfallLogits": {
                    "bias": -1.5,
                    "threshold": 0.68,
                    "minLineCount": 2,
                    "lineCountWeight": 0.35,
                    "presentWeights": {},
                    "missingWeights": {"0": 1.0},
                    "roleWeights": {"equation_rel": -0.3},
                },
            }
        ]

    entry = _sanitize_entry(
        problem_text=problem_text,
        steps=steps,
        pitfalls=pitfalls,
        hints_by_style={},
        sealed_answer=None,
        source_mode="cloud_prewarm",
    )
    return entry, None, "server-domain-compiler-v1"


async def generate_solution_graph_via_llm(problem_text: str) -> tuple[dict[str, Any], str | None, str]:
    """优先调用后端托管商业 LLM 生成带 stepLogits/pitfallLogits 的图谱；未配置或失败时平滑降级到领域编译器。"""
    if not (settings.llm_base_url and settings.llm_api_key and settings.llm_model):
        return compile_fallback_solution_graph(problem_text)

    endpoint = _resolve_chat_endpoint(settings.llm_base_url)
    prompt = (
        f"题干：{problem_text.strip()}\n\n"
        "请只输出严格合法 JSON，包含 steps(每项含 stepIndex, goalDescription, expectedTokens, stepLogits), "
        "commonPitfalls(每项含 triggerPattern, warningHint, pitfallLogits), sealedFinalAnswer, "
        "hintsByStyle(含 socratic_question, condition_reminder, algebra_check, concept_recall 各自 l1/l2/l3)。"
        "除 sealedFinalAnswer 字段外严禁在任何字段泄露最终答案。"
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                endpoint,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {settings.llm_api_key}",
                },
                json={
                    "model": settings.llm_model,
                    "stream": False,
                    "temperature": 0.15,
                    "max_tokens": 1600,
                    "messages": [
                        {"role": "system", "content": "你是大学数学解题图谱编译器，只输出严格 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
        if resp.status_code == 200:
            data = resp.json()
            raw = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            parsed = _extract_json_obj(str(raw))
            if parsed and isinstance(parsed.get("steps"), list) and len(parsed["steps"]) > 0:
                sealed = str(parsed.get("sealedFinalAnswer") or "").strip() or None
                entry = _sanitize_entry(
                    problem_text=problem_text,
                    steps=parsed["steps"],
                    pitfalls=parsed.get("commonPitfalls") if isinstance(parsed.get("commonPitfalls"), list) else [],
                    hints_by_style=parsed.get("hintsByStyle") if isinstance(parsed.get("hintsByStyle"), dict) else {},
                    sealed_answer=sealed,
                    source_mode="cloud_prewarm",
                )
                return entry, sealed, settings.llm_model
    except Exception:
        pass

    return compile_fallback_solution_graph(problem_text)


async def recognize_problem_via_vlm(image_data_url: str) -> tuple[str, float, str]:
    """BR-03 托管 VLM 识题代理：隐藏前端商业 API Key。"""
    if not (settings.vlm_base_url and settings.vlm_api_key and settings.vlm_model):
        raise RuntimeError("Server VLM credentials are not configured")

    endpoint = _resolve_chat_endpoint(settings.vlm_base_url)
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            endpoint,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.vlm_api_key}",
            },
            json={
                "model": settings.vlm_model,
                "stream": False,
                "temperature": 0.1,
                "max_tokens": 800,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是大学数学公式识别助手，只提取图片完整题干与 LaTeX 公式（$...$ / $$...$$），绝不解题或给答案。",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "请提取图中数学题目题干，不要解答。"},
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                        ],
                    },
                ],
            },
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Upstream VLM HTTP {resp.status_code}")
    raw = str(resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")).strip()
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```(?:markdown|latex|md)?\s*", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*$", "", cleaned.strip()).strip()
    if not cleaned:
        raise RuntimeError("Upstream VLM returned empty problem text")
    return cleaned, 0.96, settings.vlm_model
