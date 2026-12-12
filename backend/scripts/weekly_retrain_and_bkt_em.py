#!/usr/bin/env python3
"""
BR-05 周级离线数据导出与 8 考点 Process-BKT EM 参数校准脚本。

用法：
  python backend/scripts/weekly_retrain_and_bkt_em.py --export-dir ./ml/data/collected_annotated
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import asc, select  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.models import DatasetContributionModel, LearningSessionModel  # noqa: E402


def compute_soft_obs(row: LearningSessionModel) -> float:
    habits = row.habits or {}
    progress = max(0.0, min(1.0, float(row.final_step_progress)))
    align_norm = max(0.0, min(1.0, (float(row.mean_alignment_a) + 1.0) / 2.0))
    stuck_frac = max(
        0.0,
        min(
            1.0,
            float(habits.get("stuckConceptGapRatio", 0.0))
            + 0.7 * float(habits.get("stuckCalculationRatio", 0.0)),
        ),
    )
    pitfalls = row.hit_pitfalls if isinstance(row.hit_pitfalls, list) else []
    max_p = float(row.max_pitfall_prob)
    penalty = max(0.28, min(0.55, 0.28 + 0.25 * max_p)) if pitfalls else max(0.0, max_p - 0.5) * 0.35
    return max(0.05, min(0.96, 0.46 * progress + 0.30 * align_norm + 0.24 * (1.0 - stuck_frac) - penalty))


def estimate_bkt_em(sequences: list[list[float]], iters: int = 12) -> dict[str, float]:
    """针对连续软观测 s_obs ∈ [0, 1] 的简化 EM 参数重估计 (pInit, pTransit, pSlip, pGuess)。"""
    p_init, p_transit, p_slip, p_guess = 0.35, 0.18, 0.12, 0.18
    if not sequences:
        return {"pInit": p_init, "pTransit": p_transit, "pSlip": p_slip, "pGuess": p_guess}

    for _ in range(iters):
        init_sum = 0.0
        slip_num, slip_den = 0.0, 1e-6
        guess_num, guess_den = 0.0, 1e-6
        trans_num, trans_den = 0.0, 1e-6

        for seq in sequences:
            l_cur = p_init
            for idx, s_obs in enumerate(seq):
                l_clamped = max(0.02, min(0.98, l_cur))
                p1 = (l_clamped * (1.0 - p_slip)) / max(
                    1e-6, l_clamped * (1.0 - p_slip) + (1.0 - l_clamped) * p_guess
                )
                p0 = (l_clamped * p_slip) / max(
                    1e-6, l_clamped * p_slip + (1.0 - l_clamped) * (1.0 - p_guess)
                )
                gamma = s_obs * p1 + (1.0 - s_obs) * p0
                if idx == 0:
                    init_sum += gamma
                slip_num += gamma * (1.0 - s_obs)
                slip_den += gamma
                guess_num += (1.0 - gamma) * s_obs
                guess_den += (1.0 - gamma)
                if idx > 0:
                    trans_num += max(0.0, gamma - l_clamped)
                    trans_den += (1.0 - l_clamped)
                l_cur = gamma + (1.0 - gamma) * p_transit

        p_init = max(0.08, min(0.85, init_sum / len(sequences)))
        p_slip = max(0.03, min(0.35, slip_num / slip_den))
        p_guess = max(0.03, min(0.35, guess_num / guess_den))
        if trans_den > 1e-4:
            p_transit = max(0.05, min(0.45, trans_num / trans_den))

    return {
        "pInit": round(p_init, 4),
        "pTransit": round(p_transit, 4),
        "pSlip": round(p_slip, 4),
        "pGuess": round(p_guess, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出合规 2.0-annotated 样本并重估计 8 考点 Process-BKT 参数")
    parser.add_argument("--export-dir", type=Path, default=BACKEND_ROOT / "storage" / "weekly_export")
    parser.add_argument("--mark-exported", action="store_true")
    args = parser.parse_args()

    init_db()
    args.export_dir.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as db:
        # 1. 导出通过质检的 2.0-annotated 贡献样本供 ml/train/train_pipeline.py 微调
        pending_contribs = list(
            db.scalars(
                select(DatasetContributionModel)
                .where(
                    DatasetContributionModel.quality_passed.is_(True),
                    DatasetContributionModel.exported_for_train.is_(False),
                )
                .order_by(asc(DatasetContributionModel.created_at))
            ).all()
        )
        exported_count = 0
        for item in pending_contribs:
            src = Path(item.payload_object_key)
            if src.exists():
                shutil.copy2(src, args.export_dir / src.name)
                exported_count += 1
                if args.mark_exported:
                    item.exported_for_train = True
        if args.mark_exported and exported_count > 0:
            db.commit()

        # 2. 聚合历史 learning_sessions 执行 8 考点 Process-BKT EM 校准
        sessions = list(
            db.scalars(
                select(LearningSessionModel).order_by(
                    asc(LearningSessionModel.user_id), asc(LearningSessionModel.captured_at)
                )
            ).all()
        )
        per_tag_user: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in sessions:
            s_obs = compute_soft_obs(row)
            tags = row.knowledge_tags if isinstance(row.knowledge_tags, list) else []
            for tag in tags:
                per_tag_user[str(tag)][row.user_id].append(s_obs)

        calibrated = {
            tag: {
                "users": len(u_map),
                "observations": sum(len(v) for v in u_map.values()),
                "params": estimate_bkt_em(list(u_map.values())),
            }
            for tag, u_map in per_tag_user.items()
        }

    out_bkt = args.export_dir / "calibrated_bkt_params.json"
    out_bkt.write_text(json.dumps(calibrated, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXPORTED_SAMPLES={exported_count} BKT_CONCEPTS={len(calibrated)} OUTPUT={out_bkt}")


if __name__ == "__main__":
    main()
