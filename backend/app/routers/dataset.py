from __future__ import annotations

import json
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import DatasetContributionModel, LearnerTwinModel, utcnow
from ..schemas import DatasetContributionRequest, DatasetContributionResponse
from ..security import AuthPrincipal, enforce_rate_limit, sanitize_dataset_snapshot

router = APIRouter(prefix="/v1/dataset", tags=["dataset"])


@router.post("/annotated-session", response_model=DatasetContributionResponse)
def contribute_annotated_session(
    body: DatasetContributionRequest,
    principal: AuthPrincipal = Depends(enforce_rate_limit("dataset", 20)),
    db: Session = Depends(get_db),
) -> DatasetContributionResponse:
    """
    BR-05：仅在用户显式勾选授权（consentGranted=True）时接收 2.0-annotated 完整样本：
    1) 自动剥离题干中可能存在的姓名/学号/班级/手机号/邮箱；
    2) 冷数据载荷写入受控对象存储/本地目录，PostgreSQL 仅记录元数据索引与质检结果。
    """
    if not body.consentGranted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit user consent is required to upload annotated session",
        )

    sanitized = sanitize_dataset_snapshot(body.snapshot)
    strokes = sanitized.get("strokes")
    if not isinstance(strokes, list):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing strokes array")

    stroke_count = len(strokes)
    annotations = sanitized.get("annotations")
    ann_counts: dict[str, int] = {}
    if isinstance(annotations, list):
        for item in annotations:
            if isinstance(item, dict) and isinstance(item.get("label"), str):
                lbl = item["label"]
                ann_counts[lbl] = ann_counts.get(lbl, 0) + 1

    meta = sanitized.get("meta") if isinstance(sanitized.get("meta"), dict) else {}
    version = str(meta.get("version", ""))
    quality_passed = stroke_count >= 3 and version == "2.0-annotated"

    contribution_id = f"contrib_{uuid.uuid4().hex[:14]}"
    storage_dir: Path = settings.dataset_storage_dir
    storage_dir.mkdir(parents=True, exist_ok=True)
    payload_file = storage_dir / f"{contribution_id}.json"
    payload_file.write_text(json.dumps(sanitized, ensure_ascii=False), encoding="utf-8")

    linked_user = principal.user_id if db.get(LearnerTwinModel, principal.user_id) else None
    row = DatasetContributionModel(
        contribution_id=contribution_id,
        user_id=linked_user,
        stroke_count=stroke_count,
        annotation_counts=ann_counts,
        payload_object_key=payload_file.as_posix(),
        quality_passed=quality_passed,
        exported_for_train=False,
        created_at=utcnow(),
    )
    db.add(row)
    db.commit()

    return DatasetContributionResponse(
        ok=True,
        contributionId=contribution_id,
        strokeCount=stroke_count,
        qualityPassed=quality_passed,
        payloadObjectKey=row.payload_object_key,
    )


@router.get("/stats")
def dataset_contribution_stats(
    _principal: AuthPrincipal = Depends(enforce_rate_limit("dataset_read", settings.general_rate_limit_per_min)),
    db: Session = Depends(get_db),
) -> dict:
    rows = list(
        db.scalars(
            select(DatasetContributionModel)
            .order_by(desc(DatasetContributionModel.created_at))
            .limit(100)
        ).all()
    )
    return {
        "totalContributions": len(rows),
        "qualityPassedCount": sum(1 for r in rows if r.quality_passed),
        "pendingExportCount": sum(1 for r in rows if r.quality_passed and not r.exported_for_train),
    }
