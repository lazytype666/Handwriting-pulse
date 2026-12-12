from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


# 跨数据库兼容类型：PostgreSQL 自动编译为原生 JSONB，SQLite 自动编译为 JSON
JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserModel(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    account_identifier: Mapped[str | None] = mapped_column(String(256), unique=True, nullable=True)
    is_anonymous: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    devices: Mapped[list[DeviceSessionModel]] = relationship(back_populates="user", cascade="all, delete-orphan")
    twin: Mapped[LearnerTwinModel | None] = relationship(back_populates="user", uselist=False, cascade="all, delete-orphan")


class DeviceSessionModel(Base):
    __tablename__ = "device_sessions"

    device_uuid: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True
    )
    refresh_token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    user: Mapped[UserModel] = relationship(back_populates="devices")


class LearnerTwinModel(Base):
    __tablename__ = "learner_twins"

    user_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True
    )
    schema_version: Mapped[str] = mapped_column(String(32), default="twin-v1", nullable=False)
    server_twin_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    total_sessions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_solved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    preferred_style: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dominant_weakness: Mapped[str] = mapped_column(String(64), default="balanced", nullable=False)
    habit_profile: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    concept_mastery: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    recent_sessions: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped[UserModel] = relationship(back_populates="twin")
    sessions: Mapped[list[LearningSessionModel]] = relationship(
        back_populates="twin", cascade="all, delete-orphan"
    )


class LearningSessionModel(Base):
    __tablename__ = "learning_sessions"
    __table_args__ = (
        Index("idx_sessions_user_time", "user_id", "captured_at"),
    )

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("learner_twins.user_id", ondelete="CASCADE"), nullable=False
    )
    problem_key: Mapped[str] = mapped_column(Text, nullable=False)
    knowledge_tags: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    total_strokes: Mapped[int] = mapped_column(Integer, nullable=False)
    total_steps_expected: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    max_matched_step_index: Mapped[int] = mapped_column(Integer, default=-1, nullable=False)
    final_step_progress: Mapped[float] = mapped_column(Float, nullable=False)
    final_anchor_gap: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_alignment_a: Mapped[float] = mapped_column(Float, nullable=False)
    max_pitfall_prob: Mapped[float] = mapped_column(Float, nullable=False)
    hit_pitfalls: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    habits: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    hint_summary: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    representative_evts: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    twin: Mapped[LearnerTwinModel] = relationship(back_populates="sessions")


class SolutionGraphCacheModel(Base):
    __tablename__ = "solution_graph_cache"
    __table_args__ = (
        Index("idx_solution_cache_hits", "hit_count", "updated_at"),
    )

    problem_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    normalized_text: Mapped[str] = mapped_column(Text, nullable=False)
    steps_json: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    pitfalls_json: Mapped[list] = mapped_column(JSONType, default=list, nullable=False)
    hints_by_style: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    sealed_final_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_tag: Mapped[str] = mapped_column(String(128), nullable=False)
    hit_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class DatasetContributionModel(Base):
    __tablename__ = "dataset_contributions"
    __table_args__ = (
        Index("idx_contributions_quality", "quality_passed", "exported_for_train", "created_at"),
    )

    contribution_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(
        String(128), ForeignKey("learner_twins.user_id", ondelete="SET NULL"), nullable=True
    )
    stroke_count: Mapped[int] = mapped_column(Integer, nullable=False)
    annotation_counts: Mapped[dict] = mapped_column(JSONType, default=dict, nullable=False)
    payload_object_key: Mapped[str] = mapped_column(Text, nullable=False)
    quality_passed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    exported_for_train: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
