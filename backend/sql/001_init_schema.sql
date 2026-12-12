-- ============================================================================
-- 《笔迹脉搏》PostgreSQL 16 完整初始化 DDL (v1.0)
-- 覆盖 BR-01 ~ BR-05：身份设备、数字孪生、过程遥测、云端图谱共享缓存、标注回流
-- 隐私红线：常规业务表绝不存储任何原始 (x, y, t) 触点坐标
-- ============================================================================

-- 1. 用户主表（支持匿名设备起号与后续手机号/学号转正合并）
CREATE TABLE IF NOT EXISTS users (
  user_id             TEXT PRIMARY KEY,
  account_identifier  TEXT UNIQUE,               -- 可选：绑定后的手机号/学号哈希或账号标识
  is_anonymous        BOOLEAN NOT NULL DEFAULT TRUE,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. 设备会话与刷新令牌表（BR-01）
CREATE TABLE IF NOT EXISTS device_sessions (
  device_uuid         TEXT PRIMARY KEY,
  user_id             TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  refresh_token_hash  CHAR(64) NOT NULL,
  last_active_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_device_sessions_user
  ON device_sessions (user_id);

-- 3. 个人学习数字孪生主表（BR-02 / BR-04）
CREATE TABLE IF NOT EXISTS learner_twins (
  user_id             TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
  schema_version      TEXT NOT NULL DEFAULT 'twin-v1',
  server_twin_version INTEGER NOT NULL DEFAULT 1, -- 乐观并发控制版本号
  total_sessions      INTEGER NOT NULL DEFAULT 0,
  total_solved        INTEGER NOT NULL DEFAULT 0,
  preferred_style     TEXT,
  dominant_weakness   TEXT NOT NULL DEFAULT 'balanced',
  habit_profile       JSONB NOT NULL,             -- WritingHabitProfile EMA 画像
  concept_mastery     JSONB NOT NULL,             -- 8 大大学数学考点 Process-BKT 后验
  recent_sessions     JSONB NOT NULL DEFAULT '[]'::jsonb,
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. 单题压缩过程遥测流水表（BR-02 / BR-04，严格禁止原始坐标入库）
CREATE TABLE IF NOT EXISTS learning_sessions (
  session_id          TEXT PRIMARY KEY,           -- 端侧生成唯一 ID，ON CONFLICT 幂等去重
  user_id             TEXT NOT NULL REFERENCES learner_twins(user_id) ON DELETE CASCADE,
  problem_key         TEXT NOT NULL,
  knowledge_tags      JSONB NOT NULL,             -- 字符串数组，PostgreSQL 下支持 GIN 索引
  duration_ms         INTEGER NOT NULL,
  total_strokes       INTEGER NOT NULL,
  total_steps_expected INTEGER NOT NULL DEFAULT 1,
  max_matched_step_index INTEGER NOT NULL DEFAULT -1,
  final_step_progress REAL NOT NULL,
  final_anchor_gap    REAL NOT NULL DEFAULT 0,
  mean_alignment_a    REAL NOT NULL,
  max_pitfall_prob    REAL NOT NULL,
  hit_pitfalls        JSONB NOT NULL DEFAULT '[]'::jsonb,
  habits              JSONB NOT NULL,             -- WritingHabitMetrics 脱敏节律矢量
  hint_summary        JSONB NOT NULL,             -- 提示采纳与奖励汇总
  representative_evts JSONB NOT NULL DEFAULT '[]'::jsonb,
  captured_at         TIMESTAMPTZ NOT NULL,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_time
  ON learning_sessions (user_id, captured_at DESC);

CREATE INDEX IF NOT EXISTS idx_sessions_tags_gin
  ON learning_sessions USING GIN (knowledge_tags);

-- 5. 云端解题图谱与动态 Logits 共享缓存表（BR-03，Read-Through / Write-Through）
CREATE TABLE IF NOT EXISTS solution_graph_cache (
  problem_hash        CHAR(64) PRIMARY KEY,       -- sha256(normalizeProblemKey(problemText))
  normalized_text     TEXT NOT NULL,
  steps_json          JSONB NOT NULL,             -- 含 stepLogits
  pitfalls_json       JSONB NOT NULL,             -- 含 pitfallLogits
  hints_by_style      JSONB NOT NULL,             -- 6 风格 L0-L3 启发（严禁泄露答案）
  sealed_final_answer TEXT,                       -- 后端加密/封存答案占位，严禁向前端明文展示
  model_tag           TEXT NOT NULL,
  hit_count           INTEGER NOT NULL DEFAULT 1,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_solution_cache_hits
  ON solution_graph_cache (hit_count DESC, updated_at DESC);

-- 6. 用户显式授权贡献的 2.0-annotated 样本索引表（BR-05，冷数据落对象存储）
CREATE TABLE IF NOT EXISTS dataset_contributions (
  contribution_id     TEXT PRIMARY KEY,
  user_id             TEXT REFERENCES learner_twins(user_id) ON DELETE SET NULL,
  stroke_count        INTEGER NOT NULL,
  annotation_counts   JSONB NOT NULL,
  payload_object_key  TEXT NOT NULL,              -- S3 / MinIO / OSS / 受控本地目录路径
  quality_passed      BOOLEAN NOT NULL DEFAULT FALSE,
  exported_for_train  BOOLEAN NOT NULL DEFAULT FALSE,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_contributions_quality
  ON dataset_contributions (quality_passed, exported_for_train, created_at DESC);
