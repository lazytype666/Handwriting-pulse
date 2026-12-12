# 《笔迹脉搏》数据库交互模式与持久化架构设计

> 本文档对应已落地的后端代码 [`backend/app/`](../backend/app/)、PostgreSQL 16 初始化脚本 [`backend/sql/001_init_schema.sql`](../backend/sql/001_init_schema.sql) 以及端侧本地持久化模块 [`src/engine/storageAdapter.ts`](../src/engine/storageAdapter.ts)、[`src/agent/backendSession.ts`](../src/agent/backendSession.ts)。

---

## 一、存储分层与核心实体关系（ER 模型）

系统采用**「端侧本地文件持久化（离线优先） + Redis 热缓存/限流 + PostgreSQL 16 结构化主库 + 对象存储冷库（仅显式授权样本）」**的四层存储架构，在物理层面彻底隔离高频个人笔迹隐私与业务分析数据。

```mermaid
erDiagram
    users ||--o{ device_sessions : "owns"
    users ||--|| learner_twins : "has_twin"
    learner_twins ||--o{ learning_sessions : "aggregates"
    learner_twins ||--o{ dataset_contributions : "optionally_contributes"

    users {
        TEXT user_id PK
        TEXT account_identifier UK "绑定手机号/学号后非空"
        BOOLEAN is_anonymous
        TIMESTAMPTZ created_at
        TIMESTAMPTZ updated_at
    }

    device_sessions {
        TEXT device_uuid PK
        TEXT user_id FK
        CHAR_64 refresh_token_hash
        TIMESTAMPTZ last_active_at
    }

    learner_twins {
        TEXT user_id PK_FK
        TEXT schema_version "twin-v1"
        INTEGER server_twin_version "乐观版本递增"
        INTEGER total_sessions
        INTEGER total_solved
        TEXT preferred_style
        TEXT dominant_weakness
        JSONB habit_profile "EMA书写与心算画像"
        JSONB concept_mastery "8大考点Process-BKT"
        JSONB recent_sessions "近20题摘要"
        TIMESTAMPTZ updated_at
    }

    learning_sessions {
        TEXT session_id PK "端侧UUID幂等去重"
        TEXT user_id FK
        TEXT problem_key
        JSONB knowledge_tags "GIN索引支持考点过滤"
        INTEGER duration_ms
        INTEGER total_strokes
        REAL final_step_progress
        REAL mean_alignment_a
        REAL max_pitfall_prob
        JSONB hit_pitfalls
        JSONB habits "脱敏节律矢量,绝无坐标"
        JSONB hint_summary
        JSONB representative_evts "上限24条里程碑"
        TIMESTAMPTZ captured_at
    }

    solution_graph_cache {
        CHAR_64 problem_hash PK "sha256(规范题干)"
        TEXT normalized_text
        JSONB steps_json "含stepLogits权重"
        JSONB pitfalls_json "含pitfallLogits权重"
        JSONB hints_by_style "6风格L0-L3提示"
        TEXT sealed_final_answer "封存答案严禁前端展示"
        TEXT model_tag
        INTEGER hit_count "复用计数"
        TIMESTAMPTZ updated_at
    }

    dataset_contributions {
        TEXT contribution_id PK
        TEXT user_id FK "可空脱敏"
        INTEGER stroke_count
        JSONB annotation_counts
        TEXT payload_object_key "S3/MinIO/受控目录路径"
        BOOLEAN quality_passed
        BOOLEAN exported_for_train
        TIMESTAMPTZ created_at
    }
```

---

## 二、五大核心数据库交互模式

### 模式 1：Read-Through + Write-Through 多级共享图谱缓存（`POST /v1/graph/prewarm`）

解决核心痛点：**不同学生拍到同一道高数/线代典型题时，避免重复调用商业 LLM，把成本降低 70%+ 并把首包延迟压到 `< 20ms`**。

```mermaid
sequenceDiagram
    participant App as 移动端 (本地 SolutionCache)
    participant API as FastAPI 网关
    participant Redis as Redis 热缓存 (TTL 7天)
    participant PG as PostgreSQL solution_graph_cache
    participant LLM as 商业大模型 API

    App->>App: 查内存/本地文件缓存 (断网直接命中)
    App->>API: POST /v1/graph/prewarm (problemText)
    API->>API: problem_hash = sha256(normalize(text))
    API->>Redis: GET graph:{problem_hash}
    alt Redis 热命中
        Redis-->>API: 返回标准图谱 JSON
        API->>PG: UPDATE hit_count = hit_count + 1
        API-->>App: 200 OK (cacheHit=true, layer="redis")
    else Redis 未命中，查主库
        API->>PG: SELECT * FROM solution_graph_cache WHERE problem_hash=?
        alt PostgreSQL 持久命中
            PG-->>API: 返回缓存记录
            API->>PG: UPDATE hit_count = hit_count + 1
            API->>Redis: SETEX graph:{problem_hash} 7d
            API-->>App: 200 OK (cacheHit=true, layer="postgres")
        else 双层均未命中 (Single-Flight 防缓存击穿)
            API->>API: 获取 problem_hash 细粒度互斥锁 + 双检 DB
            API->>LLM: 请求生成 stepLogits / pitfallLogits / hintsByStyle
            LLM-->>API: 返回结构化 JSON (经防剧透过滤)
            API->>PG: INSERT INTO solution_graph_cache
            API->>Redis: SETEX graph:{problem_hash} 7d
            API-->>App: 200 OK (cacheHit=false)
        end
    end
```

* **并发防击穿**：通过 `get_problem_flight_lock(problem_hash)` 保证同一道新题在高峰并发时只向上游商业模型发一次请求，其余协程复用写穿结果。
* **安全边界**：`sealed_final_answer` 单独存入数据库字段且不在返回前端展示的提示字段中出现。

---

### 模式 2：端侧离线优先 + 后端 ACID 幂等写入（`POST /v1/telemetry/session`）

解决核心痛点：**弱网/重传时不产生重复计数、不丢数据、不阻塞手写画布，且在协议与表结构双层物理封死原始笔迹坐标**。

```mermaid
sequenceDiagram
    participant App as 移动端 (ProcessKnowledgeTracer)
    participant FS as 本地文件 inkpulse-learner-twin.json
    participant API as FastAPI /v1/telemetry/session
    participant PG as PostgreSQL (单 ACID 事务)
    participant Redis as Redis (twin:{user_id})

    App->>App: 切题/导出时本地计算 Process-BKT 与 EMA
    App->>FS: 原子覆盖写入 (.part -> moveAsync)
    Note over App,FS: 断网时到此已完整闭环，无损体验
    App->>API: 异步 POST { telemetry, twin } (Bearer JWT)
    API->>API: Pydantic extra="forbid" 强校验 (含 strokes 直接 422 拒收)
    API->>PG: BEGIN TRANSACTION
    API->>PG: INSERT INTO learning_sessions ... ON CONFLICT (session_id) DO NOTHING
    alt 新会话 (rowcount == 1)
        API->>PG: UPDATE learner_twins SET ..., server_twin_version = server_twin_version + 1
        API->>PG: COMMIT
        API->>Redis: DEL twin:{user_id} (写后失效读缓存，防脏读)
        API-->>App: 200 OK { duplicate: false, serverTwinVersion: N+1 }
    else 网络重试重复包 (rowcount == 0)
        API->>PG: COMMIT (跳过 twin 更新，保证严格幂等)
        API-->>App: 200 OK { duplicate: true, serverTwinVersion: N }
    end
```

---

### 模式 3：时间窗 + 考点索引聚合与周环比斜率读取（`POST /v1/agent/coach-report` & `GET /v1/twin/{user_id}`）

解决核心痛点：**让学习教练不只看到当前一题，而是基于数据库近 14 天真实趋势斜率给出有数据支撑的习惯诊断**。

* **读路径优化（Cache-Aside）**：`GET /v1/twin/{user_id}` 优先读 Redis `twin:{user_id}`（TTL 10 分钟），未命中时回表联查 `learner_twins` 与 `learning_sessions`（命中复合索引 `idx_sessions_user_time (user_id, captured_at DESC)` 仅扫描最近 20 条）并回填缓存；每次有新会话写入时主动删除该 Key 保证最终一致。
* **14 天趋势斜率聚合**：`POST /v1/agent/coach-report` 按 `(user_id, captured_at >= NOW() - INTERVAL '14 days')` 扫描近期记录（最多 60 条），在内存/查询中拆分为 **近 7 天** vs **前 7 天** 两个窗口，计算：
  * `eraseRatioDelta`（单笔涂改率周环比变化）
  * `structuralPauseDelta`（结构边界长停比周环比变化）
  * `momentumDelta`（平均书写动量变化）
  * `progressDelta`（解题推进度变化）
  并基于 `knowledge_tags`（PostgreSQL 原生 `JSONB GIN` 索引）筛出同考点近期历史摘要，拼装成紧凑上下文喂给大模型或服务端趋势规则引擎。

---

### 模式 4：匿名起号 → 正式账号绑定跨表合并事务（`POST /v1/auth/bind`）

解决核心痛点：**学生首次使用零注册门槛（匿名 `device_uuid` 直接起号），后续换手机或绑定学号/手机号时历史资产零丢失**。

* **单事务原子迁徙**：当检测到目标 `account_identifier` 已存在正式账号 `target_user` 时，在**同一个数据库事务**内依次完成：
  1. `UPDATE learning_sessions SET user_id = :target WHERE user_id = :anon`（无损迁移全部历史过程遥测）；
  2. 将匿名 `learner_twins` 的 `concept_mastery`（按 `attempts` 加权平均）与 `habit_profile`（按 `sessionsCount` 加权平均）及 `recent_sessions`（按 `sessionId` 去重取最近 20 条）归并写入 `target_twin`，并递增 `server_twin_version`；
  3. 更新 `device_sessions.user_id = :target` 并轮换 `refresh_token_hash`；
  4. 事务提交后双向失效 `twin:{anon}` 与 `twin:{target}` 缓存，签发绑定正式 `user_id` 的新 JWT。

---

### 模式 5：隐私隔离的冷热双通道存储（`POST /v1/dataset/annotated-session` + 周级离线任务）

解决核心痛点：**把“高频轻量业务数据”与“低频重体积原始笔迹训练样本”在物理存储与合规授权上彻底解耦**。

| 数据类别 | 授权前提 | 存储载体 | 典型单条体积 | 消费方 |
| :--- | :--- | :--- | :--- | :--- |
| **过程遥测 & 数字孪生（热数据）** | 常规使用默认脱敏采集，**绝不含 `(x,y,t)` 坐标** | PostgreSQL `learning_sessions` / `learner_twins` | `1.5 ~ 3.5 KB` | 在线教练诊断、多端恢复、Process-BKT EM 校准 |
| **2.0-annotated 微标注包（冷数据）** | 仅在 `ExportDialog` 显式勾选授权 (`consentGranted=true`) | 对象存储 / 受控文件系统 + PostgreSQL `dataset_contributions` 元数据索引 | `30 ~ 250 KB` | 周级离线脚本 `weekly_retrain_and_bkt_em.py` 导出给 `ml/train/` 微调 `CognitiveStateNet` |

入库前由 `sanitize_dataset_snapshot()` 自动正则剥离题干中可能出现的姓名、学号、班级、手机号与邮箱，并按 `strokeCount >= 3 && version == "2.0-annotated"` 写入 `quality_passed` 质检标记。

---

## 三、开发态与生产态双引擎兼容策略

为兼顾本地单机极速演示与生产高并发部署，[`backend/app/database.py`](../backend/app/database.py) 与 [`backend/app/cache.py`](../backend/app/cache.py) 实现了零代码改动的环境切换：

| 组件 | 本地零配置开发/竞赛单机模式 | 生产部署模式（`docker-compose.yml`） |
| :--- | :--- | :--- |
| **关系型主库** | SQLite 3（开启 `PRAGMA journal_mode=WAL` 与 `foreign_keys=ON`） | PostgreSQL 16（原生 `JSONB` + `GIN` 索引 + 连接池 `pool_pre_ping`） |
| **热缓存与限流** | 线程安全进程内 `OrderedDict` LRU TTL 缓存 + 滑动窗口 `deque` | Redis 7（`SETEX` 共享热缓存 + `ZREMRANGEBYSCORE / ZCARD` 原子滑动窗口限流） |
| **切换方式** | 默认留空 `DATABASE_URL` / `REDIS_URL` | 在 `.env` 填入 `DATABASE_URL=postgresql+psycopg://...` 与 `REDIS_URL=redis://...` |
