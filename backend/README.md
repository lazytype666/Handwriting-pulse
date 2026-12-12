# 《笔迹脉搏》独立智能体与托管网关后端（FastAPI + PostgreSQL 16 + Redis）

本服务完整实现 [FULLSTACK_DEV_REQUIREMENTS.md](../docs/FULLSTACK_DEV_REQUIREMENTS.md) 与 [LEARNING_AGENT_SPEC.md](../docs/LEARNING_AGENT_SPEC.md) 定义的 `BR-01` 至 `BR-05` 全部接口与数据库交互模式。

## 1. 快速启动

### 方式 A：本地零依赖快速联调（自动使用 SQLite WAL + 内存 LRU 缓存）

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 方式 B：生产级 PostgreSQL 16 + Redis 7 一键启动

```bash
cd backend
docker compose up -d
```

打开 Swagger 接口文档：`http://127.0.0.1:8000/docs`，健康检查：`GET http://127.0.0.1:8000/health`。

## 2. 接口清单（BR-01 ~ BR-05）

| 需求编号 | 路由 | 功能说明 |
| :--- | :--- | :--- |
| `BR-01` | `POST /v1/auth/device-session` | 基于端侧匿名 `deviceUuid` 签发短期 JWT + 刷新令牌 |
| `BR-01` | `POST /v1/auth/refresh` | 刷新令牌轮换 |
| `BR-01` | `POST /v1/auth/bind` | 绑定手机号/学号并在单事务内原子合并匿名历史会话与数字孪生 |
| `BR-02` | `POST /v1/telemetry/session` | `extra="forbid"` 严格拒收原始坐标；`session_id` 幂等入库并原子更新 `learner_twins` |
| `BR-03` | `POST /v1/graph/prewarm` | Redis → PostgreSQL → Single-Flight LLM 写穿解题图谱共享缓存（降本 70%+） |
| `BR-03` | `POST /v1/vlm/recognize` | 托管商业 VLM 图片识题代理，隐藏客户端 API Key + 单设备限流 |
| `BR-04` | `POST /v1/agent/coach-report` | 聚合近 14 天同考点历史会话与周环比斜率，生成个性化教练报告 |
| `BR-04` | `GET /v1/twin/{user_id}` | 多端登录/重装恢复完整 `LearnerCognitiveTwin` 与最近 20 条会话摘要 |
| `BR-05` | `POST /v1/dataset/annotated-session` | 仅用户显式勾选授权接收 `2.0-annotated` 样本，自动脱敏 PII 并落盘索引 |

## 3. 自动化测试与周期任务

```bash
pytest backend/tests/test_api_e2e.py -v
python backend/scripts/weekly_retrain_and_bkt_em.py --export-dir ./backend/storage/weekly_export
```
