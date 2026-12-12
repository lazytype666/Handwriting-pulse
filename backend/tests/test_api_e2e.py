from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_inkpulse.db"
    contrib_dir = tmp_path / "contribs"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("DATASET_STORAGE_DIR", str(contrib_dir))

    # 重新加载配置与数据库引擎指向隔离临时库
    import app.config as cfg_mod
    import app.database as db_mod
    import app.cache as cache_mod
    import app.security as sec_mod
    import app.routers.auth as auth_r
    import app.routers.telemetry as tel_r
    import app.routers.graph as graph_r
    import app.routers.agent as agent_r
    import app.routers.dataset as ds_r
    import app.main as main_mod

    new_settings = cfg_mod.load_settings()
    cfg_mod.settings = new_settings
    sec_mod.settings = new_settings
    auth_r.settings = new_settings
    tel_r.settings = new_settings
    graph_r.settings = new_settings
    agent_r.settings = new_settings
    ds_r.settings = new_settings
    main_mod.settings = new_settings

    new_cache = cache_mod.DualTierCache(redis_url="")
    cache_mod.cache = new_cache
    sec_mod.cache = new_cache
    auth_r.cache = new_cache
    tel_r.cache = new_cache
    graph_r.cache = new_cache
    agent_r.cache = new_cache
    main_mod.cache = new_cache

    test_engine = db_mod.build_engine(new_settings.database_url)
    db_mod.engine = test_engine
    db_mod.SessionLocal.configure(bind=test_engine)
    db_mod.init_db(test_engine)

    app = main_mod.create_app()
    with TestClient(app) as tc:
        yield tc

    test_engine.dispose()


def _sample_telemetry_payload(session_id: str, user_id: str, captured_ms: int | None = None, erase_ratio: float = 0.25):
    now_ms = captured_ms if captured_ms is not None else int(time.time() * 1000)
    return {
        "userId": user_id,
        "telemetry": {
            "schemaVersion": "agent-telemetry-v1",
            "sessionId": session_id,
            "capturedAt": now_ms,
            "durationMs": 42000,
            "problemKey": "求含参矩阵 A 的秩与行列式 |A|=0 临界点",
            "knowledgeTags": ["linalg.matrix_det"],
            "totalStrokes": 18,
            "totalStepsExpected": 3,
            "maxMatchedStepIndex": 2,
            "finalStepProgress": 0.82,
            "finalAnchorGap": 0.14,
            "meanAlignmentA": 0.64,
            "maxPitfallProb": 0.72,
            "hitPitfalls": ["未先讨论 |A|=0 临界点"],
            "habits": {
                "avgMomentumM": 0.62,
                "avgSpeedRatio": 0.94,
                "pauseMedianMs": 950,
                "pauseP90Ms": 3200,
                "pauseZScoreMean": 0.45,
                "pauseZScoreP90": 1.8,
                "totalEraseCount": 4,
                "totalUndoCount": 1,
                "erasePerStrokeRatio": erase_ratio,
                "fluentDerivationRatio": 0.55,
                "deepThinkingHoldRatio": 0.18,
                "stuckCalculationRatio": 0.12,
                "stuckConceptGapRatio": 0.10,
                "pitfallDriftRatio": 0.05,
                "structuralBoundaryPauseRatio": 0.64,
            },
            "hintFeedbackSummary": {
                "hintsShown": 1,
                "acceptedCount": 1,
                "dismissedCount": 0,
                "topEffectiveStyle": "socratic_question",
                "rewardSum": 1.0,
            },
            "representativeEvents": [
                {"tOffsetMs": 12000, "kind": "step_advance", "note": "step 1", "stepIndex": 0, "score": 0.4}
            ],
        },
        "twin": {
            "schemaVersion": "twin-v1",
            "userId": user_id,
            "updatedAt": now_ms,
            "totalSessions": 1,
            "totalProblemsSolved": 1,
            "conceptMastery": {
                "linalg.matrix_det": {
                    "tag": "linalg.matrix_det",
                    "label": "行列式与矩阵秩讨论",
                    "masteryProb": 0.46,
                    "attempts": 1,
                    "pitfallHits": 1,
                    "lastPracticedAt": now_ms,
                    "streak": 0,
                    "emaAlignment": 0.64,
                }
            },
            "habitProfile": {
                "sessionsCount": 1,
                "avgMomentum": 0.62,
                "avgEraseRatio": erase_ratio,
                "avgPauseZScore": 0.45,
                "structuralPauseRatio": 0.64,
                "deepThinkingRatio": 0.18,
                "pitfallFrequency": 0.5,
                "dominantWeakness": "boundary_oversight",
            },
            "preferredHintStyle": "socratic_question",
            "recentSessions": [],
        },
    }


def test_full_backend_e2e_br01_to_br05(client: TestClient):
    # 0. Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ok"] is True

    # 1. Auth guard check (未携带 Bearer 必须拒绝)
    unauth = client.post("/v1/graph/prewarm", json={"problemText": "求极限 lim_{x->0} sin(x)/x"})
    assert unauth.status_code == 401

    # 2. BR-01: 匿名设备初始化 + 令牌刷新
    auth_resp = client.post("/v1/auth/device-session", json={"deviceUuid": "dev-android-test-001"})
    assert auth_resp.status_code == 200
    auth_data = auth_resp.json()
    user_id = auth_data["userId"]
    headers = {"Authorization": f"Bearer {auth_data['accessToken']}"}

    ref_resp = client.post("/v1/auth/refresh", json={"refreshToken": auth_data["refreshToken"]})
    assert ref_resp.status_code == 200
    headers = {"Authorization": f"Bearer {ref_resp.json()['accessToken']}"}

    # 3. BR-02 隐私红线：telemetry 中非法夹带原始坐标 strokes 必须返回 422
    bad_payload = _sample_telemetry_payload("sess_bad_01", user_id)
    bad_payload["telemetry"]["strokes"] = [{"id": 1, "points": [{"x": 10, "y": 20, "t": 100}]}]
    bad_resp = client.post("/v1/telemetry/session", json=bad_payload, headers=headers)
    assert bad_resp.status_code == 422

    # 4. BR-02 正常入库 + 幂等去重校验（相同 sessionId 重复上传不递增 serverTwinVersion）
    now_ms = int(time.time() * 1000)
    prev_week_ms = now_ms - 9 * 86400 * 1000
    p_old = _sample_telemetry_payload("sess_week_prev_01", user_id, captured_ms=prev_week_ms, erase_ratio=0.42)
    r_old = client.post("/v1/telemetry/session", json=p_old, headers=headers)
    assert r_old.status_code == 200
    v1 = r_old.json()["serverTwinVersion"]
    assert r_old.json()["duplicate"] is False

    r_dup = client.post("/v1/telemetry/session", json=p_old, headers=headers)
    assert r_dup.status_code == 200
    assert r_dup.json()["duplicate"] is True
    assert r_dup.json()["serverTwinVersion"] == v1

    p_new = _sample_telemetry_payload("sess_week_curr_02", user_id, captured_ms=now_ms, erase_ratio=0.18)
    r_new = client.post("/v1/telemetry/session", json=p_new, headers=headers)
    assert r_new.status_code == 200
    assert r_new.json()["duplicate"] is False
    assert r_new.json()["serverTwinVersion"] == v1 + 1

    # 5. BR-03 Read-Through / Write-Through 共享图谱缓存测试（首次编译 -> 二次热缓存命中 -> 清理热缓存命中 DB）
    prob_text = "求含参矩阵 $A$ 的秩，讨论 $|A|=0$ 的临界点。"
    g1 = client.post("/v1/graph/prewarm", json={"problemText": prob_text}, headers=headers)
    assert g1.status_code == 200
    g1_data = g1.json()
    assert g1_data["cacheHit"] is False
    assert g1_data["hitCount"] == 1
    assert len(g1_data["entry"]["steps"]) >= 2

    g2 = client.post("/v1/graph/prewarm", json={"problemText": prob_text}, headers=headers)
    assert g2.status_code == 200
    g2_data = g2.json()
    assert g2_data["cacheHit"] is True
    assert g2_data["cacheLayer"] == "redis"
    assert g2_data["hitCount"] == 2
    assert g2_data["problemHash"] == g1_data["problemHash"]

    # 清除热缓存后再次请求应穿透至 PostgreSQL/SQLite 持久化缓存并回填 Redis
    import app.cache as cache_mod
    cache_mod.cache.delete(f"graph:{g1_data['problemHash']}")
    g3 = client.post("/v1/graph/prewarm", json={"problemText": prob_text}, headers=headers)
    assert g3.status_code == 200
    assert g3.json()["cacheHit"] is True
    assert g3.json()["cacheLayer"] == "postgres"
    assert g3.json()["hitCount"] == 3

    # 6. BR-04 14天历史周环比斜率教练报告 + 多端孪生恢复
    coach_resp = client.post(
        "/v1/agent/coach-report",
        json={"twin": p_new["twin"], "latestTelemetry": p_new["telemetry"]},
        headers=headers,
    )
    assert coach_resp.status_code == 200
    coach_data = coach_resp.json()
    assert coach_data["historySessionsAnalyzed"] == 2
    assert "eraseRatioDelta" in coach_data["weeklyDelta"]
    assert coach_data["weeklyDelta"]["eraseRatioDelta"] < 0  # 涂改率从 0.42 降到 0.18
    assert len(coach_data["nextActionPlan"]) >= 1

    twin_resp = client.get(f"/v1/twin/{user_id}", headers=headers)
    assert twin_resp.status_code == 200
    twin_body = twin_resp.json()
    assert twin_body["twin"]["userId"] == user_id
    assert len(twin_body["twin"]["recentSessions"]) == 2

    # 跨用户越权访问必须返回 403
    forbid_resp = client.get("/v1/twin/someone_else_uid", headers=headers)
    assert forbid_resp.status_code == 403

    # 7. BR-01 账号绑定 + 跨设备匿名数据合并事务测试
    bind1 = client.post(
        "/v1/auth/bind",
        json={"deviceUuid": "dev-android-test-001", "accountIdentifier": "student_2026_001"},
        headers=headers,
    )
    assert bind1.status_code == 200
    official_uid = bind1.json()["userId"]

    # 第二台匿名设备做了一题后绑定到同一正式账号，验证历史会话自动合并
    dev2_auth = client.post("/v1/auth/device-session", json={"deviceUuid": "dev-tablet-test-002"}).json()
    dev2_headers = {"Authorization": f"Bearer {dev2_auth['accessToken']}"}
    p_dev2 = _sample_telemetry_payload("sess_dev2_03", dev2_auth["userId"], captured_ms=now_ms, erase_ratio=0.20)
    assert client.post("/v1/telemetry/session", json=p_dev2, headers=dev2_headers).status_code == 200

    bind2 = client.post(
        "/v1/auth/bind",
        json={"deviceUuid": "dev-tablet-test-002", "accountIdentifier": "student_2026_001"},
        headers=dev2_headers,
    )
    assert bind2.status_code == 200
    assert bind2.json()["userId"] == official_uid
    assert bind2.json()["mergedSessions"] == 1

    # 验证合并后新 token 可读取 3 条会话
    merged_headers = {"Authorization": f"Bearer {bind2.json()['accessToken']}"}
    merged_twin = client.get(f"/v1/twin/{official_uid}", headers=merged_headers).json()
    assert len(merged_twin["twin"]["recentSessions"]) == 3

    # 8. BR-05 脱敏标注样本贡献 + PII 自动剥离验证
    no_consent = client.post(
        "/v1/dataset/annotated-session",
        json={"consentGranted": False, "snapshot": {"strokes": []}},
        headers=merged_headers,
    )
    assert no_consent.status_code == 400

    contrib_resp = client.post(
        "/v1/dataset/annotated-session",
        json={
            "consentGranted": True,
            "snapshot": {
                "meta": {"version": "2.0-annotated", "strokeCount": 4, "pointCount": 20},
                "strokes": [{"id": 1, "points": []}, {"id": 2, "points": []}, {"id": 3, "points": []}, {"id": 4, "points": []}],
                "annotations": [{"label": "DEEP_THINKING_HOLD", "timestamp": now_ms}],
                "cognitiveSession": {"problemText": "姓名:张三 班级:计科2301 求极限 lim x->0 sin x / x 联系13800138000"},
            },
        },
        headers=merged_headers,
    )
    assert contrib_resp.status_code == 200
    c_data = contrib_resp.json()
    assert c_data["ok"] is True
    assert c_data["qualityPassed"] is True
    saved_text = Path(c_data["payloadObjectKey"]).read_text(encoding="utf-8")
    assert "张三" not in saved_text
    assert "13800138000" not in saved_text
    assert "[REDACTED]" in saved_text
