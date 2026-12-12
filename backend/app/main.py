from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .cache import cache
from .config import settings
from .database import init_db
from .routers import agent, auth, dataset, graph, telemetry


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="笔迹脉搏 · Handwriting Pulse Backend API",
        version="1.0.0",
        description="端云协同学习智能体后端：设备鉴权、幂等过程遥测、共享解题图谱缓存、长期教练诊断与脱敏样本回流。",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth.router)
    app.include_router(telemetry.router)
    app.include_router(graph.router)
    app.include_router(agent.router)
    app.include_router(dataset.router)

    @app.get("/health", tags=["system"])
    def health_check() -> dict:
        return {
            "ok": True,
            "service": "inkpulse-backend",
            "databaseDialect": "postgresql" if settings.database_url.startswith("postgresql") else "sqlite",
            "cacheBackend": cache.backend_name,
            "authRequired": settings.require_auth,
            "llmGatewayConfigured": bool(settings.llm_base_url and settings.llm_api_key and settings.llm_model),
        }

    return app


app = create_app()
