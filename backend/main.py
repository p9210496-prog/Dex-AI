"""FastAPI gateway for DEX AI.

The current API exposes health/capability status and optional web search.
It deliberately returns 503 for ordinary chat until the independently trained
DEX model is actually connected; it never pretends a placeholder is an answer.
"""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

try:
    from .web_search import get_web_search_status, search_web
except ImportError:  # Supports running with backend/ as the working directory.
    from web_search import get_web_search_status, search_web


app = FastAPI(title="DEX AI API", version="0.3.0")


def _allowed_origins() -> list[str]:
    raw = os.getenv("DEX_CORS_ORIGINS", "http://localhost:3000")
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    # A wildcard is intentionally not accepted; configure concrete frontend origins.
    if "*" in origins:
        raise RuntimeError("DEX_CORS_ORIGINS must list explicit origins; wildcard is not allowed.")
    return origins or ["http://localhost:3000"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    web_search: bool = False
    language: Literal["id", "en"] = "id"

    @field_validator("message")
    @classmethod
    def strip_and_validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must contain non-whitespace characters")
        return cleaned


def _model_status() -> dict[str, object]:
    # Switch this only after a tested DEX checkpoint and runtime are loaded.
    return {
        "configured": False,
        "state": "not_connected",
        "initialization": "random_weights_training_in_progress",
    }


@app.get("/")
async def root():
    return {
        "name": "DEX AI API",
        "status": "running",
        "model": _model_status(),
        "web_search": get_web_search_status(),
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/capabilities")
async def capabilities():
    web = get_web_search_status()
    return {
        "languages": ["id", "en"],
        "model": _model_status(),
        "capabilities": {
            "general_chat": False,
            "web_search": web["enabled"],
            "web_source_links": True,
            "ai_web_synthesis": False,
            "conversation_memory": False,
            "file_analysis": False,
            "image_generation": False,
            "voice": False,
        },
        "web_search": web,
        "message": (
            "DEX base model belum terhubung. Web search dapat mengembalikan sumber, "
            "tetapi belum menghasilkan jawaban sintetis dari model DEX."
        ),
    }


@app.get("/web/status")
async def web_status():
    return get_web_search_status()


@app.post("/chat")
async def chat(request: ChatRequest):
    if not request.web_search:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "dex_model_not_connected",
                "message": (
                    "Model inti DEX belum tersedia. Aktifkan pencarian web untuk "
                    "mengambil sumber, atau tunggu hingga checkpoint model teruji."
                ),
            },
        )

    search = await search_web(request.message, limit=5, language=request.language)
    if search["available"]:
        return {
            "reply": (
                f"DEX menemukan {len(search['results'])} sumber melalui "
                f"{search['provider']}. Model inti DEX belum terhubung, jadi ini "
                "adalah hasil pencarian dan cuplikan sumber, bukan rangkuman buatan AI."
            ),
            "model_configured": False,
            "web_search_enabled": True,
            "search": search,
        }

    return {
        "reply": (
            "Pencarian web belum berhasil karena seluruh penyedia tidak tersedia "
            "atau belum dikonfigurasi. DEX tidak akan mengarang hasil."
        ),
        "model_configured": False,
        "web_search_enabled": True,
        "search": search,
    }
