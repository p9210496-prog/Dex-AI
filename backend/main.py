from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from .web_search import get_web_search_status, search_web
except ImportError:  # Supports running with backend/ as the working directory.
    from web_search import get_web_search_status, search_web


app = FastAPI(title="DEX AI API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    web_search: bool = False
    language: Literal["id", "en"] = "id"


@app.get("/")
async def root():
    return {
        "name": "DEX AI API",
        "status": "running",
        "model_configured": False,
        "web_search": get_web_search_status(),
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/web/status")
async def web_status():
    return get_web_search_status()


@app.post("/chat")
async def chat(request: ChatRequest):
    if request.web_search:
        search = await search_web(request.message, limit=5, language=request.language)
        if search["available"]:
            provider = search["provider"]
            count = len(search["results"])
            return {
                "reply": (
                    f"Aku menemukan {count} hasil dari web menggunakan {provider}. "
                    "Model AI DEX belum diaktifkan, jadi untuk sekarang aku menampilkan "
                    "judul dan cuplikan sumber, belum membuat rangkuman AI."
                ),
                "model_configured": False,
                "web_search_enabled": True,
                "search": search,
            }

        return {
            "reply": (
                "Pencarian web belum berhasil karena semua penyedia pencarian sedang "
                "tidak tersedia atau belum dikonfigurasi. Aku tidak akan mengarang "
                "hasil pencarian."
            ),
            "model_configured": False,
            "web_search_enabled": True,
            "search": search,
        }

    return {
        "reply": (
            "DEX AI backend sudah menerima pesan. Model AI belum dihubungkan. "
            "Aktifkan tombol Cari di web untuk mengambil sumber dari internet."
        ),
        "model_configured": False,
        "web_search_enabled": False,
    }
