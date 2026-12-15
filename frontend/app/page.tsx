"use client";

import { FormEvent, useState } from "react";

// Web search is opt-in; regular chat does not call external search providers.\n\ntype WebSource = {
  title: string;
  url: string;
  snippet: string;
  source: string;
  provider: string;
  date?: string;
};

type ProviderAttempt = {
  provider: string;
  status: "success" | "failed" | "skipped";
  reason: string;
};

type WebSearchInfo = {
  available: boolean;
  provider: string | null;
  results: WebSource[];
  providers_tried: ProviderAttempt[];
  reason?: string | null;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  search?: WebSearchInfo;
};

function providerStatus(attempt: ProviderAttempt) {
  if (attempt.status === "success") return "berhasil";
  if (attempt.status === "skipped") return "dilewati";
  return "gagal";
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      content:
        "Halo! Aku DEX AI. Kamu bisa mengaktifkan Cari di web untuk mengambil informasi dan sumber dari internet. Model AI DEX sendiri belum diaktifkan, jadi hasil web akan ditampilkan sebagai sumber dan cuplikan terlebih dahulu.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [webSearch, setWebSearch] = useState(false);

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || loading) return;

    setMessages((current) => [...current, { role: "user", content: message }]);
    setInput("");
    setLoading(true);

    try {
      const baseUrl = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
      const response = await fetch(`${baseUrl}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          web_search: webSearch,
          language: "id",
        }),
      });
      if (!response.ok) throw new Error("API belum tersedia");

      const data = await response.json();
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: data.reply || "DEX AI menerima pesan.",
          search: data.search,
        },
      ]);
    } catch {
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content:
            "Server DEX AI belum aktif atau belum terhubung. Coba periksa koneksi backend.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">D</span>
          <span>
            DEX<span className="accent"> AI</span>
          </span>
        </div>
        <button
          className="new-chat"
          onClick={() =>
            setMessages([
              {
                role: "assistant",
                content:
                  "Percakapan baru dimulai. Aktifkan Cari di web saat kamu membutuhkan informasi dari internet.",
              },
            ])
          }
        >
          ＋ Percakapan baru
        </button>
        <div className="side-label">RUANG KERJA</div>
        <div className="side-item active">✦ Asisten DEX</div>
        <div className="side-item">▤ Pengetahuan</div>
        <div className="side-item">⚙ Pengaturan</div>
        <div className="side-bottom">
          DEX AI <span>Versi pengembangan</span>
        </div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <span>Asisten DEX</span>
          <span className={loading ? "status searching" : "status"}>
            <i /> {loading ? (webSearch ? "Mencari di web…" : "Memproses…") : "Sistem awal"}
          </span>
        </header>

        <div className="chat-area">
          <div className="welcome">
            <div className="orb">✦</div>
            <p className="eyebrow">SELAMAT DATANG DI</p>
            <h1>
              DEX <span>AI</span>
            </h1>
            <p className="sub">Tempat ide bertemu kecerdasan.</p>
          </div>

          <div className="messages">
            {messages.map((item, index) => (
              <div className={`message ${item.role}`} key={index}>
                <div className="avatar">{item.role === "user" ? "K" : "D"}</div>
                <div className="message-content">
                  <div className="bubble">{item.content}</div>
                  {item.search && (
                    <div className="web-panel">
                      <div className="web-panel-heading">
                        {item.search.available
                          ? `Pencarian web berhasil · ${item.search.provider}`
                          : "Pencarian web tidak tersedia"}
                      </div>
                      {item.search.providers_tried.length > 0 && (
                        <div className="provider-trail">
                          {item.search.providers_tried.map((attempt, attemptIndex) => (
                            <span key={attempt.provider}>
                              {attemptIndex > 0 ? " → " : ""}
                              {attempt.provider}: {providerStatus(attempt)}
                            </span>
                          ))}
                        </div>
                      )}
                      {item.search.results.map((source) => (
                        <a
                          className="web-source"
                          href={source.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          key={source.url}
                        >
                          <span className="source-domain">{source.source}</span>
                          <strong>{source.title}</strong>
                          {source.snippet && <span>{source.snippet}</span>}
                          {source.date && <small>{source.date}</small>}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {loading && (
              <div className="message assistant">
                <div className="avatar">D</div>
                <div className="bubble loading-bubble">
                  {webSearch ? "Sedang mencari sumber dari internet…" : "Sedang memproses…"}
                </div>
              </div>
            )}
          </div>
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <button
            className={webSearch ? "web-toggle active" : "web-toggle"}
            type="button"
            onClick={() => setWebSearch((value) => !value)}
            aria-pressed={webSearch}
            title="Aktifkan atau matikan pencarian internet"
          >
            ◉ <span>Cari di web</span>
          </button>
          <input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="Tanyakan sesuatu kepada DEX AI..."
            aria-label="Pesan untuk DEX AI"
          />
          <button
            className="send-button"
            disabled={loading || !input.trim()}
            aria-label="Kirim pesan"
          >
            {loading ? "…" : "↑"}
          </button>
        </form>
        <p className="disclaimer">
          Mode web menampilkan hasil dan tautan sumber. Rangkuman AI akan aktif setelah model DEX terhubung.
        </p>
      </section>
    </main>
  );
}
