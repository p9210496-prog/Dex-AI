"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

type Language = "id" | "en";
type ApiState = "checking" | "online" | "offline";

type WebSource = {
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
  id: string;
  role: "user" | "assistant";
  content: string;
  search?: WebSearchInfo;
};

type Capabilities = {
  languages?: string[];
  model?: { configured?: boolean; state?: string };
  capabilities?: { web_search?: boolean };
};

const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

const copy = {
  id: {
    language: "Bahasa",
    newChat: "Percakapan baru",
    title: "DEX AI",
    eyebrow: "RUANG KERJA DEX",
    intro: "Asisten umum yang sedang dibangun.",
    statusChecking: "Memeriksa server…",
    statusOnline: "API terhubung",
    statusOffline: "API tidak terhubung",
    modelReady: "Model inti DEX belum terhubung",
    modelInfo: "DEX sedang disiapkan sebagai asisten serbaguna, bukan hanya alat belajar bahasa. Saat ini pencarian web dapat mengambil sumber dan cuplikan; model belum membuat rangkuman atau jawaban mandiri.",
    webToggle: "Cari di web",
    webEnabled: "Pencarian web aktif",
    webDisabled: "Pencarian web nonaktif",
    placeholder: "Tulis pertanyaan untuk dicari di web…",
    send: "Cari",
    emptyPrompt: "Aktifkan Cari di web untuk mengambil sumber. Chat AI langsung belum tersedia karena model inti belum terhubung.",
    apiOffline: "Server DEX belum bisa dijangkau. Periksa alamat API dan layanan backend.",
    searchWorking: "Mencari sumber…",
    thinking: "Memproses…",
    searchUnavailable: "Pencarian web tidak tersedia",
    searchSuccess: "Sumber ditemukan",
    noResults: "Tidak ada hasil yang dapat ditampilkan.",
    provider: "Penyedia",
    sources: "Sumber",
    disclaimer: "DEX belum menjalankan model percakapan. Hasil pencarian ditampilkan sebagai referensi, bukan jawaban AI yang sudah diverifikasi.",
    apiLabel: "Status server",
    modelLabel: "Model",
    webLabel: "Pencarian web",
    unavailable: "Belum aktif",
    ready: "Tersedia",
    error: "Terjadi kesalahan saat menghubungi server. Coba lagi.",
    assistantName: "DEX",
    userName: "Kamu",
  },
  en: {
    language: "Language",
    newChat: "New chat",
    title: "DEX AI",
    eyebrow: "DEX WORKSPACE",
    intro: "A general-purpose assistant in development.",
    statusChecking: "Checking server…",
    statusOnline: "API connected",
    statusOffline: "API offline",
    modelReady: "DEX core model is not connected",
    modelInfo: "DEX is being built as a general-purpose assistant, not only a language-learning tool. Web search can currently retrieve sources and snippets; the model does not yet generate summaries or standalone answers.",
    webToggle: "Web search",
    webEnabled: "Web search enabled",
    webDisabled: "Web search disabled",
    placeholder: "Enter a question to search the web…",
    send: "Search",
    emptyPrompt: "Enable Web search to retrieve sources. Direct AI chat is unavailable until the core model is connected.",
    apiOffline: "The DEX server cannot be reached. Check the API URL and backend service.",
    searchWorking: "Searching sources…",
    thinking: "Processing…",
    searchUnavailable: "Web search unavailable",
    searchSuccess: "Sources found",
    noResults: "No results to display.",
    provider: "Provider",
    sources: "Sources",
    disclaimer: "DEX is not running its conversational model yet. Search results are references, not verified AI answers.",
    apiLabel: "Server",
    modelLabel: "Model",
    webLabel: "Web search",
    unavailable: "Unavailable",
    ready: "Available",
    error: "Something went wrong while contacting the server. Please retry.",
    assistantName: "DEX",
    userName: "You",
  },
};

function makeMessage(role: Message["role"], content: string, search?: WebSearchInfo): Message {
  return { id: crypto.randomUUID(), role, content, search };
}

function attemptLabel(attempt: ProviderAttempt, language: Language) {
  const status = language === "id"
    ? { success: "berhasil", failed: "gagal", skipped: "dilewati" }
    : { success: "success", failed: "failed", skipped: "skipped" };
  return `${attempt.provider}: ${status[attempt.status]}`;
}

export default function Home() {
  const [language, setLanguage] = useState<Language>("id");
  const t = copy[language];
  const [messages, setMessages] = useState<Message[]>([
    makeMessage(
      "assistant",
      language === "id"
        ? "Selamat datang. Aku dapat menampilkan sumber web ketika pencarian diaktifkan. Model DEX sendiri belum siap menjawab secara mandiri."
        : "Welcome. I can show web sources when search is enabled. The DEX model is not yet ready to answer independently.",
    ),
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [webSearch, setWebSearch] = useState(false);
  const [apiState, setApiState] = useState<ApiState>("checking");
  const [modelConfigured, setModelConfigured] = useState(false);
  const [webSearchAvailable, setWebSearchAvailable] = useState(false);
  const [apiMessage, setApiMessage] = useState("");
  const controllerRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_URL}/capabilities`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("API unavailable");
        return (await response.json()) as Capabilities;
      })
      .then((data) => {
        setApiState("online");
        setModelConfigured(data.model?.configured === true);
        setWebSearchAvailable(data.capabilities?.web_search === true);
      })
      .catch((error: unknown) => {
        if (error instanceof Error && error.name === "AbortError") return;
        setApiState("offline");
        setWebSearchAvailable(false);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  function startNewChat() {
    controllerRef.current?.abort();
    setLoading(false);
    setInput("");
    setApiMessage("");
    setMessages([
      makeMessage(
        "assistant",
        language === "id"
          ? "Percakapan baru dimulai. Aktifkan Cari di web untuk mengambil referensi."
          : "A new conversation has started. Enable Web search to retrieve references.",
      ),
    ]);
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || loading) return;

    setMessages((current) => [...current, makeMessage("user", message)]);
    setInput("");
    setApiMessage("");

    if (!webSearch) {
      setMessages((current) => [
        ...current,
        makeMessage("assistant", t.emptyPrompt),
      ]);
      return;
    }
    if (apiState !== "online" || !webSearchAvailable) {
      setMessages((current) => [...current, makeMessage("assistant", t.apiOffline)]);
      return;
    }

    const controller = new AbortController();
    controllerRef.current = controller;
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          message,
          web_search: true,
          language,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        const detail = typeof data.detail === "string"
          ? data.detail
          : data.detail?.message || t.error;
        setMessages((current) => [...current, makeMessage("assistant", detail)]);
        return;
      }
      setMessages((current) => [
        ...current,
        makeMessage("assistant", data.reply || t.noResults, data.search),
      ]);
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return;
      setApiMessage(t.error);
      setMessages((current) => [...current, makeMessage("assistant", t.error)]);
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
        setLoading(false);
      }
    }
  }

  const serverText = apiState === "checking"
    ? t.statusChecking
    : apiState === "online"
      ? t.statusOnline
      : t.statusOffline;

  return (
    <main className="dex-shell">
      <header className="dex-topbar">
        <a className="dex-brand" href="/" aria-label="DEX AI home">
          <span className="dex-brand-mark">D</span>
          <span>DEX<span className="brand-accent"> AI</span></span>
        </a>
        <div className="dex-top-actions">
          <div className="language-switch" aria-label={t.language}>
            <button
              type="button"
              className={language === "id" ? "selected" : ""}
              onClick={() => setLanguage("id")}
              aria-pressed={language === "id"}
            >ID</button>
            <button
              type="button"
              className={language === "en" ? "selected" : ""}
              onClick={() => setLanguage("en")}
              aria-pressed={language === "en"}
            >EN</button>
          </div>
          <button className="new-chat-button" type="button" onClick={startNewChat}>
            <span aria-hidden="true">＋</span> {t.newChat}
          </button>
        </div>
      </header>

      <section className="dex-main">
        <div className="dex-hero">
          <div className="hero-symbol">✦</div>
          <p className="hero-eyebrow">{t.eyebrow}</p>
          <h1>{t.title}<span>.</span></h1>
          <p className="hero-intro">{t.intro}</p>
        </div>

        <section className="system-status" aria-label="System status">
          <div className="status-cell">
            <span className="status-label">{t.apiLabel}</span>
            <span className={`status-value ${apiState}`}><i />{serverText}</span>
          </div>
          <div className="status-cell">
            <span className="status-label">{t.modelLabel}</span>
            <span className={`status-value ${modelConfigured ? "online" : "pending"}`}>
              <i />{modelConfigured ? t.ready : t.unavailable}
            </span>
          </div>
          <div className="status-cell">
            <span className="status-label">{t.webLabel}</span>
            <span className={`status-value ${webSearchAvailable ? "online" : "pending"}`}>
              <i />{webSearchAvailable ? t.ready : t.unavailable}
            </span>
          </div>
        </section>

        {!modelConfigured && (
          <section className="model-notice">
            <span className="notice-icon">i</span>
            <div>
              <strong>{t.modelReady}</strong>
              <p>{t.modelInfo}</p>
            </div>
          </section>
        )}

        <section className="chat-card">
          <div className="chat-card-header">
            <div>
              <span className="card-kicker">DEX / WEB</span>
              <h2>{language === "id" ? "Riset dan sumber" : "Research and sources"}</h2>
            </div>
            <span className={apiState === "online" ? "connection-chip online" : "connection-chip"}>
              <i />{serverText}
            </span>
          </div>

          <div className="messages" role="log" aria-live="polite">
            {messages.map((item) => (
              <article className={`message-row ${item.role}`} key={item.id}>
                <div className="message-avatar">{item.role === "user" ? "U" : "D"}</div>
                <div className="message-body">
                  <div className="message-author">
                    {item.role === "user" ? t.userName : t.assistantName}
                  </div>
                  <div className="message-bubble">{item.content}</div>
                  {item.search && (
                    <div className="search-results">
                      <div className="search-results-title">
                        <strong>{item.search.available ? t.searchSuccess : t.searchUnavailable}</strong>
                        {item.search.provider && <span>{t.provider}: {item.search.provider}</span>}
                      </div>
                      {item.search.providers_tried.length > 0 && (
                        <div className="provider-trail">
                          {item.search.providers_tried.map((attempt) => (
                            <span key={attempt.provider}>{attemptLabel(attempt, language)}</span>
                          ))}
                        </div>
                      )}
                      {item.search.results.length > 0 ? item.search.results.map((source) => (
                        <a
                          className="source-card"
                          href={source.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          key={source.url}
                        >
                          <span className="source-domain">{source.source}</span>
                          <strong>{source.title}</strong>
                          {source.snippet && <span className="source-snippet">{source.snippet}</span>}
                          {source.date && <small>{source.date}</small>}
                        </a>
                      )) : <p className="empty-results">{t.noResults}</p>}
                    </div>
                  )}
                </div>
              </article>
            ))}
            {loading && (
              <div className="message-row assistant">
                <div className="message-avatar">D</div>
                <div className="message-body">
                  <div className="message-author">{t.assistantName}</div>
                  <div className="message-bubble loading-text">{t.searchWorking}</div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <form className="composer" onSubmit={sendMessage}>
            <button
              className={webSearch ? "web-toggle active" : "web-toggle"}
              type="button"
              onClick={() => setWebSearch((current) => !current)}
              aria-pressed={webSearch}
              disabled={!webSearchAvailable || apiState !== "online"}
            >
              <span aria-hidden="true">⌕</span>{t.webToggle}
            </button>
            <input
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder={t.placeholder}
              aria-label={t.placeholder}
              maxLength={2000}
              disabled={apiState !== "online"}
            />
            <button className="send-button" type="submit" disabled={loading || !input.trim() || apiState !== "online"}>
              {loading ? "…" : "↑"}
            </button>
          </form>
          <div className="composer-meta">
            <span>{webSearch ? t.webEnabled : t.webDisabled}</span>
            <span>{input.length}/2000</span>
          </div>
        </section>

        {apiMessage && <p className="inline-error">{apiMessage}</p>}
        <p className="dex-disclaimer">{t.disclaimer}</p>
      </section>
    </main>
  );
}
