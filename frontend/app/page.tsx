"use client";

import { FormEvent, useState } from "react";

type Message = { role: "user" | "assistant"; content: string };

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([
    { role: "assistant", content: "Halo! Aku DEX AI. Backend awal sudah disiapkan, tetapi model AI belum dihubungkan. Kamu bisa mencoba mengirim pesan." },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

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
        body: JSON.stringify({ message }),
      });
      if (!response.ok) throw new Error("API belum tersedia");
      const data = await response.json();
      setMessages((current) => [...current, { role: "assistant", content: data.reply || "DEX AI menerima pesan." }]);
    } catch {
      setMessages((current) => [...current, { role: "assistant", content: "Pesan tersimpan di tampilan, tetapi server DEX AI belum aktif atau belum terhubung." }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">D</span><span>DEX<span className="accent"> AI</span></span></div>
        <button className="new-chat" onClick={() => setMessages([{ role: "assistant", content: "Percakapan baru dimulai. Ada yang bisa kubantu?" }])}>＋ Percakapan baru</button>
        <div className="side-label">RUANG KERJA</div>
        <div className="side-item active">✦  Asisten DEX</div>
        <div className="side-item">▤  Pengetahuan</div>
        <div className="side-item">⚙  Pengaturan</div>
        <div className="side-bottom">DEX AI <span>Versi awal</span></div>
      </aside>
      <section className="main-panel">
        <header className="topbar"><span>Asisten DEX</span><span className="status"><i /> Sistem awal</span></header>
        <div className="chat-area">
          <div className="welcome"><div className="orb">✦</div><p className="eyebrow">SELAMAT DATANG DI</p><h1>DEX <span>AI</span></h1><p className="sub">Tempat ide bertemu kecerdasan.</p></div>
          <div className="messages">{messages.map((item, index) => <div className={`message ${item.role}`} key={index}><div className="avatar">{item.role === "user" ? "K" : "D"}</div><div className="bubble">{item.content}</div></div>)}</div>
        </div>
        <form className="composer" onSubmit={sendMessage}><input value={input} onChange={(event) => setInput(event.target.value)} placeholder="Tanyakan sesuatu kepada DEX AI..." aria-label="Pesan untuk DEX AI" /><button disabled={loading || !input.trim()} aria-label="Kirim pesan">{loading ? "…" : "↑"}</button></form>
        <p className="disclaimer">DEX AI masih dalam tahap pengembangan. Model AI belum diaktifkan.</p>
      </section>
    </main>
  );
}
