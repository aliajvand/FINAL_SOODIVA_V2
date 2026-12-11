"use client";

import React, { useState } from "react";
import { Mic, MicOff, Send, Terminal } from "lucide-react";
import {
  DataHealthBadge,
  GlassCard,
  LiveModelProvenanceBar,
  StatusPill,
} from "@/components/ui";
import { apiPost } from "@/lib/api";

interface MobileTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  trace?: { step: string; status: string }[];
}

const MOBILE_PROMPTS = [
  "سود خالص سبد بهینه چقدر است؟",
  "فروش از دست‌رفته کسری موجودی؟",
  "مشتریان پرریسک امروز کدام‌ها هستند؟",
];

export default function MobileWhisperPage() {
  const [turns, setTurns] = useState<MobileTurn[]>([
    {
      id: "init",
      role: "assistant",
      text: "برای دریافت پاسخ قطعی درباره وضعیت فروش، ریسک مشتریان یا قیمت‌گذاری روی گوی زیر ضربه بزنید یا سوالتان را بنویسید.",
      trace: [{ step: "mcp:zero_llm_math_guard", status: "READY" }],
    },
  ]);
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);

  const ask = async (txt: string) => {
    const clean = txt.trim();
    if (!clean || busy) return;
    setQuery("");
    setTurns((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", text: clean }]);
    setBusy(true);
    try {
      const res = await apiPost<{
        response_text_fa: string;
        agent_trace?: { step: string; status: string }[];
        tool_trace?: { step: string; status: string }[];
      }>("/whisper/chat", {
        query: clean,
        channel: "MOBILE_PWA",
      });
      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          text: res.response_text_fa,
          trace: res.agent_trace ?? res.tool_trace ?? [],
        },
      ]);
    } catch {
      setTurns((prev) => [
        ...prev,
        { id: `e-${Date.now()}`, role: "assistant", text: "خطا در ارتباط با دستیار." },
      ]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-3 min-w-0">
      <LiveModelProvenanceBar moduleId="M5" compact />

      <GlassCard variant="elevated" padding="md" className="items-center text-center gap-2.5">
        <div className="w-full flex items-center justify-between gap-2">
          <StatusPill tone={listening || busy ? "accent" : "profit"} pulseDot>
            {listening ? "در حال شنیدن..." : busy ? "در حال محاسبه..." : "ویسپر آماده"}
          </StatusPill>
          <DataHealthBadge status="VERIFIED_ZERO_LEAK" label="Zero-LLM-Math" />
        </div>

        <div className="relative h-28 w-28 my-1 flex items-center justify-center">
          <div
            className="absolute inset-0 rounded-full orb-spin-slow opacity-70"
            style={{
              background:
                "conic-gradient(from 0deg, var(--brand-accent-soft), var(--finance-ai-soft), var(--finance-profit-soft), var(--brand-accent-soft))",
              filter: "blur(12px)",
            }}
          />
          <button
            type="button"
            onClick={() => setListening((l) => !l)}
            aria-label="نشان سخنگوی موبایل ویسپر"
            className={`relative h-24 w-24 rounded-full orb-breathe p-0.5 flex items-center justify-center cursor-pointer overflow-hidden ring-2 ring-[var(--border-strong)] bg-[var(--bg-canvas)] ${
              listening || busy ? "scale-105" : ""
            }`}
          >
            <img
              src="/sanjeh-logo.jpg"
              alt="نشان سخنگوی سَنجه"
              className="h-full w-full rounded-full object-cover"
            />
          </button>
        </div>

        <button
          type="button"
          onClick={() => setListening((l) => !l)}
          className="min-h-[44px] liquid-pill rounded-full px-4 inline-flex items-center gap-1.5 text-[11px] font-bold cursor-pointer"
        >
          {listening ? (
            <MicOff className="h-3.5 w-3.5 text-[var(--finance-leakage)]" />
          ) : (
            <Mic className="h-3.5 w-3.5 text-[var(--brand-accent)]" />
          )}
          <span>{listening ? "توقف" : "شروع فرمان صوتی"}</span>
        </button>

        <div className="w-full flex gap-1.5 overflow-x-auto pb-1 glass-scroll">
          {MOBILE_PROMPTS.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => void ask(p)}
              className="min-h-[44px] shrink-0 liquid-pill rounded-full px-3 text-[11px] font-bold cursor-pointer"
            >
              {p}
            </button>
          ))}
        </div>
      </GlassCard>

      {/* Mobile Chat Thread */}
      <section className="space-y-2">
        {turns.map((t) => (
          <div
            key={t.id}
            className={`rounded-[var(--card-radius)] px-3.5 py-2.5 text-[12px] leading-relaxed ${
              t.role === "user"
                ? "bg-[var(--brand-accent)] text-white ms-6"
                : "liquid-glass me-4 text-[var(--text-primary)]"
            }`}
          >
            <p>{t.text}</p>
            {t.trace && t.trace.length > 0 && (
              <div className="mt-2 pt-1.5 border-t border-[var(--border-hairline)] flex flex-wrap gap-1">
                {t.trace.map((tr, i) => (
                  <StatusPill key={i} tone="ai" icon={<Terminal className="h-3 w-3" />}>
                    <span dir="ltr" className="font-mono text-[9.5px]">
                      {tr.step}
                    </span>
                  </StatusPill>
                ))}
              </div>
            )}
          </div>
        ))}
      </section>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void ask(query);
        }}
        className="liquid-glass rounded-full p-1.5 flex items-center gap-1.5"
      >
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="پرسش متنی..."
          className="flex-1 bg-transparent px-3 py-2 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || !query.trim()}
          aria-label="ارسال پیام"
          className="h-[44px] w-[44px] rounded-full bg-[var(--brand-accent)] text-white flex items-center justify-center shrink-0 cursor-pointer disabled:opacity-50"
        >
          <Send className="h-4 w-4" />
        </button>
      </form>
    </div>
  );
}
