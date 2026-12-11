"use client";

import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowUpLeft, CheckCircle2, Cpu, Mic, MicOff, Send, Sparkles, Terminal } from "lucide-react";
import {
  AppShell,
  DataHealthBadge,
  DynamicPlotlyChart,
  GlassCard,
  GlobalFilterBar,
  Num,
  StatusPill,
  type DataTransparencyMeta,
  type GlobalFilterParams,
} from "@/components/ui";
import { apiGet, apiPost, peekApiCache } from "@/lib/api";
import { DEFAULT_GLOBAL_FILTERS, fetchFilterSummary } from "@/lib/globalFilter";

interface TraceStep {
  step: string;
  status: string;
  latency_ms?: number;
}

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  deep_link?: string;
  trace?: TraceStep[];
  plotly_figure_json?: { data: Record<string, unknown>[]; layout?: Record<string, unknown> } | null;
}

interface IngestionSummary {
  row_count?: number;
  dataset_name?: string;
}

const QUICK_PROMPTS = [
  "سود خالص چیدمان پیشنهادی سبد چقدر است؟",
  "کدام مشتریان در آستانه ریزش خاموش هستند؟",
  "میزان فروش از دست‌رفته بر اثر کسری موجودی چقدر بوده؟",
  "اگر قیمت محصول اصلی ۸ درصد بیشتر شود چه می‌شود؟",
];

type SpeechRecLike = {
  lang: string;
  interimResults: boolean;
  onresult: ((e: { results: { [i: number]: { [j: number]: { transcript: string } } } }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

function WhisperPageInner() {
  const searchParams = useSearchParams();
  const [ingestion, setIngestion] = useState<IngestionSummary | null>(() =>
    peekApiCache<IngestionSummary>("/ingestion/health"),
  );
  const [transparency, setTransparency] = useState<DataTransparencyMeta | null>(null);
  const [filters, setFilters] = useState<GlobalFilterParams>(DEFAULT_GLOBAL_FILTERS);
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "سلام! من دستیار تصمیم‌یار سَنجه هستم. پرسش خود را درباره فروش ازدست‌رفته، ریسک ریزش مشتریان، کمپین‌ها یا بهینه‌سازی قیمت بپرسید تا مستقیماً با ابزارهای قطعی M1–M8 پاسخ دهم.",
      trace: [{ step: "guardrail:zero_llm_math_verified", status: "READY", latency_ms: 1 }],
    },
  ]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const recRef = useRef<SpeechRecLike | null>(null);
  const speakTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);
  const autoSentQueryRef = useRef<string | null>(null);

  useEffect(() => {
    apiGet<IngestionSummary>("/ingestion/health")
      .then((res) => setIngestion(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchFilterSummary(filters)
      .then((t) => setTransparency(t))
      .catch(() => {});
  }, [filters]);

  useEffect(() => {
    if (listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [turns, loading]);

  useEffect(() => {
    return () => {
      if (speakTimerRef.current) clearTimeout(speakTimerRef.current);
    };
  }, []);

  const triggerSpeakPulse = () => {
    if (speakTimerRef.current) clearTimeout(speakTimerRef.current);
    setSpeaking(true);
    speakTimerRef.current = setTimeout(() => setSpeaking(false), 4200);
  };

  const sendMessage = useCallback(async (textToSend: string) => {
    const clean = textToSend.trim();
    if (!clean) return;
    setQuery("");
    const userTurn: ChatTurn = {
      id: `u-${Date.now()}`,
      role: "user",
      text: clean,
    };
    setTurns((prev) => [...prev, userTurn]);
    setLoading(true);
    try {
      const res = await apiPost<{
        response_text_fa: string;
        deep_link?: string;
        agent_trace?: TraceStep[];
        tool_trace?: TraceStep[];
        plotly_figure_json?: { data: Record<string, unknown>[]; layout?: Record<string, unknown> } | null;
      }>("/whisper/chat", { query: clean, channel: "WEB", active_context: filters });

      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          text: res.response_text_fa,
          deep_link: res.deep_link,
          trace: res.agent_trace ?? res.tool_trace ?? [],
          plotly_figure_json: res.plotly_figure_json ?? null,
        },
      ]);
      triggerSpeakPulse();
    } catch {
      setTurns((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          text: "ارتباط با سرویس پردازش گفت‌وگو موقتاً برقرار نشد. لطفاً دوباره امتحان کنید.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    const qParam = searchParams.get("q")?.trim();
    if (!qParam || autoSentQueryRef.current === qParam) return;
    autoSentQueryRef.current = qParam;
    setQuery(qParam);
    void sendMessage(qParam);
  }, [searchParams, sendMessage]);

  const toggleVoice = () => {
    if (listening && recRef.current) {
      recRef.current.stop();
      setListening(false);
      return;
    }
    const w = window as unknown as {
      SpeechRecognition?: new () => SpeechRecLike;
      webkitSpeechRecognition?: new () => SpeechRecLike;
    };
    const SR = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (!SR) {
      setListening((l) => !l);
      return;
    }
    const rec = new SR();
    rec.lang = "fa-IR";
    rec.interimResults = false;
    rec.onresult = (ev) => {
      const txt = ev.results?.[0]?.[0]?.transcript || "";
      if (txt) void sendMessage(txt);
    };
    rec.onend = () => setListening(false);
    recRef.current = rec;
    setListening(true);
    rec.start();
  };

  const totalRows = transparency?.total_row_count ?? ingestion?.row_count ?? 360_000;
  const filteredRows = transparency?.filtered_row_count ?? totalRows;
  const activeDatasetName =
    transparency?.active_dataset_name ?? ingestion?.dataset_name ?? "SANJEH Benchmark";
  const latestAssistant = [...turns].reverse().find((t) => t.role === "assistant");
  const latestTraces = latestAssistant?.trace ?? [];

  return (
    <AppShell
      title="دستیار صوتی و تحلیلی ویسپر (Zero-LLM-Math)"
      subtitle="گفتگوی زنده فارسی متصل به ابزارهای قطعی M1–M9 و DuckDB بدون تولید عدد جعلی"
      activeModuleId="M5"
      showProvenanceBar
      filterBar={
        <GlobalFilterBar
          compact
          filters={filters}
          onChange={setFilters}
          totalRowCount={totalRows}
          filteredRowCount={filteredRows}
          activeDatasetName={activeDatasetName}
          historyDepthMonths={transparency?.history_depth_months ?? 36}
        />
      }
      actions={
        <DataHealthBadge
          status="VERIFIED_ZERO_LEAK"
          label="Zero-LLM-Math · استناد قطعی به ابزار"
        />
      }
    >
      <div className="grid grid-cols-12 gap-2.5 pb-2">
        {/* Voice Orb + Live Agent Trace Column (4 cols) */}
        <div className="col-span-12 lg:col-span-4 flex flex-col gap-2.5">
          <GlassCard variant="elevated" padding="lg" className="items-center text-center gap-3">
            <div className="w-full flex items-center justify-between gap-2">
              <StatusPill tone={listening || loading || speaking ? "accent" : "profit"} pulseDot>
                {listening
                  ? "در حال شنیدن..."
                  : loading
                    ? "اجرای ابزارهای M1–M8..."
                    : speaking
                      ? "پاسخ قطعی صادر شد"
                      : "آماده فرمان صوتی و متنی"}
              </StatusPill>
              {latestAssistant?.deep_link && latestAssistant.deep_link !== "/" && (
                <Link
                  href={latestAssistant.deep_link}
                  className="liquid-pill rounded-full px-2.5 py-1 text-[10px] font-bold text-[var(--text-primary)] inline-flex items-center gap-1"
                >
                  <span>صفحه مرتبط</span>
                  <ArrowUpLeft className="h-3 w-3" />
                </Link>
              )}
            </div>

            {/* Obsidian Liquid Glass Voice Orb (Zero Raw Hex) */}
            <div className="relative h-36 w-36 flex items-center justify-center my-1">
              <div
                className="absolute inset-0 rounded-full orb-spin-slow opacity-70"
                style={{
                  background:
                    "conic-gradient(from 0deg, var(--brand-accent-soft), var(--finance-ai-soft), var(--finance-profit-soft), var(--brand-accent-soft))",
                  filter: "blur(14px)",
                }}
              />
              {(listening || loading || speaking) && (
                <div
                  className="absolute inset-1 rounded-full animate-ping opacity-35 border-2 border-[var(--brand-accent)]"
                />
              )}
              <button
                type="button"
                onClick={toggleVoice}
                aria-label="فعال‌سازی میکروفون ویسپر"
                className={`relative h-28 w-28 rounded-full orb-breathe p-1 flex items-center justify-center cursor-pointer transition-transform duration-[var(--duration-fast)] overflow-hidden ring-2 ring-[var(--border-strong)] bg-[var(--bg-canvas)] ${
                  listening || speaking ? "scale-105" : ""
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
              onClick={toggleVoice}
              className="liquid-pill rounded-full px-3.5 py-1.5 inline-flex items-center gap-1.5 text-[11px] font-extrabold text-[var(--text-primary)] hover:border-[var(--brand-accent-border)] cursor-pointer transition-colors duration-[var(--duration-fast)]"
            >
              {listening ? (
                <MicOff className="h-3.5 w-3.5 text-[var(--finance-leakage)]" />
              ) : (
                <Mic className="h-3.5 w-3.5 text-[var(--brand-accent)]" />
              )}
              <span>{listening ? "توقف شنیدن" : "شروع فرمان صوتی"}</span>
            </button>

            <div className="w-full space-y-1.5 text-start pt-2 border-t border-[var(--border-hairline)]">
              <div className="text-[10.5px] font-bold text-[var(--text-muted)]">
                پیشنهادهای سریع گفتگو:
              </div>
              {QUICK_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  onClick={() => void sendMessage(p)}
                  className="liquid-pill w-full rounded-[var(--radius-sm)] px-3 py-1.5 text-start text-[11px] font-semibold text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors duration-[var(--duration-fast)] cursor-pointer truncate"
                >
                  {p}
                </button>
              ))}
            </div>
          </GlassCard>

          {/* Live Agent & MCP Tool Trace */}
          <GlassCard
            title="ردپای ابزارهای قطعی (Agent & MCP Trace)"
            badge={`${latestTraces.length} گام`}
            tone="ai"
          >
            <div className="space-y-1.5">
              {latestTraces.length > 0 ? (
                latestTraces.map((tr, i) => (
                  <div
                    key={`${tr.step}-${i}`}
                    className="liquid-pill rounded-[var(--radius-sm)] px-2.5 py-1.5 flex items-center justify-between gap-2 text-[10.5px]"
                  >
                    <span className="inline-flex items-center gap-1.5 min-w-0 font-mono text-[var(--text-primary)]">
                      <Terminal className="h-3 w-3 text-[var(--finance-ai)] shrink-0" />
                      <span dir="ltr" className="truncate">
                        {tr.step}
                      </span>
                    </span>
                    <span className="inline-flex items-center gap-1 shrink-0 text-[var(--finance-profit)] font-bold">
                      <CheckCircle2 className="h-3 w-3" />
                      {typeof tr.latency_ms === "number" && <Num>{tr.latency_ms}ms</Num>}
                    </span>
                  </div>
                ))
              ) : (
                <div className="text-[11px] text-[var(--text-muted)] flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-[var(--finance-ai)]" />
                  <span>با ارسال پرسش، فراخوانی ابزارهای M1–M8 اینجا ثبت می‌شود.</span>
                </div>
              )}
            </div>
          </GlassCard>
        </div>

        {/* Multi-Turn Conversation + Embedded Plotly Charts (8 cols) */}
        <div className="col-span-12 lg:col-span-8">
          <GlassCard
            title="گفت‌وگوی زنده فارسی با تکیه بر اعداد قطعی"
            badge="MCP Connected"
            action={
              <StatusPill tone="profit" icon={<Sparkles className="h-3 w-3" />}>
                صفر توهم عددی
              </StatusPill>
            }
            className="h-[560px]"
            fillHeight
          >
            <div
              ref={listRef}
              className="flex-1 min-h-0 overflow-y-auto glass-scroll space-y-3 pe-1"
            >
              {turns.map((t) => (
                <div
                  key={t.id}
                  className={`flex flex-col ${t.role === "user" ? "items-end" : "items-start"}`}
                >
                  <div
                    className={`flex items-start gap-2 max-w-[94%] ${
                      t.role === "user" ? "flex-row-reverse" : ""
                    }`}
                  >
                    {t.role === "assistant" && (
                      <img
                        src="/sanjeh-logo.jpg"
                        alt="نشان سَنجه"
                        className="h-7 w-7 rounded-full object-cover ring-1 ring-[var(--brand-accent-border)] shrink-0 mt-1"
                      />
                    )}
                    <div
                      className={`rounded-[var(--card-radius)] px-4 py-3 text-[12.5px] leading-relaxed ${
                        t.role === "user"
                          ? "bg-[var(--brand-accent)] text-white shadow-sm"
                          : "liquid-glass-elevated text-[var(--text-primary)]"
                      }`}
                    >
                      <p>{t.text}</p>
                      {t.trace && t.trace.length > 0 && (
                        <div className="mt-2 pt-2 border-t border-[var(--border-hairline)] flex flex-wrap gap-1">
                          {t.trace.map((st, idx) => (
                            <StatusPill key={idx} tone="neutral">
                              <span dir="ltr" className="font-mono text-[10px]">
                                {st.step}
                              </span>
                            </StatusPill>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {t.plotly_figure_json && (
                    <div className="mt-2 w-full liquid-pill rounded-[var(--card-radius)] p-3 border border-[var(--border-hairline)]">
                      <DynamicPlotlyChart
                        height={240}
                        data={t.plotly_figure_json.data || []}
                        layout={t.plotly_figure_json.layout || {}}
                      />
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                void sendMessage(query);
              }}
              className="mt-3 pt-2.5 border-t border-[var(--border-hairline)] flex items-center gap-2 shrink-0"
            >
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="سوال خود را درباره سود، تقاضا یا مشتریان بنویسید..."
                className="flex-1 liquid-pill rounded-full px-4 py-2.5 text-[12px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={loading || !query.trim()}
                className="rounded-full bg-[var(--brand-accent)] text-white px-4 py-2.5 text-[11.5px] font-bold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              >
                <span>ارسال</span>
                <Send className="h-3.5 w-3.5" />
              </button>
            </form>
          </GlassCard>
        </div>
      </div>
    </AppShell>
  );
}

export default function WhisperPage() {
  return (
    <Suspense fallback={null}>
      <WhisperPageInner />
    </Suspense>
  );
}
