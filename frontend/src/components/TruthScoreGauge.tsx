import { ShieldAlert, ShieldCheck, ShieldQuestion, Sparkles } from "lucide-react";
import type { TruthReport } from "../types/veristat";

interface TruthScoreGaugeProps {
  report: TruthReport;
  isExplaining: boolean;
  onExplain: () => void;
}

export function TruthScoreGauge({ report, isExplaining, onExplain }: TruthScoreGaugeProps) {
  const score = report.truth_score;
  const totalPenalty = report.trap_cards.reduce((acc, c) => acc + c.penalty_points, 0);

  const tierTheme =
    score >= 85
      ? {
          ring: "#10b981",
          badge: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
          Icon: ShieldCheck,
        }
      : score >= 60
        ? {
            ring: "#f59e0b",
            badge: "border-amber-500/40 bg-amber-500/15 text-amber-300",
            Icon: ShieldQuestion,
          }
        : {
            ring: "#f43f5e",
            badge: "border-rose-500/40 bg-rose-500/15 text-rose-300",
            Icon: ShieldAlert,
          };

  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (Math.max(0, Math.min(100, score)) / 100) * circumference;
  const TierIcon = tierTheme.Icon;

  const hasFormulaRisk = report.columns.some((c) => c.formula_injection_risk);

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl">
      <div className="flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
        {/* Radial Gauge */}
        <div className="flex items-center gap-6">
          <div className="relative flex h-36 w-36 shrink-0 items-center justify-center">
            <svg className="h-36 w-36 -rotate-90" viewBox="0 0 132 132">
              <circle
                cx="66"
                cy="66"
                r={radius}
                stroke="#1e293b"
                strokeWidth="12"
                fill="none"
              />
              <circle
                cx="66"
                cy="66"
                r={radius}
                stroke={tierTheme.ring}
                strokeWidth="12"
                strokeLinecap="round"
                fill="none"
                strokeDasharray={circumference}
                strokeDashoffset={offset}
                className="transition-all duration-700"
              />
            </svg>
            <div className="absolute flex flex-col items-center">
              <span className="text-3xl font-bold tracking-tight text-white">{score}</span>
              <span className="text-[11px] uppercase tracking-wider text-slate-400">/ 100</span>
            </div>
          </div>

          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${tierTheme.badge}`}
              >
                <TierIcon className="h-4 w-4" />
                {report.risk_tier}
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs font-medium text-slate-300">
                {report.execution_mode === "supervised"
                  ? `Target-Aware (${report.target_col})`
                  : "General BI Audit"}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-3 gap-4 text-xs">
              <div>
                <p className="text-slate-400">Rows Audited</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-white">
                  {report.row_count.toLocaleString()}
                </p>
              </div>
              <div>
                <p className="text-slate-400">Columns</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-white">
                  {report.column_count}
                </p>
              </div>
              <div>
                <p className="text-slate-400">Total Penalty</p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-rose-300">
                  -{totalPenalty} pts
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Penalty Breakdown + Explain CTA */}
        <div className="flex flex-col items-start gap-3 md:items-end">
          <div className="flex flex-wrap gap-1.5">
            {report.trap_cards.length === 0 ? (
              <span className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-2.5 py-1 text-xs text-emerald-300">
                0 Statistical Traps Triggered
              </span>
            ) : (
              report.trap_cards.map((card) => (
                <span
                  key={card.module_id}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono text-xs text-rose-300"
                >
                  {card.module_id}: -{card.penalty_points}
                </span>
              ))
            )}
          </div>

          <button
            type="button"
            disabled={isExplaining}
            onClick={onExplain}
            className="inline-flex items-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-600/20 px-4 py-2 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-600/35 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4 text-indigo-300" />
            <span>
              {isExplaining ? "Generating Summary..." : "Explain Like a Business Analyst"}
            </span>
          </button>
        </div>
      </div>

      {/* PII & Formula Injection Banner */}
      {(report.pii_warnings.length > 0 || hasFormulaRisk) && (
        <div className="mt-5 rounded-xl border border-amber-500/30 bg-amber-950/25 p-3.5 text-xs text-amber-200">
          <div className="font-semibold text-amber-300">
            Security &amp; Privacy Notice (Zero Raw Row Transmission)
          </div>
          <div className="mt-1 flex flex-wrap gap-3">
            {report.pii_warnings.map((w) => (
              <span key={w.column} className="rounded bg-amber-900/40 px-2 py-0.5 font-mono">
                PII in {w.column}: {w.pii_types.join(", ")}
              </span>
            ))}
            {hasFormulaRisk && (
              <span className="rounded bg-rose-900/40 px-2 py-0.5 font-mono text-rose-200">
                CSV Formula Injection Pattern Detected
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
