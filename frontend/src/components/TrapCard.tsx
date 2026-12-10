import { useState } from "react";
import { ChevronDown, ChevronUp, ShieldAlert, AlertTriangle, Info } from "lucide-react";
import type { ParadoxItem, TrapItem } from "../types/veristat";
import { ErrorBoundary } from "./ErrorBoundary";
import { ParadoxChart } from "./ParadoxChart";

interface TrapCardProps {
  card: TrapItem;
}

interface M2Finding {
  missing_col: string;
  related_col: string;
  test: string;
  fdr_p: number;
  effect_metric: string;
  effect_size: number;
}

interface M4VifItem {
  column: string;
  vif: number | null;
  vif_infinite: boolean;
}

interface M4LeakItem {
  column: string;
  leakage_type: string;
  pearson_r?: number;
  spearman_r?: number;
  normalized_mi?: number;
  linfoot_r_info?: number;
  cramers_v?: number;
  cramers_v_null_mask?: number;
}

interface M5RowItem {
  row_index: number;
  isolation_score: number;
  mahalanobis_sq: number;
  contributing_features: string[];
}

export function TrapCard({ card }: TrapCardProps) {
  const [expanded, setExpanded] = useState(card.severity === "Critical");

  const severityStyles =
    card.severity === "Critical"
      ? {
          border: "border-rose-500/35 bg-rose-950/15",
          badge: "bg-rose-500/20 text-rose-300",
          Icon: ShieldAlert,
        }
      : card.severity === "Warning"
        ? {
            border: "border-amber-500/35 bg-amber-950/15",
            badge: "bg-amber-500/20 text-amber-300",
            Icon: AlertTriangle,
          }
        : {
            border: "border-sky-500/35 bg-sky-950/15",
            badge: "bg-sky-500/20 text-sky-300",
            Icon: Info,
          };

  const SevIcon = severityStyles.Icon;
  const ev = card.evidence;

  const m2Findings = (ev.findings as M2Finding[] | undefined) ?? [];
  const paradoxes = (ev.paradoxes as ParadoxItem[] | undefined) ?? [];
  const highVif = (ev.high_vif as M4VifItem[] | undefined) ?? [];
  const leaks = (ev.target_leakage as M4LeakItem[] | undefined) ?? [];
  const topRows = (ev.top_5_suspicious_rows as M5RowItem[] | undefined) ?? [];

  return (
    <div className={`rounded-2xl border p-5 transition ${severityStyles.border}`}>
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="flex w-full items-start justify-between gap-4 text-left"
      >
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-300">
              {card.module_id}
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${severityStyles.badge}`}
            >
              <SevIcon className="h-3.5 w-3.5" />
              {card.severity}
            </span>
            <span className="font-mono text-xs font-semibold text-rose-300">
              -{card.penalty_points} pts
            </span>
            <span className="text-xs text-slate-400">{card.module_name}</span>
          </div>
          <h3 className="text-base font-semibold text-white">{card.title}</h3>
          <p className="text-sm text-slate-300">{card.summary}</p>
        </div>
        <span className="mt-1 shrink-0 rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-400">
          {expanded ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </span>
      </button>

      {expanded && (
        <div className="mt-4 space-y-4 border-t border-slate-800/80 pt-4">
          {card.affected_columns.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <span className="text-slate-400">Affected Columns:</span>
              {card.affected_columns.map((col) => (
                <span
                  key={col}
                  className="rounded-md border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-slate-200"
                >
                  {col}
                </span>
              ))}
            </div>
          )}

          {/* M2 FDR & Effect Size Table */}
          {card.module_id === "M2" && m2Findings.length > 0 && (
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/70">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Null Column</th>
                    <th className="px-3 py-2">Related Feature</th>
                    <th className="px-3 py-2">Test</th>
                    <th className="px-3 py-2">fdr_p</th>
                    <th className="px-3 py-2">effect_size</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-slate-200">
                  {m2Findings.slice(0, 5).map((f, idx) => (
                    <tr key={`${f.missing_col}-${f.related_col}-${idx}`}>
                      <td className="px-3 py-2">{f.missing_col}</td>
                      <td className="px-3 py-2">{f.related_col}</td>
                      <td className="px-3 py-2 font-sans text-slate-300">{f.test}</td>
                      <td className="px-3 py-2 text-rose-300">{f.fdr_p.toExponential(2)}</td>
                      <td className="px-3 py-2 text-amber-300">
                        {f.effect_metric}: {f.effect_size.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* M3 Simpson's Paradox Embedded Chart */}
          {card.module_id === "M3" && paradoxes.length > 0 && (
            <ErrorBoundary fallbackTitle="Failed to render Simpson's Paradox chart">
              <div className="space-y-3">
                {paradoxes.slice(0, 2).map((paradox, idx) => (
                  <ParadoxChart key={idx} paradox={paradox} />
                ))}
              </div>
            </ErrorBoundary>
          )}

          {/* M4 VIF & Leakage Metrics */}
          {card.module_id === "M4" && (leaks.length > 0 || highVif.length > 0) && (
            <div className="grid gap-3 md:grid-cols-2">
              {leaks.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                  <div className="mb-2 font-semibold text-rose-300">Target Leakage Evidence</div>
                  <div className="space-y-1.5 font-mono text-slate-200">
                    {leaks.map((l) => (
                      <div key={l.column} className="rounded bg-slate-900 p-2">
                        <div className="font-semibold text-white">{l.column}</div>
                        <div className="text-[11px] text-slate-400">
                          {l.leakage_type}
                          {l.normalized_mi !== undefined && ` | NMI=${l.normalized_mi}`}
                          {l.linfoot_r_info !== undefined && ` | r_info=${l.linfoot_r_info}`}
                          {l.pearson_r !== undefined && ` | r=${l.pearson_r}`}
                          {l.cramers_v_null_mask !== undefined &&
                            ` | null_V=${l.cramers_v_null_mask}`}
                          {l.cramers_v !== undefined && ` | V=${l.cramers_v}`}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {highVif.length > 0 && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                  <div className="mb-2 font-semibold text-amber-300">Multicollinearity (VIF)</div>
                  <div className="flex flex-wrap gap-2 font-mono">
                    {highVif.map((v) => (
                      <span
                        key={v.column}
                        className="rounded border border-slate-800 bg-slate-900 px-2.5 py-1 text-slate-200"
                      >
                        {v.column}: vif={v.vif_infinite ? "Inf" : v.vif}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* M5 Top Suspicious Rows */}
          {card.module_id === "M5" && topRows.length > 0 && (
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/70">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Row Index</th>
                    <th className="px-3 py-2">Isolation Score</th>
                    <th className="px-3 py-2">Mahalanobis D²</th>
                    <th className="px-3 py-2">Contributing Features</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-slate-200">
                  {topRows.map((row) => (
                    <tr key={row.row_index}>
                      <td className="px-3 py-2 text-amber-300">#{row.row_index}</td>
                      <td className="px-3 py-2">{row.isolation_score}</td>
                      <td className="px-3 py-2">{row.mahalanobis_sq}</td>
                      <td className="px-3 py-2 text-slate-300">
                        {row.contributing_features.join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* Generic Evidence Fallback for M1 / M6 */}
          {(card.module_id === "M1" || card.module_id === "M6") && (
            <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/70 p-3 font-mono text-xs text-slate-300">
              {JSON.stringify(ev, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
