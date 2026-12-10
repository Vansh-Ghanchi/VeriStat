import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ParadoxItem } from "../types/veristat";

interface ParadoxChartProps {
  paradox: ParadoxItem;
}

export function ParadoxChart({ paradox }: ParadoxChartProps) {
  if (paradox.type === "continuous_correlation_flip") {
    const data = [
      {
        label: "GLOBAL (Aggregated)",
        correlation: Number(paradox.global_r.toFixed(3)),
      },
      ...paradox.subgroups.map((sg) => ({
        label: `${sg.subgroup} (n=${sg.n})`,
        correlation: Number(sg.r.toFixed(3)),
      })),
    ];

    return (
      <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Global vs. Subgroup Correlation ({paradox.x_col} vs. {paradox.y_col})
            </h4>
            <p className="text-[11px] text-slate-400">
              Sliced by confounder <span className="font-mono text-indigo-300">{paradox.confounder}</span>{" "}
              — {Math.round(paradox.reversal_ratio * 100)}% of valid subgroups (n&ge;30) invert sign
            </p>
          </div>
        </div>

        <div className="h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <YAxis domain={[-1, 1]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  borderRadius: "0.5rem",
                  color: "#f8fafc",
                }}
              />
              <ReferenceLine y={0} stroke="#64748b" />
              <Bar
                dataKey="correlation"
                name="Pearson r"
                fill="#818cf8"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    );
  }

  // Binary conversion / outcome rate reversal
  const data = [
    {
      label: "GLOBAL (Aggregated)",
      [paradox.level_a]: Number((paradox.global_rate_a * 100).toFixed(1)),
      [paradox.level_b]: Number((paradox.global_rate_b * 100).toFixed(1)),
    },
    ...paradox.subgroups.map((sg) => ({
      label: `${sg.subgroup} (n=${sg.n})`,
      [paradox.level_a]: Number((sg.rate_high * 100).toFixed(1)),
      [paradox.level_b]: Number((sg.rate_low * 100).toFixed(1)),
    })),
  ];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Global vs. Subgroup Outcome Rate ({paradox.treatment_col} &rarr; {paradox.outcome_col})
          </h4>
          <p className="text-[11px] text-slate-400">
            Confounder <span className="font-mono text-indigo-300">{paradox.confounder}</span>{" "}
            {paradox.cmh_pooled_or !== null && (
              <>
                | CMH Pooled OR:{" "}
                <span className="font-mono text-slate-200">{paradox.cmh_pooled_or.toFixed(2)}</span>
              </>
            )}
          </p>
        </div>
      </div>

      <div className="h-60 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <YAxis unit="%" tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "0.5rem",
                color: "#f8fafc",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            <Bar dataKey={paradox.level_a} fill="#f43f5e" radius={[4, 4, 0, 0]} />
            <Bar dataKey={paradox.level_b} fill="#10b981" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
