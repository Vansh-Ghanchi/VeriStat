import { useMemo, useState } from "react";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getSortedRowModel,
  type SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowUpDown, Search } from "lucide-react";
import type { ColumnSchemaInfo } from "../types/veristat";

interface SchemaTableProps {
  columns: ColumnSchemaInfo[];
}

const columnHelper = createColumnHelper<ColumnSchemaInfo>();

export function SchemaTable({ columns }: SchemaTableProps) {
  const [sorting, setSorting] = useState<SortingState>([]);
  const [globalFilter, setGlobalFilter] = useState("");

  const tableCols = useMemo(
    () => [
      columnHelper.accessor("name", {
        header: "Column",
        cell: (info) => (
          <div className="font-mono font-medium text-white">
            {info.getValue()}
            {info.row.original.is_id_excluded && (
              <span className="ml-2 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                ID-Excluded
              </span>
            )}
          </div>
        ),
      }),
      columnHelper.accessor("scale", {
        header: "Scale",
        cell: (info) => {
          const scale = info.getValue();
          const badgeClass =
            scale === "Ordinal"
              ? "border-violet-500/40 bg-violet-950/50 text-violet-200"
              : scale === "Continuous" || scale === "Discrete"
                ? "border-sky-500/35 bg-sky-950/40 text-sky-200"
                : scale === "ID" || scale === "Constant" || scale === "HighNull"
                  ? "border-slate-700 bg-slate-900 text-slate-400"
                  : "border-indigo-500/30 bg-indigo-950/40 text-indigo-200";
          return (
            <span className={`rounded-md border px-2 py-0.5 text-xs ${badgeClass}`}>
              {scale}
            </span>
          );
        },
      }),
      columnHelper.accessor("null_pct", {
        header: "Null %",
        cell: (info) => {
          const val = info.getValue();
          return (
            <span
              className={`font-mono ${
                val > 20 ? "text-rose-300" : val > 2 ? "text-amber-300" : "text-slate-300"
              }`}
            >
              {val.toFixed(2)}%
            </span>
          );
        },
      }),
      columnHelper.accessor("outlier_pct", {
        header: "IQR Outliers",
        cell: (info) => {
          const val = info.getValue();
          return (
            <span className="font-mono text-slate-300">
              {val === null ? "—" : `${val.toFixed(1)}%`}
            </span>
          );
        },
      }),
      columnHelper.accessor("skewness", {
        header: "Skewness",
        cell: (info) => {
          const val = info.getValue();
          return (
            <span className="font-mono text-slate-300">
              {val === null ? "—" : val.toFixed(2)}
            </span>
          );
        },
      }),
      columnHelper.accessor("vif", {
        header: "VIF",
        cell: (info) => {
          const row = info.row.original;
          if (row.vif_infinite) {
            return <span className="font-mono font-semibold text-rose-400">Inf</span>;
          }
          if (row.vif === null) {
            return <span className="text-slate-500">—</span>;
          }
          return (
            <span
              className={`font-mono ${
                row.vif > 10 ? "font-semibold text-rose-300" : "text-slate-300"
              }`}
            >
              {row.vif.toFixed(2)}
            </span>
          );
        },
      }),
      columnHelper.display({
        id: "risk_tags",
        header: "Security / Cleaning Tags",
        cell: (info) => {
          const row = info.row.original;
          return (
            <div className="flex flex-wrap gap-1">
              {row.pii_types.map((pii) => (
                <span
                  key={pii}
                  className="rounded bg-amber-500/20 px-1.5 py-0.5 font-mono text-[10px] text-amber-300"
                >
                  PII:{pii}
                </span>
              ))}
              {row.formula_injection_risk && (
                <span className="rounded bg-rose-500/20 px-1.5 py-0.5 font-mono text-[10px] text-rose-300">
                  FormulaRisk
                </span>
              )}
              {row.was_currency_or_pct_cleaned && (
                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                  Currency/PctParsed
                </span>
              )}
              {row.pii_types.length === 0 &&
                !row.formula_injection_risk &&
                !row.was_currency_or_pct_cleaned && <span className="text-slate-600">—</span>}
            </div>
          );
        },
      }),
    ],
    []
  );

  const table = useReactTable({
    data: columns,
    columns: tableCols,
    state: { sorting, globalFilter },
    onSortingChange: setSorting,
    onGlobalFilterChange: setGlobalFilter,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="relative w-full max-w-xs">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            id="schema-column-filter"
            name="schemaColumnFilter"
            aria-label="Filter columns or scales"
            type="text"
            value={globalFilter}
            onChange={(e) => setGlobalFilter(e.target.value)}
            placeholder="Filter columns or scales..."
            className="w-full rounded-xl border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
          />
        </div>
        <span className="text-xs text-slate-400">
          Showing {table.getRowModel().rows.length} of {columns.length} columns
        </span>
      </div>

      <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/70">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-slate-950/70 text-slate-400">
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id}>
                {hg.headers.map((header) => (
                  <th
                    key={header.id}
                    onClick={header.column.getToggleSortingHandler()}
                    className="cursor-pointer select-none px-4 py-3 font-semibold hover:text-slate-200"
                  >
                    <div className="flex items-center gap-1.5">
                      {flexRender(header.column.columnDef.header, header.getContext())}
                      {header.column.getCanSort() && <ArrowUpDown className="h-3 w-3 opacity-60" />}
                    </div>
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {table.getRowModel().rows.map((row) => (
              <tr key={row.id} className="hover:bg-slate-800/40">
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="px-4 py-3">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
