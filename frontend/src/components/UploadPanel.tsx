import { useRef, useState, type DragEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Loader2,
  Play,
  Sparkles,
  Target,
  UploadCloud,
} from "lucide-react";
import { previewExcelSheets } from "../api/client";
import type { SampleDatasetInfo } from "../types/veristat";

interface UploadPanelProps {
  samples: SampleDatasetInfo[];
  isRunning: boolean;
  onRunFile: (file: File, options: { targetCol?: string; sheetName?: string }) => void;
  onRunSample: (sampleName: string, targetCol?: string | null) => void;
}

const ACCEPTED_EXT = [".csv", ".tsv", ".xlsx", ".parquet"];

export function UploadPanel({
  samples,
  isRunning,
  onRunFile,
  onRunSample,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [auditMode, setAuditMode] = useState<"unsupervised" | "supervised">("unsupervised");
  const [targetCol, setTargetCol] = useState("");
  const [sheetName, setSheetName] = useState("");
  const [availableSheets, setAvailableSheets] = useState<string[]>([]);
  const [loadingSheets, setLoadingSheets] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const validateAndSelect = (file: File) => {
    const lower = file.name.toLowerCase();
    const validExt = ACCEPTED_EXT.some((ext) => lower.endsWith(ext));
    if (!validExt) {
      setFileError("Unsupported format. Upload .csv, .tsv, .xlsx, or .parquet.");
      setSelectedFile(null);
      setAvailableSheets([]);
      setSheetName("");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setFileError("File exceeds the 25 MB public demo limit.");
      setSelectedFile(null);
      setAvailableSheets([]);
      setSheetName("");
      return;
    }
    setFileError(null);
    setSelectedFile(file);
    setAvailableSheets([]);
    setSheetName("");

    if (lower.endsWith(".xlsx")) {
      setLoadingSheets(true);
      void previewExcelSheets(file)
        .then((sheets) => {
          setAvailableSheets(sheets);
          if (sheets.length > 0) {
            setSheetName(sheets[0]);
          }
        })
        .catch(() => {
          // Graceful fallback to manual sheet name input
          setAvailableSheets([]);
        })
        .finally(() => {
          setLoadingSheets(false);
        });
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) validateAndSelect(file);
  };

  const handleSubmitFile = () => {
    if (!selectedFile || isRunning) return;
    onRunFile(selectedFile, {
      targetCol: auditMode === "supervised" ? targetCol : undefined,
      sheetName: sheetName || undefined,
    });
  };

  const isXlsx = selectedFile?.name.toLowerCase().endsWith(".xlsx");

  return (
    <section className="grid gap-6 lg:grid-cols-12">
      {/* Left: File Upload & Mode Selector */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-white">Pre-Flight Statistical Audit</h2>
            <p className="text-xs text-slate-400">
              Zero-retention ephemeral processing (max 25 MB). Supports CSV, TSV, XLSX, and Parquet.
            </p>
          </div>
          {/* Mode Toggle */}
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setAuditMode("unsupervised")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                auditMode === "unsupervised"
                  ? "bg-indigo-600 text-white shadow"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              General BI Audit
            </button>
            <button
              type="button"
              onClick={() => setAuditMode("supervised")}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                auditMode === "supervised"
                  ? "bg-indigo-600 text-white shadow"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Target className="h-3.5 w-3.5" />
              Target-Aware Audit
            </button>
          </div>
        </div>

        {/* Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
            dragActive
              ? "border-indigo-400 bg-indigo-950/30"
              : "border-slate-700 bg-slate-950/60 hover:border-slate-500"
          }`}
        >
          <input
            id="dataset-file-upload"
            name="datasetFile"
            aria-label="Upload tabular dataset file"
            ref={inputRef}
            type="file"
            accept=".csv,.tsv,.xlsx,.parquet"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) validateAndSelect(file);
            }}
          />
          <UploadCloud className="h-9 w-9 text-indigo-400" />
          {selectedFile ? (
            <div className="mt-3">
              <div className="flex items-center justify-center gap-2 text-sm font-medium text-emerald-300">
                <FileSpreadsheet className="h-4 w-4" />
                <span>{selectedFile.name}</span>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                {(selectedFile.size / 1024).toFixed(1)} KB — click to replace
              </p>
            </div>
          ) : (
            <div className="mt-3">
              <p className="text-sm font-medium text-slate-200">
                Drag &amp; drop a tabular dataset here, or click to browse
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Auto-detects UTF-8/CP1252 encoding, delimiters, currency strings, and Excel offset headers
              </p>
            </div>
          )}
        </div>

        {fileError && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{fileError}</span>
          </div>
        )}

        {/* Optional Target / Excel Sheet inputs */}
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          {auditMode === "supervised" && (
            <div>
              <label
                htmlFor="target-col-input"
                className="mb-1 block text-xs font-medium text-slate-300"
              >
                Target Column Name (Supervised Mode A)
              </label>
              <input
                id="target-col-input"
                name="targetCol"
                type="text"
                value={targetCol}
                onChange={(e) => setTargetCol(e.target.value)}
                placeholder="e.g., is_fraud, converted, churned"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          )}

          {isXlsx && (
            <div>
              <label
                htmlFor={availableSheets.length > 0 ? "excel-sheet-select" : "excel-sheet-input"}
                className="mb-1 flex items-center gap-2 text-xs font-medium text-slate-300"
              >
                <span>Excel Sheet Selector</span>
                {loadingSheets && <Loader2 className="h-3 w-3 animate-spin text-indigo-400" />}
              </label>
              {availableSheets.length > 0 ? (
                <select
                  id="excel-sheet-select"
                  name="sheetName"
                  value={sheetName}
                  onChange={(e) => setSheetName(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  {availableSheets.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  id="excel-sheet-input"
                  name="sheetName"
                  type="text"
                  value={sheetName}
                  onChange={(e) => setSheetName(e.target.value)}
                  placeholder={loadingSheets ? "Detecting sheets..." : "Defaults to first sheet"}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              )}
            </div>
          )}
        </div>

        <div className="mt-5 flex justify-end">
          <button
            type="button"
            disabled={!selectedFile || isRunning || loadingSheets}
            onClick={handleSubmitFile}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-900/40 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Play className="h-4 w-4" />
            <span>{isRunning ? "Auditing Dataset..." : "Run Truth-Score Audit"}</span>
          </button>
        </div>
      </div>

      {/* Right: 4 One-Click Sample Benchmark Cards */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl lg:col-span-5">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-amber-400" />
          <h2 className="text-base font-semibold text-white">1-Click Benchmark Datasets</h2>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Test VeriStat instantly against clean and statistically poisoned reference datasets.
        </p>

        <div className="mt-4 space-y-2.5">
          {samples.map((sample) => {
            const isClean = sample.category === "clean";
            return (
              <button
                key={sample.name}
                type="button"
                disabled={isRunning}
                onClick={() => onRunSample(sample.name, sample.default_target_col)}
                className="group w-full rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-left transition hover:border-indigo-500/60 hover:bg-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Database className="h-4 w-4 shrink-0 text-indigo-400" />
                    <span className="text-sm font-medium text-slate-100 group-hover:text-white">
                      {sample.title}
                    </span>
                  </div>
                  <span
                    className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                      isClean
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {isClean ? (
                      <CheckCircle2 className="h-3 w-3" />
                    ) : (
                      <AlertCircle className="h-3 w-3" />
                    )}
                    {isClean ? "Clean" : "Trapped"}
                  </span>
                </div>
                <p className="mt-1.5 line-clamp-2 text-xs text-slate-400">{sample.description}</p>
                <div className="mt-2 flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                  {sample.default_target_col && (
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-slate-300">
                      target: {sample.default_target_col}
                    </span>
                  )}
                  {sample.expected_traps.map((mod) => (
                    <span
                      key={mod}
                      className="rounded bg-rose-950/60 px-1.5 py-0.5 font-mono text-rose-300"
                    >
                      {mod}
                    </span>
                  ))}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
