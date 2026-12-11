import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  FileSearch,
  Lock,
  Shield,
  Sparkles,
  Table2,
} from "lucide-react";
import {
  fetchPlainExplanation,
  fetchSamples,
  pollJobStatus,
  submitFileJob,
  submitSampleJob,
} from "./api/client";
import { AuditCertificateButton } from "./components/AuditCertificateButton";
import { ColdStartBanner } from "./components/ColdStartBanner";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { FixCodeModal } from "./components/FixCodeModal";
import { SchemaTable } from "./components/SchemaTable";
import { TrapCard } from "./components/TrapCard";
import { TruthScoreGauge } from "./components/TruthScoreGauge";
import { UploadPanel } from "./components/UploadPanel";
import type {
  ExplainResponse,
  JobStatus,
  SampleDatasetInfo,
  TruthReport,
} from "./types/veristat";

type DashboardTab = "traps" | "schema" | "fix" | "summary";

export default function App() {
  const [samples, setSamples] = useState<SampleDatasetInfo[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null);
  const [report, setReport] = useState<TruthReport | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isExplaining, setIsExplaining] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<DashboardTab>("traps");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadOptions, setUploadOptions] = useState<{ targetCol?: string; sheetName?: string } | null>(
    null
  );

  const loadSamples = useCallback(async () => {
    try {
      const list = await fetchSamples();
      setSamples(list);
    } catch {
      // Handled gracefully by ColdStartBanner until backend wakes up
    }
  }, []);

  useEffect(() => {
    void loadSamples();
  }, [loadSamples]);

  const handleHealthChange = useCallback(
    (ready: boolean) => {
      if (ready && samples.length === 0) {
        void loadSamples();
      }
    },
    [loadSamples, samples.length]
  );

  const runAndPoll = async (submitFn: () => Promise<{ job_id: string }>) => {
    setIsRunning(true);
    setErrorMsg(null);
    setReport(null);
    setExplanation(null);
    setJobStatus("queued");

    try {
      const { job_id } = await submitFn();
      setActiveJobId(job_id);
      const finalRes = await pollJobStatus(job_id, (tick) => {
        setJobStatus(tick.status);
      });
      if (finalRes.status === "failed" || !finalRes.report) {
        throw new Error(finalRes.error ?? "Audit job failed.");
      }
      setReport(finalRes.report);
      setActiveTab("traps");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Unexpected error during dataset audit.");
    } finally {
      setIsRunning(false);
    }
  };

  const handleRunFile = (file: File, options: { targetCol?: string; sheetName?: string }) => {
    setUploadedFile(file);
    setUploadOptions(options);
    void runAndPoll(() => submitFileJob(file, options));
  };

  const handleRunSample = (sampleName: string, targetCol?: string | null) => {
    setUploadedFile(null);
    setUploadOptions(null);
    void runAndPoll(() => submitSampleJob(sampleName, targetCol));
  };

  const handleExplain = async () => {
    if (!activeJobId || isExplaining) return;
    setIsExplaining(true);
    setErrorMsg(null);
    try {
      const res = await fetchPlainExplanation(activeJobId);
      setExplanation(res);
      setActiveTab("summary");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate executive summary.");
    } finally {
      setIsExplaining(false);
    }
  };

  const criticalCount = report?.trap_cards.filter((c) => c.severity === "Critical").length ?? 0;
  const warningCount = report?.trap_cards.filter((c) => c.severity === "Warning").length ?? 0;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navigation */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 shadow-lg shadow-indigo-900/50">
              <Shield className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">VeriStat</h1>
                <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                  Statistical Immune System
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Pre-Flight Truth-Score &amp; Hallucination Risk Profiler for BI, ML &amp; Tabular AI
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900 px-3 py-1 text-xs text-slate-300 sm:inline-flex">
              <Lock className="h-3.5 w-3.5 text-emerald-400" />
              Zero-Retention Sandbox
            </span>
            <ColdStartBanner onStatusChange={handleHealthChange} />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-8 px-4 py-8 sm:px-6">
        <UploadPanel
          samples={samples}
          isRunning={isRunning}
          onRunFile={handleRunFile}
          onRunSample={handleRunSample}
        />

        {errorMsg && (
          <div className="flex items-center gap-3 rounded-xl border border-rose-500/40 bg-rose-950/30 p-4 text-sm text-rose-200">
            <AlertTriangle className="h-5 w-5 shrink-0 text-rose-400" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* Loading Skeleton */}
        {isRunning && (
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <div className="flex items-center justify-between">
              <div className="space-y-2">
                <div className="h-5 w-56 animate-pulse rounded bg-slate-800" />
                <div className="h-3 w-80 animate-pulse rounded bg-slate-800/70" />
              </div>
              <span className="rounded-full border border-indigo-500/30 bg-indigo-950/40 px-3 py-1 font-mono text-xs text-indigo-300">
                status: {jobStatus ?? "queued"}
              </span>
            </div>
            <div className="grid gap-4 md:grid-cols-3">
              <div className="h-28 animate-pulse rounded-xl bg-slate-800/60" />
              <div className="h-28 animate-pulse rounded-xl bg-slate-800/60" />
              <div className="h-28 animate-pulse rounded-xl bg-slate-800/60" />
            </div>
          </div>
        )}

        {/* Audit Results Dashboard */}
        {report && !isRunning && (
          <section className="space-y-6">
            {/* Hero Gauge + Executive Summary Card */}
            <div className="grid gap-6 lg:grid-cols-12">
              <div className="lg:col-span-8">
                <TruthScoreGauge
                  report={report}
                  isExplaining={isExplaining}
                  onExplain={() => void handleExplain()}
                />
              </div>

              <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl lg:col-span-4">
                <div>
                  <h3 className="text-sm font-semibold text-white">Executive Risk Brief</h3>
                  <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                      <p className="text-slate-400">Critical Traps</p>
                      <p className="mt-1 font-mono text-xl font-bold text-rose-400">
                        {criticalCount}
                      </p>
                    </div>
                    <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                      <p className="text-slate-400">Warnings</p>
                      <p className="mt-1 font-mono text-xl font-bold text-amber-300">
                        {warningCount}
                      </p>
                    </div>
                  </div>
                  <p className="mt-3 text-xs leading-relaxed text-slate-400">
                    Source: <span className="font-mono text-slate-200">{report.ingestion.source_type}</span>
                    {report.ingestion.sheet_name && ` (sheet: ${report.ingestion.sheet_name})`}
                    {report.ingestion.available_sheets.length > 1 &&
                      ` • Sheets: ${report.ingestion.available_sheets.join(", ")}`}
                    {report.ingestion.sampled &&
                      ` • Stratified sample of ${report.ingestion.analyzed_rows.toLocaleString()} / ${report.ingestion.original_rows.toLocaleString()} rows`}
                  </p>
                </div>

                <div className="mt-5">
                  <AuditCertificateButton report={report} explanation={explanation} />
                </div>
              </div>
            </div>

            {/* 4-Tab Diagnostic Explorer */}
            <div className="border-b border-slate-800">
              <nav className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setActiveTab("traps")}
                  className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                    activeTab === "traps"
                      ? "border-indigo-500 text-white"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <FileSearch className="h-4 w-4" />
                  <span>All Traps ({report.trap_cards.length})</span>
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab("schema")}
                  className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                    activeTab === "schema"
                      ? "border-indigo-500 text-white"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Table2 className="h-4 w-4" />
                  <span>Schema &amp; Distributions ({report.columns.length})</span>
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab("fix")}
                  className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                    activeTab === "fix"
                      ? "border-indigo-500 text-white"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Code2 className="h-4 w-4" />
                  <span>Fix Script</span>
                </button>

                <button
                  type="button"
                  onClick={() => setActiveTab("summary")}
                  className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                    activeTab === "summary"
                      ? "border-indigo-500 text-white"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Sparkles className="h-4 w-4" />
                  <span>Plain-English Summary</span>
                </button>
              </nav>
            </div>

            {/* Tab Panels */}
            {activeTab === "traps" && (
              <div className="space-y-4">
                {report.trap_cards.length === 0 ? (
                  <div className="flex items-center gap-3 rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-6 text-emerald-200">
                    <CheckCircle2 className="h-6 w-6 text-emerald-400" />
                    <div>
                      <h3 className="font-semibold text-white">
                        All 6 Statistical Integrity Modules Passed
                      </h3>
                      <p className="text-xs text-emerald-300/80">
                        No Simpson&apos;s Paradox, MAR/MNAR bias, imputation spikes, multicollinearity,
                        target leakage, or CLT instability detected.
                      </p>
                    </div>
                  </div>
                ) : (
                  report.trap_cards.map((card) => <TrapCard key={card.module_id} card={card} />)
                )}
              </div>
            )}

            {activeTab === "schema" && (
              <ErrorBoundary fallbackTitle="Failed to render SchemaTable">
                <SchemaTable columns={report.columns} />
              </ErrorBoundary>
            )}

            {activeTab === "fix" && (
              <FixCodeModal
                code={report.remediation_code}
                astValid={report.remediation_ast_valid}
                uploadedFile={uploadedFile}
                targetCol={uploadOptions?.targetCol}
                sheetName={uploadOptions?.sheetName}
              />
            )}

            {activeTab === "summary" && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6">
                {explanation ? (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-base font-semibold text-white">
                        Stakeholder Executive Explanation
                      </h3>
                      <span className="rounded-full border border-indigo-500/30 bg-indigo-950/40 px-2.5 py-0.5 font-mono text-xs text-indigo-300">
                        provider: {explanation.provider}
                      </span>
                    </div>
                    <p className="text-sm leading-relaxed text-slate-200">{explanation.summary}</p>
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Recommended Actions
                      </h4>
                      <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-slate-300">
                        {explanation.key_recommendations.map((rec, idx) => (
                          <li key={idx}>{rec}</li>
                        ))}
                      </ul>
                    </div>
                    <p className="border-t border-slate-800 pt-3 text-xs text-slate-400">
                      {explanation.privacy_notice}
                    </p>
                  </div>
                ) : (
                  <div className="flex flex-col items-start gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div>
                      <h3 className="text-sm font-semibold text-white">
                        Generate Plain-English Executive Summary
                      </h3>
                      <p className="text-xs text-slate-400">
                        Evaluates only anonymized schema-level metrics (raw rows never leave the server).
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={isExplaining}
                      onClick={() => void handleExplain()}
                      className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
                    >
                      <Sparkles className="h-4 w-4" />
                      <span>{isExplaining ? "Generating..." : "Generate Summary"}</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
