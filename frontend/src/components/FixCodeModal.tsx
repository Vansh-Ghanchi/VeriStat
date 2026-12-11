import { Fragment, useState, type ReactNode } from "react";
import {
  AlertCircle,
  Check,
  Code2,
  Copy,
  Download,
  Loader2,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { downloadCleanedDataset } from "../api/client";

interface FixCodeModalProps {
  code: string;
  astValid: boolean;
  uploadedFile?: File | null;
  targetCol?: string;
  sheetName?: string;
}

const PY_KEYWORDS = new Set([
  "import",
  "from",
  "as",
  "def",
  "return",
  "if",
  "else",
  "elif",
  "for",
  "in",
  "not",
  "and",
  "or",
  "is",
  "None",
  "True",
  "False",
]);

const PY_BUILTINS = new Set(["pd", "np", "df", "len", "float", "int", "str", "sorted"]);

const TOKEN_RE =
  /(#.*$|[rRfFbB]?(?:'[^'\\]*(?:\\.[^'\\]*)*'|"[^"\\]*(?:\\.[^"\\]*)*")|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b(?=\s*\()|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function highlightPythonLine(line: string): ReactNode[] {
  const parts: ReactNode[] = [];
  let lastIndex = 0;

  for (const match of line.matchAll(TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      parts.push(line.slice(lastIndex, idx));
    }
    const token = match[0];
    const nextChar = line[idx + token.length] ?? "";

    let cls = "text-slate-200";
    if (token.startsWith("#")) {
      cls = "text-slate-500 italic";
    } else if (/^[rRfFbB]?['"]/.test(token)) {
      cls = "text-amber-300";
    } else if (/^\d/.test(token)) {
      cls = "text-orange-300";
    } else if (PY_KEYWORDS.has(token)) {
      cls = "text-violet-400 font-semibold";
    } else if (PY_BUILTINS.has(token)) {
      cls = "text-sky-300";
    } else if (nextChar === "(") {
      cls = "text-emerald-300";
    }

    parts.push(
      <span key={`${idx}-${token}`} className={cls}>
        {token}
      </span>
    );
    lastIndex = idx + token.length;
  }

  if (lastIndex < line.length) {
    parts.push(line.slice(lastIndex));
  }
  return parts;
}

export function FixCodeModal({
  code,
  astValid,
  uploadedFile,
  targetCol,
  sheetName,
}: FixCodeModalProps) {
  const [copied, setCopied] = useState(false);
  const [isCleaning, setIsCleaning] = useState(false);
  const [cleanError, setCleanError] = useState<string | null>(null);
  const lines = code.replace(/\n$/, "").split("\n");

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadScript = () => {
    const blob = new Blob([code], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "veristat_fix.py";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const handleDownloadCleanedCsv = async () => {
    if (!uploadedFile || isCleaning) return;
    setIsCleaning(true);
    setCleanError(null);
    try {
      const blob = await downloadCleanedDataset(uploadedFile, targetCol, sheetName);
      const baseStem = uploadedFile.name.replace(/\.[^.]+$/, "") || "dataset";
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `cleaned_${baseStem}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setCleanError(err instanceof Error ? err.message : "Failed to download cleaned CSV.");
    } finally {
      setIsCleaning(false);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-2.5">
          <Code2 className="h-5 w-5 text-indigo-400" />
          <div>
            <h3 className="text-sm font-semibold text-white">
              Auto-Generated Pandas Remediation Script (clean_dataset)
            </h3>
            <div className="mt-0.5 flex items-center gap-1.5 text-xs text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>
                {astValid ? "Validated via Python ast.parse()" : "Syntax fallback active"}
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!uploadedFile || isCleaning}
            title={
              uploadedFile
                ? "Run AST-validated remediation in memory and download cleaned CSV"
                : "Upload a local dataset file to download a cleaned CSV"
            }
            onClick={() => void handleDownloadCleanedCsv()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {isCleaning ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Cleaning Dataset...</span>
              </>
            ) : (
              <>
                <Sparkles className="h-3.5 w-3.5" />
                <span>Download Cleaned CSV</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-400" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                <span>Copy Code</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={handleDownloadScript}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Download veristat_fix.py</span>
          </button>
        </div>
      </div>

      <p className="mt-2.5 text-xs text-slate-400">
        Tip: Re-upload the downloaded CSV into VeriStat to verify your improved Truth-Score.
        {!uploadedFile && " (Built-in sample mode: upload a local file to enable Cleaned CSV export.)"}
      </p>

      {cleanError && (
        <div className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{cleanError}</span>
        </div>
      )}

      <pre className="mt-3 max-h-[460px] overflow-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed">
        <code>
          {lines.map((line, i) => (
            <Fragment key={i}>
              <span className="mr-4 inline-block w-6 select-none text-right text-slate-600">
                {i + 1}
              </span>
              {highlightPythonLine(line)}
              {i < lines.length - 1 ? "\n" : null}
            </Fragment>
          ))}
        </code>
      </pre>
    </div>
  );
}
