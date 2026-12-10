import { Fragment, useState, type ReactNode } from "react";
import { Check, Code2, Copy, Download, ShieldCheck } from "lucide-react";

interface FixCodeModalProps {
  code: string;
  astValid: boolean;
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

export function FixCodeModal({ code, astValid }: FixCodeModalProps) {
  const [copied, setCopied] = useState(false);
  const lines = code.replace(/\n$/, "").split("\n");

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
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

        <div className="flex items-center gap-2">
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
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Download veristat_fix.py</span>
          </button>
        </div>
      </div>

      <pre className="mt-4 max-h-[460px] overflow-auto rounded-xl border border-slate-800 bg-slate-950 p-4 font-mono text-xs leading-relaxed">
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
