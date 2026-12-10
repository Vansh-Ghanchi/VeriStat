import { jsPDF } from "jspdf";
import { FileDown } from "lucide-react";
import type { ExplainResponse, TruthReport } from "../types/veristat";

interface AuditCertificateButtonProps {
  report: TruthReport;
  explanation?: ExplainResponse | null;
}

export function AuditCertificateButton({ report, explanation }: AuditCertificateButtonProps) {
  const handleExportPdf = () => {
    const doc = new jsPDF({ unit: "pt", format: "a4" });
    let y = 48;
    const left = 44;
    const maxWidth = 505;

    doc.setFont("helvetica", "bold");
    doc.setFontSize(18);
    doc.text("VeriStat Statistical Audit Certificate", left, y);
    y += 22;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    doc.setTextColor(100);
    doc.text(`Generated: ${new Date().toISOString()}`, left, y);
    y += 24;

    doc.setTextColor(20);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(13);
    doc.text(
      `Truth-Score: ${report.truth_score}/100 (${report.risk_tier})`,
      left,
      y
    );
    y += 18;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    doc.text(
      `Mode: ${report.execution_mode}${report.target_col ? ` (target: ${report.target_col})` : ""} | Rows: ${report.row_count} | Columns: ${report.column_count}`,
      left,
      y
    );
    y += 22;

    if (explanation) {
      doc.setFont("helvetica", "bold");
      doc.setFontSize(11);
      doc.text("Executive Risk Summary", left, y);
      y += 14;
      doc.setFont("helvetica", "normal");
      doc.setFontSize(10);
      const summaryLines = doc.splitTextToSize(explanation.summary, maxWidth) as string[];
      doc.text(summaryLines, left, y);
      y += summaryLines.length * 13 + 12;
    }

    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.text("Diagnostic Trap Findings", left, y);
    y += 16;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    if (report.trap_cards.length === 0) {
      doc.text("No structural traps detected across Modules M1-M6.", left, y);
      y += 16;
    } else {
      for (const card of report.trap_cards) {
        if (y > 740) {
          doc.addPage();
          y = 48;
        }
        doc.setFont("helvetica", "bold");
        doc.text(
          `[${card.module_id}] ${card.title} (${card.severity}, -${card.penalty_points} pts)`,
          left,
          y
        );
        y += 13;
        doc.setFont("helvetica", "normal");
        const lines = doc.splitTextToSize(card.summary, maxWidth) as string[];
        doc.text(lines, left, y);
        y += lines.length * 13 + 10;
      }
    }

    if (report.pii_warnings.length > 0) {
      if (y > 740) {
        doc.addPage();
        y = 48;
      }
      doc.setFont("helvetica", "bold");
      doc.text("PII Exposure Warnings (Column Names Only)", left, y);
      y += 14;
      doc.setFont("helvetica", "normal");
      for (const pii of report.pii_warnings) {
        doc.text(`- ${pii.column}: ${pii.pii_types.join(", ")}`, left, y);
        y += 13;
      }
    }

    doc.save("veristat_audit_report.pdf");
  };

  return (
    <button
      type="button"
      onClick={handleExportPdf}
      className="inline-flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-600/20 px-4 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-600/35"
    >
      <FileDown className="h-4 w-4" />
      <span>Export PDF Audit Certificate</span>
    </button>
  );
}
