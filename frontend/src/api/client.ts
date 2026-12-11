import type {
  ExplainResponse,
  HealthResponse,
  JobStatusResponse,
  JobSubmissionResponse,
  SampleDatasetInfo,
  SampleListResponse,
  SheetPreviewResponse,
} from "../types/veristat";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchSamples(): Promise<SampleDatasetInfo[]> {
  const res = await fetch(`${API_BASE_URL}/api/samples`);
  const data = await parseJsonOrThrow<SampleListResponse>(res);
  return data.samples;
}

export async function previewExcelSheets(file: File): Promise<string[]> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/preview-sheets`, {
    method: "POST",
    body: formData,
  });
  const data = await parseJsonOrThrow<SheetPreviewResponse>(res);
  return data.sheet_names;
}

export async function submitSampleJob(
  sampleName: string,
  targetCol?: string | null
): Promise<JobSubmissionResponse> {
  const url = new URL(`${API_BASE_URL}/api/analyze/sample/${encodeURIComponent(sampleName)}`);
  if (targetCol && targetCol.trim()) {
    url.searchParams.set("target_col", targetCol.trim());
  }
  const res = await fetch(url.toString(), { method: "POST" });
  return parseJsonOrThrow<JobSubmissionResponse>(res);
}

export async function submitFileJob(
  file: File,
  options?: { targetCol?: string; sheetName?: string }
): Promise<JobSubmissionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  if (options?.targetCol?.trim()) {
    formData.append("target_col", options.targetCol.trim());
  }
  if (options?.sheetName?.trim()) {
    formData.append("sheet_name", options.sheetName.trim());
  }
  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow<JobSubmissionResponse>(res);
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/status/${encodeURIComponent(jobId)}`);
  return parseJsonOrThrow<JobStatusResponse>(res);
}

export async function pollJobStatus(
  jobId: string,
  onTick?: (status: JobStatusResponse) => void,
  timeoutMs = 120_000
): Promise<JobStatusResponse> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const status = await fetchJobStatus(jobId);
    onTick?.(status);
    if (status.status === "completed" || status.status === "failed") {
      return status;
    }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
  throw new Error("Analysis job timed out while polling status.");
}

export async function fetchPlainExplanation(jobId: string): Promise<ExplainResponse> {
  const res = await fetch(`${API_BASE_URL}/api/explain/${encodeURIComponent(jobId)}`, {
    method: "POST",
  });
  return parseJsonOrThrow<ExplainResponse>(res);
}

export async function downloadCleanedDataset(
  file: File,
  targetCol?: string,
  sheetName?: string
): Promise<Blob> {
  const formData = new FormData();
  formData.append("file", file);
  if (targetCol?.trim()) {
    formData.append("target_col", targetCol.trim());
  }
  if (sheetName?.trim()) {
    formData.append("sheet_name", sheetName.trim());
  }

  const res = await fetch(`${API_BASE_URL}/api/clean`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    if (res.status === 413) {
      throw new Error("File too large: maximum upload size is 25 MB.");
    }
    if (res.status === 429) {
      throw new Error("Rate limit exceeded (10 requests/minute). Please wait and retry.");
    }
    let detail = res.status === 422 ? "Invalid file format or parameters." : `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }

  return res.blob();
}
