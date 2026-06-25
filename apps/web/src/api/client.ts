const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const API_DEBUG = import.meta.env.VITE_API_DEBUG === "true";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = init?.body instanceof FormData;
  const method = init?.method ?? "GET";
  const started = performance.now();
  logApi("started", {
    method,
    path,
    body: summarizeBody(init?.body),
  });
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: isFormData
      ? init?.headers
      : {
          "Content-Type": "application/json",
          ...(init?.headers ?? {}),
      },
    ...init,
  });
  const durationMs = Math.round(performance.now() - started);

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    let responseSummary: unknown = null;
    try {
      const body = (await response.json()) as { detail?: string };
      responseSummary = summarizeJson(body);
      if (body.detail) {
        message = body.detail;
      }
    } catch {
      // Keep the status-based fallback when the server returns non-JSON errors.
    }
    logApi("failed", {
      method,
      path,
      status: response.status,
      durationMs,
      response: responseSummary,
      requestId: requestIdFromResponse(response),
    });
    throw new Error(message);
  }

  if (response.status === 204) {
    logApi("finished", {
      method,
      path,
      status: response.status,
      durationMs,
      response: "empty",
      requestId: requestIdFromResponse(response),
    });
    return undefined as T;
  }

  const body = (await response.json()) as T;
  logApi("finished", {
    method,
    path,
    status: response.status,
    durationMs,
    response: summarizeJson(body),
    requestId: requestIdFromResponse(response),
  });
  return body;
}

async function download(path: string): Promise<{ blob: Blob; filename: string }> {
  const started = performance.now();
  logApi("download_started", { method: "GET", path });
  const response = await fetch(`${API_BASE_URL}${path}`);
  const durationMs = Math.round(performance.now() - started);

  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    let responseSummary: unknown = null;
    try {
      const body = (await response.json()) as { detail?: string };
      responseSummary = summarizeJson(body);
      if (body.detail) {
        message = body.detail;
      }
    } catch {
      // Keep the status-based fallback when the server returns non-JSON errors.
    }
    logApi("download_failed", {
      method: "GET",
      path,
      status: response.status,
      durationMs,
      response: responseSummary,
      requestId: requestIdFromResponse(response),
    });
    throw new Error(message);
  }

  const blob = await response.blob();
  const filename = filenameFromDisposition(response.headers.get("content-disposition"));
  logApi("download_finished", {
    method: "GET",
    path,
    status: response.status,
    durationMs,
    bytes: blob.size,
    filename,
    requestId: requestIdFromResponse(response),
  });
  return {
    blob,
    filename,
  };
}

function requestIdFromResponse(response: Response): string | null {
  return response.headers?.get("x-request-id") ?? null;
}

function filenameFromDisposition(header: string | null): string {
  if (!header) {
    return "resume";
  }
  const match = /filename="([^"]+)"/.exec(header);
  return match?.[1] ?? "resume";
}

function logApi(event: string, details: Record<string, unknown>): void {
  if (!API_DEBUG) {
    return;
  }
  console.info(`[api] ${event}`, details);
}

function summarizeBody(body: BodyInit | null | undefined): unknown {
  if (!body) {
    return null;
  }
  if (body instanceof FormData) {
    return {
      type: "FormData",
      fields: Array.from(body.keys()),
    };
  }
  if (typeof body === "string") {
    try {
      return summarizeJson(JSON.parse(body) as unknown);
    } catch {
      return { type: "string", chars: body.length };
    }
  }
  return { type: body.constructor.name };
}

function summarizeJson(value: unknown): unknown {
  if (Array.isArray(value)) {
    return { type: "array", count: value.length };
  }
  if (!value || typeof value !== "object") {
    return value;
  }
  const objectValue = value as Record<string, unknown>;
  const summary: Record<string, unknown> = {
    type: "object",
    keys: Object.keys(objectValue),
  };
  for (const key of [
    "id",
    "resume_id",
    "version_id",
    "provider",
    "model",
    "overall_score",
    "ats_score",
    "status",
  ]) {
    if (key in objectValue) {
      summary[key] = objectValue[key];
    }
  }
  for (const key of [
    "matched_keywords",
    "missing_keywords",
    "warnings",
    "length_warnings",
    "rewritten_bullets",
  ]) {
    const nestedValue = objectValue[key];
    if (Array.isArray(nestedValue)) {
      summary[`${key}_count`] = nestedValue.length;
    }
  }
  for (const key of ["text", "resume_text", "job_description"]) {
    const nestedValue = objectValue[key];
    if (typeof nestedValue === "string") {
      summary[`${key}_chars`] = nestedValue.length;
    }
  }
  return summary;
}

export const apiClient = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body: unknown) =>
    request<T>(path, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  put: <T>(path: string, body: unknown) =>
    request<T>(path, {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  postForm: <T>(path: string, body: FormData) =>
    request<T>(path, {
      method: "POST",
      body,
    }),
  delete: (path: string) =>
    request<void>(path, {
      method: "DELETE",
    }),
  download,
};
