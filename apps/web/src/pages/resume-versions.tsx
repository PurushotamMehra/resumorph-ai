import { Download, FileText, Loader2, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { resumeApi } from "@/api/resume";
import { MarkdownPreview } from "@/components/markdown-preview";
import { PageShell } from "@/components/page-shell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { downloadBlob } from "@/lib/download";
import { providerModelLabel } from "@/lib/provider-options";
import {
  pageCountWarning,
  resumeLengthLabel,
  resumeTargetLengthLabel,
} from "@/lib/resume-length";
import type {
  GeneratedResumeVersion,
  ResumeVersionSummary,
  RewriteStrategy,
} from "@/types/api";

export function ResumeVersionsPage() {
  const [versions, setVersions] = useState<ResumeVersionSummary[]>([]);
  const [selectedVersion, setSelectedVersion] =
    useState<GeneratedResumeVersion | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isOpening, setIsOpening] = useState(false);
  const [isDownloading, setIsDownloading] = useState(false);
  const [error, setError] = useState("");

  const openVersion = useCallback(async (id: string) => {
    setError("");
    setIsOpening(true);
    try {
      const version = await resumeApi.getResumeVersion(id);
      setSelectedVersion(version);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Unable to open version.",
      );
    } finally {
      setIsOpening(false);
    }
  }, []);

  const loadVersions = useCallback(async () => {
    setError("");
    setIsLoading(true);
    try {
      const savedVersions = await resumeApi.listResumeVersions();
      setVersions(savedVersions);
      if (savedVersions.length) {
        await openVersion(savedVersions[0].id);
      }
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Unable to load versions.",
      );
    } finally {
      setIsLoading(false);
    }
  }, [openVersion]);

  useEffect(() => {
    void loadVersions();
  }, [loadVersions]);

  async function deleteVersion(id: string) {
    setError("");
    try {
      await resumeApi.deleteResumeVersion(id);
      setSelectedVersion((current) => (current?.id === id ? null : current));
      await loadVersions();
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Unable to delete version.",
      );
    }
  }

  async function downloadVersion(
    format: "pdf" | "docx" | "tex",
    id: string,
  ) {
    setError("");
    setIsDownloading(true);
    try {
      const downloaded =
        format === "pdf"
          ? await resumeApi.downloadResumePdfWithTemplate(
              id,
              selectedVersion?.latex_template_id ?? "jake_latex",
            )
          : format === "docx"
            ? await resumeApi.downloadResumeDocx(id)
            : await resumeApi.downloadResumeTex(
                id,
                selectedVersion?.latex_template_id ?? "jake_latex",
              );
      downloadBlob(downloaded.blob, downloaded.filename);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : `Unable to download ${format}.`,
      );
    } finally {
      setIsDownloading(false);
    }
  }

  return (
    <PageShell
      title="Resume Versions"
      description="Review locally saved optimized Markdown resume drafts."
    >
      <div className="grid gap-6 xl:grid-cols-[360px_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle>Saved drafts</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {isLoading ? (
              <p className="inline-flex items-center text-sm text-slate-600">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading versions...
              </p>
            ) : versions.length ? (
              versions.map((version) => (
                <button
                  key={version.id}
                  className="w-full rounded-md border bg-white p-3 text-left text-sm hover:bg-slate-50"
                  onClick={() => void openVersion(version.id)}
                  type="button"
                >
                  <span className="flex items-start justify-between gap-3">
                    <span>
                      <span className="block font-semibold text-slate-900">
                        {version.title}
                      </span>
                      <span className="mt-1 block text-slate-500">
                        {new Date(version.created_at).toLocaleString()} ·{" "}
                        {providerModelLabel(version.provider, version.model)} ·{" "}
                        {Math.round(version.ats_score)} / 100
                      </span>
                      <span className="mt-1 block text-slate-500">
                        {resumeLengthLabel(version)} ·{" "}
                        {resumeTargetLengthLabel(version)}
                      </span>
                      {version.source_filename ? (
                        <span className="mt-1 block text-slate-500">
                          Source: {version.source_filename}
                        </span>
                      ) : null}
                      {version.template_name ? (
                        <span className="mt-1 block text-slate-500">
                          Template: {version.template_name}
                        </span>
                      ) : null}
                    </span>
                    <FileText className="mt-1 h-4 w-4 shrink-0 text-slate-400" />
                  </span>
                </button>
              ))
            ) : (
              <p className="text-sm text-slate-500">
                No generated resume versions yet.
              </p>
            )}
            {error ? (
              <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                {error}
              </p>
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>
              {selectedVersion ? selectedVersion.title : "Version preview"}
            </CardTitle>
            {selectedVersion ? (
              <p className="text-sm text-slate-500">
                Version {selectedVersion.id} ·{" "}
                {new Date(selectedVersion.created_at).toLocaleString()}
              </p>
            ) : null}
          </CardHeader>
          <CardContent className="space-y-4">
            {isOpening ? (
              <p className="inline-flex items-center text-sm text-slate-600">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Opening version...
              </p>
            ) : selectedVersion ? (
              <>
                <div className="flex flex-wrap gap-2 text-sm text-slate-600">
                  <span>
                    Provider:{" "}
                    {providerModelLabel(
                      selectedVersion.provider,
                      selectedVersion.model,
                    )}
                  </span>
                  <span>Score: {Math.round(selectedVersion.ats_score)} / 100</span>
                  <span>{resumeLengthLabel(selectedVersion)}</span>
                  <span>{resumeTargetLengthLabel(selectedVersion)}</span>
                  <span>
                    Limit mode: {selectedVersion.page_limit_mode}
                  </span>
                  <span>Detail level: {selectedVersion.content_density}</span>
                  <span>
                    Rewrite strategy:{" "}
                    {strategyLabel(selectedVersion.rewrite_strategy)}
                  </span>
                  <span>
                    PDF:{" "}
                    {selectedVersion.latex_template_id === "jake_latex"
                      ? "Jake LaTeX"
                      : "Plain LaTeX"}
                  </span>
                  {selectedVersion.source_filename ? (
                    <span>Source: {selectedVersion.source_filename}</span>
                  ) : null}
                  {selectedVersion.template_name ? (
                    <span>Template: {selectedVersion.template_name}</span>
                  ) : null}
                </div>
                <WarningPanel
                  warnings={[
                    pageCountWarning(selectedVersion),
                    ...selectedVersion.warnings,
                    ...selectedVersion.length_warnings,
                    ...(selectedVersion.structured_resume?.warnings ?? []),
                  ]}
                />
                <QualityChecks
                  warnings={[
                    pageCountWarning(selectedVersion),
                    ...selectedVersion.warnings,
                    ...selectedVersion.length_warnings,
                    ...(selectedVersion.structured_resume?.warnings ?? []),
                  ]}
                />
                <div className="space-y-3 rounded-md border bg-slate-50 p-3">
                  <p className="text-sm text-slate-600">
                    PDF is the primary polished resume output. DOCX is available
                    for portals that specifically request Word files.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      type="button"
                      variant="default"
                      disabled={isDownloading}
                      onClick={() =>
                        void downloadVersion("pdf", selectedVersion.id)
                      }
                    >
                      <Download className="mr-2 h-4 w-4" />
                      Download PDF
                    </Button>
                    <Button
                      type="button"
                      variant="secondary"
                      disabled={isDownloading}
                      onClick={() => void downloadVersion("docx", selectedVersion.id)}
                    >
                      <Download className="mr-2 h-4 w-4" />
                      Download DOCX
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      disabled={isDownloading}
                      onClick={() => void downloadVersion("tex", selectedVersion.id)}
                    >
                      <Download className="mr-2 h-4 w-4" />
                      Download LaTeX source
                    </Button>
                  </div>
                  {pageCountWarning(selectedVersion) ? (
                    <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
                      {pageCountWarning(selectedVersion)}
                    </p>
                  ) : null}
                </div>
                <MarkdownPreview
                  markdown={selectedVersion.generated_resume_markdown}
                />
                <details className="rounded-md border bg-white p-3 text-sm">
                  <summary className="cursor-pointer font-semibold text-slate-900">
                    Analysis summary
                  </summary>
                  <p className="mt-2 text-slate-700">
                    {selectedVersion.analysis_summary}
                  </p>
                </details>
                <details className="rounded-md border bg-white p-3 text-sm">
                  <summary className="cursor-pointer font-semibold text-slate-900">
                    Job description
                  </summary>
                  <p className="mt-2 whitespace-pre-wrap text-slate-700">
                    {selectedVersion.job_description}
                  </p>
                </details>
                <Button
                  type="button"
                  variant="outline"
                  onClick={() => void deleteVersion(selectedVersion.id)}
                >
                  <Trash2 className="mr-2 h-4 w-4" />
                  Delete version
                </Button>
              </>
            ) : (
              <p className="text-sm text-slate-500">
                Select a saved generated resume version to preview it.
              </p>
            )}
          </CardContent>
        </Card>
      </div>
    </PageShell>
  );
}

function WarningPanel({ warnings }: { warnings: Array<string | null> }) {
  const uniqueWarnings = unique(warnings);
  if (!uniqueWarnings.length) {
    return null;
  }
  return (
    <section className="space-y-2 rounded-md border border-amber-200 bg-amber-50 p-3">
      <h3 className="text-sm font-semibold text-amber-950">Saved warnings</h3>
      <ul className="space-y-1 text-sm text-amber-900">
        {uniqueWarnings.map((warning) => (
          <li key={warning}>{warning}</li>
        ))}
      </ul>
    </section>
  );
}

function QualityChecks({ warnings }: { warnings: Array<string | null> }) {
  const groups = groupWarnings(warnings);
  if (!Object.values(groups).some((items) => items.length)) {
    return null;
  }
  return (
    <section className="space-y-3 rounded-md border bg-white p-3">
      <h3 className="text-sm font-semibold text-slate-900">Quality Checks</h3>
      <div className="grid gap-3 md:grid-cols-2">
        {Object.entries(groups).map(([label, items]) => (
          <div key={label} className="rounded-md border bg-slate-50 p-3">
            <p className="text-sm font-semibold text-slate-800">{label}</p>
            {items.length ? (
              <ul className="mt-2 space-y-1 text-sm text-slate-700">
                {items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-slate-500">No warnings.</p>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}

function groupWarnings(warnings: Array<string | null>) {
  const groups: Record<string, string[]> = {
    "Possible unsupported facts": [],
    "Missing evidence": [],
    "Unsupported metrics": [],
    "Generic bullets": [],
    "Strict one-page reductions": [],
    "Skills/tools/certs/roles/dates warnings": [],
  };

  for (const warning of unique(warnings)) {
    const lower = warning.toLowerCase();
    if (lower.includes("missing source evidence")) {
      groups["Missing evidence"].push(warning);
    } else if (lower.includes("unsupported metric")) {
      groups["Unsupported metrics"].push(warning);
    } else if (lower.includes("generic bullet")) {
      groups["Generic bullets"].push(warning);
    } else if (lower.includes("strict one-page")) {
      groups["Strict one-page reductions"].push(warning);
    } else if (
      lower.includes("skill") ||
      lower.includes("tool") ||
      lower.includes("certification") ||
      lower.includes("role") ||
      lower.includes("title") ||
      lower.includes("date")
    ) {
      groups["Skills/tools/certs/roles/dates warnings"].push(warning);
    } else if (lower.includes("unsupported")) {
      groups["Possible unsupported facts"].push(warning);
    }
  }

  return groups;
}

function unique(items: Array<string | null>) {
  return Array.from(new Set(items.filter((item): item is string => Boolean(item))));
}

function strategyLabel(value: RewriteStrategy) {
  const labels: Record<RewriteStrategy, string> = {
    improve_weak_only: "Improve weak bullets only",
    preserve_original: "Preserve original wording",
    aggressive_targeting: "Aggressive JD targeting",
    strict_compression: "Strict one-page compression",
  };
  return labels[value] ?? value;
}
