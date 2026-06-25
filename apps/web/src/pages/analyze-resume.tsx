import { Download, Loader2, Sparkles, Upload } from "lucide-react";
import { ChangeEvent, FormEvent, useState } from "react";
import { Link } from "react-router-dom";

import { resumeApi } from "@/api/resume";
import { MarkdownPreview } from "@/components/markdown-preview";
import { PageShell } from "@/components/page-shell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { downloadBlob } from "@/lib/download";
import {
  generationProviderOptions,
  providerModelLabel,
} from "@/lib/provider-options";
import {
  pageCountWarning,
  resumeLengthLabel,
  resumeTargetLengthLabel,
} from "@/lib/resume-length";
import type {
  AIProvider,
  ContentDensity,
  GeneratedResumeVersion,
  LatexTemplateId,
  PageLimitMode,
  ResumeAnalysisResult,
  ResumeBulletItem,
  ResumeTemplateUploadResponse,
  RewriteStrategy,
  TargetPageCount,
} from "@/types/api";

const rewriteStrategies: { label: string; value: RewriteStrategy }[] = [
  { label: "Improve weak bullets only", value: "improve_weak_only" },
  { label: "Preserve original wording", value: "preserve_original" },
  { label: "Aggressive JD targeting", value: "aggressive_targeting" },
  { label: "Strict one-page compression", value: "strict_compression" },
];

export function AnalyzeResumePage() {
  const [resumeText, setResumeText] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [provider, setProvider] = useState<AIProvider>("mock");
  const [result, setResult] = useState<ResumeAnalysisResult | null>(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [uploadedFilename, setUploadedFilename] = useState("");
  const [extractionWarnings, setExtractionWarnings] = useState<string[]>([]);
  const [uploadError, setUploadError] = useState("");
  const [isExtracting, setIsExtracting] = useState(false);
  const [generatedVersion, setGeneratedVersion] =
    useState<GeneratedResumeVersion | null>(null);
  const [generationError, setGenerationError] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [exportError, setExportError] = useState("");
  const [isExporting, setIsExporting] = useState(false);
  const [targetPageCount, setTargetPageCount] = useState<TargetPageCount>(1);
  const [pageLimitMode, setPageLimitMode] = useState<PageLimitMode>("strict");
  const [contentDensity, setContentDensity] =
    useState<ContentDensity>("balanced");
  const [rewriteStrategy, setRewriteStrategy] =
    useState<RewriteStrategy>("improve_weak_only");
  const [template, setTemplate] = useState<ResumeTemplateUploadResponse | null>(
    null,
  );
  const [templateError, setTemplateError] = useState("");
  const [isUploadingTemplate, setIsUploadingTemplate] = useState(false);
  const [latexTemplateId, setLatexTemplateId] =
    useState<LatexTemplateId>("jake_latex");

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    setUploadError("");
    setExtractionWarnings([]);
    setUploadedFilename("");
    setIsExtracting(true);

    try {
      const extraction = await resumeApi.extractResume(file);
      setResumeText(extraction.text);
      setUploadedFilename(extraction.filename);
      setExtractionWarnings(extraction.warnings);
      setResult(null);
      setGeneratedVersion(null);
    } catch (caught) {
      setUploadError(
        caught instanceof Error ? caught.message : "Unable to extract resume.",
      );
    } finally {
      setIsExtracting(false);
    }
  }

  async function handleGenerateResume() {
    setGenerationError("");
    setExportError("");
    setGeneratedVersion(null);
    setIsGenerating(true);

    try {
      const generated = await resumeApi.generateResume({
        resume_text: resumeText,
        job_description: jobDescription,
        source_filename: uploadedFilename || null,
        provider,
        target_page_count: targetPageCount,
        page_limit_mode: pageLimitMode,
        content_density: contentDensity,
        layout_density: "balanced",
        rewrite_strategy: rewriteStrategy,
        template_id: template?.template_id ?? null,
        latex_template_id: latexTemplateId,
      });
      setGeneratedVersion(generated);
    } catch (caught) {
      setGenerationError(
        caught instanceof Error
          ? caught.message
          : "Unable to generate optimized resume.",
      );
    } finally {
      setIsGenerating(false);
    }
  }

  async function handleTemplateChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    setTemplateError("");
    setTemplate(null);
    setIsUploadingTemplate(true);
    try {
      const uploadedTemplate = await resumeApi.uploadResumeTemplate(file);
      setTemplate(uploadedTemplate);
    } catch (caught) {
      setTemplateError(
        caught instanceof Error
          ? caught.message
          : "Unable to upload DOCX template.",
      );
    } finally {
      setIsUploadingTemplate(false);
    }
  }

  async function handleQuickDownload(format: "pdf" | "docx") {
    if (!generatedVersion) {
      return;
    }

    setExportError("");
    setIsExporting(true);
    try {
      const downloaded =
        format === "pdf"
          ? await resumeApi.downloadResumePdfWithTemplate(
              generatedVersion.id,
              generatedVersion.latex_template_id,
            )
          : await resumeApi.downloadResumeDocx(generatedVersion.id);
      downloadBlob(downloaded.blob, downloaded.filename);
    } catch (caught) {
      setExportError(
        caught instanceof Error
          ? caught.message
          : `Unable to download ${format}.`,
      );
    } finally {
      setIsExporting(false);
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setResult(null);
    setIsLoading(true);

    try {
      const analysis = await resumeApi.analyzeResume({
        resume_text: resumeText,
        job_description: jobDescription,
        provider,
      });
      setResult(analysis);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Unable to analyze resume.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <PageShell
      title="Resume Analyzer"
      description="Paste a resume and job description to get a first ATS/recruiter pass with keyword gaps and X-Y-Z rewrites."
    >
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_420px]">
        <Card>
          <CardHeader>
            <CardTitle>Analyze match</CardTitle>
          </CardHeader>
          <CardContent>
            <form className="space-y-5" onSubmit={handleSubmit}>
              <div className="space-y-2">
                <label
                  className="text-sm font-semibold text-slate-700"
                  htmlFor="resume-file"
                >
                  Resume file
                </label>
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                  <Input
                    id="resume-file"
                    type="file"
                    accept=".pdf,.docx,.txt,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain"
                    onChange={handleFileChange}
                    disabled={isExtracting || isLoading}
                  />
                  <div className="min-h-5 text-sm text-slate-600 sm:min-w-44">
                    {isExtracting ? (
                      <span className="inline-flex items-center">
                        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                        Extracting resume...
                      </span>
                    ) : uploadedFilename ? (
                      <span className="inline-flex items-center">
                        <Upload className="mr-2 h-4 w-4" />
                        {uploadedFilename}
                      </span>
                    ) : null}
                  </div>
                </div>
                {uploadError ? (
                  <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                    {uploadError}
                  </p>
                ) : null}
                {extractionWarnings.length ? (
                  <div className="space-y-2">
                    {extractionWarnings.map((warning) => (
                      <p
                        key={warning}
                        className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900"
                      >
                        {warning}
                      </p>
                    ))}
                  </div>
                ) : null}
              </div>

              <div className="space-y-2">
                <label
                  className="text-sm font-semibold text-slate-700"
                  htmlFor="resume-text"
                >
                  Resume text
                </label>
                <Textarea
                  id="resume-text"
                  className="min-h-[220px]"
                  placeholder="Paste resume text here..."
                  value={resumeText}
                  onChange={(event) => setResumeText(event.target.value)}
                  required
                />
              </div>

              <div className="space-y-2">
                <label
                  className="text-sm font-semibold text-slate-700"
                  htmlFor="job-description"
                >
                  Job description
                </label>
                <Textarea
                  id="job-description"
                  className="min-h-[220px]"
                  placeholder="Paste the job description here..."
                  value={jobDescription}
                  onChange={(event) => setJobDescription(event.target.value)}
                  required
                />
              </div>

              <div className="space-y-3">
                <h3 className="text-sm font-semibold text-slate-700">
                  Generation Settings
                </h3>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="provider"
                    >
                      Provider
                    </label>
                    <select
                      id="provider"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={provider}
                      onChange={(event) =>
                        setProvider(event.target.value as AIProvider)
                      }
                    >
                      {generationProviderOptions.map((item) => (
                        <option key={item.value} value={item.value}>
                          {item.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="rewrite-strategy"
                    >
                      Rewrite strategy
                    </label>
                    <select
                      id="rewrite-strategy"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={rewriteStrategy}
                      onChange={(event) =>
                        setRewriteStrategy(event.target.value as RewriteStrategy)
                      }
                    >
                      {rewriteStrategies.map((item) => (
                        <option key={item.value} value={item.value}>
                          {item.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="target-page-count"
                    >
                      Target length
                    </label>
                    <select
                      id="target-page-count"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={targetPageCount}
                      onChange={(event) =>
                        setTargetPageCount(Number(event.target.value) as TargetPageCount)
                      }
                    >
                      <option value={1}>1 page</option>
                      <option value={2}>2 pages</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="page-limit-mode"
                    >
                      Limit mode
                    </label>
                    <select
                      id="page-limit-mode"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={pageLimitMode}
                      onChange={(event) =>
                        setPageLimitMode(event.target.value as PageLimitMode)
                      }
                    >
                      <option value="strict">Strict</option>
                      <option value="preferred">Preferred</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="content-density"
                    >
                      Detail level
                    </label>
                    <select
                      id="content-density"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={contentDensity}
                      onChange={(event) =>
                        setContentDensity(event.target.value as ContentDensity)
                      }
                    >
                      <option value="concise">Concise</option>
                      <option value="balanced">Balanced</option>
                      <option value="detailed">Detailed</option>
                    </select>
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-semibold text-slate-700"
                      htmlFor="latex-template"
                    >
                      PDF template
                    </label>
                    <select
                      id="latex-template"
                      className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      value={latexTemplateId}
                      onChange={(event) =>
                        setLatexTemplateId(event.target.value as LatexTemplateId)
                      }
                    >
                      <option value="jake_latex">Jake LaTeX</option>
                      <option value="plain_latex">Plain LaTeX</option>
                    </select>
                  </div>
                </div>
              </div>
              <p className="rounded-md border bg-slate-50 px-3 py-2 text-sm text-slate-600">
                Most early-career resumes should fit on one page. Use two pages
                only when the experience genuinely needs it.
              </p>

              <div className="space-y-2">
                <label
                  className="text-sm font-semibold text-slate-700"
                  htmlFor="format-reference"
                >
                  Format reference
                </label>
                <Input
                  id="format-reference"
                  type="file"
                  accept=".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                  onChange={handleTemplateChange}
                  disabled={isUploadingTemplate || isGenerating}
                />
                <p className="text-sm text-slate-500">
                  Optional: upload a DOCX resume template to guide fonts,
                  margins, and section styling.
                </p>
                {isUploadingTemplate ? (
                  <p className="inline-flex items-center text-sm text-slate-600">
                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    Reading template...
                  </p>
                ) : template ? (
                  <div className="space-y-2 rounded-md border bg-slate-50 px-3 py-2 text-sm text-slate-600">
                    <p>Template: {template.template_name}</p>
                    {template.extracted_style_profile.warnings.map((warning) => (
                      <p key={warning} className="text-amber-800">
                        {warning}
                      </p>
                    ))}
                  </div>
                ) : null}
                {templateError ? (
                  <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                    {templateError}
                  </p>
                ) : null}
              </div>

              <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-end">
                <div className="flex flex-col gap-2 sm:flex-row">
                  <Button type="submit" disabled={isLoading || isExtracting}>
                    {isLoading ? (
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                      <Sparkles className="mr-2 h-4 w-4" />
                    )}
                    Analyze
                  </Button>
                  <Button
                    type="button"
                    variant="secondary"
                    disabled={
                      isGenerating ||
                      isLoading ||
                      isExtracting ||
                      isUploadingTemplate
                    }
                    onClick={handleGenerateResume}
                  >
                    {isGenerating ? (
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                      <Sparkles className="mr-2 h-4 w-4" />
                    )}
                    Generate Optimized Resume
                  </Button>
                </div>
              </div>

              {error ? (
                <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                  {error}
                </p>
              ) : null}
              {generationError ? (
                <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                  {generationError}
                </p>
              ) : null}
            </form>
          </CardContent>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Overall score</CardTitle>
            </CardHeader>
            <CardContent>
              <p className="text-4xl font-extrabold text-slate-950">
                {result ? Math.round(result.overall_score) : "--"}
                <span className="text-lg text-slate-500"> / 100</span>
              </p>
              <p className="mt-3 text-sm leading-6 text-slate-600">
                {result?.summary ??
                  "Run an analysis to see recruiter and ATS notes."}
              </p>
            </CardContent>
          </Card>

          {result ? <AnalysisResults result={result} /> : null}
        </div>
      </div>

      {generatedVersion ? (
        <Card className="mt-6">
          <CardHeader>
            <CardTitle>{generatedVersion.title}</CardTitle>
            <p className="text-sm text-slate-500">
              Saved version {generatedVersion.id} ·{" "}
              {new Date(generatedVersion.created_at).toLocaleString()} · Score{" "}
              {Math.round(generatedVersion.ats_score)} / 100 · Provider:{" "}
              {providerModelLabel(generatedVersion.provider, generatedVersion.model)}
            </p>
          </CardHeader>
          <CardContent className="space-y-4">
            <WarningPanel
              warnings={[
                pageCountWarning(generatedVersion),
                ...generatedVersion.warnings,
                ...generatedVersion.length_warnings,
                ...(generatedVersion.structured_resume?.warnings ?? []),
              ]}
            />
            <QualityChecks
              warnings={[
                pageCountWarning(generatedVersion),
                ...generatedVersion.warnings,
                ...generatedVersion.length_warnings,
                ...(generatedVersion.structured_resume?.warnings ?? []),
              ]}
            />
            <div className="space-y-3 rounded-md border bg-slate-50 p-3">
              <p className="text-sm text-slate-600">
                PDF is the primary polished resume output. DOCX is available for
                portals that specifically request Word files.
              </p>
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="default"
                  disabled={isExporting}
                  onClick={() => void handleQuickDownload("pdf")}
                >
                  <Download className="mr-2 h-4 w-4" />
                  Download PDF
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  disabled={isExporting}
                  onClick={() => void handleQuickDownload("docx")}
                >
                  <Download className="mr-2 h-4 w-4" />
                  Download DOCX
                </Button>
                <Button asChild type="button" variant="outline">
                  <Link to="/versions">Open saved versions</Link>
                </Button>
              </div>
              {exportError ? (
                <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                  {exportError}
                </p>
              ) : null}
              {pageCountWarning(generatedVersion) ? (
                <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
                  {pageCountWarning(generatedVersion)}
                </p>
              ) : null}
            </div>
            <p className="text-sm text-slate-500">
              {resumeLengthLabel(generatedVersion)} ·{" "}
              {resumeTargetLengthLabel(generatedVersion)} ·{" "}
              {generatedVersion.page_limit_mode} ·{" "}
              {generatedVersion.content_density} ·{" "}
              {strategyLabel(generatedVersion.rewrite_strategy)}
              {generatedVersion.template_name
                ? ` · Template: ${generatedVersion.template_name}`
                : ""}
              {" · PDF: "}
              {generatedVersion.latex_template_id === "jake_latex"
                ? "Jake LaTeX"
                : "Plain LaTeX"}
            </p>
            <MarkdownPreview
              markdown={generatedVersion.generated_resume_markdown}
            />
            <BulletEvidencePanel version={generatedVersion} />
          </CardContent>
        </Card>
      ) : null}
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
      <h3 className="text-sm font-semibold text-amber-950">Review before export</h3>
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

function BulletEvidencePanel({ version }: { version: GeneratedResumeVersion }) {
  const bullets = collectStructuredBullets(version);
  if (!bullets.length) {
    return null;
  }
  return (
    <details className="rounded-md border bg-white p-3 text-sm">
      <summary className="cursor-pointer font-semibold text-slate-900">
        Bullet evidence and confidence
      </summary>
      <div className="mt-3 space-y-3">
        {bullets.map(({ section, bullet }, index) => (
          <div key={`${section}-${index}`} className="rounded-md border p-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <p className="font-medium text-slate-900">{bullet.text}</p>
              <ConfidenceBadge confidence={bullet.confidence} />
            </div>
            <p className="mt-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              {section}
              {bullet.needs_user_metric ? " · needs metric" : ""}
            </p>
            {bullet.source_evidence.length ? (
              <ul className="mt-2 space-y-1 text-slate-700">
                {bullet.source_evidence.map((evidence) => (
                  <li key={evidence} className="rounded bg-slate-50 px-2 py-1">
                    {evidence}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-slate-500">No source evidence returned.</p>
            )}
          </div>
        ))}
      </div>
    </details>
  );
}

function ConfidenceBadge({ confidence }: { confidence: number }) {
  const percent = Math.round(confidence * 100);
  const tone =
    confidence >= 0.75
      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
      : confidence >= 0.45
        ? "border-amber-200 bg-amber-50 text-amber-800"
        : "border-rose-200 bg-rose-50 text-rose-800";
  return (
    <span className={`rounded-full border px-2 py-0.5 text-xs font-semibold ${tone}`}>
      {percent}% confidence
    </span>
  );
}

function AnalysisResults({ result }: { result: ResumeAnalysisResult }) {
  return (
    <>
      <ResultList title="Matched keywords" items={result.matched_keywords} />
      <ResultList
        title="Missing keywords"
        items={result.missing_keywords}
        tone="warn"
      />
      <ResultList title="Rewritten bullets" items={result.rewritten_bullets} />
      <ResultList
        title="Profile gaps"
        items={result.profile_gaps}
        tone="warn"
      />
      <ResultList title="Next actions" items={result.next_actions} />
    </>
  );
}

function ResultList({
  title,
  items,
  tone = "default",
}: {
  title: string;
  items: string[];
  tone?: "default" | "warn";
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent>
        {items.length ? (
          <ul className="space-y-2 text-sm leading-6 text-slate-700">
            {items.map((item) => (
              <li
                key={item}
                className={
                  tone === "warn"
                    ? "rounded-md bg-amber-50 px-3 py-2 text-amber-900"
                    : undefined
                }
              >
                {item}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-slate-500">No items returned.</p>
        )}
      </CardContent>
    </Card>
  );
}

function collectStructuredBullets(version: GeneratedResumeVersion) {
  const structured = version.structured_resume;
  if (!structured) {
    return [];
  }

  const experience = structured.experience.flatMap((item) =>
    item.bullets.map((bullet) => ({
      section: [item.title, item.company].filter(Boolean).join(" · "),
      bullet,
    })),
  );
  const projects = structured.projects.flatMap((item) =>
    item.bullets.map((bullet) => ({
      section: `Project · ${item.name}`,
      bullet,
    })),
  );
  return [...experience, ...projects].filter(({ bullet }) =>
    hasBulletMetadata(bullet),
  );
}

function hasBulletMetadata(bullet: ResumeBulletItem) {
  return (
    bullet.source_evidence.length > 0 ||
    bullet.confidence > 0 ||
    bullet.needs_user_metric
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
  return (
    rewriteStrategies.find((strategy) => strategy.value === value)?.label ??
    value
  );
}
