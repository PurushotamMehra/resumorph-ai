import { Download, Loader2, WandSparkles } from "lucide-react";
import { useState } from "react";

import { resumeApi } from "@/api/resume";
import { MarkdownPreview } from "@/components/markdown-preview";
import { PageShell } from "@/components/page-shell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import {
  generationProviderOptions,
  providerModelLabel,
} from "@/lib/provider-options";
import { downloadBlob } from "@/lib/download";
import type {
  AIProvider,
  AnalyzeJDResponse,
  GenerateFromJDBatchResponse,
  GenerateFromJDBatchResult,
  GenerateFromJDResponse,
  GeneratedResumeVersion,
  JDResumeGenerationSettings,
} from "@/types/api";

const defaultSettings: JDResumeGenerationSettings = {
  target_page_count: 1,
  page_limit_mode: "strict",
  content_density: "balanced",
  layout_density: "balanced",
};
const comparisonProviderModes: AIProvider[] = [
  "gemini",
  "deepseek_v4_flash",
  "deepseek_v4_pro",
];

export function JDMatchPage() {
  const [title, setTitle] = useState("");
  const [company, setCompany] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [analysisResult, setAnalysisResult] = useState<AnalyzeJDResponse | null>(
    null,
  );
  const [generatedResult, setGeneratedResult] =
    useState<GenerateFromJDResponse | null>(null);
  const [batchResult, setBatchResult] = useState<GenerateFromJDBatchResponse | null>(
    null,
  );
  const [previewVersion, setPreviewVersion] =
    useState<GeneratedResumeVersion | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isBatchGenerating, setIsBatchGenerating] = useState(false);
  const [error, setError] = useState("");
  const [provider, setProvider] = useState<AIProvider>("mock");

  async function analyzeJD() {
    setError("");
    setGeneratedResult(null);
    setBatchResult(null);
    setPreviewVersion(null);
    setIsAnalyzing(true);
    try {
      const result = await resumeApi.analyzeJD({
        title,
        company,
        job_description: jobDescription,
      });
      setAnalysisResult(result);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to analyze JD.");
    } finally {
      setIsAnalyzing(false);
    }
  }

  async function generateTargetedResume() {
    if (!analysisResult) {
      return;
    }
    setError("");
    setBatchResult(null);
    setPreviewVersion(null);
    setIsGenerating(true);
    try {
      const result = await resumeApi.generateResumeFromJD({
        master_profile_id: "default",
        job_target_id: analysisResult.target.id,
        settings: {
          ...defaultSettings,
          provider,
        },
      });
      setGeneratedResult(result);
      setPreviewVersion(result.resume_version);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Unable to generate targeted resume.",
      );
    } finally {
      setIsGenerating(false);
    }
  }

  async function generateComparisonSet() {
    if (!analysisResult) {
      return;
    }
    setError("");
    setGeneratedResult(null);
    setPreviewVersion(null);
    setIsBatchGenerating(true);
    try {
      const result = await resumeApi.generateResumeFromJDBatch({
        master_profile_id: "default",
        job_target_id: analysisResult.target.id,
        provider_modes: comparisonProviderModes,
        settings: defaultSettings,
      });
      setBatchResult(result);
      const firstSuccess = result.results.find(
        (item) => item.status === "success" && item.resume_version,
      );
      setPreviewVersion(firstSuccess?.resume_version ?? null);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Unable to generate comparison set.",
      );
    } finally {
      setIsBatchGenerating(false);
    }
  }

  async function exportVersion(
    version: GeneratedResumeVersion,
    format: "pdf" | "docx" | "markdown" | "tex",
  ) {
    try {
      const downloaded =
        format === "pdf"
          ? await resumeApi.downloadResumePdf(version.id)
          : format === "docx"
            ? await resumeApi.downloadResumeDocx(version.id)
            : format === "tex"
              ? await resumeApi.downloadResumeTex(
                  version.id,
                  version.latex_template_id,
                )
              : await resumeApi.downloadResumeMarkdown(version.id);
      downloadBlob(downloaded.blob, downloaded.filename);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to export resume.");
    }
  }

  return (
    <PageShell
      title="JD Match"
      description="Analyze a role, select truthful Master Profile evidence, and generate a targeted resume draft."
    >
      <div className="grid gap-6 xl:grid-cols-[420px_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle>Job description</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <Input
              placeholder="Role title"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />
            <Input
              placeholder="Company"
              value={company}
              onChange={(event) => setCompany(event.target.value)}
            />
            <Textarea
              className="min-h-[260px]"
              placeholder="Paste the job description here..."
              value={jobDescription}
              onChange={(event) => setJobDescription(event.target.value)}
            />
            <div className="flex flex-wrap gap-2">
              <select
                aria-label="Generation provider"
                className="h-10 rounded-md border border-input bg-white px-3 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                value={provider}
                onChange={(event) => setProvider(event.target.value as AIProvider)}
              >
                {generationProviderOptions.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
              <Button
                type="button"
                disabled={isAnalyzing || jobDescription.trim().length < 20}
                onClick={() => void analyzeJD()}
              >
                {isAnalyzing ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <WandSparkles className="mr-2 h-4 w-4" />
                )}
                Analyze JD
              </Button>
              <Button
                type="button"
                variant="secondary"
                disabled={!analysisResult || isGenerating || isBatchGenerating}
                onClick={() => void generateTargetedResume()}
              >
                {isGenerating ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : null}
                Generate Targeted Resume
              </Button>
              <Button
                type="button"
                variant="secondary"
                disabled={!analysisResult || isGenerating || isBatchGenerating}
                onClick={() => void generateComparisonSet()}
              >
                {isBatchGenerating ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : null}
                Generate all models
              </Button>
            </div>
            {error ? (
              <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                {error}
              </p>
            ) : null}
          </CardContent>
        </Card>

        <div className="space-y-6">
          {analysisResult ? <AnalysisPanel result={analysisResult} /> : null}
          {generatedResult ? <DiagnosisPanel result={generatedResult} /> : null}
          {generatedResult?.guardrail_report ? (
            <GuardrailPanel result={generatedResult} />
          ) : null}
          {batchResult ? (
            <BatchResultsPanel
              results={batchResult.results}
              onPreview={setPreviewVersion}
              onExport={(version, format) => void exportVersion(version, format)}
            />
          ) : null}
          {previewVersion ? (
            <Card>
              <CardHeader>
                <CardTitle>Targeted resume preview</CardTitle>
                <p className="text-sm text-slate-500">
                  Provider:{" "}
                  {providerModelLabel(
                    previewVersion.provider,
                    previewVersion.model,
                  )}
                </p>
              </CardHeader>
              <CardContent>
                <MarkdownPreview markdown={previewVersion.generated_resume_markdown} />
              </CardContent>
            </Card>
          ) : null}
        </div>
      </div>
    </PageShell>
  );
}

function BatchResultsPanel({
  results,
  onPreview,
  onExport,
}: {
  results: GenerateFromJDBatchResult[];
  onPreview: (version: GeneratedResumeVersion) => void;
  onExport: (
    version: GeneratedResumeVersion,
    format: "pdf" | "docx" | "markdown" | "tex",
  ) => void;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Comparison set</CardTitle>
      </CardHeader>
      <CardContent className="grid gap-3 lg:grid-cols-3">
        {results.map((result) => (
          <div key={result.provider_mode} className="rounded-md border bg-white p-3">
            <div className="space-y-1">
              <p className="text-sm font-semibold text-slate-900">
                Provider: {result.provider_label}
              </p>
              <p className="text-xs text-slate-500">
                Status: {batchStatusLabel(result)}
              </p>
              <p className="text-xs text-slate-500">
                Rewrite mode: {rewriteModeLabel(result)}
              </p>
              {result.resume_version ? (
                <p className="text-xs text-slate-500">
                  Target role: {result.resume_version.target_role ?? result.resume_version.title}
                </p>
              ) : null}
              {result.review_diagnosis ? (
                <p className="text-xs text-slate-500">
                  Score: {Math.round(result.review_diagnosis.overall_score)} / 100
                </p>
              ) : null}
              {result.error ? (
                <p className="text-xs text-rose-700">{result.error}</p>
              ) : null}
            </div>
            {result.resume_version ? (
              <div className="mt-3 flex flex-wrap gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => onPreview(result.resume_version!)}
                >
                  Preview
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => onExport(result.resume_version!, "pdf")}
                >
                  <Download className="mr-1 h-3.5 w-3.5" />
                  PDF
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => onExport(result.resume_version!, "docx")}
                >
                  DOCX
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => onExport(result.resume_version!, "markdown")}
                >
                  MD
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="secondary"
                  onClick={() => onExport(result.resume_version!, "tex")}
                >
                  TeX
                </Button>
              </div>
            ) : null}
          </div>
        ))}
      </CardContent>
    </Card>
  );
}

function batchStatusLabel(result: GenerateFromJDBatchResult) {
  if (result.status === "success") {
    return result.guardrail_report?.application_ready
      ? "Application-ready"
      : "Needs review";
  }
  if (result.status === "needs_configuration") {
    return "Missing API key/config";
  }
  if (result.status === "success_with_fallback") {
    return "Fallback used";
  }
  return "Failed";
}

function rewriteModeLabel(result: GenerateFromJDBatchResult) {
  const report = result.provider_rewrite_report;
  if (!report) {
    return "Deterministic fallback used";
  }
  if (report.provider_rewrite_used) {
    return "Provider rewrite used";
  }
  const reason = report.provider_rewrite_failed_reason ?? "";
  if (/missing api key|config/i.test(reason)) {
    return "Missing API key/config";
  }
  if (report.provider_rewrite_attempted) {
    return "Provider failed, fallback used";
  }
  return "Deterministic fallback used";
}

function AnalysisPanel({ result }: { result: AnalyzeJDResponse }) {
  const analysis = result.analysis;
  return (
    <Card>
      <CardHeader>
        <CardTitle>JD analysis</CardTitle>
      </CardHeader>
      <CardContent className="grid gap-4 text-sm md:grid-cols-2">
        <FactList label="Required skills" items={analysis.required_skills} />
        <FactList label="Preferred skills" items={analysis.preferred_skills} />
        <FactList label="Tools and platforms" items={analysis.tools_platforms_frameworks} />
        <FactList label="Keywords" items={analysis.keywords} />
        <div className="rounded-md border bg-slate-50 p-3">
          <p className="font-semibold text-slate-900">Role category</p>
          <p className="mt-1 text-slate-600">{analysis.role_category}</p>
        </div>
        <div className="rounded-md border bg-slate-50 p-3">
          <p className="font-semibold text-slate-900">Seniority</p>
          <p className="mt-1 text-slate-600">{analysis.seniority_signal}</p>
        </div>
      </CardContent>
    </Card>
  );
}

function GuardrailPanel({ result }: { result: GenerateFromJDResponse }) {
  const report = result.guardrail_report;
  if (!report) {
    return null;
  }
  const status = report.application_ready
    ? "Application-ready"
    : "Needs source review";
  return (
    <Card>
      <CardHeader>
        <CardTitle>Final output guardrail</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        <div className="grid gap-3 md:grid-cols-2">
          <div className="rounded-md border bg-white p-3">
            <p className="font-semibold text-slate-900">Status</p>
            <p className="mt-1 text-slate-600">{status}</p>
          </div>
          <div className="rounded-md border bg-white p-3">
            <p className="font-semibold text-slate-900">Severity</p>
            <p className="mt-1 text-slate-600">{formatSeverity(report.severity)}</p>
          </div>
          <div className="rounded-md border bg-white p-3">
            <p className="font-semibold text-slate-900">Final score</p>
            <p className="mt-1 text-slate-600">
              {report.final_score === null
                ? "Not scored"
                : `${Math.round(report.final_score)} / 100`}
            </p>
          </div>
          <div className="rounded-md border bg-white p-3">
            <p className="font-semibold text-slate-900">Source-backed claims</p>
            <p className="mt-1 text-slate-600">
              {report.source_backed_claim_count}
            </p>
          </div>
        </div>
        {report.score_cap_reason ? (
          <FactList label="Score cap reason" items={[report.score_cap_reason]} />
        ) : null}
        <FactList
          label="Still needs review"
          items={report.final_resume_issues}
        />
        <FactList
          label="Resolved during cleanup"
          items={report.resolved_generation_issues}
        />
        <FactList
          label="Source-backed but worth checking"
          items={report.source_review_notes}
        />
        <FactList
          label="Placeholder/demo content found"
          items={report.placeholder_terms_found}
        />
        <FactList label="Unsupported metrics" items={report.unsupported_metrics} />
        <FactList
          label="Unsupported skills/tools"
          items={[...report.unsupported_skills, ...report.unsupported_tools]}
        />
        <FactList
          label="Removed or rewritten claims"
          items={report.removed_or_rewritten_claims}
        />
        <FactList
          label="Duplicate bullets removed"
          items={report.removed_duplicates}
        />
        <FactList label="Style adjustments" items={report.style_adjustments} />
        <FactList
          label="Repeated wording removed"
          items={report.repeated_phrases_removed}
        />
        <FactList
          label="Metric wording corrected"
          items={report.metric_label_fixes}
        />
        <FactList
          label="Remaining items needing source review"
          items={report.unresolved_guardrail_issues}
        />
        <FactList
          label="Review these before applying"
          items={report.suggested_user_actions}
        />
      </CardContent>
    </Card>
  );
}

function DiagnosisPanel({ result }: { result: GenerateFromJDResponse }) {
  const diagnosis = result.review_diagnosis;
  const loop = result.review_loop;
  const scores = loop?.final_scores;
  const selected = result.selected_profile_content;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Review loop</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        <div className="grid gap-3 md:grid-cols-4">
          <Score label="Overall" value={scores?.overall_score ?? diagnosis.overall_score} />
          <Score label="JD match" value={scores?.jd_match_score ?? diagnosis.jd_match_score} />
          <Score
            label="ATS"
            value={scores?.ats_readability_score ?? diagnosis.ats_readability_score}
          />
          <Score
            label="Bullets"
            value={scores?.bullet_quality_score ?? diagnosis.bullet_quality_score}
          />
          <Score
            label="Truthfulness"
            value={scores?.truthfulness_score ?? diagnosis.truthfulness_score}
          />
          <Score label="Page fit" value={scores?.page_fit_score ?? diagnosis.page_fit_score} />
        </div>
        <FactList label="Selected skills" items={selected.selected_skills} />
        {loop ? (
          <>
            <FactList
              label="Reviewer comments"
              items={loop.reviewer_reports.flatMap((report) =>
                report.comments.map(
                  (comment) => `${formatReviewer(report.reviewer)}: ${comment}`,
                ),
              )}
            />
            <FactList label="Applied changes" items={loop.applied_changes} />
          </>
        ) : null}
        <FactList
          label="Remaining weak areas"
          items={loop?.remaining_issues ?? selected.missing_or_weak_areas}
        />
        <FactList
          label="Suggested next actions"
          items={loop?.suggested_next_actions ?? diagnosis.suggested_next_actions}
        />
      </CardContent>
    </Card>
  );
}

function formatSeverity(severity: string) {
  if (severity === "pass") {
    return "Pass";
  }
  if (severity === "block") {
    return "Needs source review";
  }
  return "Warning";
}

function formatReviewer(reviewer: string) {
  return reviewer
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function Score({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-md border bg-white p-3">
      <p className="font-semibold text-slate-900">{label}</p>
      <p className="mt-1 text-xl font-bold text-slate-950">
        {Math.round(value)} / 100
      </p>
    </div>
  );
}

function FactList({ label, items }: { label: string; items: string[] }) {
  return (
    <div className="rounded-md border bg-slate-50 p-3">
      <p className="font-semibold text-slate-900">{label}</p>
      {items.length ? (
        <ul className="mt-2 space-y-1 text-slate-600">
          {items.map((item) => (
            <li key={item}>- {item}</li>
          ))}
        </ul>
      ) : (
        <p className="mt-2 text-slate-500">None found.</p>
      )}
    </div>
  );
}
