import { Loader2, Save, Sparkles } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { resumeApi } from "@/api/resume";
import { PageShell } from "@/components/page-shell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { generationProviderOptions } from "@/lib/provider-options";
import type {
  AIProvider,
  ContentDensity,
  GeneratedResumeVersion,
  MasterProfile,
  PageLimitMode,
  RewriteStrategy,
  TargetPageCount,
} from "@/types/api";

export function MasterProfilePage() {
  const [profileText, setProfileText] = useState("");
  const [profilePath, setProfilePath] = useState("");
  const [targetRole, setTargetRole] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [provider, setProvider] = useState<AIProvider>("mock");
  const [targetPageCount, setTargetPageCount] = useState<TargetPageCount>(1);
  const [pageLimitMode, setPageLimitMode] = useState<PageLimitMode>("strict");
  const [contentDensity, setContentDensity] =
    useState<ContentDensity>("balanced");
  const [rewriteStrategy, setRewriteStrategy] =
    useState<RewriteStrategy>("improve_weak_only");
  const [generated, setGenerated] = useState<GeneratedResumeVersion | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");

  useEffect(() => {
    async function loadProfile() {
      setError("");
      setIsLoading(true);
      try {
        const response = await resumeApi.getMasterProfile();
        setProfileText(JSON.stringify(response.profile, null, 2));
        setProfilePath(response.path);
        setTargetRole(response.profile.target_roles[0] ?? "");
      } catch (caught) {
        setError(
          caught instanceof Error ? caught.message : "Unable to load profile.",
        );
      } finally {
        setIsLoading(false);
      }
    }

    void loadProfile();
  }, []);

  const parsedProfile = useMemo(() => {
    try {
      return JSON.parse(profileText) as MasterProfile;
    } catch {
      return null;
    }
  }, [profileText]);

  async function saveProfile() {
    setError("");
    setStatus("");
    let parsed: MasterProfile;
    try {
      parsed = JSON.parse(profileText) as MasterProfile;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Invalid JSON.");
      return;
    }

    setIsSaving(true);
    try {
      const response = await resumeApi.saveMasterProfile(parsed);
      setProfileText(JSON.stringify(response.profile, null, 2));
      setProfilePath(response.path);
      setStatus("Master Profile saved.");
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Unable to save profile.",
      );
    } finally {
      setIsSaving(false);
    }
  }

  async function generateFromProfile() {
    setError("");
    setStatus("");
    setGenerated(null);

    setIsGenerating(true);
    try {
      const version = await resumeApi.generateResume({
        use_master_profile: true,
        target_role: targetRole || null,
        job_description: jobDescription,
        provider,
        target_page_count: targetPageCount,
        page_limit_mode: pageLimitMode,
        content_density: contentDensity,
        layout_density: "balanced",
        rewrite_strategy: rewriteStrategy,
      });
      setGenerated(version);
      setStatus(
        targetRole.trim() || jobDescription.trim()
          ? "Profile-based resume generated."
          : "Generic profile-based resume generated.",
      );
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Unable to generate resume from profile.",
      );
    } finally {
      setIsGenerating(false);
    }
  }

  return (
    <PageShell
      title="Master Profile"
      description="Edit the local source-of-truth profile used for targeted resume generation."
    >
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        <Card>
          <CardHeader>
            <CardTitle>Profile JSON</CardTitle>
            {profilePath ? (
              <p className="text-sm text-slate-500">{profilePath}</p>
            ) : null}
          </CardHeader>
          <CardContent className="space-y-4">
            {isLoading ? (
              <p className="inline-flex items-center text-sm text-slate-600">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading Master Profile...
              </p>
            ) : (
              <Textarea
                aria-label="Master Profile JSON"
                className="min-h-[560px] font-mono text-xs leading-5"
                spellCheck={false}
                value={profileText}
                onChange={(event) => setProfileText(event.target.value)}
              />
            )}
            <div className="flex flex-wrap items-center gap-3">
              <Button type="button" disabled={isSaving} onClick={saveProfile}>
                {isSaving ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Save className="mr-2 h-4 w-4" />
                )}
                Save Profile
              </Button>
              {parsedProfile ? (
                <span className="text-sm text-slate-500">
                  {parsedProfile.experience?.length ?? 0} roles ·{" "}
                  {parsedProfile.projects?.length ?? 0} projects ·{" "}
                  {Object.values(parsedProfile.skills ?? {}).flat().length} skills
                </span>
              ) : (
                <span className="text-sm text-amber-700">
                  JSON must parse before saving.
                </span>
              )}
            </div>
          </CardContent>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Generate Resume</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <label className="block space-y-2 text-sm font-medium">
                <span>Target role</span>
                <Input
                  value={targetRole}
                  onChange={(event) => setTargetRole(event.target.value)}
                  placeholder="AI Engineer"
                />
              </label>
              <label className="block space-y-2 text-sm font-medium">
                <span>Job description</span>
                <Textarea
                  className="min-h-[180px]"
                  value={jobDescription}
                  onChange={(event) => setJobDescription(event.target.value)}
                  placeholder="Paste the role description here..."
                />
              </label>
              <label className="block space-y-2 text-sm font-medium">
                <span>Provider</span>
                <select
                  className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm"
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
              </label>
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="block space-y-2 text-sm font-medium">
                  <span>Target length</span>
                  <select
                    className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm"
                    value={targetPageCount}
                    onChange={(event) =>
                      setTargetPageCount(Number(event.target.value) as TargetPageCount)
                    }
                  >
                    <option value={1}>1 page</option>
                    <option value={2}>2 pages</option>
                  </select>
                </label>
                <label className="block space-y-2 text-sm font-medium">
                  <span>Limit mode</span>
                  <select
                    className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm"
                    value={pageLimitMode}
                    onChange={(event) =>
                      setPageLimitMode(event.target.value as PageLimitMode)
                    }
                  >
                    <option value="strict">Strict</option>
                    <option value="preferred">Preferred</option>
                  </select>
                </label>
              </div>
              <label className="block space-y-2 text-sm font-medium">
                <span>Detail level</span>
                <select
                  className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm"
                  value={contentDensity}
                  onChange={(event) =>
                    setContentDensity(event.target.value as ContentDensity)
                  }
                >
                  <option value="concise">Concise</option>
                  <option value="balanced">Balanced</option>
                  <option value="detailed">Detailed</option>
                </select>
              </label>
              <label className="block space-y-2 text-sm font-medium">
                <span>Rewrite strategy</span>
                <select
                  className="h-10 w-full rounded-md border border-input bg-white px-3 text-sm"
                  value={rewriteStrategy}
                  onChange={(event) =>
                    setRewriteStrategy(event.target.value as RewriteStrategy)
                  }
                >
                  <option value="preserve_original">Preserve original</option>
                  <option value="improve_weak_only">Improve weak bullets only</option>
                  <option value="aggressive_targeting">Aggressive targeting</option>
                  <option value="strict_compression">Strict compression</option>
                </select>
              </label>
              <Button
                type="button"
                className="w-full"
                disabled={isGenerating}
                onClick={generateFromProfile}
              >
                {isGenerating ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="mr-2 h-4 w-4" />
                )}
                Generate From Profile
              </Button>
            </CardContent>
          </Card>

          {error ? (
            <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
              {error}
            </p>
          ) : null}
          {status ? (
            <p className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-sm text-emerald-700">
              {status}
            </p>
          ) : null}
          {generated ? (
            <Card>
              <CardHeader>
                <CardTitle>Generated draft</CardTitle>
              </CardHeader>
              <CardContent className="space-y-3 text-sm">
                <p className="font-medium text-slate-900">{generated.title}</p>
                <p className="text-slate-600">
                  Saved as version {generated.id} ·{" "}
                  {Math.round(generated.ats_score)} / 100
                </p>
                <Button asChild variant="secondary">
                  <Link to="/versions">Open Resume Versions</Link>
                </Button>
              </CardContent>
            </Card>
          ) : null}
        </div>
      </div>
    </PageShell>
  );
}
