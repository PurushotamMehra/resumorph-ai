import { useQuery } from "@tanstack/react-query";

import { resumeApi } from "@/api/resume";
import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function HomePage() {
  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: resumeApi.health,
  });

  return (
    <PageShell
      title="Resume maker foundation"
      description="This local-first shell is wired for resume parsing, ATS diagnosis, JD matching, bullet rewriting, and interview prep."
    >
      <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-3">
        <Card>
          <CardHeader>
            <CardTitle>Backend status</CardTitle>
            <CardDescription>Live health check against the FastAPI server.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-slate-600">
            <p>
              Status:{" "}
              <span className="font-semibold text-slate-900">
                {healthQuery.isLoading ? "Checking..." : healthQuery.data?.status ?? "Unavailable"}
              </span>
            </p>
            <p>Service: {healthQuery.data?.service ?? "Not connected"}</p>
            {healthQuery.error ? <p className="text-rose-600">Unable to reach the backend.</p> : null}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Planned AI modules</CardTitle>
            <CardDescription>Core roadmap modules already reflected in the backend structure.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-slate-600">
            <p>Resume Parser</p>
            <p>ATS Diagnoser</p>
            <p>XYZ Bullet Rewriter</p>
            <p>Interview Question Pack Generator</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>XYZ rewrite rule</CardTitle>
            <CardDescription>Prepared for metric-safe bullet rewriting.</CardDescription>
          </CardHeader>
          <CardContent className="text-sm text-slate-600">
            Accomplished [X] as measured by [Y], by doing [Z]. Missing metrics should trigger follow-up questions instead of fabricated numbers.
          </CardContent>
        </Card>
      </div>
    </PageShell>
  );
}
