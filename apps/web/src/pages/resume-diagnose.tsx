import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

export function ResumeDiagnosePage() {
  return (
    <PageShell
      title="Resume Diagnose"
      description="ATS and structure analysis will be driven by backend diagnosis modules. This page is ready for request wiring."
    >
      <Card>
        <CardHeader>
          <CardTitle>Diagnosis inputs</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <Input placeholder="Resume ID" />
          <Textarea placeholder="Optional target job description for ATS comparison..." />
        </CardContent>
      </Card>
    </PageShell>
  );
}
