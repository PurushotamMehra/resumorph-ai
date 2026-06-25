import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

export function UploadResumePage() {
  return (
    <PageShell
      title="Upload Resume"
      description="Prepared for PDF and DOCX intake. The endpoint is stubbed, but the schema and page contract are in place."
    >
      <Card>
        <CardHeader>
          <CardTitle>Resume source</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <Input placeholder="resume.pdf" />
          <Textarea placeholder="Optional pasted resume content for local testing..." />
        </CardContent>
      </Card>
    </PageShell>
  );
}
