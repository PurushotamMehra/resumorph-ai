import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

export function QuestionPackPage() {
  return (
    <PageShell
      title="Question Pack"
      description="Interview prep scaffolding is ready for role-specific question generation and prep notes."
    >
      <Card>
        <CardHeader>
          <CardTitle>Interview target</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <Input placeholder="Role" />
          <Input placeholder="Company" />
          <Textarea placeholder="Optional job description context..." />
        </CardContent>
      </Card>
    </PageShell>
  );
}
