import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";

export function BulletRewriterPage() {
  return (
    <PageShell
      title="Bullet Rewriter"
      description="This flow is shaped around the Google XYZ formula and explicitly avoids fabricating metrics."
    >
      <Card>
        <CardHeader>
          <CardTitle>Rewrite input</CardTitle>
          <CardDescription>Future responses will return follow-up metric questions when bullets lack evidence.</CardDescription>
        </CardHeader>
        <CardContent>
          <Textarea placeholder="Paste one bullet per line..." className="min-h-[180px]" />
        </CardContent>
      </Card>
    </PageShell>
  );
}
