import { useAppStore } from "@/stores/app-store";

import { PageShell } from "@/components/page-shell";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { generationProviderOptions } from "@/lib/provider-options";

export function SettingsPage() {
  const defaultProvider = useAppStore((state) => state.defaultProvider);
  const modelName = useAppStore((state) => state.modelName);
  const setDefaultProvider = useAppStore((state) => state.setDefaultProvider);
  const setModelName = useAppStore((state) => state.setModelName);

  return (
    <PageShell
      title="Settings"
      description="Provider defaults can be adjusted here. API keys should stay in backend environment variables rather than browser storage."
    >
      <Card>
        <CardHeader>
          <CardTitle>AI defaults</CardTitle>
          <CardDescription>These settings are local UI defaults only.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <label className="block text-sm font-medium text-slate-700">
            Default AI provider
            <select
              value={defaultProvider}
              onChange={(event) => setDefaultProvider(event.target.value as typeof defaultProvider)}
              className="mt-2 flex h-10 w-full rounded-md border border-input bg-white px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {generationProviderOptions.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-sm font-medium text-slate-700">
            Model name
            <Input value={modelName} onChange={(event) => setModelName(event.target.value)} className="mt-2" />
          </label>
          <p className="text-sm text-slate-500">Backend environment variables remain the preferred place for actual provider credentials.</p>
        </CardContent>
      </Card>
    </PageShell>
  );
}
