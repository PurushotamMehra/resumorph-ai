function lineKey(line: string, index: number) {
  return `${index}-${line.slice(0, 24)}`;
}

export function MarkdownPreview({ markdown }: { markdown: string }) {
  const lines = markdown.split("\n");

  return (
    <div className="space-y-2 rounded-md border bg-white p-4 text-sm leading-6 text-slate-700">
      {lines.map((line, index) => {
        const trimmed = line.trim();
        if (!trimmed) {
          return <div key={lineKey(line, index)} className="h-2" />;
        }
        if (trimmed.startsWith("# ")) {
          return (
            <h1
              key={lineKey(line, index)}
              className="text-2xl font-extrabold text-slate-950"
            >
              <HighlightedPlaceholders text={trimmed.replace(/^#\s+/, "")} />
            </h1>
          );
        }
        if (trimmed.startsWith("## ")) {
          return (
            <h2
              key={lineKey(line, index)}
              className="border-b pt-3 text-lg font-bold text-slate-900"
            >
              <HighlightedPlaceholders text={trimmed.replace(/^##\s+/, "")} />
            </h2>
          );
        }
        if (trimmed.startsWith("### ")) {
          return (
            <h3
              key={lineKey(line, index)}
              className="pt-2 font-semibold text-slate-900"
            >
              <HighlightedPlaceholders text={trimmed.replace(/^###\s+/, "")} />
            </h3>
          );
        }
        if (trimmed.startsWith("- ")) {
          return (
            <p key={lineKey(line, index)} className="pl-4">
              <span className="mr-2">-</span>
              <HighlightedPlaceholders text={trimmed.replace(/^-\s+/, "")} />
            </p>
          );
        }
        if (trimmed.startsWith("> ")) {
          return (
            <p
              key={lineKey(line, index)}
              className="border-l-4 border-amber-300 bg-amber-50 px-3 py-2 text-amber-900"
            >
              <HighlightedPlaceholders text={trimmed.replace(/^>\s+/, "")} />
            </p>
          );
        }
        return (
          <p key={lineKey(line, index)}>
            <HighlightedPlaceholders text={trimmed} />
          </p>
        );
      })}
    </div>
  );
}

function HighlightedPlaceholders({ text }: { text: string }) {
  const parts = text.split(/(\[[^\]]+\])/g);
  return (
    <>
      {parts.map((part, index) =>
        /^\[[^\]]+\]$/.test(part) ? (
          <mark
            key={`${part}-${index}`}
            className="rounded bg-amber-100 px-1 font-semibold text-amber-950"
          >
            {part}
          </mark>
        ) : (
          <span key={`${part}-${index}`}>{part}</span>
        ),
      )}
    </>
  );
}
