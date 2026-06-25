import type { PageLimitMode, TargetPageCount } from "@/types/api";

type ResumeLengthFields = {
  actual_rendered_page_count: number | null;
  target_page_count: TargetPageCount;
  page_limit_mode: PageLimitMode;
};

export function resumeLengthLabel(version: ResumeLengthFields): string {
  if (typeof version.actual_rendered_page_count === "number") {
    return `Length: ${pageLabel(version.actual_rendered_page_count)} verified`;
  }
  return "Length: unverified";
}

export function resumeTargetLengthLabel(version: ResumeLengthFields): string {
  return `Target: ${pageLabel(version.target_page_count)}`;
}

export function pageCountWarning(version: ResumeLengthFields): string | null {
  if (
    version.actual_rendered_page_count === null &&
    version.page_limit_mode === "preferred"
  ) {
    return (
      "Page count was not verified because local PDF rendering was unavailable. "
      + `The requested target was ${pageLabel(version.target_page_count)}, but the `
      +
      "actual exported length may differ."
    );
  }
  if (
    version.actual_rendered_page_count === null &&
    version.page_limit_mode === "strict"
  ) {
    return "Page count was not verified for this strict resume version.";
  }
  return null;
}

export function pageLabel(pageCount: number): string {
  return `${pageCount} page${pageCount === 1 ? "" : "s"}`;
}
