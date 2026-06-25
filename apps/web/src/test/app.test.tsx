import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import App from "@/App";

describe("App routes", () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it("renders the upload route UI", () => {
    render(
      <MemoryRouter initialEntries={["/upload"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Upload Resume" }),
    ).toBeInTheDocument();
    expect(screen.getByPlaceholderText("resume.pdf")).toBeInTheDocument();
  });

  it("renders the resume analyzer route UI", () => {
    render(
      <MemoryRouter initialEntries={["/analyze"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Resume Analyzer" }),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("Resume file")).toBeInTheDocument();
    expect(screen.getByLabelText("Resume text")).toBeInTheDocument();
    expect(screen.getByLabelText("Job description")).toBeInTheDocument();
    expect(screen.getByText("Generation Settings")).toBeInTheDocument();
    expect(screen.getByText("DeepSeek V4 Flash")).toBeInTheDocument();
    expect(screen.getByText("DeepSeek V4 Pro")).toBeInTheDocument();
    expect(screen.getByLabelText("Target length")).toHaveValue("1");
    expect(screen.getByLabelText("Limit mode")).toHaveValue("strict");
    expect(screen.getByLabelText("Detail level")).toHaveValue("balanced");
    expect(screen.getByLabelText("Rewrite strategy")).toHaveValue(
      "improve_weak_only",
    );
    expect(screen.getByText("Improve weak bullets only")).toBeInTheDocument();
    expect(screen.getByText("Preserve original wording")).toBeInTheDocument();
    expect(screen.getByText("Aggressive JD targeting")).toBeInTheDocument();
    expect(screen.getByText("Strict one-page compression")).toBeInTheDocument();
    expect(screen.getByLabelText("PDF template")).toHaveValue("jake_latex");
    expect(screen.getByLabelText("Format reference")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /analyze/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /generate optimized resume/i }),
    ).toBeInTheDocument();
  });

  it("renders the master profile route UI", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            profile: masterProfileFixture(),
            path: "/tmp/master_profile.json",
          }),
      }),
    );

    render(
      <MemoryRouter initialEntries={["/master-profile"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Master Profile" }),
    ).toBeInTheDocument();
    expect(await screen.findByLabelText("Master Profile JSON")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /save profile/i })).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /generate from profile/i }),
    ).toBeInTheDocument();
  });

  it("can request a generic resume from the master profile", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            profile: masterProfileFixture(),
            path: "/tmp/master_profile.json",
          }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            ...generatedVersionFixture(),
            source: "master_profile",
            source_filename: "master_profile.json",
            target_role: "Generic resume target",
          }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/master-profile"]}>
        <App />
      </MemoryRouter>,
    );

    const roleInput = await screen.findByPlaceholderText("AI Engineer");
    fireEvent.change(roleInput, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: /generate from profile/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenLastCalledWith(
        expect.stringContaining("/api/generate-resume"),
        expect.objectContaining({
          method: "POST",
          body: expect.stringContaining('"use_master_profile":true'),
        }),
      );
    });
    expect(fetchMock.mock.calls[1][1]?.body).toContain('"target_role":null');
    expect(fetchMock.mock.calls[1][1]?.body).toContain('"job_description":""');
    expect(
      await screen.findByText("Generic profile-based resume generated."),
    ).toBeInTheDocument();
  });

  it("sends selected rewrite strategy and displays generation warnings", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: () => Promise.resolve(generatedVersionFixture()),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/analyze"]}>
        <App />
      </MemoryRouter>,
    );

    fireEvent.change(screen.getByLabelText("Resume text"), {
      target: {
        value:
          "Backend Engineer\n- Built Python APIs with FastAPI and SQL for internal users.",
      },
    });
    fireEvent.change(screen.getByLabelText("Job description"), {
      target: {
        value:
          "Backend Engineer role building reliable Python APIs with FastAPI and SQL.",
      },
    });
    fireEvent.change(screen.getByLabelText("Rewrite strategy"), {
      target: { value: "aggressive_targeting" },
    });
    fireEvent.change(screen.getByLabelText("Provider"), {
      target: { value: "deepseek_v4_pro" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /generate optimized resume/i }),
    );

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/generate-resume"),
        expect.objectContaining({
          method: "POST",
          body: expect.stringContaining(
            '"rewrite_strategy":"aggressive_targeting"',
          ),
        }),
      );
    });
    expect(fetchMock.mock.calls[0][1]?.body).toContain(
      '"provider":"deepseek_v4_pro"',
    );
    await waitFor(() => {
      expect(
        screen.getAllByText("Missing source evidence for bullet: Built APIs."),
      ).toHaveLength(2);
    });
    expect(screen.getByText("[add metric]")).toBeInTheDocument();
    expect(screen.getByText("Quality Checks")).toBeInTheDocument();
    expect(screen.getByText("75% confidence")).toBeInTheDocument();
    expect(screen.getByText(/Length: 1 page verified/)).toBeInTheDocument();
  });

  it("shows unverified length on analyze page for preferred unmeasured output", async () => {
    const version = {
      ...generatedVersionFixture(),
      page_limit_mode: "preferred",
      actual_rendered_page_count: null,
      warnings: [],
      length_warnings: [],
    };
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: () => Promise.resolve(version),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/analyze"]}>
        <App />
      </MemoryRouter>,
    );

    fireEvent.change(screen.getByLabelText("Resume text"), {
      target: {
        value:
          "Backend Engineer\n- Built Python APIs with FastAPI and SQL for internal users.",
      },
    });
    fireEvent.change(screen.getByLabelText("Job description"), {
      target: {
        value:
          "Backend Engineer role building reliable Python APIs with FastAPI and SQL.",
      },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /generate optimized resume/i }),
    );

    expect(await screen.findByText(/Length: unverified/)).toBeInTheDocument();
    expect(screen.getByText(/Target: 1 page/)).toBeInTheDocument();
    expect(
      screen.getAllByText(
        "Page count was not verified because local PDF rendering was unavailable. The requested target was 1 page, but the actual exported length may differ.",
      ),
    ).not.toHaveLength(0);
    expect(screen.queryByText("Length: 1 page")).not.toBeInTheDocument();
  });

  it("displays strict LaTeX rendering errors from generation", async () => {
    const message =
      "Strict page enforcement requires local LaTeX rendering so the app can measure the final PDF page count. Install the LaTeX dependency or switch page limit mode to preferred.";
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 422,
      json: () => Promise.resolve({ detail: message }),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/analyze"]}>
        <App />
      </MemoryRouter>,
    );

    fireEvent.change(screen.getByLabelText("Resume text"), {
      target: {
        value:
          "Backend Engineer\n- Built Python APIs with FastAPI and SQL for internal users.",
      },
    });
    fireEvent.change(screen.getByLabelText("Job description"), {
      target: {
        value:
          "Backend Engineer role building reliable Python APIs with FastAPI and SQL.",
      },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /generate optimized resume/i }),
    );

    expect(await screen.findByText(message)).toBeInTheDocument();
  });

  it("renders the resume versions route UI", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: () => Promise.resolve([]),
      }),
    );

    render(
      <MemoryRouter initialEntries={["/versions"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Resume Versions" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Saved drafts")).toBeInTheDocument();
  });

  it("shows saved resume version warnings and generation settings", async () => {
    const version = generatedVersionFixture();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        return Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            Promise.resolve(url.endsWith("/api/resume-versions") ? [version] : version),
        });
      }),
    );

    render(
      <MemoryRouter initialEntries={["/versions"]}>
        <App />
      </MemoryRouter>,
    );

    expect(await screen.findByText("Saved warnings")).toBeInTheDocument();
    expect(screen.getByText("Provider: Mock")).toBeInTheDocument();
    expect(screen.getAllByText(/Length: 1 page verified/)).not.toHaveLength(0);
    expect(screen.getByText("Limit mode: strict")).toBeInTheDocument();
    expect(screen.getByText("Detail level: balanced")).toBeInTheDocument();
    expect(
      screen.getByText("Rewrite strategy: Improve weak bullets only"),
    ).toBeInTheDocument();
    expect(
      screen.getAllByText("Missing source evidence for bullet: Built APIs."),
    ).toHaveLength(2);
    expect(screen.getByText("Quality Checks")).toBeInTheDocument();
  });

  it("sends the selected JD generation provider", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            target: {
              id: "target-1",
              title: "Agentic AI Developer",
              company: "OrbitWorks",
              raw_job_description: "Build agentic AI systems with FastAPI.",
              inferred_role_category: "agentic_ai_engineer",
              required_skills: ["FastAPI"],
              preferred_skills: [],
              responsibilities: [],
              keywords: ["FastAPI"],
              seniority_signal: "mid",
              created_at: new Date().toISOString(),
              updated_at: new Date().toISOString(),
            },
            analysis: {
              required_skills: ["FastAPI"],
              preferred_skills: [],
              responsibilities: [],
              tools_platforms_frameworks: ["FastAPI"],
              domain_keywords: [],
              keywords: ["FastAPI"],
              role_category: "agentic_ai_engineer",
              seniority_signal: "mid",
            },
          }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            resume_version: {
              ...generatedVersionFixture(),
              title: "Agentic AI Developer resume for OrbitWorks",
              provider: "deepseek",
              model: "deepseek-v4-pro",
            },
            jd_analysis: {
              required_skills: ["FastAPI"],
              preferred_skills: [],
              responsibilities: [],
              tools_platforms_frameworks: ["FastAPI"],
              domain_keywords: [],
              keywords: ["FastAPI"],
              role_category: "agentic_ai_engineer",
              seniority_signal: "mid",
            },
            selected_profile_content: {
              selected_profile_facts: [],
              selected_skills: ["FastAPI"],
              selected_experience: [],
              selected_projects: [],
              selected_education: [],
              selected_certifications: [],
              omitted_but_possible_items: [],
              missing_or_weak_areas: [],
            },
            review_diagnosis: {
              overall_score: 80,
              jd_match_score: 80,
              ats_readability_score: 80,
              bullet_quality_score: 80,
              truthfulness_score: 80,
              page_fit_score: 80,
              comments: [],
              weak_sections: [],
              suggested_next_actions: [],
            },
            review_loop: null,
            guardrail_report: null,
            export_text_report: null,
            provider_rewrite_report: {
              provider_rewrite_attempted: true,
              provider_rewrite_used: true,
              provider_rewrite_failed_reason: null,
              fallback_bullets_used: [],
              rejected_bullets: [],
              validation_failures: [],
            },
          }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/jd-match"]}>
        <App />
      </MemoryRouter>,
    );

    fireEvent.change(screen.getByPlaceholderText("Paste the job description here..."), {
      target: {
        value:
          "Agentic AI Developer role building FastAPI services and tool workflows.",
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze jd/i }));
    expect(await screen.findByText("JD analysis")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Generation provider"), {
      target: { value: "deepseek_v4_pro" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /generate targeted resume/i }),
    );

    await waitFor(() => {
      expect(fetchMock.mock.calls[1][1]?.body).toContain(
        '"provider":"deepseek_v4_pro"',
      );
    });
    expect(await screen.findByText("Provider: DeepSeek V4 Pro")).toBeInTheDocument();
  });

  it("generates a JD comparison set and shows provider labels", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            target: {
              id: "target-1",
              title: "Agentic AI Developer",
              company: "OrbitWorks",
              raw_job_description: "Build agentic AI systems with FastAPI.",
              inferred_role_category: "agentic_ai_engineer",
              required_skills: ["FastAPI"],
              preferred_skills: [],
              responsibilities: [],
              keywords: ["FastAPI"],
              seniority_signal: "mid",
              created_at: new Date().toISOString(),
              updated_at: new Date().toISOString(),
            },
            analysis: {
              required_skills: ["FastAPI"],
              preferred_skills: [],
              responsibilities: [],
              tools_platforms_frameworks: ["FastAPI"],
              domain_keywords: [],
              keywords: ["FastAPI"],
              role_category: "agentic_ai_engineer",
              seniority_signal: "mid",
            },
          }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: () =>
          Promise.resolve({
            batch_id: "batch-1",
            results: [
              batchResultFixture("gemini", "Gemini", {
                provider: "gemini",
                model: null,
              }),
              batchResultFixture("deepseek_v4_flash", "DeepSeek V4 Flash", {
                provider: "deepseek",
                model: "deepseek-v4-flash",
              }),
              batchResultFixture("deepseek_v4_pro", "DeepSeek V4 Pro", {
                provider: "deepseek",
                model: "deepseek-v4-pro",
              }),
            ],
          }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <MemoryRouter initialEntries={["/jd-match"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("button", { name: /generate all models/i }),
    ).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText("Paste the job description here..."), {
      target: {
        value:
          "Agentic AI Developer role building FastAPI services and tool workflows.",
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze jd/i }));
    expect(await screen.findByText("JD analysis")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /generate all models/i }));

    await waitFor(() => {
      expect(fetchMock.mock.calls[1][0]).toContain(
        "/api/resumes/generate-from-jd-batch",
      );
      expect(fetchMock.mock.calls[1][1]?.body).toContain(
        '"provider_modes":["gemini","deepseek_v4_flash","deepseek_v4_pro"]',
      );
    });
    expect(await screen.findByText("Comparison set")).toBeInTheDocument();
    expect(screen.getAllByText("Provider: Gemini").length).toBeGreaterThan(0);
    expect(screen.getByText("Provider: DeepSeek V4 Flash")).toBeInTheDocument();
    expect(screen.getAllByText("Provider: DeepSeek V4 Pro").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Rewrite mode: Provider rewrite used")).toHaveLength(3);
    expect(screen.getAllByRole("button", { name: "PDF" })).toHaveLength(3);
  });

  it("uses unverified length display in versions list and detail", async () => {
    const version = {
      ...generatedVersionFixture(),
      page_limit_mode: "preferred",
      actual_rendered_page_count: null,
      warnings: [],
      length_warnings: [],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        return Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            Promise.resolve(url.endsWith("/api/resume-versions") ? [version] : version),
        });
      }),
    );

    render(
      <MemoryRouter initialEntries={["/versions"]}>
        <App />
      </MemoryRouter>,
    );

    expect(await screen.findAllByText(/Length: unverified/)).not.toHaveLength(0);
    expect(screen.getAllByText(/Target: 1 page/)).not.toHaveLength(0);
    expect(
      screen.getAllByText(
        "Page count was not verified because local PDF rendering was unavailable. The requested target was 1 page, but the actual exported length may differ.",
      ),
    ).not.toHaveLength(0);
    expect(screen.queryByText("Length: 1 page")).not.toBeInTheDocument();
  });

  it("renders the JD match route UI", () => {
    render(
      <MemoryRouter initialEntries={["/jd-match"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "JD Match" }),
    ).toBeInTheDocument();
    expect(
      screen.getByPlaceholderText("Paste the job description here..."),
    ).toBeInTheDocument();
  });

  it("renders the diagnose route UI", () => {
    render(
      <MemoryRouter initialEntries={["/diagnose"]}>
        <App />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Resume Diagnose" }),
    ).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Resume ID")).toBeInTheDocument();
  });
});

function generatedVersionFixture() {
  return {
    id: "version-1",
    title: "Backend Engineer draft",
    source_filename: "resume.txt",
    source: "resume_text",
    target_role: "Backend Engineer",
    provider: "mock",
    model: null,
    created_at: "2026-05-23T10:00:00Z",
    original_resume_text:
      "Backend Engineer\n- Built Python APIs with FastAPI and SQL.",
    job_description: "Backend Engineer role using Python and FastAPI.",
    generated_resume_markdown:
      "# Jane Candidate\n\n## Experience\n\n- Built APIs as measured by [add metric].",
    structured_resume: {
      header: {
        name: "Jane Candidate",
        email: null,
        phone: null,
        location: null,
        links: [],
      },
      contact: {
        name: "Jane Candidate",
        email: null,
        phone: null,
        location: null,
        links: [],
      },
      summary: "Backend engineer.",
      skills: [{ label: "Languages", skills: ["Python"] }],
      experience: [
        {
          title: "Backend Engineer",
          company: "Example Co",
          location: null,
          start_date: null,
          end_date: null,
          bullets: [
            {
              text: "Built APIs as measured by [add metric].",
              source_evidence: ["Built Python APIs with FastAPI and SQL."],
              source_ids: [],
              confidence: 0.75,
              needs_user_metric: true,
            },
          ],
        },
      ],
      projects: [],
      education: [],
      certifications: [],
      extra_sections: [],
      warnings: ["Generic bullet needs stronger source detail: Built APIs."],
    },
    analysis_summary: "Good match.",
    ats_score: 82,
    matched_keywords: ["python"],
    missing_keywords: ["monitoring"],
    warnings: ["Missing source evidence for bullet: Built APIs."],
    target_page_count: 1,
    page_limit_mode: "strict",
    content_density: "balanced",
    rewrite_strategy: "improve_weak_only",
    formatting_source: "default",
    template_id: null,
    template_name: null,
    latex_template_id: "jake_latex",
    template_type: "built_in_latex",
    actual_rendered_page_count: 1,
    density_status: "comfortable",
    fit_decisions: ["Final PDF page count verified as 1."],
    length_warnings: [
      "Strict one-page mode reduced lower-priority bullets before weakening retained bullets.",
    ],
  };
}

function batchResultFixture(
  providerMode: string,
  providerLabel: string,
  metadata: { provider: string; model: string | null },
) {
  return {
    provider_mode: providerMode,
    provider_label: providerLabel,
    status: "success",
    resume_version: {
      ...generatedVersionFixture(),
      id: `${providerMode}-version`,
      provider: metadata.provider,
      model: metadata.model,
      target_role: "Agentic AI Developer",
    },
    review_diagnosis: {
      overall_score: 84,
      jd_match_score: 84,
      ats_readability_score: 84,
      bullet_quality_score: 84,
      truthfulness_score: 84,
      page_fit_score: 84,
      comments: [],
      weak_sections: [],
      suggested_next_actions: [],
    },
    guardrail_report: {
      application_ready: true,
      severity: "pass",
      final_score: 84,
      score_cap_reason: null,
      placeholder_terms_found: [],
      unsupported_metrics: [],
      unsupported_skills: [],
      unsupported_tools: [],
      unsupported_certifications: [],
      unsupported_companies_or_schools: [],
      removed_or_rewritten_claims: [],
      final_resume_issues: [],
      resolved_generation_issues: [],
      source_review_notes: [],
      strongest_sections: [],
      weakest_sections: [],
      removed_duplicates: [],
      repeated_phrases_removed: [],
      metric_label_fixes: [],
      style_adjustments: [],
      source_backed_claim_count: 4,
      unresolved_guardrail_issues: [],
      warnings: [],
      suggested_user_actions: [],
    },
    export_text_report: {
      export_text_safe: true,
      severity: "pass",
      corrupted_symbols: [],
      malformed_fragments: [],
      broken_metrics: [],
      date_issues: [],
      jd_copy_leakage: [],
      empty_sections: [],
      repeated_phrases: [],
      duplicate_bullets: [],
      parseability_warnings: [],
      repair_actions: [],
      suggested_user_actions: [],
    },
    provider_rewrite_report: {
      provider_rewrite_attempted: true,
      provider_rewrite_used: true,
      provider_rewrite_failed_reason: null,
      fallback_bullets_used: [],
      rejected_bullets: [],
      validation_failures: [],
    },
    error: null,
  };
}

function masterProfileFixture() {
  return {
    personal: {
      name: "Jane Candidate",
      email: "jane@example.com",
      phone: "",
      location: "",
      links: [],
    },
    summary: "Backend and AI engineer.",
    skills: { languages: ["Python"], backend: ["FastAPI"] },
    experience: [],
    projects: [],
    education: [],
    certifications: [],
    achievements: [],
    extra_notes: [],
    career_notes: [],
    target_roles: ["Backend Engineer"],
    resume_targets: [],
  };
}
