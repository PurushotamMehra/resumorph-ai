export type HealthResponse = {
  status: string;
  service: string;
};

export type AIProvider =
  | "mock"
  | "gemini"
  | "deepseek"
  | "deepseek_v4_flash"
  | "deepseek_v4_pro";
export type TargetPageCount = 1 | 2;
export type PageLimitMode = "strict" | "preferred";
export type ContentDensity = "concise" | "balanced" | "detailed";
export type LayoutDensity = "comfortable" | "balanced" | "dense" | "compact";
export type RewriteStrategy =
  | "preserve_original"
  | "improve_weak_only"
  | "aggressive_targeting"
  | "strict_compression";
export type FormattingSource = "default" | "docx_template" | "none";
export type LatexTemplateId = "jake_latex" | "plain_latex";
export type TemplateType =
  | "built_in_latex"
  | "custom_latex_future"
  | "docx_template";
export type DensityStatus =
  | "underfilled"
  | "comfortable"
  | "tight"
  | "overcrowded";

export type ResumeUploadPayload = {
  filename: string;
  content_base64?: string | null;
};

export type ResumeDiagnosePayload = {
  resume_id: string;
  target_job_description?: string | null;
};

export type RewriteBulletsPayload = {
  bullets: string[];
  provider: AIProvider;
  job_description?: string | null;
};

export type JobAnalyzePayload = {
  title: string;
  company: string;
  description: string;
};

export type InterviewQuestionPackPayload = {
  role: string;
  company: string;
  job_description?: string | null;
  resume_id?: string | null;
};

export type ResumeAnalysisPayload = {
  resume_text: string;
  job_description: string;
  provider?: AIProvider | null;
};

export type ResumeAnalysisResult = {
  overall_score: number;
  summary: string;
  matched_keywords: string[];
  missing_keywords: string[];
  weak_bullets: string[];
  rewritten_bullets: string[];
  profile_gaps: string[];
  ats_notes: string[];
  next_actions: string[];
};

export type ResumeExtractionResponse = {
  filename: string;
  file_type: string;
  text: string;
  character_count: number;
  warnings: string[];
};

export type GenerateResumePayload = {
  resume_text?: string | null;
  job_description?: string;
  target_role?: string | null;
  use_master_profile?: boolean;
  source_filename?: string | null;
  provider?: AIProvider | null;
  target_page_count?: TargetPageCount;
  page_limit_mode?: PageLimitMode;
  content_density?: ContentDensity;
  layout_density?: LayoutDensity;
  rewrite_strategy?: RewriteStrategy;
  template_id?: string | null;
  latex_template_id?: LatexTemplateId;
};

export type ResumeContact = {
  name: string;
  email: string | null;
  phone: string | null;
  location: string | null;
  links: { label: string; url: string | null }[];
};

export type ResumeLink = { label: string; url: string | null };

export type ResumeCertificationItem = {
  name: string;
  issuer: string | null;
  date: string | null;
  expiry: string | null;
  credential_url: string | null;
  skills: string[];
};

export type ResumeBulletItem = {
  text: string;
  source_evidence: string[];
  source_ids: string[];
  confidence: number;
  needs_user_metric: boolean;
};

export type StructuredResume = {
  header: ResumeContact;
  contact: ResumeContact;
  summary: string | null;
  skills: { label: string; skills: string[] }[];
  experience: {
    title: string;
    company: string | null;
    location: string | null;
    start_date: string | null;
    end_date: string | null;
    bullets: ResumeBulletItem[];
  }[];
  projects: {
    name: string;
    technologies: string[];
    links: ResumeLink[];
    start_date: string | null;
    end_date: string | null;
    bullets: ResumeBulletItem[];
  }[];
  education: {
    institution: string;
    degree: string | null;
    location: string | null;
    graduation_date: string | null;
    details: string[];
  }[];
  certifications: ResumeCertificationItem[];
  extra_sections: { title: string; items: string[] }[];
  warnings: string[];
};

export type GeneratedResumeVersion = {
  id: string;
  title: string;
  source_filename: string | null;
  source: "resume_text" | "master_profile";
  target_role: string | null;
  provider: string;
  model: string | null;
  generation_fingerprint: string | null;
  generation_pipeline_version: string | null;
  created_at: string;
  original_resume_text: string;
  job_description: string;
  generated_resume_markdown: string;
  structured_resume: StructuredResume | null;
  analysis_summary: string;
  ats_score: number;
  matched_keywords: string[];
  missing_keywords: string[];
  warnings: string[];
  target_page_count: TargetPageCount;
  page_limit_mode: PageLimitMode;
  content_density: ContentDensity;
  layout_density: LayoutDensity;
  rewrite_strategy: RewriteStrategy;
  formatting_source: FormattingSource;
  template_id: string | null;
  template_name: string | null;
  latex_template_id: LatexTemplateId;
  template_type: TemplateType;
  length_warnings: string[];
  actual_rendered_page_count: number | null;
  density_status: DensityStatus | null;
  fit_decisions: string[];
  layout_diagnostics: Record<string, unknown>;
};

export type ResumeVersionSummary = {
  id: string;
  title: string;
  source_filename: string | null;
  source: "resume_text" | "master_profile";
  target_role: string | null;
  provider: string;
  model: string | null;
  generation_fingerprint: string | null;
  generation_pipeline_version: string | null;
  created_at: string;
  ats_score: number;
  analysis_summary: string;
  warnings: string[];
  target_page_count: TargetPageCount;
  page_limit_mode: PageLimitMode;
  content_density: ContentDensity;
  layout_density: LayoutDensity;
  rewrite_strategy: RewriteStrategy;
  formatting_source: FormattingSource;
  template_id: string | null;
  template_name: string | null;
  latex_template_id: LatexTemplateId;
  template_type: TemplateType;
  length_warnings: string[];
  actual_rendered_page_count: number | null;
  density_status: DensityStatus | null;
  fit_decisions: string[];
  layout_diagnostics: Record<string, unknown>;
};

export type RoleCategory =
  | "software_engineer"
  | "backend_engineer"
  | "ai_engineer"
  | "agentic_ai_engineer"
  | "mobile_developer"
  | "frontend_engineer"
  | "full_stack_engineer"
  | "devops_engineer"
  | "data_engineer"
  | "qa_automation_engineer"
  | "cloud_engineer"
  | "product_engineer"
  | "product_manager"
  | "unknown";

export type SenioritySignal =
  | "intern"
  | "junior"
  | "mid"
  | "senior"
  | "lead"
  | "unknown";

export type JDAnalysis = {
  required_skills: string[];
  preferred_skills: string[];
  responsibilities: string[];
  tools_platforms_frameworks: string[];
  domain_keywords: string[];
  keywords: string[];
  role_category: RoleCategory;
  seniority_signal: SenioritySignal;
};

export type AIJDAnalysis = {
  role_title: string;
  role_category: RoleCategory;
  seniority: SenioritySignal;
  employment_type: string | null;
  location_mode: string | null;
  must_have_skills: string[];
  preferred_skills: string[];
  tools_and_frameworks: string[];
  programming_languages: string[];
  databases: string[];
  cloud_devops: string[];
  frontend_skills: string[];
  backend_skills: string[];
  ai_or_data_skills: string[];
  testing_quality_skills: string[];
  responsibilities: string[];
  domain_signals: string[];
  hidden_requirements: string[];
  deal_breakers: string[];
  keyword_clusters: Record<string, string[]>;
  ats_keywords: string[];
  resume_strategy: string[];
  confidence: number;
  extraction_notes: string[];
};

export type JDResumeScoringRubric = {
  target_role: string;
  role_family: RoleCategory;
  seniority_level: SenioritySignal;
  scoring_weights: Record<string, number>;
  required_keywords: string[];
  preferred_keywords: string[];
  high_value_keywords: string[];
  keyword_clusters: Record<string, string[]>;
  evidence_selection_strategy: string[];
  project_selection_strategy: string[];
  certification_selection_strategy: string[];
  summary_strategy: string[];
  skills_strategy: string[];
  experience_strategy: string[];
  underfill_strategy: string[];
  avoid_overfocus: string[];
  unsupported_or_missing_requirements: string[];
  confidence: number;
};

export type JobTarget = {
  id: string;
  title: string;
  company: string;
  raw_job_description: string;
  inferred_role_category: RoleCategory;
  required_skills: string[];
  preferred_skills: string[];
  responsibilities: string[];
  keywords: string[];
  seniority_signal: SenioritySignal;
  ai_jd_analysis: AIJDAnalysis | null;
  jd_scoring_rubric: JDResumeScoringRubric | null;
  jd_analysis_diagnostics: Record<string, unknown>;
  created_at: string;
  updated_at: string;
};

export type AnalyzeJDPayload = {
  title: string;
  company: string;
  job_description: string;
};

export type AnalyzeJDResponse = {
  target: JobTarget;
  analysis: JDAnalysis;
  ai_jd_analysis: AIJDAnalysis | null;
  jd_scoring_rubric: JDResumeScoringRubric | null;
  jd_analysis_diagnostics: Record<string, unknown>;
};

export type SelectedProfileContent = {
  selected_profile_facts: string[];
  selected_skills: string[];
  selected_experience: Array<Record<string, unknown>>;
  selected_projects: Array<Record<string, unknown>>;
  selected_education: Array<Record<string, unknown>>;
  selected_certifications: Array<Record<string, unknown>>;
  omitted_but_possible_items: string[];
  missing_or_weak_areas: string[];
};

export type JDResumeGenerationSettings = {
  provider?: AIProvider | null;
  target_page_count: TargetPageCount;
  page_limit_mode: PageLimitMode;
  content_density: ContentDensity;
  layout_density: LayoutDensity;
};

export type GenerateFromJDPayload = {
  master_profile_id: "default";
  job_target_id: string;
  settings: JDResumeGenerationSettings;
};

export type GenerateFromJDBatchPayload = {
  master_profile_id: "default";
  job_target_id: string;
  provider_modes: AIProvider[];
  settings: Omit<JDResumeGenerationSettings, "provider">;
};

export type ReviewDiagnosis = {
  overall_score: number;
  jd_match_score: number;
  ats_readability_score: number;
  bullet_quality_score: number;
  truthfulness_score: number;
  page_fit_score: number;
  comments: string[];
  weak_sections: string[];
  suggested_next_actions: string[];
};

export type ResumeReviewScores = {
  overall_score: number;
  ats_readability_score: number;
  jd_match_score: number;
  recruiter_score: number;
  technical_depth_score: number;
  bullet_quality_score: number;
  truthfulness_score: number;
  page_fit_score: number;
};

export type ResumeReviewerReport = {
  reviewer: string;
  score: number;
  comments: string[];
  weak_sections: string[];
  specific_findings: string[];
  suggested_fixes: string[];
};

export type ResumeReviewIteration = {
  iteration: number;
  scores_before_rewrite: ResumeReviewScores;
  changes_attempted: string[];
  scores_after_rewrite: ResumeReviewScores;
  stop_reason: string | null;
};

export type ResumeReviewLoop = {
  initial_resume: StructuredResume;
  final_resume: StructuredResume;
  initial_scores: ResumeReviewScores;
  final_scores: ResumeReviewScores;
  reviewer_reports: ResumeReviewerReport[];
  weak_sections: string[];
  applied_changes: string[];
  iteration_history: ResumeReviewIteration[];
  remaining_issues: string[];
  suggested_next_actions: string[];
};

export type GuardrailSeverity = "pass" | "warning" | "block";

export type ResumeGuardrailReport = {
  application_ready: boolean;
  severity: GuardrailSeverity;
  final_score: number | null;
  score_cap_reason: string | null;
  placeholder_terms_found: string[];
  unsupported_metrics: string[];
  unsupported_skills: string[];
  unsupported_tools: string[];
  unsupported_certifications: string[];
  unsupported_companies_or_schools: string[];
  removed_or_rewritten_claims: string[];
  final_resume_issues: string[];
  resolved_generation_issues: string[];
  source_review_notes: string[];
  strongest_sections: string[];
  weakest_sections: string[];
  removed_duplicates: string[];
  repeated_phrases_removed: string[];
  metric_label_fixes: string[];
  style_adjustments: string[];
  source_backed_claim_count: number;
  unresolved_guardrail_issues: string[];
  warnings: string[];
  suggested_user_actions: string[];
};

export type ResumeExportTextReport = {
  export_text_safe: boolean;
  severity: string;
  corrupted_symbols: string[];
  malformed_fragments: string[];
  broken_metrics: string[];
  date_issues: string[];
  jd_copy_leakage: string[];
  empty_sections: string[];
  repeated_phrases: string[];
  duplicate_bullets: string[];
  parseability_warnings: string[];
  repair_actions: string[];
  suggested_user_actions: string[];
};

export type ProviderRewriteReport = {
  provider_rewrite_attempted: boolean;
  provider_rewrite_used: boolean;
  provider_rewrite_failed_reason: string | null;
  fallback_bullets_used: string[];
  rejected_bullets: string[];
  validation_failures: string[];
};

export type GenerateFromJDResponse = {
  resume_version: GeneratedResumeVersion;
  jd_analysis: JDAnalysis;
  selected_profile_content: SelectedProfileContent;
  review_diagnosis: ReviewDiagnosis;
  review_loop: ResumeReviewLoop | null;
  guardrail_report: ResumeGuardrailReport | null;
  export_text_report: ResumeExportTextReport | null;
  provider_rewrite_report: ProviderRewriteReport | null;
  ai_jd_analysis: AIJDAnalysis | null;
  jd_scoring_rubric: JDResumeScoringRubric | null;
  jd_analysis_diagnostics: Record<string, unknown>;
};

export type GenerateFromJDBatchResult = {
  provider_mode: AIProvider;
  provider_label: string;
  status:
    | "success"
    | "success_with_fallback"
    | "needs_configuration"
    | "failed";
  resume_version: GeneratedResumeVersion | null;
  review_diagnosis: ReviewDiagnosis | null;
  guardrail_report: ResumeGuardrailReport | null;
  export_text_report: ResumeExportTextReport | null;
  provider_rewrite_report: ProviderRewriteReport | null;
  error: string | null;
};

export type GenerateFromJDBatchResponse = {
  batch_id: string;
  results: GenerateFromJDBatchResult[];
};

export type MasterProfile = {
  personal: {
    name: string;
    email: string;
    phone: string;
    location: string;
    links: Array<{ label: string; url: string | null } | string>;
    [key: string]: unknown;
  };
  summary: string;
  skills: Record<string, string[]>;
  experience: Array<Record<string, unknown>>;
  projects: Array<{
    id?: string | null;
    name: string;
    description: string;
    tech_stack: string[];
    role: string;
    features: string[];
    impact: string[];
    github_url?: string | null;
    live_url?: string | null;
    demo_url?: string | null;
    notes: string;
    [key: string]: unknown;
  }>;
  education: Array<Record<string, unknown>>;
  certifications: Array<{
    id?: string | null;
    name: string;
    issuer: string;
    issue_date: string;
    expiry_date: string;
    credential_url?: string | null;
    skills: string[];
    notes: string;
    [key: string]: unknown;
  }>;
  achievements: Array<string | Record<string, unknown>>;
  extra_notes: string[];
  career_notes: string[];
  target_roles: string[];
  resume_targets: Array<string | Record<string, unknown>>;
  [key: string]: unknown;
};

export type MasterProfileResponse = {
  profile: MasterProfile;
  path: string;
};

export type DocxTemplateStyleProfile = {
  page_margins_inches: Record<string, number | null>;
  default_font_name: string | null;
  default_font_size_pt: number | null;
  heading_styles: Record<string, Record<string, string | number | null>>;
  section_heading_examples: string[];
  uses_bullets: boolean;
  warnings: string[];
};

export type ResumeTemplateUploadResponse = {
  template_id: string;
  template_name: string;
  extracted_style_profile: DocxTemplateStyleProfile;
};
