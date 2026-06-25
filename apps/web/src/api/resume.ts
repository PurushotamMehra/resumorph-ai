import { apiClient } from "@/api/client";
import type {
  HealthResponse,
  AnalyzeJDPayload,
  AnalyzeJDResponse,
  GenerateResumePayload,
  GenerateFromJDBatchPayload,
  GenerateFromJDBatchResponse,
  GenerateFromJDPayload,
  GenerateFromJDResponse,
  GeneratedResumeVersion,
  InterviewQuestionPackPayload,
  JobAnalyzePayload,
  MasterProfile,
  MasterProfileResponse,
  ResumeAnalysisPayload,
  ResumeAnalysisResult,
  ResumeExtractionResponse,
  ResumeDiagnosePayload,
  ResumeTemplateUploadResponse,
  ResumeVersionSummary,
  ResumeUploadPayload,
  RewriteBulletsPayload,
} from "@/types/api";

export const resumeApi = {
  health: () => apiClient.get<HealthResponse>("/api/health"),
  analyzeResume: (payload: ResumeAnalysisPayload) =>
    apiClient.post<ResumeAnalysisResult>("/api/analyze", payload),
  analyzeJD: (payload: AnalyzeJDPayload) =>
    apiClient.post<AnalyzeJDResponse>("/api/job-targets/analyze", payload),
  generateResume: (payload: GenerateResumePayload) =>
    apiClient.post<GeneratedResumeVersion>("/api/generate-resume", payload),
  generateResumeFromJD: (payload: GenerateFromJDPayload) =>
    apiClient.post<GenerateFromJDResponse>(
      "/api/resumes/generate-from-jd",
      payload,
    ),
  generateResumeFromJDBatch: (payload: GenerateFromJDBatchPayload) =>
    apiClient.post<GenerateFromJDBatchResponse>(
      "/api/resumes/generate-from-jd-batch",
      payload,
    ),
  getMasterProfile: () =>
    apiClient.get<MasterProfileResponse>("/api/master-profile"),
  saveMasterProfile: (profile: MasterProfile) =>
    apiClient.put<MasterProfileResponse>("/api/master-profile", profile),
  uploadResumeTemplate: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return apiClient.postForm<ResumeTemplateUploadResponse>(
      "/api/resume-templates",
      body,
    );
  },
  listResumeVersions: () =>
    apiClient.get<ResumeVersionSummary[]>("/api/resume-versions"),
  getResumeVersion: (id: string) =>
    apiClient.get<GeneratedResumeVersion>(`/api/resume-versions/${id}`),
  deleteResumeVersion: (id: string) =>
    apiClient.delete(`/api/resume-versions/${id}`),
  downloadResumeMarkdown: (id: string) =>
    apiClient.download(`/api/resume-versions/${id}/export/markdown`),
  downloadResumeDocx: (id: string) =>
    apiClient.download(`/api/resume-versions/${id}/export/docx`),
  downloadResumePdf: (id: string) =>
    apiClient.download(`/api/resume-versions/${id}/export/pdf`),
  downloadResumePdfWithTemplate: (id: string, template: string) =>
    apiClient.download(
      `/api/resume-versions/${id}/export/pdf?template=${encodeURIComponent(template)}`,
    ),
  downloadResumeTex: (id: string, template: string) =>
    apiClient.download(
      `/api/resume-versions/${id}/export/tex?template=${encodeURIComponent(template)}`,
    ),
  extractResume: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return apiClient.postForm<ResumeExtractionResponse>(
      "/api/extract-resume",
      body,
    );
  },
  upload: (payload: ResumeUploadPayload) =>
    apiClient.post("/api/resume/upload", payload),
  diagnose: (payload: ResumeDiagnosePayload) =>
    apiClient.post("/api/resume/diagnose", payload),
  rewriteBullets: (payload: RewriteBulletsPayload) =>
    apiClient.post("/api/resume/rewrite-bullets", payload),
  analyzeJob: (payload: JobAnalyzePayload) =>
    apiClient.post("/api/jobs/analyze", payload),
  questionPack: (payload: InterviewQuestionPackPayload) =>
    apiClient.post("/api/interview/question-pack", payload),
};
