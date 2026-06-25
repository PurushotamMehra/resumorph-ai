import { Route, Routes } from "react-router-dom";

import { AppLayout } from "@/components/app-layout";
import { AnalyzeResumePage } from "@/pages/analyze-resume";
import { BulletRewriterPage } from "@/pages/bullet-rewriter";
import { HomePage } from "@/pages/home";
import { JDMatchPage } from "@/pages/jd-match";
import { MasterProfilePage } from "@/pages/master-profile";
import { QuestionPackPage } from "@/pages/question-pack";
import { ResumeDiagnosePage } from "@/pages/resume-diagnose";
import { ResumeVersionsPage } from "@/pages/resume-versions";
import { SettingsPage } from "@/pages/settings";
import { UploadResumePage } from "@/pages/upload-resume";

export default function App() {
  return (
    <AppLayout>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/analyze" element={<AnalyzeResumePage />} />
        <Route path="/upload" element={<UploadResumePage />} />
        <Route path="/master-profile" element={<MasterProfilePage />} />
        <Route path="/versions" element={<ResumeVersionsPage />} />
        <Route path="/diagnose" element={<ResumeDiagnosePage />} />
        <Route path="/jd-match" element={<JDMatchPage />} />
        <Route path="/bullet-rewriter" element={<BulletRewriterPage />} />
        <Route path="/question-pack" element={<QuestionPackPage />} />
        <Route path="/settings" element={<SettingsPage />} />
      </Routes>
    </AppLayout>
  );
}
