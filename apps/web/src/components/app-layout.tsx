import {
  FileSearch,
  FileText,
  Files,
  Home,
  MessagesSquare,
  SearchCheck,
  Settings,
  Sparkles,
  Upload,
  UserRound,
} from "lucide-react";
import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";

import { cn } from "@/lib/utils";

const navigation = [
  { to: "/", label: "Home", icon: Home },
  { to: "/master-profile", label: "Master Profile", icon: UserRound },
  { to: "/analyze", label: "Resume Analyzer", icon: SearchCheck },
  { to: "/versions", label: "Resume Versions", icon: Files },
  { to: "/upload", label: "Upload Resume", icon: Upload },
  { to: "/diagnose", label: "Resume Diagnose", icon: FileSearch },
  { to: "/jd-match", label: "JD Match", icon: FileText },
  { to: "/bullet-rewriter", label: "Bullet Rewriter", icon: Sparkles },
  { to: "/question-pack", label: "Question Pack", icon: MessagesSquare },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function AppLayout({ children }: { children: ReactNode }) {
  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[280px_1fr]">
      <aside className="border-b border-white/60 bg-white/70 backdrop-blur lg:min-h-screen lg:border-b-0 lg:border-r">
        <div className="flex h-full flex-col p-6">
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.3em] text-sky-600">
              Resume AI
            </p>
            <h1 className="mt-3 text-2xl font-extrabold leading-tight">
              Local-first resume workflows for serious job search prep.
            </h1>
          </div>
          <nav className="mt-8 flex flex-col gap-2">
            {navigation.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-3 rounded-xl px-4 py-3 text-sm font-medium transition-colors",
                    isActive
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:bg-slate-100",
                  )
                }
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>
      </aside>
      <main className="p-5 md:p-8">{children}</main>
    </div>
  );
}
