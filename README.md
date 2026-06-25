# ResuMorphAI

A local-first resume and job-description assistant for creating truthful, ATS-friendly, recruiter-ready resumes.

## Overview

ResuMorphAI pairs a React web app with a FastAPI backend to help turn an existing resume, master profile, and target job description into stronger role-specific resume output. The project is designed around preserving user-provided facts, surfacing missing evidence, and avoiding dishonest ATS tactics.

The app supports local resume parsing, JD analysis, master profile management, fit scoring, bullet rewriting, generated resume versions, and export-oriented validation. AI provider integrations are optional: the backend can run with mock behavior for local development and can use configured Gemini or DeepSeek providers when keys are supplied.

## Key Features

- Upload and extract text from PDF, DOCX, and TXT resumes.
- Maintain a local master profile as the source of confirmed career facts.
- Analyze job descriptions for responsibilities, skills, keywords, and fit signals.
- Generate JD-specific resume drafts from available evidence.
- Rewrite bullets using impact-oriented, X-Y-Z style structure while flagging missing metrics.
- Review generated content with guardrails for unsupported claims, duplicated ideas, weak evidence, and readability.
- Store local resume versions, job targets, templates, and master profile data.
- Export resume content through backend exporter and renderer services.
- Run without committed secrets or cloud infrastructure for local development.

## Tech Stack

- Frontend: React 18, TypeScript, Vite, React Router, Tailwind CSS, Radix UI primitives, TanStack Query, Zustand, Lucide icons, Vitest, ESLint.
- Backend: Python 3.12, FastAPI, Pydantic Settings, SQLModel, SQLite, Uvicorn, HTTPX, pytest, Ruff.
- Resume parsing: `pypdf`, `python-docx`, PDF/DOCX/TXT extraction services.
- AI providers: internal provider interface with mock, Gemini, and DeepSeek implementations.
- Packaging: `npm` for the frontend and `uv` for the backend.

## Architecture

The repository is organized as a small monorepo:

- `apps/web` contains the Vite React application, pages, API client, UI primitives, and frontend tests.
- `apps/server` contains the FastAPI app, schemas, routes, parsers, services, exporters, AI providers, and backend tests.
- `scripts/check.sh` runs the routine backend and frontend verification suite.

```mermaid
flowchart LR
  User[User] --> Web[React Web App]
  Web --> API[FastAPI API]
  API --> Parsers[Resume Parsers]
  API --> Services[Resume, JD, Profile, Guardrail Services]
  Services --> Store[(SQLite + Local Data Files)]
  Services --> Providers[Mock / Gemini / DeepSeek Providers]
  Services --> Exporters[DOCX / PDF / Text Exporters]
  Exporters --> Web
```

## Data Flow

```mermaid
sequenceDiagram
  participant U as User
  participant W as Web App
  participant A as FastAPI
  participant P as Parsers
  participant S as Resume Services
  participant D as Local Storage
  participant AI as AI Provider

  U->>W: Upload resume and enter target JD
  W->>A: Send resume/JD/profile requests
  A->>P: Extract resume text
  P-->>A: Normalized text and warnings
  A->>S: Analyze, score, rewrite, generate
  S->>D: Read/write profile, targets, versions
  S->>AI: Optional provider call when configured
  AI-->>S: Structured draft or analysis
  S-->>A: Guardrailed resume output
  A-->>W: Scores, suggestions, versions, exports
  W-->>U: Editable resume workflow
```

## Setup

### Prerequisites

- Python 3.12 or newer
- `uv`
- Node.js and npm

### Environment Variables

The root `.env.example` lists the expected configuration keys. Keep real values in ignored local `.env` files, not in Git.

Important variables:

- `RESUME_AI_PROVIDER`: `mock`, `gemini`, `deepseek`, or `deepseek_v4_pro`.
- `GEMINI_API_KEY`, `GEMINI_MODEL`: Gemini provider settings.
- `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`: DeepSeek provider settings.
- `DATABASE_URL`: SQLite database URL for the backend.
- `VITE_API_BASE_URL`: frontend API base URL.

AI keys can be left blank when using the mock provider for local development.

### Backend

```bash
cd apps/server
uv sync --dev
uv run uvicorn app.main:app --reload
```

The API runs at `http://127.0.0.1:8000` by default. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Frontend

```bash
cd apps/web
npm install
npm run dev
```

The web app runs at `http://127.0.0.1:5173` by default.

### Docker

No Dockerfile or Docker Compose configuration is currently included. Run the frontend and backend directly with the commands above.

## Development Commands

Run all configured checks from the repository root:

```bash
./scripts/check.sh
```

Run backend checks directly:

```bash
cd apps/server
uv run ruff check app tests
uv run ruff format --check app tests
uv run pytest
```

Run frontend checks directly:

```bash
cd apps/web
npm run lint
npm run test:run
npm run build
```

## Project Structure

```text
resumorph-ai/
  apps/
    server/                 FastAPI app, schemas, parsers, services, exporters, tests
      app/
        ai/                 Mock, Gemini, and DeepSeek provider adapters
        api/                API routes and endpoint modules
        core/               Settings and request logging
        db/                 SQLModel session/bootstrap
        exporters/          Resume export helpers
        parsers/            PDF and DOCX parsing
        services/           Resume, JD, evidence, guardrail, and export logic
      tests/                Backend test suite
    web/                    React/Vite frontend
      src/
        api/                Browser API client
        components/         Layout and reusable UI
        pages/              Main resume workflow screens
        stores/             Frontend state
        test/               Frontend tests
  scripts/check.sh          Combined backend/frontend verification
  .env.example              Safe configuration template
```

## Usage Notes

- Treat the master profile and uploaded resume text as the source of truth.
- Use generated bullets as editable drafts, not as permission to invent metrics or experience.
- Keep real provider keys and local resume data in ignored `.env` and data files.
- Uploaded resume files, generated exports, logs, caches, and local SQLite databases should not be committed.
- Some workflows can use mock provider behavior; full AI-assisted generation requires provider configuration.

## Current Limitations

- Authentication and multi-user account separation are not implemented.
- The default local database is SQLite and is intended for development.
- AI quality depends on the configured provider and the completeness of the master profile/resume evidence.
- Screenshots and product images are intentionally omitted for now and can be added later.

## License

No license file has been added yet.
