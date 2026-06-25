from fastapi import APIRouter

from app.api.endpoints import (
    analysis,
    extraction,
    generated_resume,
    health,
    interview,
    job_targets,
    jobs,
    master_profile,
    resume,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(analysis.router, tags=["analysis"])
api_router.include_router(extraction.router, tags=["extraction"])
api_router.include_router(generated_resume.router, tags=["generated-resume"])
api_router.include_router(master_profile.router, tags=["master-profile"])
api_router.include_router(
    job_targets.router, prefix="/job-targets", tags=["job-targets"]
)
api_router.include_router(resume.router, prefix="/resume", tags=["resume"])
api_router.include_router(jobs.router, prefix="/jobs", tags=["jobs"])
api_router.include_router(interview.router, prefix="/interview", tags=["interview"])
