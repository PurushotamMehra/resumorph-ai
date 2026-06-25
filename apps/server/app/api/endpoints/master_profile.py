import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.master_profile import MasterProfile, MasterProfileResponse
from app.services.master_profile_store import MasterProfileError, MasterProfileStore

router = APIRouter()
logger = logging.getLogger(__name__)


def get_master_profile_store() -> MasterProfileStore:
    return MasterProfileStore()


@router.get("/master-profile", response_model=MasterProfileResponse)
def get_master_profile(
    store: MasterProfileStore = Depends(get_master_profile_store),
) -> MasterProfileResponse:
    try:
        profile = store.load_profile()
    except MasterProfileError as exc:
        logger.warning("master_profile_load_failed error=%s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(
        "master_profile_loaded path=%s experience=%s projects=%s skills_groups=%s",
        store.profile_path,
        len(profile.experience),
        len(profile.projects),
        len(profile.skills),
    )
    return MasterProfileResponse(profile=profile, path=str(store.profile_path))


@router.put("/master-profile", response_model=MasterProfileResponse)
def put_master_profile(
    profile: MasterProfile,
    store: MasterProfileStore = Depends(get_master_profile_store),
) -> MasterProfileResponse:
    logger.info(
        "master_profile_save_started experience=%s projects=%s skills_groups=%s",
        len(profile.experience),
        len(profile.projects),
        len(profile.skills),
    )
    try:
        saved = store.save_profile(profile)
    except MasterProfileError as exc:
        logger.warning("master_profile_save_failed error=%s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    logger.info(
        "master_profile_save_finished path=%s experience=%s projects=%s",
        store.profile_path,
        len(saved.experience),
        len(saved.projects),
    )
    return MasterProfileResponse(profile=saved, path=str(store.profile_path))
