"""The one store of a local profile, put together from its subjects."""

from __future__ import annotations

from .local_projects.copying import LocalCopying
from .local_projects.data import LocalData
from .local_projects.exports import LocalExports
from .local_projects.jobs import LocalJobs
from .local_projects.saving import LocalSaving
from .local_projects.sharing import LocalSharing
from .local_projects.sign_in import LocalSignIn


class ProjectRepository(
    LocalJobs,
    LocalData,
    LocalSaving,
    LocalCopying,
    LocalSharing,
    LocalExports,
    LocalSignIn,
):
    """Small SQLite repository suitable for the local V2 development service."""
