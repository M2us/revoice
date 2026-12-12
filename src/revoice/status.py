"""Line statuses in pipeline order, their Russian labels, and lowering a status after an upstream change."""
from enum import StrEnum


class Stage(StrEnum):
    """Where a line is in the pipeline, in order."""

    IMPORTED = "imported"
    TRANSCRIBED = "transcribed"
    TEXT_CHECKED = "text-checked"
    TRANSLATED = "translated"
    VOICED = "voiced"
    APPROVED = "approved"


STAGE_LABELS = {Stage.IMPORTED: "импортирована", Stage.TRANSCRIBED: "распознана",
                Stage.TEXT_CHECKED: "текст проверен", Stage.TRANSLATED: "переведена",
                Stage.VOICED: "озвучена", Stage.APPROVED: "принята"}
_ORDER = {stage: i for i, stage in enumerate(Stage)}


def rank(status: str) -> int:
    """Position of a status in the pipeline."""
    return _ORDER[Stage(status)]


def lower_to(line, stage: Stage) -> bool:
    """Set the line's status to the lower of its own and stage.

    @returns True when the status changed.
    """
    if rank(line["status"]) > rank(stage):
        line["status"] = str(stage)
        return True
    return False
