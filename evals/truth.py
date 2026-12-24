"""The answers. Never import this from `src/copilot`."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from copilot.state import FaultType


class Truth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: str | None
    fault_type: FaultType
    explanation: str

    @model_validator(mode="after")
    def _service_matches_fault(self) -> Truth:
        if (self.service is None) != (self.fault_type == FaultType.NONE):
            raise ValueError("service must be null exactly when fault_type is none")
        return self


def load_truth(folder: Path) -> Truth:
    return Truth.model_validate_json((folder / "truth.json").read_text(encoding="utf-8"))
