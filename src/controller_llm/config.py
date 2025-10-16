from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

from pydantic import BaseModel, Field, validator


class CommandDefinition(BaseModel):
    """Single command description."""

    name: str
    description: str = Field(default="")
    spellings: List[str] = Field(default_factory=list)
    sequence: List[str] = Field(default_factory=list)
    n_slots: int = 0
    slot_types: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)

    @validator("spellings", "sequence", "slot_types", "examples", pre=True)
    def _ensure_list(cls, value: Iterable[str] | None) -> List[str]:  # noqa: B902
        if value is None:
            return []
        return [str(item) for item in value]


class CommandLibrary(BaseModel):
    """In-memory catalog of commands loaded from JSON."""

    commands: List[CommandDefinition]

    @classmethod
    def from_json_file(cls, path: Path | str) -> "CommandLibrary":
        path = Path(path)
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
        if not isinstance(payload, Sequence):
            raise ValueError(f"Expected a list at root of {path}, got {type(payload)!r}")
        commands = [CommandDefinition.model_validate(item) for item in payload]
        return cls(commands=commands)

    def names(self) -> List[str]:
        return [cmd.name for cmd in self.commands]

    def as_prompt_payload(self) -> List[dict]:
        return [cmd.model_dump() for cmd in self.commands]

    def find(self, name: str) -> CommandDefinition | None:
        for cmd in self.commands:
            if cmd.name == name:
                return cmd
        return None
