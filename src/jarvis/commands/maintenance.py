"""Jarvis Doctor diagnostics & Brain Backup command plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.services.maintenance import backup_brain, run_doctor


class MaintenancePlugin(CommandPlugin):
    """Runs Jarvis Doctor health checks and creates secret-free memory .zip backups."""

    def __init__(
        self,
        memory_dir: Path | None = None,
        config_path: Path | None = None,
        backups_dir: Path | None = None,
    ) -> None:
        self._mem_dir = Path(memory_dir) if memory_dir else Path("memory")
        self._cfg_path = Path(config_path) if config_path else Path("config.yaml")
        self._backups_dir = Path(backups_dir) if backups_dir else Path("backups")
        self._spec = CommandSpec(
            name="jarvis_maintenance",
            description=(
                "Run 'doctor' diagnostics to verify packages, Ollama models, and config, "
                "or 'backup_brain' to create a secret-free .zip snapshot of memory/ and config.yaml."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'doctor' or 'backup_brain'.",
            },
            examples=["run jarvis doctor", "back up my memory"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "doctor").strip().lower()
        if action == "doctor":
            report = run_doctor(config_path=self._cfg_path)
            return CommandResult(
                success=True,
                spoken_response=f"Doctor check complete: {report['passed']} of {report['total']} checks passed, sir.",
                data=report,
            )
        if action == "backup_brain":
            zip_path = backup_brain(
                memory_dir=self._mem_dir,
                config_path=self._cfg_path,
                backups_dir=self._backups_dir,
            )
            return CommandResult(
                success=True,
                spoken_response=f"Brain backup saved to {zip_path.name} with all secrets excluded, sir.",
                data={"path": str(zip_path), "name": zip_path.name},
            )
        return CommandResult(success=False, spoken_response="Unknown jarvis_maintenance action, sir.")
