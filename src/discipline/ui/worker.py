from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QThread, Signal

from ..config import AppConfig, QualityMode
from ..generators import GenerativePipeline


class AnalysisWorker(QThread):
    """Runs computer vision analysis and drawing-program planning off the GUI thread."""

    progress_changed = Signal(float, str)
    program_ready = Signal(object)
    analysis_failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        source_path: Path | str,
        quality: QualityMode,
        style_path: Optional[Path | str] = None,
        title_text: Optional[str] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.source_path = Path(source_path)
        self.quality = quality
        self.style_path = Path(style_path) if style_path else None
        self.title_text = title_text

    def run(self) -> None:
        try:
            pipeline = GenerativePipeline(self.config)

            def on_progress(pct: float, msg: str) -> None:
                if not self.isInterruptionRequested():
                    self.progress_changed.emit(float(pct), msg)

            program, _ = pipeline.build_program(
                source_path=self.source_path,
                quality=self.quality,
                style_path=self.style_path,
                title_text=self.title_text,
                on_progress=on_progress,
            )
            if not self.isInterruptionRequested():
                self.program_ready.emit(program)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.analysis_failed.emit(str(exc))
