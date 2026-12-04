from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, QualityMode
from ..models import DrawingProgram, DrawOp, FilledPathOp, GuideOp, Stage, StippleOp, StrokeOp
from ..rendering import CanvasCompositor, export_canvas_image
from .canvas_widget import InkCanvasWidget
from .theme import DARK_STUDIO_STYLESHEET
from .worker import AnalysisWorker

# Quality-independent normalized stage timing weights (sum = 1.0)
# Controls visual pacing across stages regardless of FAST vs ULTRA stroke density
STAGE_DURATION_WEIGHTS: Dict[Stage, float] = {
    Stage.COMPOSITION: 0.06,
    Stage.PRIMARY_OUTLINES: 0.13,
    Stage.INTRICATE_LINE_ART: 0.23,
    Stage.BLACK_SHADOWS: 0.09,
    Stage.COLOR_LAYERING: 0.24,
    Stage.FINAL_DETAILING: 0.11,
    Stage.TYPOGRAPHY: 0.10,
    Stage.FINAL_ARTWORK: 0.04,
}
BASE_RENDER_SECONDS_AT_1X = 52.0


def _op_tip_point(op: DrawOp) -> Optional[QPointF]:
    if isinstance(op, StrokeOp) and len(op.points) > 0:
        return QPointF(float(op.points[-1, 0]), float(op.points[-1, 1]))
    if isinstance(op, FilledPathOp) and len(op.points) > 0:
        return QPointF(float(op.points[0, 0]), float(op.points[0, 1]))
    if isinstance(op, StippleOp) and len(op.points) > 0:
        return QPointF(float(op.points[-1, 0]), float(op.points[-1, 1]))
    if isinstance(op, GuideOp) and len(op.coords) >= 2:
        return QPointF(float(op.coords[0]), float(op.coords[1]))
    return None


class MainWindow(QMainWindow):
    """Primary desktop application window for progressive generative ink illustration."""

    def __init__(
        self,
        config: AppConfig,
        initial_source: Optional[Path | str] = None,
        initial_style: Optional[Path | str] = None,
        initial_quality: Optional[QualityMode] = None,
        initial_speed: Optional[float] = None,
        initial_title: Optional[str] = None,
        auto_start: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.source_path: Optional[Path] = Path(initial_source) if initial_source else None
        self.style_path: Optional[Path] = Path(initial_style) if initial_style else None
        self.quality: QualityMode = initial_quality or config.default_quality
        self.speed: float = float(initial_speed if initial_speed is not None else config.default_speed)
        self.title_text: str = (initial_title or config.title_text).strip().upper()
        self.auto_start = auto_start

        self.compositor = CanvasCompositor(width=1200, height=1440, background=config.canvas_background)
        self.program: Optional[DrawingProgram] = None
        self.worker: Optional[AnalysisWorker] = None
        self._is_running: bool = False
        self._is_paused: bool = False
        self._op_accumulator: float = 0.0
        self._last_tick_time: float = 0.0
        self._draw_elapsed: float = 0.0
        self._last_stage: Optional[Stage] = None

        self._render_timer = QTimer(self)
        self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(self._on_render_tick)

        self.setWindowTitle("PROJECT DISCIPLINE — Generative Ink Art Engine")
        self.resize(1380, 920)
        self.setStyleSheet(DARK_STUDIO_STYLESHEET)

        self._build_ui()
        self._bind_shortcuts()

        # Start with a completely blank black canvas
        self.canvas_widget.set_canvas_image(self.compositor.composite, reset_view=True)
        self._sync_controls()

        if self.source_path is not None and self.source_path.exists():
            QTimer.singleShot(120, lambda: self.load_source_image(self.source_path, start_after=self.auto_start))

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        main_vbox = QVBoxLayout(root)
        main_vbox.setContentsMargins(10, 10, 10, 10)
        main_vbox.setSpacing(8)

        # Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 8, 14, 8)

        app_title = QLabel("DISCIPLINE // INK ENGINE")
        app_title.setObjectName("AppTitle")
        header_layout.addWidget(app_title)
        header_layout.addSpacing(14)

        self.stage_badge = QLabel("READY — BLANK BLACK CANVAS")
        self.stage_badge.setObjectName("StageBadge")
        header_layout.addWidget(self.stage_badge, 1)

        header_layout.addSpacing(12)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("MetaLabel")
        header_layout.addWidget(self.zoom_label)

        btn_zoom_out = QPushButton("-")
        btn_zoom_out.setFixedWidth(36)
        btn_zoom_out.setStyleSheet("padding: 6px 0px;")
        btn_zoom_out.setToolTip("Zoom Out (-)")
        btn_zoom_out.clicked.connect(self.canvas_widget_zoom_out)
        header_layout.addWidget(btn_zoom_out)

        btn_zoom_fit = QPushButton("Fit")
        btn_zoom_fit.setToolTip("Fit Canvas to Window (0)")
        btn_zoom_fit.clicked.connect(self.canvas_widget_fit)
        header_layout.addWidget(btn_zoom_fit)

        btn_zoom_100 = QPushButton("1:1")
        btn_zoom_100.setToolTip("Actual Pixel Size (1)")
        btn_zoom_100.clicked.connect(self.canvas_widget_actual)
        header_layout.addWidget(btn_zoom_100)

        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setFixedWidth(36)
        btn_zoom_in.setStyleSheet("padding: 6px 0px;")
        btn_zoom_in.setToolTip("Zoom In (+)")
        btn_zoom_in.clicked.connect(self.canvas_widget_zoom_in)
        header_layout.addWidget(btn_zoom_in)

        self.btn_fullscreen = QPushButton("Fullscreen")
        self.btn_fullscreen.setToolTip("Toggle Fullscreen (F11)")
        self.btn_fullscreen.clicked.connect(self.toggle_fullscreen)
        header_layout.addWidget(self.btn_fullscreen)

        main_vbox.addWidget(header)

        # Workspace: Large Canvas + Compact Right Control Panel
        body_hbox = QHBoxLayout()
        body_hbox.setSpacing(10)

        self.canvas_widget = InkCanvasWidget(self)
        self.canvas_widget.image_dropped.connect(lambda p: self.load_source_image(Path(p), start_after=True))
        self.canvas_widget.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{int(round(z * 100))}%"))
        body_hbox.addWidget(self.canvas_widget, 1)

        self.control_panel = QFrame()
        self.control_panel.setObjectName("ControlPanel")
        self.control_panel.setFixedWidth(364)
        panel_layout = QVBoxLayout(self.control_panel)
        panel_layout.setContentsMargins(14, 12, 14, 12)
        panel_layout.setSpacing(8)

        # Source & Style Image Section
        lbl_inputs = QLabel("INPUT IMAGES")
        lbl_inputs.setObjectName("SectionHeading")
        panel_layout.addWidget(lbl_inputs)

        self.btn_load_source = QPushButton("Select Source Image...")
        self.btn_load_source.clicked.connect(self._choose_source_image)
        panel_layout.addWidget(self.btn_load_source)

        self.lbl_source_name = QLabel("Source: None selected")
        self.lbl_source_name.setObjectName("MetaLabel")
        self.lbl_source_name.setWordWrap(True)
        panel_layout.addWidget(self.lbl_source_name)

        style_row = QHBoxLayout()
        self.btn_load_style = QPushButton("Style Ref (Optional)")
        self.btn_load_style.clicked.connect(self._choose_style_image)
        style_row.addWidget(self.btn_load_style, 1)
        self.btn_clear_style = QPushButton("Reset")
        self.btn_clear_style.setFixedWidth(60)
        self.btn_clear_style.clicked.connect(self._clear_style_image)
        style_row.addWidget(self.btn_clear_style)
        panel_layout.addLayout(style_row)

        self.lbl_style_name = QLabel("Style: Monochromatic Cyan Ink Profile")
        self.lbl_style_name.setObjectName("MetaLabel")
        self.lbl_style_name.setWordWrap(True)
        panel_layout.addWidget(self.lbl_style_name)

        # Playback Controls
        lbl_playback = QLabel("PROGRESSIVE DRAWING")
        lbl_playback.setObjectName("SectionHeading")
        panel_layout.addWidget(lbl_playback)

        play_row = QHBoxLayout()
        self.btn_start_pause = QPushButton("Start")
        self.btn_start_pause.setObjectName("PrimaryButton")
        self.btn_start_pause.clicked.connect(self.toggle_start_pause)
        play_row.addWidget(self.btn_start_pause, 1)

        self.btn_resume = QPushButton("Resume")
        self.btn_resume.clicked.connect(self.resume_drawing)
        play_row.addWidget(self.btn_resume)

        self.btn_restart = QPushButton("Restart")
        self.btn_restart.clicked.connect(self.restart_drawing)
        play_row.addWidget(self.btn_restart)
        panel_layout.addLayout(play_row)

        # Drawing Speed Control (independent from quality)
        speed_header = QHBoxLayout()
        lbl_speed = QLabel("DRAWING SPEED")
        lbl_speed.setObjectName("SectionHeading")
        speed_header.addWidget(lbl_speed)
        speed_header.addStretch(1)
        self.lbl_speed_value = QLabel(f"{self.speed:.2f}x")
        self.lbl_speed_value.setObjectName("MetaLabel")
        speed_header.addWidget(self.lbl_speed_value)
        panel_layout.addLayout(speed_header)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setMinimum(25)
        self.speed_slider.setMaximum(1000)
        self.speed_slider.setSingleStep(25)
        self.speed_slider.setValue(int(round(self.speed * 100)))
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        panel_layout.addWidget(self.speed_slider)

        # Quality Mode Selector
        lbl_quality = QLabel("QUALITY MODE")
        lbl_quality.setObjectName("SectionHeading")
        panel_layout.addWidget(lbl_quality)

        self.quality_combo = QComboBox()
        for mode in QualityMode:
            self.quality_combo.addItem(mode.value, mode)
        self.quality_combo.setCurrentText(self.quality.value)
        self.quality_combo.currentIndexChanged.connect(self._on_quality_changed)
        panel_layout.addWidget(self.quality_combo)

        # Artwork Typography Title
        lbl_title = QLabel("ARTWORK TITLE")
        lbl_title.setObjectName("SectionHeading")
        panel_layout.addWidget(lbl_title)

        self.title_edit = QLineEdit(self.title_text)
        self.title_edit.setPlaceholderText("DISCIPLINE")
        self.title_edit.editingFinished.connect(self._on_title_changed)
        panel_layout.addWidget(self.title_edit)

        # 8-Stage Progression List
        lbl_stages = QLabel("RENDERING STAGES")
        lbl_stages.setObjectName("SectionHeading")
        panel_layout.addWidget(lbl_stages)

        self.stage_list = QListWidget()
        self.stage_list.setObjectName("StageList")
        self.stage_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stage_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.stage_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for st in Stage:
            item = QListWidgetItem(st.label)
            item.setData(Qt.ItemDataRole.UserRole, int(st))
            self.stage_list.addItem(item)
        panel_layout.addWidget(self.stage_list, 1)

        # Export Button
        self.btn_export = QPushButton("Export High-Res Artwork...")
        self.btn_export.setObjectName("PrimaryButton")
        self.btn_export.clicked.connect(self._export_artwork)
        panel_layout.addWidget(self.btn_export)

        body_hbox.addWidget(self.control_panel)
        main_vbox.addLayout(body_hbox, 1)

        # Footer Progress & Telemetry Bar
        footer = QFrame()
        footer.setObjectName("StatusFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(12, 6, 12, 6)
        footer_layout.setSpacing(12)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        footer_layout.addWidget(self.progress_bar, 1)

        self.lbl_ops_stats = QLabel("0 / 0 ops")
        self.lbl_ops_stats.setObjectName("MetaLabel")
        footer_layout.addWidget(self.lbl_ops_stats)

        self.lbl_status_msg = QLabel("Load a source image to begin progressive ink reconstruction.")
        self.lbl_status_msg.setObjectName("MetaLabel")
        footer_layout.addWidget(self.lbl_status_msg)

        main_vbox.addWidget(footer)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_start_pause)
        QShortcut(QKeySequence("R"), self, activated=self.restart_drawing)
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._exit_fullscreen)
        QShortcut(QKeySequence("+"), self, activated=self.canvas_widget_zoom_in)
        QShortcut(QKeySequence("="), self, activated=self.canvas_widget_zoom_in)
        QShortcut(QKeySequence("-"), self, activated=self.canvas_widget_zoom_out)
        QShortcut(QKeySequence("0"), self, activated=self.canvas_widget_fit)
        QShortcut(QKeySequence("1"), self, activated=self.canvas_widget_actual)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._choose_source_image)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._export_artwork)

    def canvas_widget_zoom_in(self) -> None:
        self.canvas_widget.zoom_in()

    def canvas_widget_zoom_out(self) -> None:
        self.canvas_widget.zoom_out()

    def canvas_widget_fit(self) -> None:
        self.canvas_widget.fit_to_window()

    def canvas_widget_actual(self) -> None:
        self.canvas_widget.zoom_actual_size()

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.btn_fullscreen.setText("Fullscreen")
        else:
            self.showFullScreen()
            self.btn_fullscreen.setText("Exit Fullscreen")

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.btn_fullscreen.setText("Fullscreen")

    def _choose_source_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Source Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if file_path:
            self.load_source_image(Path(file_path), start_after=True)

    def _choose_style_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Style Reference Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if file_path:
            self.style_path = Path(file_path)
            self.lbl_style_name.setText(f"Style: {self.style_path.name}")
            if self.source_path is not None and self.source_path.exists():
                self.load_source_image(self.source_path, start_after=True)

    def _clear_style_image(self) -> None:
        self.style_path = None
        self.lbl_style_name.setText("Style: Monochromatic Cyan Ink Profile")
        if self.source_path is not None and self.source_path.exists():
            self.load_source_image(self.source_path, start_after=True)

    def _on_speed_changed(self, value: int) -> None:
        self.speed = max(0.25, value / 100.0)
        self.lbl_speed_value.setText(f"{self.speed:.2f}x")

    def _on_quality_changed(self) -> None:
        selected = self.quality_combo.currentData()
        if isinstance(selected, QualityMode) and selected != self.quality:
            self.quality = selected
            if self.source_path is not None and self.source_path.exists():
                self.load_source_image(self.source_path, start_after=True)

    def _on_title_changed(self) -> None:
        new_title = self.title_edit.text().strip().upper() or "DISCIPLINE"
        if new_title != self.title_text:
            self.title_text = new_title
            self.title_edit.setText(new_title)
            if self.source_path is not None and self.source_path.exists():
                self.load_source_image(self.source_path, start_after=True)

    def load_source_image(self, path: Path, start_after: bool = True) -> None:
        self._stop_timer()
        self._cancel_worker()

        self.source_path = Path(path)
        self.lbl_source_name.setText(f"Source: {self.source_path.name}")
        self.program = None
        self._is_running = False
        self._is_paused = False
        self._last_stage = None
        self.canvas_widget.set_active_pen_point(None)

        # Reset canvas immediately to blank black before analysis finishes
        self.compositor.clear_to_blank()
        self.canvas_widget.set_canvas_image(self.compositor.composite, reset_view=True)

        self.stage_badge.setText(f"ANALYZING IMAGE ({self.quality.value})...")
        self.lbl_status_msg.setText("Computing multi-scale contours, orientation field, and regions...")
        self.progress_bar.setValue(0)
        self._sync_controls()

        self._auto_start_pending = start_after
        self.worker = AnalysisWorker(
            config=self.config,
            source_path=self.source_path,
            quality=self.quality,
            style_path=self.style_path,
            title_text=self.title_text,
            parent=self,
        )
        self.worker.progress_changed.connect(self._on_analysis_progress)
        self.worker.program_ready.connect(self._on_program_ready)
        self.worker.analysis_failed.connect(self._on_analysis_failed)
        self.worker.start()

    def _cancel_worker(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(1500)
        self.worker = None

    def _on_analysis_progress(self, fraction: float, message: str) -> None:
        self.progress_bar.setValue(int(round(fraction * 1000)))
        self.lbl_status_msg.setText(message)

    def _on_program_ready(self, program: DrawingProgram) -> None:
        self.program = program
        self.worker = None
        self.compositor.load_program(program)
        self.canvas_widget.set_canvas_image(self.compositor.composite, reset_view=True)
        self.progress_bar.setValue(0)
        self.lbl_ops_stats.setText(f"0 / {program.total_ops:,} ops")
        self.lbl_status_msg.setText(
            f"Prepared {program.total_ops:,} drawing ops ({program.layout.width}x{program.layout.height}) "
            f"in {program.analysis_seconds:.2f}s"
        )
        self.stage_badge.setText("READY TO DRAW — BLANK BLACK CANVAS")
        self._sync_controls()
        if self._auto_start_pending:
            self.start_drawing()

    def _on_analysis_failed(self, error_msg: str) -> None:
        self.worker = None
        self.stage_badge.setText("ANALYSIS FAILED")
        self.lbl_status_msg.setText(error_msg)
        self._sync_controls()
        QMessageBox.warning(self, "Image Analysis Error", error_msg)

    def start_drawing(self) -> None:
        if self.program is None:
            if self.source_path is not None and self.source_path.exists():
                self.load_source_image(self.source_path, start_after=True)
            else:
                self._choose_source_image()
            return
        if self.compositor.is_finished:
            self.restart_drawing()
            return
        self._is_running = True
        self._is_paused = False
        self._op_accumulator = 0.0
        self._last_tick_time = time.perf_counter()
        self._render_timer.start()
        self._sync_controls()

    def pause_drawing(self) -> None:
        if not self._is_running:
            return
        self._is_running = False
        self._is_paused = True
        self._render_timer.stop()
        self.canvas_widget.set_active_pen_point(None)
        self.canvas_widget.update()
        self.lbl_status_msg.setText("Paused")
        self._sync_controls()

    def resume_drawing(self) -> None:
        if self.program is None or self.compositor.is_finished:
            return
        if not self._is_running:
            self._is_running = True
            self._is_paused = False
            self._last_tick_time = time.perf_counter()
            self._render_timer.start()
            self.lbl_status_msg.setText("Drawing resumed...")
            self._sync_controls()

    def toggle_start_pause(self) -> None:
        if self._is_running:
            self.pause_drawing()
        elif self._is_paused:
            self.resume_drawing()
        else:
            self.start_drawing()

    def restart_drawing(self) -> None:
        if self.program is None:
            return
        self._stop_timer()
        self.compositor.reset()
        self._draw_elapsed = 0.0
        self._op_accumulator = 0.0
        self._last_stage = None
        self.canvas_widget.set_active_pen_point(None)
        self.canvas_widget.set_canvas_image(self.compositor.composite, reset_view=False)
        self.progress_bar.setValue(0)
        self.lbl_ops_stats.setText(f"0 / {self.program.total_ops:,} ops")
        self.start_drawing()

    def _stop_timer(self) -> None:
        self._render_timer.stop()
        self._is_running = False

    def _ops_per_second_for_stage(self, stage: Stage) -> float:
        """Compute drawing rate so stage wall-clock pacing is independent of quality op density."""
        if self.program is None:
            return 200.0
        s0, s1 = self.program.stage_ranges.get(stage, (0, 1))
        stage_ops = max(1, s1 - s0)
        weight = STAGE_DURATION_WEIGHTS.get(stage, 0.12)
        stage_seconds_at_1x = max(1.6, BASE_RENDER_SECONDS_AT_1X * weight)
        return (stage_ops / stage_seconds_at_1x) * self.speed

    def _on_render_tick(self) -> None:
        if self.program is None or not self._is_running:
            return
        now = time.perf_counter()
        dt = min(0.08, max(0.001, now - self._last_tick_time))
        self._last_tick_time = now
        self._draw_elapsed += dt

        next_stage = self.program.stage_for_index(self.compositor.cursor)
        ops_rate = self._ops_per_second_for_stage(next_stage)
        self._op_accumulator += ops_rate * dt
        batch_size = int(self._op_accumulator)
        if batch_size < 1:
            return
        # Cap batch size per frame so UI stays responsive even on high speed + ULTRA mode
        max_frame_batch = max(120, int(1800 * self.speed))
        batch_size = min(batch_size, max_frame_batch)
        self._op_accumulator -= batch_size

        # Stop right at stage boundary so stage transitions update cleanly
        _, stage_end = self.program.stage_ranges.get(next_stage, (0, self.program.total_ops))
        remaining_in_stage = max(1, stage_end - self.compositor.cursor)
        batch_size = min(batch_size, remaining_in_stage)

        self.compositor.step(batch_size)

        if self.compositor.cursor > 0:
            last_op = self.program.ops[self.compositor.cursor - 1]
            self.canvas_widget.set_active_pen_point(_op_tip_point(last_op))

        self.canvas_widget.update()
        self._update_telemetry()

        if self.compositor.is_finished:
            self._stop_timer()
            self._is_paused = False
            self.canvas_widget.set_active_pen_point(None)
            self.canvas_widget.update()
            self.stage_badge.setText(f"{Stage.FINAL_ARTWORK.label} — COMPLETE")
            self.lbl_status_msg.setText(
                f"Completed {self.program.total_ops:,} drawing ops in {self._draw_elapsed:.1f}s"
            )
            self._sync_controls()

    def _update_telemetry(self) -> None:
        if self.program is None:
            return
        cur_stage = self.compositor.current_stage
        if cur_stage != self._last_stage:
            self._last_stage = cur_stage
            self.stage_badge.setText(cur_stage.label)
            self.stage_list.setCurrentRow(int(cur_stage) - 1)

        pct = int(round(self.compositor.progress * 1000))
        self.progress_bar.setValue(pct)
        self.lbl_ops_stats.setText(f"{self.compositor.cursor:,} / {self.program.total_ops:,} ops")
        self.lbl_status_msg.setText(f"Drawing ({self.quality.value}, {self.speed:.2f}x) — {self._draw_elapsed:.1f}s")

    def _sync_controls(self) -> None:
        analyzing = self.worker is not None and self.worker.isRunning()
        has_program = self.program is not None

        self.btn_load_source.setEnabled(not analyzing)
        self.btn_load_style.setEnabled(not analyzing)
        self.btn_clear_style.setEnabled(not analyzing and self.style_path is not None)
        self.quality_combo.setEnabled(not analyzing)
        self.title_edit.setEnabled(not analyzing)

        self.btn_start_pause.setEnabled(not analyzing)
        if self._is_running:
            self.btn_start_pause.setText("Pause")
        elif self._is_paused:
            self.btn_start_pause.setText("Start")
        elif has_program and self.compositor.is_finished:
            self.btn_start_pause.setText("Redraw")
        else:
            self.btn_start_pause.setText("Start")

        self.btn_resume.setEnabled(has_program and self._is_paused and not self.compositor.is_finished)
        self.btn_restart.setEnabled(has_program and not analyzing)
        self.btn_export.setEnabled(has_program and not analyzing)

    def _export_artwork(self) -> None:
        if self.program is None:
            return
        default_dir = Path(self.config.default_output_dir)
        default_dir.mkdir(parents=True, exist_ok=True)
        stem = self.source_path.stem if self.source_path else "discipline_artwork"
        suggested = default_dir / f"{stem}_{self.quality.value.lower()}.png"

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export High-Resolution Artwork",
            str(suggested),
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;TIFF Image (*.tif *.tiff)",
        )
        if not file_path:
            return
        try:
            saved = export_canvas_image(self.compositor.composite, file_path, dpi=self.config.export_dpi)
            self.lbl_status_msg.setText(f"Exported {saved.name} ({self.compositor.width}x{self.compositor.height})")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def closeEvent(self, event) -> None:
        self._stop_timer()
        self._cancel_worker()
        super().closeEvent(event)
