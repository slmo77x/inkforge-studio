from __future__ import annotations

from pathlib import Path

from discipline.config import AppConfig, QualityMode
from discipline.generators import GenerativePipeline
from discipline.models import Stage
from discipline.ui import MainWindow


def test_mainwindow_starts_blank_and_supports_pause_resume_restart(qapp, sample_image_path: Path) -> None:
    config = AppConfig(auto_start_on_load=False)
    window = MainWindow(config=config, auto_start=False)
    window.show()
    qapp.processEvents()

    # Canvas starts blank black
    assert window.compositor.cursor == 0
    assert window.program is None

    # Load a pre-built program cleanly to test UI controls deterministically
    pipeline = GenerativePipeline(config)
    program, _ = pipeline.build_program(sample_image_path, quality=QualityMode.FAST)
    window._auto_start_pending = False
    window._on_program_ready(program)
    assert window.compositor.cursor == 0

    # Start -> advance ticks -> Pause
    window.speed = 4.0
    window.start_drawing()
    assert window._is_running is True
    for _ in range(8):
        window._last_tick_time -= 0.05
        window._on_render_tick()
    cursor_after_start = window.compositor.cursor
    assert cursor_after_start > 0

    window.pause_drawing()
    assert window._is_running is False
    assert window._is_paused is True
    window._on_render_tick()
    assert window.compositor.cursor == cursor_after_start

    # Resume -> advances further
    window.resume_drawing()
    assert window._is_running is True
    for _ in range(8):
        window._last_tick_time -= 0.05
        window._on_render_tick()
    assert window.compositor.cursor > cursor_after_start

    # Restart -> resets cleanly back to blank start and begins drawing again
    window.restart_drawing()
    assert window.compositor.cursor == 0
    assert window._is_running is True

    # Speed independence: ops/sec scales proportionally to quality op count so wall-clock stage duration stays constant
    fast_rate = window._ops_per_second_for_stage(Stage.COLOR_LAYERING)
    normal_program, _ = pipeline.build_program(sample_image_path, quality=QualityMode.NORMAL)
    window._on_program_ready(normal_program)
    normal_rate = window._ops_per_second_for_stage(Stage.COLOR_LAYERING)
    assert normal_rate > fast_rate

    window.close()
