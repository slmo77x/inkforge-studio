from __future__ import annotations

from pathlib import Path

from discipline.config import AppConfig, QualityMode
from discipline.generators import GenerativePipeline
from discipline.models import Stage, StippleOp, StrokeOp


def test_pipeline_generates_all_eight_ordered_stages(qapp, sample_image_path: Path) -> None:
    config = AppConfig()
    pipeline = GenerativePipeline(config)
    program, _ = pipeline.build_program(sample_image_path, quality=QualityMode.FAST, title_text="DISCIPLINE")

    assert program.total_ops > 1000
    prev_end = 0
    for stage in Stage:
        assert stage in program.stage_ranges
        s0, s1 = program.stage_ranges[stage]
        assert s0 == prev_end
        assert s1 > s0, f"Stage {stage.label} produced no drawing operations"
        for op in program.ops[s0:s1]:
            assert op.stage == stage
        prev_end = s1
    assert prev_end == program.total_ops

    # Verify structured generative primitives exist (variable-width outlines, hatching, stippling)
    s2_start, s2_end = program.stage_ranges[Stage.PRIMARY_OUTLINES]
    assert any(isinstance(op, StrokeOp) and op.widths is not None for op in program.ops[s2_start:s2_end])

    s3_start, s3_end = program.stage_ranges[Stage.INTRICATE_LINE_ART]
    assert any(isinstance(op, StippleOp) for op in program.ops[s3_start:s3_end])


def test_quality_modes_scale_resolution_and_detail_density(qapp, sample_image_path: Path) -> None:
    config = AppConfig()
    pipeline = GenerativePipeline(config)
    fast_prog, _ = pipeline.build_program(sample_image_path, quality=QualityMode.FAST)
    normal_prog, _ = pipeline.build_program(sample_image_path, quality=QualityMode.NORMAL)

    assert normal_prog.layout.width > fast_prog.layout.width
    assert normal_prog.total_ops > fast_prog.total_ops
