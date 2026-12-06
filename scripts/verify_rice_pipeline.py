#!/usr/bin/env python3
"""CLI verification for RiceInspect pipeline (exit 0 on success)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rice_inspect import (
    default_output_dir,
    get_project_root,
    print_rice_report,
    run_full_inspection,
    verify_pipeline,
)

THRESHOLD = 190
NOISE_KERNEL = 3
MORPH_ITERATIONS = 5
PIXEL_MM = 0.10
BROKEN_MM = 3.0
BROKEN_RELATIVE = 0.65
MIN_PIXEL_AREA = 150
WATERSHED_MIN_DISTANCE = 22
DARK_GRAIN_MAX = 140
MIN_GRAIN_COUNT = 15
AUTO_ROTATE = False
SAMPLE_IMAGE = "IMG_3866.jpg"
SAVE_TRANSITIONS = True
NEAR_MAX_FRACTION = 0.85
BROKEN_LENGTH_FRACTION = 0.5
MIN_WHOLE_LENGTH_MM = 2.5
MAX_FRAGMENT_LENGTH_MM = 2.85
MIN_SOLIDITY_WHOLE = 0.92
MIN_SOLIDITY_BROKEN = 0.93


def main() -> int:
    project_root = get_project_root()
    img_path = project_root / "samples" / SAMPLE_IMAGE
    if not img_path.exists():
        print(f"Missing sample image: {img_path}", file=sys.stderr)
        return 1

    verify_pipeline(
        img_path,
        threshold=THRESHOLD,
        noise_kernel=NOISE_KERNEL,
        morph_iterations=MORPH_ITERATIONS,
        pixel_mm=PIXEL_MM,
        broken_mm=BROKEN_MM,
        broken_relative=BROKEN_RELATIVE,
        min_pixel_area=MIN_PIXEL_AREA,
        watershed_min_distance=WATERSHED_MIN_DISTANCE,
        min_grain_count=MIN_GRAIN_COUNT,
        auto_rotate=AUTO_ROTATE,
        dark_grain_max=DARK_GRAIN_MAX,
        near_max_fraction=NEAR_MAX_FRACTION,
        broken_length_fraction=BROKEN_LENGTH_FRACTION,
        min_whole_length_mm=MIN_WHOLE_LENGTH_MM,
        max_fragment_length_mm=MAX_FRAGMENT_LENGTH_MM,
        min_solidity_whole=MIN_SOLIDITY_WHOLE,
        min_solidity_broken=MIN_SOLIDITY_BROKEN,
    )
    print("All verification checks passed.")

    output_dir = (
        default_output_dir(img_path) if SAVE_TRANSITIONS else None
    )

    report = run_full_inspection(
        img_path,
        threshold=THRESHOLD,
        noise_kernel=NOISE_KERNEL,
        morph_iterations=MORPH_ITERATIONS,
        pixel_mm=PIXEL_MM,
        broken_mm=BROKEN_MM,
        broken_relative=BROKEN_RELATIVE,
        min_pixel_area=MIN_PIXEL_AREA,
        watershed_min_distance=WATERSHED_MIN_DISTANCE,
        dark_grain_max=DARK_GRAIN_MAX,
        auto_rotate=AUTO_ROTATE,
        output_dir=output_dir,
        near_max_fraction=NEAR_MAX_FRACTION,
        broken_length_fraction=BROKEN_LENGTH_FRACTION,
        min_whole_length_mm=MIN_WHOLE_LENGTH_MM,
        max_fragment_length_mm=MAX_FRAGMENT_LENGTH_MM,
        min_solidity_whole=MIN_SOLIDITY_WHOLE,
        min_solidity_broken=MIN_SOLIDITY_BROKEN,
    )
    print()
    print_rice_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())