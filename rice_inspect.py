"""RiceInspect: grain counting, watershed segmentation, and quality reporting."""

from __future__ import annotations

import csv
import inspect
from pathlib import Path
from typing import Any

import cv2 as cv
import cv2 as cv2
import numpy as np
from scipy import ndimage
from skimage import color as sk_color
from skimage import feature, measure
from skimage.segmentation import watershed


def get_project_root() -> Path:
    current = Path.cwd().resolve()
    for path in [current, *current.parents]:
        if (path / "pyproject.toml").exists():
            return path
    raise FileNotFoundError("pyproject.toml not found")


def read_image(path: str | Path, *, auto_rotate: bool = True):
    path = str(path)
    src = cv.imread(path)
    if src is None:
        return None
    if auto_rotate:
        height, width, _ = src.shape
        if float(height) > float(width):
            src = cv.rotate(src, cv.ROTATE_90_CLOCKWISE)
    return src


def gray_scale(img, thres: int = 100):
    grayscale_image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh_img = cv.threshold(grayscale_image, thres, 255, cv.THRESH_BINARY)
    return thresh_img


def noise_removal(img, unit: int = 2, iterations: int = 8):
    kernel = np.ones((unit,), np.uint8)
    return cv.morphologyEx(img, cv.MORPH_OPEN, kernel, iterations=iterations)


def preprocess_image(
    img_bgr,
    *,
    threshold: int = 100,
    noise_kernel: int = 2,
    morph_iterations: int = 8,
):
    return noise_removal(
        gray_scale(img_bgr, threshold),
        unit=noise_kernel,
        iterations=morph_iterations,
    )


def compute_pipeline_stages(
    img_bgr: np.ndarray,
    *,
    threshold: int,
    noise_kernel: int,
    morph_iterations: int,
    pixel_mm: float,
    min_pixel_area: int,
    watershed_min_distance: int,
) -> dict[str, np.ndarray]:
    """Intermediate images for inspection (BGR, grayscale, or binary)."""
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    _, binary = cv.threshold(gray, threshold, 255, cv.THRESH_BINARY)
    clear = noise_removal(
        binary, unit=noise_kernel, iterations=morph_iterations
    )
    dist = ndimage.distance_transform_edt(clear)
    _, labels = water_shed(
        clear,
        pixel_mm,
        min_pixel_area=min_pixel_area,
        min_distance=watershed_min_distance,
    )

    if float(dist.max()) > 0:
        dist_viz = (dist / float(dist.max()) * 255).astype(np.uint8)
    else:
        dist_viz = np.zeros_like(clear, dtype=np.uint8)

    labels_rgb = (sk_color.label2rgb(labels, bg_label=0) * 255).astype(np.uint8)
    labels_bgr = cv.cvtColor(labels_rgb, cv.COLOR_RGB2BGR)

    overlay = img_bgr.copy()
    contours, _ = cv.findContours(
        clear, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    cv.drawContours(overlay, contours, -1, (0, 255, 0), 2)

    return {
        "01_original": img_bgr,
        "02_grayscale": gray,
        "03_threshold_binary": binary,
        "04_morphology_open": clear,
        "05_distance_transform": dist_viz,
        "06_watershed_labels": labels_bgr,
        "07_contours_overlay": overlay,
    }


def save_transition_images(
    stages: dict[str, np.ndarray],
    output_dir: str | Path,
) -> list[Path]:
    """Write pipeline stage images to output_dir (PNG)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name, image in stages.items():
        path = out / f"{name}.png"
        if not cv.imwrite(str(path), image):
            raise OSError(f"Failed to write {path}")
        saved.append(path)
    return saved


def default_output_dir(
    image_path: str | Path,
    base_dir: str | Path | None = None,
) -> Path:
    root = Path(base_dir) if base_dir is not None else get_project_root() / "output"
    return root / Path(image_path).stem


def calculate_object_areas(
    labels,
    pixel_size: float,
    min_pixel_area: int = 30,
) -> list[float]:
    object_areas: list[float] = []
    for label in np.unique(labels):
        if label == 0:
            continue
        area = int(np.sum(labels == label))
        if area < min_pixel_area:
            continue
        eq_diameter = np.sqrt(4 * area / np.pi)
        object_areas.append(round(eq_diameter * pixel_size, 3))
    return object_areas


def water_shed(
    img,
    pixel_size: float,
    min_pixel_area: int = 30,
    min_distance: int = 22,
):
    dist_trans = ndimage.distance_transform_edt(img)
    if float(dist_trans.max()) <= 0:
        return [], np.zeros(img.shape, dtype=int)

    local_max = feature.peak_local_max(dist_trans, min_distance=min_distance)
    if local_max.size == 0:
        labels = measure.label(img)
    else:
        local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
        local_max_mask[tuple(local_max.T)] = True
        markers = measure.label(local_max_mask)
        labels = watershed(-dist_trans, markers, mask=img)

    object_areas = calculate_object_areas(labels, pixel_size, min_pixel_area)
    return object_areas, labels


def check_pixel_color_inside_contour(image_bgr, contour):
    grayscale_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = cv2.drawContours(
        np.zeros_like(grayscale_image), [contour], 0, 255, -1
    )
    masked = grayscale_image[mask == 255]
    if masked.size == 0:
        return 0, 0
    return int(np.min(masked)), int(np.max(masked))


def summarize_grain_colors(
    image_bgr,
    clear_binary,
    *,
    dark_grain_max: int = 140,
    min_contour_area: int = 30,
) -> dict[str, int]:
    contours, _ = cv2.findContours(
        clear_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    scanned = 0
    dark_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_contour_area:
            continue
        scanned += 1
        _, max_color = check_pixel_color_inside_contour(image_bgr, contour)
        if max_color < dark_grain_max:
            dark_count += 1
    return {"grains_scanned": scanned, "dark_grains": dark_count}


# BGR overlay / outline colors for final report image
QUALITY_COLORS_BGR = {
    "ok": (0, 200, 0),
    "broken": (0, 0, 255),
    "color_defect": (0, 165, 255),
    "broken_and_color": (255, 0, 255),
}


def measure_grain_geometry(mask: np.ndarray, pixel_mm: float) -> dict[str, float]:
    mask_uint8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv.findContours(
        mask_uint8, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return {}
    cnt = max(contours, key=cv.contourArea)
    area = float(cv.contourArea(cnt))
    hull = cv.convexHull(cnt)
    hull_area = float(cv.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0
    _, (rect_w, rect_h), _ = cv.minAreaRect(cnt)
    length_px = max(rect_w, rect_h)
    width_px = min(rect_w, rect_h)
    eq_d_px = np.sqrt(4 * area / np.pi)
    return {
        "length_mm": float(length_px * pixel_mm),
        "width_mm": float(width_px * pixel_mm),
        "diameter_mm": float(eq_d_px * pixel_mm),
        "solidity": float(solidity),
    }


def reference_avg_near_max_length(
    lengths_mm: list[float],
    near_max_fraction: float,
) -> float:
    if not lengths_mm:
        return 0.0
    l_max = max(lengths_mm)
    cohort = [length for length in lengths_mm if length >= near_max_fraction * l_max]
    if not cohort:
        return float(np.median(lengths_mm))
    return float(np.mean(cohort))


def classify_labeled_grains(
    image_bgr: np.ndarray,
    labels: np.ndarray,
    *,
    pixel_mm: float,
    min_pixel_area: int,
    dark_grain_max: int,
    near_max_fraction: float = 0.85,
    broken_length_fraction: float = 0.5,
    min_whole_length_mm: float = 2.0,
    max_fragment_length_mm: float = 3.2,
    min_solidity_whole: float = 0.92,
    min_solidity_broken: float = 0.88,
    broken_mm: float | None = None,
    broken_relative: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gray = cv.cvtColor(image_bgr, cv.COLOR_BGR2GRAY)
    pre_grains: list[dict[str, Any]] = []

    for label in np.unique(labels):
        if label == 0:
            continue
        mask = labels == label
        if int(np.sum(mask)) < min_pixel_area:
            continue
        geom = measure_grain_geometry(mask, pixel_mm)
        if not geom:
            continue
        pre_grains.append({"label": int(label), "mask": mask, **geom})

    if not pre_grains:
        return [], {"reference_avg_length_mm": 0.0, "length_cutoff_mm": 0.0}

    lengths = [g["length_mm"] for g in pre_grains]
    l_max = max(lengths)
    ref_avg = reference_avg_near_max_length(lengths, near_max_fraction)
    length_cutoff = broken_length_fraction * ref_avg

    grains: list[dict[str, Any]] = []
    for g in pre_grains:
        mask = g["mask"]
        length_mm = g["length_mm"]
        solidity = g["solidity"]
        max_gray = int(gray[mask].max())
        color_defect = max_gray < dark_grain_max
        near_max = length_mm >= near_max_fraction * l_max

        broken_by_length = length_mm <= length_cutoff
        short_whole_ok = (
            broken_by_length
            and length_mm >= min_whole_length_mm
            and length_mm <= max_fragment_length_mm
            and solidity >= min_solidity_whole
        )
        broken_by_shape = near_max and solidity < min_solidity_broken
        broken = (broken_by_length and not short_whole_ok) or broken_by_shape

        legacy_d = g["diameter_mm"]
        legacy_rel = False
        if broken_relative is not None and lengths:
            legacy_rel = legacy_d < broken_relative * float(np.median(lengths))

        grain = {
            "label": g["label"],
            "length_mm": round(length_mm, 3),
            "width_mm": round(g["width_mm"], 3),
            "diameter_mm": round(legacy_d, 3),
            "solidity": round(solidity, 4),
            "near_max_cohort": near_max,
            "reference_avg_length_mm": round(ref_avg, 3),
            "length_cutoff_mm": round(length_cutoff, 3),
            "broken_by_length": broken_by_length,
            "short_whole_ok": short_whole_ok,
            "broken_by_shape": broken_by_shape,
            "broken": broken,
            "broken_absolute": broken,
            "broken_relative": legacy_rel,
            "color_defect": color_defect,
            "max_grayscale": max_gray,
        }
        grain["category"] = _category_from_flags(grain)
        grains.append(grain)

    meta = {
        "reference_avg_length_mm": round(ref_avg, 3),
        "length_cutoff_mm": round(length_cutoff, 3),
        "near_max_fraction": near_max_fraction,
        "broken_length_fraction": broken_length_fraction,
        "broken_by_length_count": sum(1 for x in grains if x["broken_by_length"]),
        "broken_by_shape_count": sum(1 for x in grains if x["broken_by_shape"]),
        "short_whole_rescue_count": sum(1 for x in grains if x["short_whole_ok"]),
        "broken_total_count": sum(1 for x in grains if x["broken"]),
    }
    return grains, meta


def _category_from_flags(grain: dict[str, Any]) -> str:
    if grain["broken"] and grain["color_defect"]:
        return "broken_and_color"
    if grain["broken"]:
        return "broken"
    if grain["color_defect"]:
        return "color_defect"
    return "ok"


def grain_quality_category(grain: dict[str, Any]) -> str:
    return grain.get("category") or _category_from_flags(grain)


def summarize_grain_quality(
    grains: list[dict[str, Any]],
    length_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    counts = {key: 0 for key in QUALITY_COLORS_BGR}
    for grain in grains:
        counts[grain_quality_category(grain)] += 1
    scanned = len(grains)
    summary: dict[str, Any] = {
        "grains_scanned": scanned,
        "ok": counts["ok"],
        "broken": counts["broken"],
        "color_defect": counts["color_defect"],
        "broken_and_color": counts["broken_and_color"],
        "dark_grains": counts["color_defect"] + counts["broken_and_color"],
    }
    if length_meta:
        summary.update(length_meta)
    return summary


def stitch_actual_vs_annotated(
    original_bgr: np.ndarray,
    annotated_bgr: np.ndarray,
) -> np.ndarray:
    h = max(original_bgr.shape[0], annotated_bgr.shape[0])

    def _pad_to_height(img: np.ndarray) -> np.ndarray:
        if img.shape[0] == h:
            return img
        pad = h - img.shape[0]
        return cv.copyMakeBorder(img, 0, pad, 0, 0, cv.BORDER_CONSTANT, value=(0, 0, 0))

    left = _pad_to_height(original_bgr)
    right = _pad_to_height(annotated_bgr)
    return np.hstack([left, right])


def save_grains_detail_csv(grains: list[dict[str, Any]], path: Path) -> None:
    if not grains:
        return
    fieldnames = [
        "label",
        "length_mm",
        "width_mm",
        "solidity",
        "diameter_mm",
        "reference_avg_length_mm",
        "length_cutoff_mm",
        "broken_by_length",
        "short_whole_ok",
        "broken_by_shape",
        "broken",
        "color_defect",
        "category",
        "max_grayscale",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(grains)


def save_verify_length_rule_txt(
    path: Path,
    length_meta: dict[str, Any],
    grain_quality: dict[str, Any],
) -> None:
    text = (
        f"reference_avg_length_mm={length_meta.get('reference_avg_length_mm')}; "
        f"length_cutoff_mm={length_meta.get('length_cutoff_mm')}; "
        f"broken_total={length_meta.get('broken_total_count')}; "
        f"broken_by_length={length_meta.get('broken_by_length_count')}; "
        f"broken_by_shape={length_meta.get('broken_by_shape_count')}; "
        f"short_whole_rescues={length_meta.get('short_whole_rescue_count')}; "
        f"ok={grain_quality.get('ok')}; "
        f"broken_annotated={grain_quality.get('broken')}"
    )
    path.write_text(text + "\n", encoding="utf-8")


def _draw_legend(panel: np.ndarray, quality: dict[str, int]) -> None:
    entries = [
        ("OK", QUALITY_COLORS_BGR["ok"], quality.get("ok", 0)),
        ("Broken rice", QUALITY_COLORS_BGR["broken"], quality.get("broken", 0)),
        (
            "Color defect",
            QUALITY_COLORS_BGR["color_defect"],
            quality.get("color_defect", 0),
        ),
        (
            "Broken + color",
            QUALITY_COLORS_BGR["broken_and_color"],
            quality.get("broken_and_color", 0),
        ),
    ]
    x0, y0 = 16, 28
    line_h = 28
    cv.rectangle(panel, (8, 8), (340, 8 + line_h * len(entries) + 16), (0, 0, 0), -1)
    cv.rectangle(panel, (8, 8), (340, 8 + line_h * len(entries) + 16), (255, 255, 255), 1)
    for i, (text, color, count) in enumerate(entries):
        y = y0 + i * line_h
        cv.rectangle(panel, (16, y - 14), (36, y + 6), color, -1)
        cv.putText(
            panel,
            f"{text}: {count}",
            (44, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )


def render_grain_quality_image(
    image_bgr: np.ndarray,
    labels: np.ndarray,
    grains: list[dict[str, Any]],
    *,
    quality_summary: dict[str, int],
    fill_alpha: float = 0.45,
) -> np.ndarray:
    """Overlay color by quality: broken vs color defect vs both vs OK."""
    if not grains:
        return image_bgr.copy()

    base = image_bgr.copy()
    tint = np.zeros_like(image_bgr)
    for grain in grains:
        mask = labels == grain["label"]
        category = grain_quality_category(grain)
        tint[mask] = QUALITY_COLORS_BGR[category]

    blended = cv.addWeighted(tint, fill_alpha, base, 1.0 - fill_alpha, 0)

    for grain in grains:
        mask_uint8 = ((labels == grain["label"]).astype(np.uint8)) * 255
        contours, _ = cv.findContours(
            mask_uint8, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        color = QUALITY_COLORS_BGR[grain_quality_category(grain)]
        cv.drawContours(blended, contours, -1, color, 2)

    _draw_legend(blended, quality_summary)
    return blended


def _wrap_report_lines(text: str, max_chars: int = 72) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        if len(raw) <= max_chars:
            lines.append(raw)
            continue
        words = raw.split()
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if len(trial) <= max_chars:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines


def create_final_report_card(
    annotated_bgr: np.ndarray,
    report_text: str,
    *,
    max_width: int = 1400,
    line_height: int = 22,
) -> np.ndarray:
    """Stack annotated image and text summary into one export image."""
    h, w = annotated_bgr.shape[:2]
    scale = min(1.0, max_width / w)
    if scale < 1.0:
        annotated_bgr = cv.resize(
            annotated_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv.INTER_AREA,
        )

    text_lines = _wrap_report_lines(report_text)
    text_h = 24 + line_height * len(text_lines)
    card = np.full(
        (annotated_bgr.shape[0] + text_h, annotated_bgr.shape[1], 3),
        255,
        dtype=np.uint8,
    )
    card[: annotated_bgr.shape[0], :] = annotated_bgr
    y = annotated_bgr.shape[0] + 20
    for line in text_lines:
        cv.putText(
            card,
            line,
            (12, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv.LINE_AA,
        )
        y += line_height
    return card


def analyze_rice_sample(
    clear_img,
    *,
    pixel_mm: float,
    broken_mm: float,
    broken_relative: float,
    min_pixel_area: int = 30,
    watershed_min_distance: int = 22,
) -> dict[str, Any]:
    diameters_mm, labels = water_shed(
        clear_img,
        pixel_mm,
        min_pixel_area=min_pixel_area,
        min_distance=watershed_min_distance,
    )
    count = len(diameters_mm)
    if count == 0:
        return {
            "total_grain_count": 0,
            "diameters_mm": [],
            "labels": labels,
            "size_mm": None,
            "broken_absolute": None,
            "broken_relative": None,
            "calibration_warning": (
                "No grains detected; check threshold and noise settings."
            ),
        }

    arr = np.array(diameters_mm, dtype=float)
    median_mm = float(np.median(arr))
    relative_threshold = broken_relative * median_mm
    abs_broken = int(np.sum(arr < broken_mm))
    rel_broken = int(np.sum(arr < relative_threshold))

    calibration_warning = None
    if median_mm < 0.5 * broken_mm:
        calibration_warning = (
            "Median grain size is far below broken_mm; PIXEL_MM may be uncalibrated. "
            "Use broken_relative for uncalibrated images, or measure mm/pixel with a scale."
        )

    return {
        "total_grain_count": count,
        "diameters_mm": diameters_mm,
        "labels": labels,
        "size_mm": {
            "min": round(float(arr.min()), 3),
            "max": round(float(arr.max()), 3),
            "mean": round(float(arr.mean()), 3),
            "median": round(median_mm, 3),
        },
        "broken_absolute": {
            "threshold_mm": broken_mm,
            "count": abs_broken,
            "percent": round(100 * abs_broken / count, 1),
        },
        "broken_relative": {
            "fraction_of_median": broken_relative,
            "threshold_mm": round(relative_threshold, 3),
            "count": rel_broken,
            "percent": round(100 * rel_broken / count, 1),
        },
        "calibration_warning": calibration_warning,
    }


def build_report(
    image_path: str | Path,
    analysis: dict[str, Any],
    parameters: dict[str, Any],
    color_summary: dict[str, int] | None = None,
) -> dict[str, Any]:
    objectives_status = {
        "objective_1_count": analysis["total_grain_count"] > 0,
        "objective_2_broken": analysis.get("broken_absolute") is not None,
        "objective_3_sizes": analysis.get("size_mm") is not None,
        "objective_4_color": color_summary is not None
        and color_summary.get("grains_scanned", 0) > 0,
    }
    return {
        "image": str(image_path),
        "parameters": parameters,
        "total_grain_count": analysis["total_grain_count"],
        "size_mm": analysis.get("size_mm"),
        "broken_absolute": analysis.get("broken_absolute"),
        "broken_relative": analysis.get("broken_relative"),
        "calibration_warning": analysis.get("calibration_warning"),
        "color_summary": color_summary,
        "grain_quality": color_summary,
        "objectives_status": objectives_status,
        "diameters_mm": analysis.get("diameters_mm", []),
        "labels": analysis.get("labels"),
        "report_image": None,
        "report_annotated_image": None,
        "length_broken": analysis.get("length_broken"),
        "length_stats_mm": analysis.get("length_stats_mm"),
        "verify_comparison_image": None,
        "grains_detail_csv": None,
    }


def format_rice_report(report: dict[str, Any]) -> str:
    lines = [
        "=== RiceInspect Final Report ===",
        f"Image: {report['image']}",
        "",
        "Parameters",
    ]
    for key, val in report["parameters"].items():
        lines.append(f"  {key}={val}")

    lines.append("")
    lines.append(f"Grain count: {report['total_grain_count']}")

    size = report.get("size_mm")
    if size:
        lines.extend(
            [
                "",
                "Size (equivalent diameter, mm)",
                f"  min / median / mean / max: {size['min']} / {size['median']} / "
                f"{size['mean']} / {size['max']}",
            ]
        )

    ls = report.get("length_stats_mm")
    if ls:
        lines.extend(
            [
                "",
                "Length (major axis, mm)",
                f"  min / median / mean / max: {ls['min']} / {ls['median']} / "
                f"{ls['mean']} / {ls['max']}",
            ]
        )

    lb = report.get("length_broken")
    if lb and lb.get("reference_avg_length_mm"):
        lines.extend(
            [
                "",
                "Broken rice (length rule, primary)",
                f"  near-max cohort avg length: {lb['reference_avg_length_mm']} mm",
                f"  broken if length <= {lb['length_cutoff_mm']} mm "
                f"({lb.get('broken_length_fraction', 0.5)} x ref)",
                f"  broken total: {lb.get('broken_total_count', 0)}",
                f"  by length: {lb.get('broken_by_length_count', 0)}; "
                f"by chipped shape: {lb.get('broken_by_shape_count', 0)}; "
                f"short-whole rescues: {lb.get('short_whole_rescue_count', 0)}",
            ]
        )

    ba = report.get("broken_absolute")
    if ba:
        lines.append("")
        lines.append(
            f"Broken rice (legacy diameter, < {ba['threshold_mm']} mm): "
            f"{ba['count']} ({ba['percent']}%)"
        )

    br = report.get("broken_relative")
    if br:
        lines.append(
            f"Broken rice (legacy relative diameter): "
            f"{br['count']} ({br['percent']}%)"
        )

    if report.get("calibration_warning"):
        lines.extend(["", f"Calibration: WARNING — {report['calibration_warning']}"])

    if report.get("output_dir"):
        lines.extend(
            [
                "",
                "Transition images saved to:",
                f"  {report['output_dir']}",
            ]
        )
        for path in report.get("transition_images") or []:
            lines.append(f"  {Path(path).name}")

    gq = report.get("grain_quality") or report.get("color_summary")
    if gq:
        lines.extend(
            [
                "",
                "Grain quality (color-coded on report image)",
                f"  grains scanned: {gq.get('grains_scanned', 0)}",
                f"  OK (green): {gq.get('ok', 0)}",
                f"  broken (red): {gq.get('broken', 0)}",
                f"  color defect (orange): {gq.get('color_defect', 0)}",
                f"  broken + color (magenta): {gq.get('broken_and_color', 0)}",
            ]
        )

    if report.get("report_annotated_image"):
        lines.extend(
            [
                "",
                "Report images:",
                f"  annotated: {report['report_annotated_image']}",
            ]
        )
    if report.get("report_image"):
        lines.append(f"  full card: {report['report_image']}")
    if report.get("verify_comparison_image"):
        lines.append(f"  actual vs annotated: {report['verify_comparison_image']}")
    if report.get("grains_detail_csv"):
        lines.append(f"  grains CSV: {report['grains_detail_csv']}")

    obj = report.get("objectives_status", {})
    lines.extend(
        [
            "",
            "Objectives:",
            f"  [1 count] {'OK' if obj.get('objective_1_count') else 'FAIL'}",
            f"  [2 broken metrics] {'OK' if obj.get('objective_2_broken') else 'FAIL'}",
            f"  [3 per-grain sizes] {'OK' if obj.get('objective_3_sizes') else 'FAIL'}",
            f"  [4 color summary] {'OK' if obj.get('objective_4_color') else 'FAIL'}",
            "=== End Report ===",
        ]
    )
    return "\n".join(lines)


def print_rice_report(report: dict[str, Any]) -> None:
    print(format_rice_report(report))


def run_full_inspection(
    image_path: str | Path,
    *,
    threshold: int = 100,
    noise_kernel: int = 2,
    morph_iterations: int = 8,
    pixel_mm: float = 0.10,
    broken_mm: float = 3.0,
    broken_relative: float = 0.65,
    min_pixel_area: int = 30,
    watershed_min_distance: int = 22,
    dark_grain_max: int = 140,
    auto_rotate: bool = True,
    output_dir: str | Path | None = None,
    near_max_fraction: float = 0.85,
    broken_length_fraction: float = 0.5,
    min_whole_length_mm: float = 2.0,
    max_fragment_length_mm: float = 3.2,
    min_solidity_whole: float = 0.92,
    min_solidity_broken: float = 0.88,
) -> dict[str, Any]:
    parameters = {
        "threshold": threshold,
        "noise_kernel": noise_kernel,
        "morph_iterations": morph_iterations,
        "pixel_mm": pixel_mm,
        "broken_mm": broken_mm,
        "broken_relative": broken_relative,
        "min_pixel_area": min_pixel_area,
        "watershed_min_distance": watershed_min_distance,
        "dark_grain_max": dark_grain_max,
        "auto_rotate": auto_rotate,
        "near_max_fraction": near_max_fraction,
        "broken_length_fraction": broken_length_fraction,
        "min_whole_length_mm": min_whole_length_mm,
        "max_fragment_length_mm": max_fragment_length_mm,
        "min_solidity_whole": min_solidity_whole,
        "min_solidity_broken": min_solidity_broken,
    }
    src = read_image(image_path, auto_rotate=auto_rotate)
    if src is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    clear_img = preprocess_image(
        src,
        threshold=threshold,
        noise_kernel=noise_kernel,
        morph_iterations=morph_iterations,
    )
    analysis = analyze_rice_sample(
        clear_img,
        pixel_mm=pixel_mm,
        broken_mm=broken_mm,
        broken_relative=broken_relative,
        min_pixel_area=min_pixel_area,
        watershed_min_distance=watershed_min_distance,
    )
    labels = analysis.get("labels")
    length_meta: dict[str, Any] = {}
    grains: list[dict[str, Any]] = []
    if labels is not None:
        grains, length_meta = classify_labeled_grains(
            src,
            labels,
            pixel_mm=pixel_mm,
            broken_mm=broken_mm,
            broken_relative=broken_relative,
            min_pixel_area=min_pixel_area,
            dark_grain_max=dark_grain_max,
            near_max_fraction=near_max_fraction,
            broken_length_fraction=broken_length_fraction,
            min_whole_length_mm=min_whole_length_mm,
            max_fragment_length_mm=max_fragment_length_mm,
            min_solidity_whole=min_solidity_whole,
            min_solidity_broken=min_solidity_broken,
        )

    if grains:
        length_arr = np.array([g["length_mm"] for g in grains], dtype=float)
        analysis["length_stats_mm"] = {
            "min": round(float(length_arr.min()), 3),
            "max": round(float(length_arr.max()), 3),
            "mean": round(float(length_arr.mean()), 3),
            "median": round(float(np.median(length_arr)), 3),
        }
        count = len(grains)
        analysis["length_broken"] = {
            **length_meta,
            "broken_total_percent": round(
                100 * length_meta.get("broken_total_count", 0) / count, 1
            ),
        }
        analysis["broken_absolute"] = {
            "threshold_mm": length_meta.get("length_cutoff_mm"),
            "count": length_meta.get("broken_total_count", 0),
            "percent": analysis["length_broken"]["broken_total_percent"],
        }

    color_summary = (
        summarize_grain_quality(grains, length_meta)
        if grains
        else summarize_grain_colors(
            src,
            clear_img,
            dark_grain_max=dark_grain_max,
            min_contour_area=min_pixel_area,
        )
    )
    report = build_report(image_path, analysis, parameters, color_summary)
    report["grain_quality"] = color_summary
    report["length_broken"] = analysis.get("length_broken")
    report["length_stats_mm"] = analysis.get("length_stats_mm")

    if output_dir is not None:
        stages = compute_pipeline_stages(
            src,
            threshold=threshold,
            noise_kernel=noise_kernel,
            morph_iterations=morph_iterations,
            pixel_mm=pixel_mm,
            min_pixel_area=min_pixel_area,
            watershed_min_distance=watershed_min_distance,
        )
        saved = save_transition_images(stages, output_dir)

        if grains and labels is not None:
            annotated = render_grain_quality_image(
                src,
                labels,
                grains,
                quality_summary=color_summary,
            )
            ann_path = Path(output_dir) / "08_final_report_annotated.png"
            cv.imwrite(str(ann_path), annotated)
            saved.append(ann_path)
            report["report_annotated_image"] = str(ann_path.resolve())

            compare = stitch_actual_vs_annotated(stages["01_original"], annotated)
            compare_path = Path(output_dir) / "10_verify_actual_vs_annotated.png"
            cv.imwrite(str(compare_path), compare)
            saved.append(compare_path)
            report["verify_comparison_image"] = str(compare_path.resolve())

            csv_path = Path(output_dir) / "grains_detail.csv"
            save_grains_detail_csv(grains, csv_path)
            saved.append(csv_path)
            report["grains_detail_csv"] = str(csv_path.resolve())

            verify_txt = Path(output_dir) / "verify_length_rule.txt"
            save_verify_length_rule_txt(verify_txt, length_meta, color_summary)
            saved.append(verify_txt)

            card_path = Path(output_dir) / "09_final_report_card.png"
            card = create_final_report_card(
                annotated,
                format_rice_report(report),
            )
            cv.imwrite(str(card_path), card)
            saved.append(card_path)
            report["report_image"] = str(card_path.resolve())

        report["output_dir"] = str(Path(output_dir).resolve())
        report["transition_images"] = [str(p.resolve()) for p in saved]
    else:
        report["output_dir"] = None
        report["transition_images"] = []

    return report


def riceInspect(
    img,
    brokenRiceSize,
    noise,
    pixel,
    *,
    threshold: int = 100,
    morph_iterations: int = 8,
    broken_relative: float = 0.65,
    min_pixel_area: int = 30,
    watershed_min_distance: int = 22,
    auto_rotate: bool = True,
    verbose: bool = False,
):
    """path, broken mm, noise kernel, pixel mm."""
    report = run_full_inspection(
        img,
        threshold=threshold,
        noise_kernel=noise,
        morph_iterations=morph_iterations,
        pixel_mm=pixel,
        broken_mm=brokenRiceSize,
        broken_relative=broken_relative,
        min_pixel_area=min_pixel_area,
        watershed_min_distance=watershed_min_distance,
        auto_rotate=auto_rotate,
    )
    print_rice_report(report)
    if verbose and report["diameters_mm"]:
        for i, d in enumerate(report["diameters_mm"], start=1):
            print(f"  grain {i}: {d} mm")
    return report


def _rice_inspect_param_order_ok() -> bool:
    params = list(inspect.signature(riceInspect).parameters.keys())
    return len(params) >= 3 and params[1] == "brokenRiceSize" and params[2] == "noise"


def verify_pipeline(
    image_path: str | Path,
    *,
    threshold: int = 100,
    noise_kernel: int = 2,
    morph_iterations: int = 8,
    pixel_mm: float = 0.10,
    broken_mm: float = 3.0,
    broken_relative: float = 0.65,
    min_pixel_area: int = 30,
    watershed_min_distance: int = 22,
    min_grain_count: int = 40,
    auto_rotate: bool = True,
    near_max_fraction: float = 0.85,
    broken_length_fraction: float = 0.5,
    min_whole_length_mm: float = 2.0,
    max_fragment_length_mm: float = 3.2,
    min_solidity_whole: float = 0.92,
    min_solidity_broken: float = 0.88,
    dark_grain_max: int = 140,
) -> None:
    assert _rice_inspect_param_order_ok(), (
        "riceInspect parameter order regressed; expected (img, brokenRiceSize, noise, pixel)"
    )

    src = read_image(image_path, auto_rotate=auto_rotate)
    assert src is not None, "Image failed to load; check img_path"

    clear = preprocess_image(
        src,
        threshold=threshold,
        noise_kernel=noise_kernel,
        morph_iterations=morph_iterations,
    )
    assert int(np.sum(clear > 0)) > 0, (
        "No foreground after preprocess; lower THRESHOLD or reduce MORPH_ITERATIONS"
    )

    ws_areas, _ = water_shed(
        clear,
        pixel_mm,
        min_pixel_area=min_pixel_area,
        min_distance=watershed_min_distance,
    )
    _, labels = water_shed(
        clear,
        pixel_mm,
        min_pixel_area=min_pixel_area,
        min_distance=watershed_min_distance,
    )
    grains, length_meta = classify_labeled_grains(
        src,
        labels,
        pixel_mm=pixel_mm,
        broken_mm=broken_mm,
        broken_relative=broken_relative,
        min_pixel_area=min_pixel_area,
        dark_grain_max=dark_grain_max,
        near_max_fraction=near_max_fraction,
        broken_length_fraction=broken_length_fraction,
        min_whole_length_mm=min_whole_length_mm,
        max_fragment_length_mm=max_fragment_length_mm,
        min_solidity_whole=min_solidity_whole,
        min_solidity_broken=min_solidity_broken,
    )
    assert len(ws_areas) == len(grains), (
        "watershed and classify_labeled_grains counts differ"
    )
    assert len(grains) >= min_grain_count, (
        f"Grain count {len(grains)} < {min_grain_count}; "
        "check THRESHOLD, NOISE_KERNEL, and parameter order on riceInspect()"
    )
    assert length_meta.get("reference_avg_length_mm", 0) > 0, (
        "reference_avg_length_mm must be positive for length-based broken rule"
    )

    dummy = np.zeros((20, 20, 3), dtype=np.uint8)
    cnt = np.array([[[5, 5]], [[15, 5]], [[15, 15]], [[5, 15]]], dtype=np.int32)
    mn, mx = check_pixel_color_inside_contour(dummy, cnt)
    assert isinstance(mn, int) and isinstance(mx, int), "color helper must return two ints"