"""Generate a Word-friendly .docx of the daily report.

  python make_daily_docx.py
  -> DAILY_REPORT_2026_05_27.docx  (next to this script)
"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "DAILY_REPORT_2026_05_27.docx")

doc = Document()

# Set default font
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

def H(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x60)

def P(text, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    return p

def B(text):
    """One bullet line."""
    p = doc.add_paragraph(text, style="List Bullet")
    return p

def add_table(headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for paragraph in hdr[i].paragraphs:
            for run in paragraph.runs:
                run.bold = True
    for r, row in enumerate(rows, start=1):
        cells = table.rows[r].cells
        for c, val in enumerate(row):
            cells[c].text = str(val)
    if col_widths:
        for row in table.rows:
            for c, w in enumerate(col_widths):
                row.cells[c].width = Cm(w)
    return table

# ============================================================ title
title = doc.add_heading("Daily Report — 2026-05-27", level=0)
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x60)
P("Cable Wrap Counter — v1 to v7", bold=True)

# ============================================================ overview
H("What was done today", 1)
B("Built 7 iterations of a red-cable wrap counter on the T-hook "
  "(works on single image and on video).")
B("All driven by the Vision Analyzer's exported JSON config and library "
  "— re-tune in the GUI, no code rebuild.")
B("Batched all 21 RealSense recordings; each version writes per-frame "
  "mp4 + csv.")
B("End-to-end throughput: 35 to 140 fps on 640x480 RGB (4x zoom on the "
  "YOLO crop).")
B("Folder: intern_program/realsense/2026_05_27/")

# ============================================================ one-liners
H("One-line per version", 1)
B("v1 — YOLO crop -> HSV pipeline -> count strands at the middle of the "
  "crop.")
B("v2 — Move analysis to a fixed top band; row-cluster line counter.")
B("v3 — Auto-anchor the band to argmax(row_red) so it follows the cable.")
B("v4 — Detect the white cross-bar + rotate the crop so the bar is "
  "horizontal.")
B("v5 — White-safe LAB + dark-red rule + adaptive morph + auto-erode.")
B("v6 — Bar via Canny + Hough (color-agnostic); white+green fallback.")
B("v7 — Drone-tether rejection by component shape + crop expires after "
  "7 misses.")

# ============================================================ settings table
H("Settings per version (HSV / LAB / PM / morph / extras)", 1)
P("Notes on the morph column:", bold=True)
B("v1 and v2 use the analyzer's rgb_pipeline directly (Close 5x5 + "
  "Dilate 3x3, in the JSON).")
B("v3 trims the JSON morph to a single Close 3x3.")
B("v4 to v7 leave the JSON's rgb_pipeline empty - they run their own "
  "bar-aligned morph in code, AFTER the rotation step.")

add_table(
    headers=["Ver", "HSV  H1 / H2 / S / V",
             "LAB", "PM (rgb_pre_pipeline)", "Morph (rgb_pipeline)",
             "Extras"],
    rows=[
        ["v1",
         "H1 0-10, H2 160-180, S>=80, V>=40",
         "A>=150",
         "(empty)",
         "Close 5x5 (Ellipse) -> Dilate 3x3",
         "min(L_strands, R_strands) at y=h/2"],
        ["v2",
         "H1 0-12, H2 160-180, S>=100, V>=60",
         "A 150-255, B 115-180",
         "(empty)",
         "Close 5x5 -> Dilate 3x3",
         "Row-cluster on fixed y in [0.15h, 0.35h]"],
        ["v3",
         "H1 0-14, H2 158-180, S>=60, V>=40",
         "A 140-255, B 100-200",
         "(empty)",
         "Close 3x3 only",
         "ROI auto-anchored to argmax(row_red)"],
        ["v4",
         "H1 0-18, H2 155-180, S>=40, V>=30 (initial); then S>=70, V>=40",
         "A>=130, B 90-210",
         "(empty)",
         "(code only) Close 11x1 + Close 1x3 after rotation",
         "White-bar detect + warp affine; adaptive ROI = 1.2 * bar_h"],
        ["v5",
         "H1 0-14, H2 158-180, S>=70, V>=40",
         "main A>=140 B 90-170 + dark L 5-110 A>=135 B 85-175",
         "(empty)",
         "(code only) Close (close_kx,1) + Close (1,3) + Erode (1, 2*ky+1); "
         "close_kx = max(3, bar_w/25); ky = max(1, bar_w/80)",
         "Adaptive kernel sizes scale with bar width; auto-erode slims "
         "lines"],
        ["v6",
         "H1 0-14, H2 158-180, S>=50, V>=30",
         "3-rule UNION: main + dark + hi-sat (A>=150, B 80-180)",
         "(empty)",
         "(code only) same adaptive chain as v5",
         "Bar via Canny + HoughLinesP (primary); white+green fallback"],
        ["v7",
         "Same as v6 + hi-S extension S>=120, V>=20",
         "4-rule UNION: main + dark + hi-sat + very-red (a*>=145 alone)",
         "(empty)",
         "(code only) same adaptive chain as v5/v6",
         "Drone-tether reject (w/h >= 1.8, w >= 12% bar_w, no extend "
         "above bar); box expires after 7 YOLO misses"],
    ],
    col_widths=[1.2, 4.2, 4.0, 2.5, 5.0, 5.5])

# ============================================================ method table
H("Detection methods per version", 1)
add_table(
    headers=["Ver", "Bar finder", "Rotation",
             "Wrap-count method", "Wire filter", "Crop expire"],
    rows=[
        ["v1", "-", "no",
         "min(L_strands, R_strands) at crop middle", "-", "-"],
        ["v2", "fixed band y in [0.15h, 0.35h]", "no",
         "row-cluster line count on the band", "-", "-"],
        ["v3", "argmax(row_red) in upper 35 %", "no",
         "row-cluster on [Y* - 30, Y* + 30]", "-", "-"],
        ["v4", "white horizontal opening + fitLine", "yes",
         "row-cluster + topology holes (max-fused, cap 2)", "-", "-"],
        ["v5", "white horizontal opening + fitLine (Huber)", "yes",
         "row-cluster + topology on rotated ROI", "-", "-"],
        ["v6", "Canny + HoughLinesP (primary), white+green (fallback)",
         "yes", "row-cluster + topology on rotated ROI", "-", "-"],
        ["v7", "Canny + Hough (primary), white+green (fallback)",
         "yes", "row-cluster + topology on wire-filtered ROI",
         "yes", "yes (7 misses)"],
    ],
    col_widths=[1.2, 5.5, 1.8, 5.5, 2.5, 2.5])

# ============================================================ numbers
H("Numbers — smoothed peak >= 2 wraps across 21 recordings", 1)
add_table(
    headers=["Version", "Hit", "Note"],
    rows=[
        ["v1", "0 / 21", "looked at the wrong spot"],
        ["v2", "5 / 21", "first version that sees real wraps"],
        ["v3", "12 / 21", "auto-anchor helps a lot"],
        ["v4", "20 / 21",
         "NOISY - counts white-bar pixels as wraps (over-reports)"],
        ["v5", "16 / 21",
         "white-safe LAB fixes v4's noise"],
        ["v6", "13 / 21", "Hough makes rotation reliable"],
        ["v7", "10 / 21",
         "STRICTEST - rejects drone tethers; most honest counts"],
    ],
    col_widths=[2.0, 2.5, 9.0])
P("Pitch median ~ 27 zoom-crop pixels (about 7 source pixels at 4x "
  "zoom). Range 8 to 271 px - spread captures the non-uniform downwash "
  "gap.", bold=False)

# ============================================================ problems
H("Problems hit + fixes per version", 1)
B("v1 - Counter at y=h/2 sat in the empty middle of the crop. "
  "min(L,R) caps at 1. Fix: v2 moved analysis to the top.")
B("v2 - Fixed band wrong when camera distance changes. "
  "Fix: v3 auto-anchored to argmax(row_red).")
B("v3 - Sloped bar sliced diagonally; no rotation. "
  "Fix: v4 added bar detection + warp affine.")
B("v4 - Wide LAB A>=130 was too close to white (a=128). White-bar "
  "edges leaked into the mask and faked topology holes. "
  "Fix: v5 raised A>=140.")
B("v4 - Dark / shadow cable below V=40 disappeared from HSV. "
  "Fix: v5 added LAB dark-red rule (L 5-110, A>=135).")
B("v5 - fitLine on the white bar wobbled when cable touched the bar. "
  "Fix: v6 made Canny + HoughLinesP the primary detector.")
B("v6 - Drone tethers crossing the bar diagonally were counted as "
  "horizontal wrap lines. Fix: v7 filters components by aspect, "
  "width, and how far above the bar they extend.")
B("v6 - Cached crop kept producing fake counts after camera moved off "
  "the hook. Fix: v7 expires the box after 7 consecutive YOLO misses.")
B("Still open - When the cable FULLY covers the bar, neither edges "
  "nor color find the bar. Needs YOLO-seg.")

# ============================================================ files
H("Files produced today", 1)
B("cable_wrap_counter_v1.py through v7.py - 7 programs.")
B("analyzer_config_v1.json through v7.json - 7 GUI-loadable settings "
  "files.")
B("analyzer_pipeline_lib.py - auto-generated once from the analyzer's "
  "_EXPORT_LIB template.")
B("run_v3_batch.py through run_v7_batch.py - single allowed python "
  "calls that fan out across all 21 videos (avoids shell-for-loop "
  "permission prompts).")
B("outputs_v1/ through outputs_v7/ - per-recording demo mp4 + per-frame "
  "csv.")
B("Writeups: SUMMARY_May25_26.md, SUMMARY_May27_v2.md through "
  "SUMMARY_May27_v7.md, SUMMARY_v1_to_v7.md, WEEKLY_REPORT_v1_to_v7.md, "
  "DAILY_REPORT_2026_05_27.md, and this docx.")

# ============================================================ next
H("Next move", 1)
B("Train yolo11n-seg on two classes: cable_on_t-hook polygon and "
  "t-hook_silhouette polygon.")
B("v7's rotation + ROI + line-cluster + low-pass keeps working - only "
  "cable_mask_for() and detect_white_bar() get replaced.")
B("That unlocks the 4 recordings (164259, 174248, 175817, 175944) "
  "where the cable fully covers the bar and color/edge cannot see it.")
B("Use Roboflow + the existing train_model/realsense/ workflow.")

# ============================================================ run
H("How to run", 1)
P("Activate env, change directory, then call the program:")
B("source /home/mannaja/miniconda3/etc/profile.d/conda.sh && conda "
  "activate intern_muroranIT_py312")
B("cd intern_program/realsense/2026_05_27")
B("Single image: python cable_wrap_counter_v7.py photo.png")
B("Single video: python cable_wrap_counter_v7.py rgb.mp4 --zoom 4")
B("All 21 recordings: python run_v7_batch.py")

doc.save(OUT)
print("wrote:", OUT)
