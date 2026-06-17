# Summary — May 23 vs May 25

May 25 fixes the YOLO-crop visualisation (black thumbnails), adds a
true zoom-per-crop pipeline, rebuilds the per-detection flowchart row,
ships a new "Apply / Cancel" Settings dialog, and reaches RGB ↔ IR
parity for every YC view. All pipeline / morph / branch logic is
unchanged from May 23 — only the layout, views, and Settings UX
changed.

## Cosmetic identity

| Item         | May 23                                   | May 25                                   |
|--------------|------------------------------------------|------------------------------------------|
| Window title | `Vision Analyzer (23 May)`               | `Vision Analyzer (25 May)`               |
| Prefs file   | `.vision_analyzer_2026_05_23_prefs.json` | `.vision_analyzer_2026_05_25_prefs.json` |
| Folder       | `vision_analyzer/2026_05_23/`            | `vision_analyzer/2026_05_25/`            |

## 1. Black-thumbnail root cause — found and fixed

The flowchart update loop reads from a `views` dict (line 2968), not
from `view_lookup`. The `views` dict was hand-built with a fixed set
of named entries (`rgb_raw`, `rgb_hsv_full`, …) — every YC view
(`rgb_yc_image`, `rgb_yc_raw_<i>`, etc.) was published to
`view_lookup` and never reached `views`, so every YC tile in the
flowchart fell through to `_blank` (all-zeros = black).

**Fix** in [processing_mixin.py:2934-2950](processing_mixin.py#L2934-L2950):
right before the flowchart update loop, every `view_lookup` key not
already in `views` is copied across (with 2D → 3-channel BGR
promotion). YC tiles now render with their real RGB content.

**`_put` also patched** in [vision_analyzer.py:3288-3309](vision_analyzer.py#L3288-L3309):
2D / 1-channel grayscale views (masks, IR threshold) are promoted to
3-channel BGR before `cvtColor(BGR2RGB)`. Previously the BGR2RGB call
silently failed on grayscale and Tk fell back to a black image.

## 2. Focus mode — no union crop, no in-between pixels

May 23 built a UNION crop of all detection boxes — when YOLO found
drone + t-hook far apart, HSV / PM / morph saw the gap between them.

May 25 builds a **frame-sized BLACK CANVAS** with each detection's
box pasted at its ORIGINAL location ([processing_mixin.py:1078-1098](processing_mixin.py#L1078-L1098)):

- `work_rgb` stays at the source frame size
- Each detection area carries the source pixels
- BETWEEN detections is true black → HSV (0, 0, 0) → no false
  contribution to any threshold
- Stage 1 → Stage 2 chain: Stage 2's YOLO runs on the canvas, so it
  only sees content inside Stage 1's detection regions

## 3. Per-crop zoom — actually visible now

Zoom is applied PER DETECTION (not on the whole canvas). Each crop's
HSV / PM / mask views are computed at the zoomed resolution:

| View                        | What it shows                                |
|-----------------------------|----------------------------------------------|
| `<prefix>_raw_<i>`          | Original-box-size crop                       |
| `<prefix>_crop_<i>`         | Zoomed crop (raw × zoom %)                   |
| `<prefix>_hsv_<i>`          | HSV of zoomed crop                           |
| `<prefix>_pm_<i>`           | PM pipeline applied to zoomed crop           |
| `<prefix>_mask_<i>`         | Detection mask cropped at this box           |
| `<prefix>_morph_<i>`        | Post-morph result cropped at this box        |
| `<prefix>_final_<i>`        | Raw zoomed crop + mask overlay (red blend)   |

Smoke-tested at 400 % zoom — for a 60 × 108 detection box, `crop`
becomes 240 × 432 (4 ×), and `hsv` / `pm` / `final` all sit at the
zoomed resolution. The flowchart tile downsizes for display; the
underlying view is full-resolution when opened via click-to-zoom.

Prefixes: `rgb_yc`, `rgb_yc2`, `ir_yc`, `ir_yc2`, and
`up_<branch>_yc` / `up_<branch>_yc2`.

## 4. Final YC thumbnail (raw + mask overlay)

A new per-detection `<prefix>_final_<i>` view shows the raw ZOOMED
crop in the background with the final morph mask painted on top in
red (50 / 50 blend). Sized at the zoomed resolution so the per-crop
detail is visible.

Implemented for main RGB / IR and for branches — see
[processing_mixin.py:1862-1888](processing_mixin.py#L1862-L1888) (branches)
and [processing_mixin.py:2227-2245](processing_mixin.py#L2227-L2245) (main).

## 5. Flowchart layout — YC crop comes BEFORE HSV

Main RGB row 0 now reads:
```
1 Input → 2 YC1 crop → 3 HSV colour → 4 Hue+cmap → 5 Sat+cmap → 6 Val+cmap → 3r HSV raw → YOLO
```

IR row 0:
```
17 IR input → 18 Grayscale → 19 YC1 crop → 20 CLAHE → 21 BG sub → 22 Threshold → 23 Pre-pipeline → YOLO
```

YC2 sits on the post-PM row at cols 0-1 (BEFORE m1 / m2 / hsv_mask).

Per-detection band sits below the post-pipeline row, **6 tiles per
row**:
```
raw → hsv → pm → mask → morph → final
```

YC nodes are CONDITIONAL — only added when the stage is enabled. No
black placeholder tiles when YC is off.

## 6. Stage 1 → Stage 2 sequential chaining (verified)

Both `main_*_yc2["yolo_crop_base_view"]` initialize to `"auto"`,
which routes YOLO to Stage 1's PM output. Verified by tracing every
`_run_yolo_for` call:

```
src='rgb_raw'                classes=frozenset({1})   ← Stage 1 (t-hook)
src='_yc2_main_rgb_pm'       classes=frozenset({0})   ← Stage 2 (drone on Stage 1's output)
```

Stage 2 NEVER reads from raw when `base_view == "auto"`. If you see
"child class detected outside parent class", that's a YOLO model
false-positive inside the visible parent region, not a routing bug.

## 7. RGB ↔ IR parity (now complete)

| View                                  | RGB main | IR main | RGB branch | IR branch |
|---------------------------------------|----------|---------|------------|-----------|
| `yc_image` / `yc2_image`              | ✓        | ✓       | ✓          | ✓         |
| `yc_focus` / `yc2_input`              | ✓        | ✓       | n / a      | n / a     |
| `yc_raw_<i>`                          | ✓        | ✓       | ✓          | ✓ (added) |
| `yc_crop_<i>` (zoomed)                | ✓        | ✓       | ✓ (added)  | ✓ (added) |
| `yc_hsv_<i>` / `yc_pm_<i>`            | ✓        | ✓       | ✓          | ✓         |
| `yc_mask_<i>` / `yc_morph_<i>`        | ✓        | ✓       | ✓          | ✓         |
| `yc_final_<i>`                        | ✓        | ✓       | ✓          | ✓         |

## 8. Number-input UX — Enter / FocusOut commit

The `_adj_row` helper (YC zoom / scale / pad) and a new
[`_deferred_int_entry`](vision_analyzer.py#L3288-L3325) method on
`VideoAnalyzer` create entries with a **draft StringVar**. The real
IntVar only updates on `<Return>`, `<KP_Enter>`, or `<FocusOut>`.

Before: typing "4" while aiming for "400" clamped instantly to the
slider's min (25) — impossible to retype.
After: type "400", press Enter, value commits cleanly.

## 9. Settings dialog — shadow vars + Apply / Cancel / dirty-prompt

[`_open_settings_window`](vision_analyzer.py#L2050-L2347) rebuilt with
a snapshot-and-Apply workflow. Every widget binds to a SHADOW Tk
variable. The real app vars only update when Apply is pressed.

| Button / Action | Behavior                                                                  |
|-----------------|---------------------------------------------------------------------------|
| **Apply**       | Copies shadow → real, persists folder / yolo paths, keeps window open     |
| **Apply & Close** | Same as Apply, then closes                                              |
| **Cancel**      | Closes immediately, discards all shadow changes                           |
| **WM close (X)** | If any shadow ≠ real, prompts "Apply changes? — Yes / No / Cancel"      |

Folder pickers ("Video folder", "Recordings", "Screenshots") and the
YOLO-model picker route to shadow vars too — Browse → pick → preview
in the dialog, but nothing persists until Apply.

Smoke-tested:
```
orig set_steps_row = 7
after type 11 + Return: draft=11, real=7      ← shadow committed, real unchanged
after Apply:            real=11               ← Apply copied shadow → real
after type  8 + Return: draft=8,  real=11     ← shadow updated, real still 11
after Cancel:           real=11 (NOT 8)       ← Cancel discarded
```

## File-level diff

| File                       | May 23 → May 25                                                                                         |
|----------------------------|---------------------------------------------------------------------------------------------------------|
| `processing_mixin.py`      | view_lookup → views merge before flowchart update; focus-mode canvas (no union); per-det `crop` / `hsv` / `pm` / `mask` / `morph` / `final` views; IR branch + branch-crop parity fixes |
| `flowchart_mixin.py`       | YC1 tile moved to col 1 (before HSV); per-det rows extended to 6 tiles; renderer mappings for `_yc_final_<i>` and friends |
| `vision_analyzer.py`       | `_put` 2D-input handling; `_deferred_int_entry` helper; Settings dialog rebuilt with shadow/Apply workflow; title + prefs bumped to 25 May |
| `user_pipelines_mixin.py`  | `_adj_row` uses deferred-commit Entry; YC panel hints updated                                           |
| `config.py`, `config_io_mixin.py`, `export_mixin.py`, `pipeline_ui_mixin.py`, `build_examples.py`, `edge_cases.py`, `stress_test.py` | unchanged from May 23 |

## In short

May 25 is the YOLO-crop completeness pass:

- YC thumbnails actually render (views merged into the right dict; 1-channel handling)
- Focus mode never drags "between" pixels into HSV (frame-sized canvas, no union)
- Zoom now visibly applies per detection — `_crop_<i>` view exposes the bigger pixels
- Each detection gets a 6-tile row: raw → hsv → pm → mask → morph → final
- The "final" tile shows the raw zoomed crop with the mask painted in red
- Stage 1 → Stage 2 is provably sequential (Stage 2 YOLO sees Stage 1's canvas)
- IR has the same views, the same chaining, and the same flowchart layout as RGB
- Numeric inputs no longer clamp mid-keystroke
- Settings has Apply / Cancel and prompts before discarding edits
