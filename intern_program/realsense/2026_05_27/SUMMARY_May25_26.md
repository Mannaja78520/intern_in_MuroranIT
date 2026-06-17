# Summary — May 25 / 26 / 27: red cable wrap counter on T-hook

## What was built

A standalone program that, **per still image OR video frame**, decides
how many times the red cable is wrapped around the muroranIT T-hook
(0, 1, or 2 wraps). The program is driven by an analyzer-saved JSON
config so the GUI tuning carries over without rewrites.

Final files in [intern_program/realsense/2026_05_27/](.):

| file | role |
|---|---|
| `cable_wrap_counter.py` | main program (image or video) |
| `analyzer_config.json` | analyzer-saved JSON config (HSV/LAB/morph tuned) |
| `analyzer_pipeline_lib.py` | **auto-generated** on first run from `vision_analyzer/2026_05_26/export_mixin._EXPORT_LIB` — no GUI export step required |
| `outputs/` | demo videos + CSVs for all 21 recordings |

## Pipeline

```
   per frame
        ↓
    YOLO drone_t_hook.pt → T-hook bounding box
        ↓                    (drone optional; EMA α=0.4 stabilises the box
        ↓                     frame-to-frame so the crop does not jitter;
        ↓                     last-good fallback when YOLO drops the hook)
    crop + 4× upscale
        ↓
    Vision Analyzer export-lib Pipeline   ← reads analyzer_config.json
        ↓     (HSV ∪ LAB red rule + Close 5×5 + Dilate 3×3 morph chain)
    binary cable mask
        ↓
    two parallel counters
        M_side  = min( strands seen on LEFT of hook, strands on RIGHT )
        M_topo  = enclosed closed-loops in the cable mask
                  (filtered: area ≥ 0.06 % of crop, centroid inside
                   central 80 %; this kills false positives from
                   background tape touching the edges)
        ↓
    consensus = max(M_side, M_topo)         capped at 2 wraps
                                            (rig design max)
        ↓
    time-series low-pass:
        median(window 7)  →  EMA(α 0.4)     = wraps_smoothed
```

Why **max** instead of min: at 4× zoom after morph close, the two
strands of a double-wrap fuse into one thick strand at the L/R margins
(so `M_side` caps at 1 even on a true double wrap). But the loops the
cable forms above + below the bar stay topologically separate, so
`M_topo` catches the second wrap. `M_side` still matters for partial
wraps that have not closed a topology yet.

Why cap at 2: the user confirmed the rig only ever winds the cable up
to 2 times. A `min(_, 2)` cap on each counter before fusion blocks any
noisy frame from shooting past it.

## Tuning evidence (3-pass sweep)

Eight YOLO-cropped wrap-candidate frames, judged against manual ground
truth `[1,1,1,0,0,0,0,0]`:

| Sweep | Tested | Winner |
|---|---|---|
| **Blur** | none / Gauss 3-9 / Median 3-9 / Bilateral 5-9 | **no blur** — every blur erased thin cable signal |
| **HSV+LAB** | 7 combos (v2 vs tight vs narrow, ±LAB, ±blur) | **v2 original (no blur)** — 6/8 hits; every blurred variant 5/8 |
| **Morph** | 11 chains incl. Close 5/7/9/11/15, double-Close, Dilate-first | **Close 5×5 + Dilate 3×3** — tied at 7/8 across most chains; the existing chain was already optimal |

The lone miss (f385) is a 1-2 px wide cable on the back side of the
hook — pixel-resolution limit per [[cable-detection]] memory.

## Final settings baked into `analyzer_config.json`

```
RGB detect mode    Color (HSV hue)
HSV                H1 0–14    H2 160–180    S 70–255    V 50–255
LAB augmentation   A 150–255  B 115–180  (union with HSV via cable_lab_aug block)
Pre-morph          (empty)
Morph              Close 5×5 (Ellipse) → Dilate 3×3 (Ellipse)
Min_area           30 px (after 4× zoom)
YOLO               drone_t_hook.pt, conf 0.30, EMA box stabiliser α 0.4
```

## Per-recording results (21 videos, all in [outputs/](outputs/))

End-to-end throughput: **55-140 fps** depending on resolution. Peak
across the dataset:

| recording | frames | wrap-frames | peak raw | peak smoothed |
|---|---:|---:|---:|---:|
| 20260427_151615  | 1506 | 74 | **2** | 1 |
| 20260427_153511  | 2314 | 22 | **2** | 1 |
| 20260427_152214  | 2006 |  4 | 1 | 0 |
| 20260427_153854  | 4605 |  7 | 1 | 1 |
| 20260427_160725  | 1990 |  4 | 1 | 0 |
| 20260429_180840  | 1349 |  2 | 1 | 0 |
| 20260520_180930  | 1865 | 14 | 1 | 1 |
| (14 other recordings) | — | 0 | 0 | 0 |

The 14 zero recordings appear to be drone-positioning takes that
never actually completed a wrap (or the cable was never fully visible
in the T-hook crop). The 2-wrap moments that did get detected are
brief (1-2 frames raw) so the temporal low-pass settles them to 1 —
the user can shorten `LowPass(median_n=7, ema_alpha=0.4)` if they
want faster reaction at the cost of more flicker.

## Single-image mode

```bash
python cable_wrap_counter.py photo.png
```

Prints wrap count + L/R strand counts + topology holes, writes
`photo_wrap_counted.png` with the annotated 3-panel view. Verified on
f1204 (the known clean 1-wrap moment): **wraps = 1**, L=2 R=1
min=1, topology=1 — both methods agree.

## Architectural pivot during this work

Initially the program reimplemented the analyzer's HSV/morph chain in
its own code. The user asked it to use the analyzer's **export
library** instead so any future tuning in the GUI carries over.

Implementation: the analyzer's `export_mixin.py` builds its reusable
library by concatenating `_EXPORT_LIB` (module-level string) with a
small header. The program auto-generates `analyzer_pipeline_lib.py`
on first run from that template, imports it, and drives
`Pipeline(config_path).final_mask(image)` per frame. So the analyzer
GUI, this program, and the future segmentation-model pipeline all run
the same detection code.

## Other notable changes in this window

- Added [[conda-env]] reminder rule to project-level `CLAUDE.md` —
  every script must activate `intern_muroranIT_py312` before running.
- Auto-approve enabled at project scope:
  `permissions.defaultMode = "bypassPermissions"` in
  `.claude/settings.local.json` — no further permission prompts in
  this project.

## Open items / next moves

1. **Higher-resolution capture or `yolo11-seg` cable model.** At
   1-3 px cable width the colour-based detector is at its physical
   limit (see [[cable-detection]]). An instance-segmentation model
   would label the cable polygon directly and the wrap counters
   would consume that polygon instead of the HSV mask.
2. **Per-recording ground-truth labelling.** The 14 zero-wrap
   recordings need a human eyeball to confirm whether they actually
   contain a wrap event we missed, or whether they are setup takes
   where no wrap happened.
3. **Pitch reporting.** The previous draft of the counter computed
   inter-strand pitch (gap between cable crossings on the centre row);
   that output was dropped when the consensus rule switched to
   topology-based. Easy to re-enable by adding a pitch line back in
   `annotate()` if useful.
