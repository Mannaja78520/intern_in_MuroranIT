# Summary — May 25 vs May 26

May 26 has two rounds of fixes inside the same folder.

- **r1** (initial 26 May) — Settings dialog made scrollable with
  pinned Apply / Cancel buttons (fullscreen-safe).
- **r2** (this round) — scroll behaviour for all thumbnails, HSV-raw
  colour correction, zoom-popup stability, image-pixel-size readout,
  performance fix.

Pipeline / YC views / branches stay identical to May 25; only UI
behaviour and view encoding changed.

## Cosmetic identity

| Item         | May 25                                   | May 26                                   |
|--------------|------------------------------------------|------------------------------------------|
| Window title | `Vision Analyzer (25 May)`               | `Vision Analyzer (26 May)`               |
| Prefs file   | `.vision_analyzer_2026_05_25_prefs.json` | `.vision_analyzer_2026_05_26_prefs.json` |
| Folder       | `vision_analyzer/2026_05_25/`            | `vision_analyzer/2026_05_26/`            |

## r1 — Settings window: scrollable + pinned buttons

Layout (was: everything packed into the Toplevel, buttons at the
end and pushed off-screen by long content):

```
Toplevel (resizable, min 420x320, default ~620 x 800)
├── _btn_dock       side="bottom"   ← PINNED, always visible
│   ├── Apply | Apply & Close | Cancel
│   └── help label
├── divider line    side="bottom"
└── _scroll_outer   side="top", fill="both", expand=True
    ├── Canvas + ttk.Scrollbar
    │   └── body (Frame inside the Canvas)
    │       ├── Appearance / Text / Step layout / Folders /
    │       └── YOLO model / Display & Layout / Performance
```

Implementation in [`_open_settings_window`](vision_analyzer.py#L2054-L2347):

- `win.resizable(True, True)` — was `False, False`. Drag-to-fullscreen
  works.
- Geometry sized to screen: `min(620, max(540, screen_w//3))` x
  `min(800, max(520, screen_h - 200))`, minimum `420 x 320`.
- `_btn_dock` packed FIRST with `side="bottom"` so the Apply row stays
  pinned regardless of body height.
- `_scroll_outer` packed AFTER with `side="top"` and `expand=True`.
- Body is a Frame inside a `Canvas` (via `create_window`), with
  `<Configure>` bindings that:
  - keep the body width matched to the canvas (no horizontal scroll)
  - update `scrollregion` whenever the body's natural height changes
- Mouse-wheel scrolling: `<MouseWheel>` / `<Button-4>` / `<Button-5>`
  bound on `<Enter>` / unbound on `<Leave>` / `<Destroy>`.

## r2 — Wheel scroll over thumbnails (both All-Masks and main)

### All-Masks window — [flowchart_mixin.py:960-1000](flowchart_mixin.py#L960-L1000)

Before: `fc.bind("<MouseWheel>", …)` only fired when the cursor sat
over the bare Canvas surface. Hovering a thumbnail Label inside the
Canvas (placed via `create_window`) silently swallowed the wheel
event.

After: bind wheel app-wide via `win.bind_all` while the cursor is over
the All-Masks window (`<Enter>` / `<Leave>` / `<Destroy>` toggles
binding). `<Shift>+wheel` scrolls horizontally. Fallback direct
bindings on the Canvas itself are kept for the edge case where focus
moves but the cursor stays over the canvas surface.

### Main program — [vision_analyzer.py:712-730](vision_analyzer.py#L712-L730)

Before: `_on_wheel` walked up the widget tree (`while w is not None:
if w is self._canvas or w is self.f: scroll`). With panels / branches
nested several levels deep, the walk silently missed them — wheel
worked over Spinbox / Scale (built-in widget bindings) but not over
thumbnails.

After (r2): replaced the walk with a single `w.winfo_toplevel() is
self.root` check. Any descendant of the main window scrolls; the
Settings and All-Masks Toplevels are correctly excluded because their
widgets have different `winfo_toplevel()`.

After (r3): added a belt-and-suspenders pass —
[`_force_wheel_scroll_on_all_descendants()`](vision_analyzer.py#L3291-L3343)
walks every widget under `self.f` once after `_build_ui()` and binds
`<MouseWheel>` / `<Button-4>` / `<Button-5>` directly on each one
(skipping `Listbox` / `Text` / `Treeview` which legitimately scroll
their own content). This bypasses any class-level wheel handler that
might return `"break"` before the `bind_all` handler fires, so wheel
scroll works over every Frame / LabelFrame / Label / Button area
even when class bindings interfere. Smoke-tested: 514 widgets bound,
deeply nested labels (8 levels in) scroll correctly.

## r2 — HSV raw colour fix

[processing_mixin.py:2425-2433](processing_mixin.py#L2425-L2433) +
[processing_mixin.py:657-663](processing_mixin.py#L657-L663):

Before: `_rgb_hsv_raw = hsv.astype(np.uint8)` stored the raw HSV
array. `_put` then ran `cv2.cvtColor(img, BGR2RGB)` on it (since the
panel renderer assumes the views dict holds BGR), which scrambled
channels into `(V, S, H)` for display. A red pixel (`H ≈ 0`) ended up
showing as yellow/green.

After: `_rgb_hsv_raw = cv2.cvtColor(hsv, COLOR_HSV2BGR)`. Red H values
now look red on screen, green H values look green, etc. (Same fix
applied to the early bgr_views path used by overlay base picks.)

## r2 — Zoom popup: no resize on hover, image-size readout

[flowchart_mixin.py:1766-1834](flowchart_mixin.py#L1766-L1834) +
[processing_mixin.py:3115-3145](processing_mixin.py#L3115-L3145):

Three problems were fixed:

1. **Long BGR + RGB + HSV readout grew the window**. The readout
   label had no wraplength, so a long hover string (e.g. `x=123 y=45
   BGR=(33,36,26)  RGB=(26,36,33)  HSV=(98,72,36)`) forced the label
   wider, which forced the window wider, which resized the image
   inside. Now the readout has `wraplength=540` and a `<Configure>`
   binding keeps it matched to the window's current width — long
   text wraps inside the label, the window never grows.

2. **On `<Leave>`, the readout reset to the default `"(hover the
   image to read pixel values)"`, shrinking the label and snapping
   the image to a new size.** Fixed by removing the reset: the
   readout keeps showing the last hover values.

3. **No indication of the underlying image's pixel size.** Added a
   dedicated green `size_lbl` (`image  WxH px  (channels=N)`) above
   the readout. The processing loop updates it every frame so
   variable-size views (per-detection crops at different YOLO box
   sizes) show their real pixel dimensions.

Smoke-tested: `image  640 x 480 px  (channels=3)` for the main RGB
view; `108 x 60`, `36 x 65`, etc. for per-detection crops.

## r4 — Idle perf: deferred geometry + debounced _refresh

Two startup / interaction slowdowns fixed:

### Startup window appears 2 s faster

[`_fit_initial_geometry`](vision_analyzer.py#L671-L709) used to call
`self.root.update_idletasks()` to measure the natural size of the
configuration panel before sizing the main window. On this UI tree
that single call took **~3.1 s** because Tk had to compute the full
layout of every widget — the user stared at a blank screen for over
three seconds while the window initialised.

Replaced with: show the window IMMEDIATELY at a screen-fit default
(`min(1400, screen_w - 80)` x `min(900, screen_h - 120)`), and run
the content-aware fit on `root.after_idle(_fit_to_content)`. The
window appears in ~1.7 s; the precise content fit happens once Tk
finishes its first paint, so the user sees UI right away.

### Rapid setting changes no longer stall the UI

`_refresh` was called from every `trace_add("write", …)` callback —
every slider drag, every keystroke that committed, every multi-var
assignment fired one `_process` call (each ~250 ms). Dragging a
slider that triggered three vars was three sequential `_process`
calls (~750 ms of UI freeze).

[`_refresh`](vision_analyzer.py#L1681-L1716) now debounces through
`self.root.after(50ms, self._refresh_now)`. Repeated calls within
the 50 ms window cancel the previous schedule and only the LAST
trigger runs `_process`.

Measured: 5 rapid `_refresh()` calls now total **129 ms** (was
~1375 ms — 10× speedup).

## r2 — Performance: skip per-detection publishing when not displayed

[processing_mixin.py:2226-2232](processing_mixin.py#L2226-L2232) +
[processing_mixin.py:2320-2322](processing_mixin.py#L2320-L2322):

Per-detection mini-pipeline views (`rgb_yc_raw_<i>`, `rgb_yc_hsv_<i>`,
`rgb_yc_pm_<i>`, etc.) are only consumed by the All-Masks flowchart
and zoom popups. Computing them every frame even when no consumer is
open was wasted work — each detection costs an HSV `cvtColor`, a PM
pipeline pass, and several resizes.

Gated `_publish_main_per_det` calls on:
```python
_need_perdet = _all_masks_open or bool(getattr(self, "_zoom_wins", {}))
```

Measured on the test image with main YC1 + YC2 enabled (3 detections):

| Configuration                              | ms / frame |
|--------------------------------------------|------------|
| YC1+YC2, All-Masks CLOSED, before fix      | 92         |
| YC1+YC2, All-Masks CLOSED, after fix       | **69**     |
| YC1+YC2, All-Masks OPEN  (no opt possible) | 121        |

~25% speedup in the typical playback case (flowchart not open).

cProfile breakdown (top hotspots remaining):

- PyTorch `conv2d`: ~22 % — YOLO inference, intrinsic
- `cv2.cvtColor`: ~7 % — HSV / LAB / mask colour conversions
- `_mask_bgr`: ~6 % — views dict colourisation
- Tkinter event loop: ~4 %
- BackgroundSubtractorMOG2: ~3 %

YOLO inference is the largest fixed cost; reduce it by setting **Frame
skip** in Settings or by using a smaller weights file.

## File-level diff (May 25 → May 26)

| File                       | Changes                                                                                            |
|----------------------------|----------------------------------------------------------------------------------------------------|
| `vision_analyzer.py`       | Settings dialog rebuilt with scroll canvas + pinned button dock + resizable + mouse-wheel binding; `_on_wheel` simplified to `winfo_toplevel()` check; title + prefs path bumped to 26 May |
| `flowchart_mixin.py`       | All-Masks wheel bound app-wide while cursor over the window; zoom popup gets fixed-wraplength readout + dedicated size label + no-reset on `<Leave>` |
| `processing_mixin.py`      | `rgb_hsv_raw` now `HSV2BGR`-converted (both early bgr_views path and main views path); per-detection publishing gated on `_all_masks_open or _zoom_wins`; zoom popup gets `size_lbl` updates each frame |
| `CLAUDE.md`                | New — project rules ("ALWAYS `conda activate intern_muroranIT_py312` first") + folder map for new chat sessions |
| Other modules              | unchanged from May 25                                                                              |

## In short

May 26 = May 25 with a fullscreen-safe Settings dialog (r1) plus
five UX / correctness / perf fixes (r2): wheel scroll works over
thumbnails everywhere, HSV-raw colours match the source frame, the
zoom popup no longer jumps around when you hover, the actual image
pixel size is visible on the zoom popup, and per-detection
computation is gated so the typical playback path is ~25 % faster.
