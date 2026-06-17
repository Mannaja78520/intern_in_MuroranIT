"""Mixin: user-defined parallel pipelines (branches).

Each branch has a TYPE picked at creation time:

  * ``rgb``       - same H1/H2 + S + V detection structure as the
                    main RGB pipeline, with a CHANNELS dropdown that
                    selects which channels participate in the AND
                    combination (H, S, V, HS, HV, SV, HSV, full).
  * ``ir``        - IR threshold detection (lo/hi).
  * ``custom``    - pass-through: pick any view in the program (e.g.
                    ``rgb_step3``, ``ir_clahe``, ``up_branch1``) as
                    the source. No channel detection.

In addition, EVERY branch (rgb / ir / custom) carries an OPTIONAL
``use_yolo_crop`` toggle that applies a YOLO pre-stage on the branch
SOURCE image BEFORE the type's detection runs. When on, YOLO runs on
a chosen base view, then the branch source is modified per ``mode``:

  * ``focus``     - keep the box area (with scale% + pad px), optional
                    zoom (e.g. 4x), and paste-back. ON no detection the
                    output goes BLANK (true "focus or nothing").
  * ``subtract``  - black out the box area. On no detection -> BYPASS
                    (output = source) so the rest still runs.
  * ``box_only``  - draw boxes only, leave image untouched. On no
                    detection -> BYPASS.
  * ``none``      - YOLO doesn't run; same as use_yolo_crop = False.

The class ticks pick WHICH YOLO classes drive the crop, so the same
toggle works for any object the model knows (e.g. zoom on one class
then run HSV detection on the cropped image inside the same branch).

Detection result is exposed as ``up_<name>_det`` and is the default
input to the branch's pipeline steps.

Host class must already include PipelineUIMixin and FlowchartMixin and
provide:
    self.root, self.user_pipelines, self.user_pipelines_host
    self._refresh, self._rebuild_all_masks_if_open
"""
import tkinter as tk
from tkinter import ttk
from config import UI_FONT_FAMILY

# OpenCV's hue is 0-179, but the user wants the slider to go to 180 so
# the upper edge is clearly inclusive of every red. cv2.inRange's upper
# bound is inclusive, and a value of 180 still selects every legal H.
H_MAX = 180

# Channel-combination modes for branch RGB detection. Upper-case
# H/S/V are HSV channels; lower-case a/b are LAB channels. A mode ANDs
# every channel whose letter it contains (H = H1 OR H2). "full" stays
# HSV-only for backward compatibility; "HSVab" is everything.
CHANNEL_MODES = ["H", "S", "V", "HS", "HV", "SV", "HSV",
                 "a", "b", "ab", "Ha", "HSVab", "full"]
TYPE_OPTIONS  = ["rgb", "ir", "custom"]

# YOLO-crop branch modes.
#   focus     - keep only the YOLO box area on the source image; the
#               area can be grown / shrunk with scale% + pad px, and
#               optionally zoomed up (e.g. 4x).
#   subtract  - black out the YOLO box area on the source image
#               (analyse "everything BUT the drone").
#   box_only  - source image is passed through unchanged, YOLO boxes
#               are just drawn on top so the user can SEE what the
#               detector found (useful after PM blur).
#   none      - branch behaves as plain custom passthrough; YOLO does
#               nothing. Lets the user keep a branch configured but
#               turn the crop off without deleting it.
YOLO_CROP_MODES = ["focus", "subtract", "box_only", "none"]


class UserPipelinesMixin:
    """Adds user-defined parallel pipeline UI methods."""

    # ------------------------------------------------------------------
    # Default YOLO crop sub-dict shape (shared by Stage 1 fields at
    # the top of a branch record AND by Stage 2 / main-pipeline yc
    # dicts). Centralising the defaults keeps the two stages in lock
    # step — adding a new field once propagates everywhere.
    # ------------------------------------------------------------------
    def _new_yolo_crop_state_dict(self):
        return {
            "use_yolo_crop":        tk.BooleanVar(value=False),
            "yolo_crop_base_view":  tk.StringVar(value="auto"),
            "yolo_crop_mode":       tk.StringVar(value="focus"),
            "yolo_crop_scale":      tk.IntVar(value=100),
            "yolo_crop_pad":        tk.IntVar(value=0),
            "yolo_crop_zoom":       tk.IntVar(value=100),
            "yolo_crop_paste_back": tk.BooleanVar(value=True),
            "yolo_crop_input_kind": tk.StringVar(value="rgb"),
            "yolo_crop_yolo_after_pm": tk.BooleanVar(value=False),
            "yolo_crop_crop_after_pm": tk.BooleanVar(value=False),
            "yolo_crop_classes":    {},
        }

    # ------------------------------------------------------------------
    # Public list of selectable source views (built-ins + per-branch
    # masks + every other user-pipeline output).
    # ------------------------------------------------------------------
    def _all_view_names(self):
        ups = []
        # YOLO per-class views (model classes + the "any" union mask)
        try:
            ym = getattr(self, "yolo_model", None)
            if ym is not None:
                _names = (ym.names if isinstance(ym.names, dict)
                          else dict(enumerate(ym.names)))
                for _cid, _cname in _names.items():
                    _slug = str(_cname).strip().replace(" ", "_") \
                            or f"c{int(_cid)}"
                    ups.append(f"yolo_{_slug}_rgb")
                    ups.append(f"yolo_{_slug}_ir")
                ups += ["yolo_any_rgb", "yolo_any_ir"]
        except Exception:
            pass
        for p in self.user_pipelines:
            nm = p["name"].get().strip()
            if not nm:
                continue
            ups.append(f"up_{nm}")
            ups += [f"up_{nm}_det",
                    f"up_{nm}_mask",
                    f"up_{nm}_overlay_rgb",
                    f"up_{nm}_overlay_hsv",
                    f"up_{nm}_overlay_ir",
                    f"up_{nm}_bgsub",
                    f"up_{nm}_h1_mask", f"up_{nm}_h2_mask",
                    f"up_{nm}_s_mask",  f"up_{nm}_v_mask",
                    f"up_{nm}_ir_mask",
                    # yolo_crop branches publish these — present only
                    # for that type, harmless on others.
                    f"up_{nm}_yolo_mask",
                    f"up_{nm}_yc_image",
                    f"up_{nm}_yc_boxes"]
            for i in range(len(p["steps"])):
                ups.append(f"up_{nm}_step{i+1}")
            # Branch PM (pre-morph) step views run on the source
            # image before detection — published as `up_<name>_pre_step{N}`.
            for i in range(len(p.get("pre_steps") or [])):
                ups.append(f"up_{nm}_pre_step{i+1}")
        # Built-in views — step entries sized from the LIVE pipeline
        # lengths (no fixed 20-step cap).
        nr = len(getattr(self, "rgb_pipeline", []))
        ni = len(getattr(self, "ir_pipeline", []))
        base = [
            "rgb_raw", "rgb_hsv_full", "rgb_hsv_H", "rgb_hsv_S",
            "rgb_hsv_V", "rgb_m1", "rgb_m2", "rgb_hsv_mask", "rgb_bgsub",
            "rgb_mask_pre",
            *[f"rgb_step{i}" for i in range(1, nr + 1)],
            "rgb_mask", "rgb_post_blur", "rgb_det",
            # Main-RGB YOLO-crop thumbnails (populated when the main
            # RGB YOLO-crop pre-stage is enabled).
            "rgb_yc_image", "rgb_yc_boxes", "rgb_yolo_mask",
            "rgb_yc2_image", "rgb_yc2_boxes",
            "ir_raw", "ir_gray", "ir_clahe",
            "ir_bgsub", "ir_thresh", "ir_mask_pre",
            *[f"ir_step{i}" for i in range(1, ni + 1)],
            "ir_mask", "ir_post_blur", "ir_det",
            # Main-IR YOLO-crop thumbnails.
            "ir_yc_image", "ir_yc_boxes", "ir_yolo_mask",
            "ir_yc2_image", "ir_yc2_boxes",
            "combined", "combined_overlay",
        ]
        return base + ups

    # ------------------------------------------------------------------
    # Add / remove a branch
    # ------------------------------------------------------------------
    def _new_branch_record(self, name=None):
        """Build the StringVar/IntVar dict for a new branch (used by
        both the interactive setup dialog and the config-load path)."""
        idx = len(self.user_pipelines) + 1
        nm  = name or f"branch{idx}"
        return {
            "name":     tk.StringVar(value=nm),
            "type":     tk.StringVar(value="rgb"),
            "source":   tk.StringVar(value=f"up_{nm}_det"),
            "color":    tk.StringVar(value="#00ffff"),
            "channels": tk.StringVar(value="HSV"),
            # H1 / H2 / S / V mirror the main RGB pipeline params.
            "h1_lo":    tk.IntVar(value=0),
            "h1_hi":    tk.IntVar(value=10),
            "h2_lo":    tk.IntVar(value=170),
            "h2_hi":    tk.IntVar(value=180),
            "s_lo":     tk.IntVar(value=120),
            "s_hi":     tk.IntVar(value=255),
            "v_lo":     tk.IntVar(value=70),
            "v_hi":     tk.IntVar(value=255),
            # LAB a*/b* detection — used by the a / b / ab / HSVab
            # channel modes. a* is red<->green (>128 = red), b* is
            # yellow<->blue. Defaults target red on any background.
            "a_lo":     tk.IntVar(value=150),
            "a_hi":     tk.IntVar(value=255),
            "b_lo":     tk.IntVar(value=0),
            "b_hi":     tk.IntVar(value=255),
            "ir_lo":    tk.IntVar(value=80),
            "ir_hi":    tk.IntVar(value=255),
            # PM (Pre-morph) pipeline — list of 10-tuples (same shape
            # as `steps`). Each step is an op applied to the branch's
            # SOURCE image (BGR for rgb/custom branches, grayscale for
            # ir branches) BEFORE HSV / IR detection. Replaces the old
            # single-knob pre_blur_type / pre_blur_k / pre_blur_ky.
            "pre_steps":      [],
            "pre_steps_row":  None,
            "use_bgsub":      tk.BooleanVar(value=False),
            "bgsub_src":      tk.StringVar(value="auto"),
            "bgsub_history":  tk.IntVar(value=500),
            "bgsub_varth":    tk.IntVar(value=16),
            "_backSub":       None,
            "_backSub_sig":   None,
            # Dedicated IR CLAHE for ir-type branches. Applied to the
            # branch's IR gray feed before PM steps + threshold so the
            # branch detection sees contrast-enhanced input.
            "use_clahe_ir":   tk.BooleanVar(value=False),
            "clahe_ir_clip":  tk.IntVar(value=2),
            "clahe_ir_tile":  tk.IntVar(value=8),
            "overlay":  tk.StringVar(value="mask"),
            # -- Optional YOLO crop pre-stage (any branch type) -------
            # When `use_yolo_crop` is True, YOLO runs on `base_view`
            # and the branch SOURCE image is modified per `mode`
            # BEFORE the branch's own rgb/ir/custom detection runs.
            # On no detection: 'focus' goes blank; 'subtract' /
            # 'box_only' / 'none' bypass (source passes through).
            #
            # base_view : which view YOLO RUNS on (often differs from
            #             `source` — e.g. detect on rgb_blur, crop
            #             rgb_raw).
            # mode      : focus / subtract / box_only / none.
            # scale     : box-scale % around centre (100 = unchanged).
            # pad       : pixel pad on every side (+ grow, - trim).
            # zoom      : zoom % applied AFTER cropping to the box
            #             (100 = 1x, 200 = 2x, 400 = 4x).
            # paste_back: True  -> output is same size as the source
            #             (rest blacked out). False -> output is the
            #             zoomed-crop at its new dims.
            # input_kind: "rgb" -> crop the BGR feed, "ir" -> crop
            #             grayscale IR. Matches the branch type by
            #             default.
            "use_yolo_crop":        tk.BooleanVar(value=False),
            # Position toggles (independent):
            #   yolo_after_pm = True  -> YOLO INFERENCE runs on the
            #     PM-processed view (so detection survives blur,
            #     CLAHE, etc.). Default: False (YOLO infers on the
            #     raw view).
            #   crop_after_pm = True  -> the crop / subtract is
            #     applied to the PM-processed IMAGE (i.e. PM runs
            #     first, then YOLO crop modifies the PM output).
            #     Default: False (crop applied on raw, then PM).
            "yolo_crop_yolo_after_pm": tk.BooleanVar(value=False),
            "yolo_crop_crop_after_pm": tk.BooleanVar(value=False),
            # "auto" means: run YOLO on this branch's own natural
            # feed (rgb_raw for rgb branches, ir_raw for ir, the
            # branch's source view for custom). Set explicitly only
            # when YOLO needs to look at a DIFFERENT view than the
            # one being cropped (e.g. detect on rgb_blur, crop
            # rgb_raw).
            "yolo_crop_base_view":  tk.StringVar(value="auto"),
            "yolo_crop_mode":       tk.StringVar(value="focus"),
            "yolo_crop_scale":      tk.IntVar(value=100),
            "yolo_crop_pad":        tk.IntVar(value=0),
            "yolo_crop_zoom":       tk.IntVar(value=100),
            "yolo_crop_paste_back": tk.BooleanVar(value=True),
            # Kept for back-compat; not used by the UI anymore — the
            # branch type / main-pipeline side determines whether
            # YOLO crop runs on the BGR or gray feed.
            "yolo_crop_input_kind": tk.StringVar(value="rgb"),
            # Per-class ticks: {class_id: BooleanVar(True/False)}.
            # Lazily populated by the YOLO-crop panel so the rec
            # works before the YOLO model is loaded. Empty dict =
            # "every enabled class".
            "yolo_crop_classes":    {},
            # -- Stage 2 YOLO crop (after PM) -----------------------
            # Independent second YOLO crop applied AFTER the branch
            # PM steps. Same shape as Stage 1 but in a sub-dict so a
            # different class set (e.g. inner-class B inside outer-
            # class A from Stage 1) can be selected without sharing
            # the Stage-1 class ticks. Stage 1 sits before PM with
            # its own class filter; Stage 2 sits after PM with its
            # own. Together they let you narrow the search to a
            # parent class first, then drill into a child class.
            "yc2": self._new_yolo_crop_state_dict(),
            "steps":    [],
            "frame":    None,
            "steps_row": None,
        }

    def _on_add_user_pipeline(self):
        """Open a 'New Branch' setup dialog. The user picks the type
        (rgb / ir / custom), tunes the detection or source, then clicks
        Submit. Only after Submit is the branch actually added."""
        rec = self._new_branch_record()
        self._open_branch_setup_dialog(rec, on_submit=self._submit_new_branch)

    def _add_user_pipeline(self, rec):
        """Programmatic branch-add (skips the setup dialog). Used by
        the config loader."""
        self._submit_new_branch(rec)

    def _add_branch_pre_step(self, rec, step_dict, defer_ui=False):
        """Append a PM (Pre-morph) step to `rec`'s branch from a
        serialised step dict. PM steps only use the morph fields
        (en/op/n/dir/kx/ky/t) plus the per-step kshape and Target
        channel; combine / overlay / yolo are unused for image-stage
        ops.

        `defer_ui=True` skips the per-step UI rebuild — the caller
        (config load) rebuilds once after appending every step, which
        turns an O(n^2) load into O(n)."""
        self._create_default_steps(rec["pre_steps"], [
            (step_dict.get("en", False),
             step_dict.get("op", "GaussBlur"),
             step_dict.get("n", 1),
             step_dict.get("dir", "XY"),
             step_dict.get("kx", 5),
             step_dict.get("ky", 5),
             step_dict.get("t", 0))])
        if "kshape" in step_dict:
            ks = self._kshape_state_for(rec["pre_steps"][-1])
            try:
                ks["kshape"].set(step_dict["kshape"])
            except Exception:
                pass
        if "pm_target" in step_dict:
            pmt = self._pm_target_state_for(rec["pre_steps"][-1])
            try:
                pmt["target"].set(step_dict["pm_target"])
            except Exception:
                pass
        if not defer_ui and rec.get("pre_steps_row") is not None:
            self._rebuild_pre_morph_pipeline_ui(
                rec["pre_steps_row"], rec["pre_steps"])

    def _add_branch_step(self, rec, step_dict, defer_ui=False):
        """Append a single step to `rec`'s branch from a serialised
        step dict (the inverse of _step_to_dict).

        `defer_ui=True` skips the per-step UI rebuild so a config load
        can rebuild once at the end (O(n) instead of O(n^2))."""
        self._create_default_steps(rec["steps"], [
            (step_dict.get("en", False),
             step_dict.get("op", "Dilate"),
             step_dict.get("n", 1),
             step_dict.get("dir", "Both"),
             step_dict.get("kx", 3),
             step_dict.get("ky", 3),
             step_dict.get("t", 0))])
        st = rec["steps"][-1]
        (en, op, n, dr, kx, ky, th, cen, cop, csr) = st
        if "comb_en" in step_dict:
            cen.set(step_dict["comb_en"])
        if "comb_op" in step_dict:
            cop.set(step_dict["comb_op"])
        if "comb_src" in step_dict:
            csr.set(step_dict["comb_src"])
        if "kshape" in step_dict:
            ks = self._kshape_state_for(st)
            try:
                ks["kshape"].set(step_dict["kshape"])
            except Exception:
                pass
        ov = (getattr(self, "_overlay_state", {}) or {}).get(id(st))
        for k, v in (step_dict.get("overlay") or {}).items():
            if ov is not None and k in ov:
                try:
                    ov[k].set(v)
                except Exception:
                    pass
        ys = (getattr(self, "_yolo_state", {}) or {}).get(id(st))
        for k, v in (step_dict.get("yolo") or {}).items():
            if ys is not None and k in ys and k != "yolo_classes":
                try:
                    ys[k].set(v)
                except Exception:
                    pass
        if ys is not None:
            _ycl = (step_dict.get("yolo") or {}).get("yolo_classes")
            if isinstance(_ycl, dict):
                for _cid_s, _val in _ycl.items():
                    try:
                        self._yolo_class_var(
                            ys, int(_cid_s)).set(bool(_val))
                    except Exception:
                        pass
        if "step_kind" in step_dict:
            stt = self._step_type_state_for(st)
            try:
                stt["kind"].set(step_dict["step_kind"])
            except Exception:
                pass
        # Refresh the branch's step UI so the new step card appears.
        if not defer_ui and rec.get("steps_row") is not None:
            self._rebuild_pipeline_ui(rec["steps_row"], rec["steps"])

    def _submit_new_branch(self, rec):
        """Called by the setup dialog's Submit button.
        The new branch's UI card is built immediately so the user
        sees that the add worked, but the All-Masks flowchart and
        the pipeline reprocess are NOT triggered here — adding a
        branch is potentially expensive (every step rebuilds), so
        we wait for the user to press Apply (F5) or hit play."""
        self.user_pipelines.append(rec)
        # Trace every config var so EDITS auto-refresh (slider
        # tweaks should feel live), but not the initial add itself.
        # NOTE: rec["name"] is also not traced — typing in the name
        # field would otherwise rebuild on every keystroke.
        for _key in ("type", "channels",
                     "h1_lo", "h1_hi", "h2_lo", "h2_hi",
                     "s_lo",  "s_hi",  "v_lo",  "v_hi",
                     "a_lo",  "a_hi",  "b_lo",  "b_hi",
                     "ir_lo", "ir_hi",
                     "use_bgsub", "bgsub_src",
                     "bgsub_history", "bgsub_varth",
                     "use_clahe_ir", "clahe_ir_clip", "clahe_ir_tile",
                     "overlay",
                     "use_yolo_crop",
                     "yolo_crop_base_view", "yolo_crop_mode",
                     "yolo_crop_scale", "yolo_crop_pad",
                     "yolo_crop_zoom", "yolo_crop_paste_back",
                     "yolo_crop_input_kind",
                     "yolo_crop_yolo_after_pm",
                     "yolo_crop_crop_after_pm",
                     "source", "color"):
            rec[_key].trace_add("write", lambda *a: self._refresh())
        rec["_committed_name"] = rec["name"].get().strip()
        self._build_user_pipeline_frame(rec)

    # ------------------------------------------------------------------
    # Dynamic branch rename — keep every reference wired
    # ------------------------------------------------------------------
    @staticmethod
    def _branch_view_rewrite(s, old, new):
        """Rewrite one view-name string from `up_<old>...` to
        `up_<new>...`. Anything else is returned untouched."""
        if not isinstance(s, str) or not old:
            return s
        if s == f"up_{old}":
            return f"up_{new}"
        if s.startswith(f"up_{old}_"):
            return f"up_{new}_" + s[len(f"up_{old}_"):]
        return s

    def _commit_branch_rename(self, rec):
        """Called when a branch's Name entry loses focus / Enter is
        pressed. If the name actually changed, rewrite EVERY view
        reference that pointed at the old `up_<old>...` name so the
        whole program stays wired automatically — branch sources,
        step combine-sources, YOLO / overlay source pickers and the
        main 6-panel selectors all follow the rename."""
        old = rec.get("_committed_name", "")
        new = rec["name"].get().strip()
        if not new:                       # empty name not allowed
            rec["name"].set(old)
            return
        if new == old:
            return
        # Reject a duplicate name — `up_<name>` must stay unique.
        for up in self.user_pipelines:
            if up is not rec and up["name"].get().strip() == new:
                rec["name"].set(old)
                return
        rec["_committed_name"] = new
        if not old:
            return
        rw = lambda s: self._branch_view_rewrite(s, old, new)
        # 1) every branch's source view + yolo-crop base view
        for up in self.user_pipelines:
            up["source"].set(rw(up["source"].get()))
            if up.get("yolo_crop_base_view") is not None:
                up["yolo_crop_base_view"].set(
                    rw(up["yolo_crop_base_view"].get()))
        # 2) every step's combine-source (10th tuple slot) in the RGB,
        #    IR and every branch step / pre-step pipeline
        pipelines = [getattr(self, "rgb_pipeline", []),
                     getattr(self, "ir_pipeline", [])]
        for up in self.user_pipelines:
            pipelines.append(up.get("steps") or [])
            pipelines.append(up.get("pre_steps") or [])
        for pl in pipelines:
            for st in pl:
                try:
                    st[9].set(rw(st[9].get()))
                except Exception:
                    pass
        # 3) per-step YOLO / overlay source pickers
        for st in (getattr(self, "_yolo_state", {}) or {}).values():
            for k in ("yolo_src", "yolo_mask_src"):
                if k in st:
                    st[k].set(rw(st[k].get()))
        for st in (getattr(self, "_overlay_state", {}) or {}).values():
            if "mask2_src" in st:
                st["mask2_src"].set(rw(st["mask2_src"].get()))
        # 4) main 6-panel view selectors
        for v in (getattr(self, "panel_view", {}) or {}).values():
            v.set(rw(v.get()))
        try:
            self._refresh()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # YOLO-crop config panel (used by setup dialog AND inline view)
    # ------------------------------------------------------------------
    def _build_yolo_crop_panel(self, parent, rec,
                               title="YOLO crop / zoom  (optional pre-stage)",
                               show_position_toggles=True):
        """Build a LabelFrame holding every YOLO-crop control for `rec`.
        `rec` only needs to have the yolo_crop_* keys (top-level for
        Stage 1 on a branch, sub-dict for Stage 2 or for the main
        pipeline yc dicts).
        Returns the LabelFrame (caller decides where to pack it).

        `title` -> LabelFrame heading. Use this to distinguish Stage 1
        ("before PM") from Stage 2 ("after PM") in the UI.
        `show_position_toggles` -> Stage 2 doesn't need the in-pipeline
        position toggles (it's by definition after PM), so the caller
        passes False to keep that panel simpler.

        The body is LAZY-LOADED: only the Enable checkbox is shown
        when use_yolo_crop is off. Tick Enable and the full set of
        controls (mode, base view, zoom, classes, ...) is built once
        and stays. This keeps the panel from being a long scroll for
        users that haven't opted in yet."""
        lf = tk.LabelFrame(parent,
                           text=title,
                           font=(UI_FONT_FAMILY, 9, "bold"),
                           fg="#cc88ff")

        # -- Master Enable checkbox (always visible) -------------------
        en_row = tk.Frame(lf)
        en_row.pack(fill="x", padx=6, pady=(4, 2))
        tk.Checkbutton(en_row, text="Enable YOLO crop",
                       variable=rec["use_yolo_crop"],
                       font=(UI_FONT_FAMILY, 9, "bold")
                       ).pack(side="left")
        tk.Label(en_row,
                 text=("Off -> branch behaves normally. "
                       "On -> YOLO modifies the SOURCE image before "
                       "the branch's own detection runs."),
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                 wraplength=380, justify="left"
                 ).pack(side="left", padx=4)

        # Container for the rest of the controls — built on first enable.
        body = tk.Frame(lf)
        # Stash a guard so we only build once.
        rec.setdefault("_yc_body_built", False)
        rec["_yc_body_frame"] = body

        def _build_body_once():
            if rec.get("_yc_body_built"):
                return
            rec["_yc_body_built"] = True
            self._build_yolo_crop_panel_body(
                body, rec,
                show_position_toggles=show_position_toggles)
            # 26 May r7: YC panel body is built LAZILY, so the
            # startup wheel-binding pass (which walks self.f at
            # __init__ time) missed every widget inside it. Re-arm
            # wheel scrolling on the freshly-built subtree so
            # hovering the YC area scrolls the main canvas.
            try:
                self._force_wheel_scroll_on_subtree(body)
            except Exception:
                pass

        def _refresh_body_visibility(*_):
            if rec["use_yolo_crop"].get():
                _build_body_once()
                if not body.winfo_manager():
                    body.pack(fill="x", padx=2, pady=2)
            else:
                if body.winfo_manager():
                    body.pack_forget()

        rec["use_yolo_crop"].trace_add("write",
                                       _refresh_body_visibility)
        _refresh_body_visibility()
        return lf

    def _build_yolo_crop_panel_body(self, lf, rec,
                                    show_position_toggles=True):
        """Build the heavy YOLO-crop body inside `lf`. Called once,
        lazily, the first time use_yolo_crop is enabled."""
        # Mode-specific description text. Updates whenever the mode
        # changes so the user sees what THIS mode does without
        # hunting in docs.
        _MODE_DESC = {
            "focus":    ("Focus / zoom in:  keep only the area inside "
                         "every YOLO box; the rest is blacked out. "
                         "Combine with Zoom % to magnify the detection. "
                         "On no detection -> blank (when paste-back "
                         "is off) or source pass-through (paste-back "
                         "on)."),
            "subtract": ("Subtract:  black out every YOLO box area on "
                         "the source. Use to analyse 'everything BUT "
                         "the detected thing'. On no detection -> "
                         "source unchanged."),
            "box_only": ("Box only:  draw YOLO boxes on the source "
                         "image but don't modify the pixels. Useful "
                         "to SEE what YOLO catches without changing "
                         "what the rest of the pipeline analyses."),
            "none":     ("None:  YOLO doesn't run. Use to disable "
                         "the crop without removing the branch."),
        }
        mode_desc_var = tk.StringVar(value=_MODE_DESC.get(
            rec["yolo_crop_mode"].get(), ""))
        def _refresh_mode_desc(*_):
            mode_desc_var.set(_MODE_DESC.get(
                rec["yolo_crop_mode"].get(), ""))
        rec["yolo_crop_mode"].trace_add("write", _refresh_mode_desc)

        # -- Base view: where YOLO RUNS. Defaults to 'auto', which
        # means "the same feed this branch / pipeline already uses"
        # (rgb_raw for rgb / main-RGB, ir_raw for ir / main-IR, the
        # branch's source view for custom). Override only when YOLO
        # should look at a different view than the one being cropped.
        # We use a side StringVar for the cascading picker so its
        # init doesn't overwrite "auto" — the picker only writes back
        # to base_view when the user actually picks a real view.
        base_row = tk.LabelFrame(lf,
                                 text="Base view (YOLO runs on this)",
                                 font=(UI_FONT_FAMILY, 9, "italic"),
                                 fg="#aaccff")
        base_row.pack(fill="x", padx=4, pady=(2, 2))
        auto_row = tk.Frame(base_row)
        auto_row.pack(fill="x", padx=4, pady=(2, 0))
        tk.Radiobutton(auto_row, text="auto",
                       variable=rec["yolo_crop_base_view"],
                       value="auto",
                       font=(UI_FONT_FAMILY, 9, "bold")
                       ).pack(side="left")
        tk.Label(auto_row,
                 text=("(use this branch's / pipeline's own feed: "
                       "rgb_raw for RGB, ir_raw for IR, the source "
                       "view for Custom)"),
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                 wraplength=420, justify="left"
                 ).pack(side="left", padx=4)
        tk.Label(base_row,
                 text="Or pick a specific view (overrides auto):",
                 font=(UI_FONT_FAMILY, 9), fg="#aaccaa",
                 anchor="w").pack(fill="x", padx=4, pady=(2, 0))
        # Side picker var. Seeded from base_view when it's a real
        # view; falls back to rgb_raw when base_view is "auto".
        _picker_var = tk.StringVar(
            value=(rec["yolo_crop_base_view"].get()
                   if rec["yolo_crop_base_view"].get()
                   and rec["yolo_crop_base_view"].get() != "auto"
                   else "rgb_raw"))
        # Build the cascading picker FIRST. It calls .set() on
        # _picker_var as part of its own init — we don't want those
        # writes to leak into base_view (they would clobber 'auto').
        self._make_cascading_picker(
            base_row, _picker_var,
            pipeline_list=[],
            label_from="From:", label_step="Step:",
            allow_none=False)
        # Trace AFTER init so only genuine user picks propagate.
        def _picker_to_base(*_, _pv=_picker_var, _bv=rec["yolo_crop_base_view"]):
            v = _pv.get()
            if v and v != "auto":
                _bv.set(v)
        _picker_var.trace_add("write", _picker_to_base)
        # Reverse sync: when base_view is set from outside (e.g.
        # config load) to a real view, mirror it into the picker.
        def _base_to_picker(*_, _pv=_picker_var, _bv=rec["yolo_crop_base_view"]):
            v = _bv.get()
            if v and v != "auto" and _pv.get() != v:
                _pv.set(v)
        rec["yolo_crop_base_view"].trace_add("write", _base_to_picker)

        # -- Mode radio buttons ----------------------------------------
        mode_row = tk.Frame(lf)
        mode_row.pack(fill="x", padx=6, pady=2)
        tk.Label(mode_row, text="Mode:",
                 font=(UI_FONT_FAMILY, 9, "bold"),
                 width=12, anchor="w").pack(side="left")
        for _v, _label, _hint in [
            ("focus",    "Focus / zoom in",
             "Keep box area only; rest blacked out."),
            ("subtract", "Subtract area",
             "Black out box area; keep rest."),
            ("box_only", "Box only",
             "No image change, just draw boxes."),
            ("none",     "None (passthrough)",
             "Disable YOLO crop without removing the branch."),
        ]:
            _rb = tk.Radiobutton(mode_row, text=_label,
                                 variable=rec["yolo_crop_mode"],
                                 value=_v,
                                 font=(UI_FONT_FAMILY, 9))
            _rb.pack(side="left", padx=4)

        # Live description that changes when Mode is changed.
        tk.Label(lf,
                 textvariable=mode_desc_var,
                 font=(UI_FONT_FAMILY, 9, "italic"), fg="#aaccff",
                 wraplength=520, justify="left", anchor="w"
                 ).pack(fill="x", padx=20, pady=(0, 4))

        tk.Label(lf,
                 text=("In-branch sub-detection is implicit: the "
                       "branch's TYPE (rgb / ir / custom) is run on "
                       "the YOLO-modified image. So 'rgb' + YOLO "
                       "focus -> HSV detection on the zoomed crop. "
                       "Image format (BGR / gray) is also implied by "
                       "the branch type / pipeline side."),
                 font=(UI_FONT_FAMILY, 9, "italic"), fg="#aaccaa",
                 wraplength=480, justify="left"
                 ).pack(anchor="w", padx=6, pady=(0, 2))

        # -- Box-size adjustments --------------------------------------
        # 25 May r5: numeric fields commit on <Return> / <FocusOut>
        # instead of every keystroke (paired with a Scale slider that
        # would otherwise clamp typed digits mid-keystroke).
        # 25 May r7: the commit callback is also registered on
        # self._deferred_commits so _process() auto-flushes pending
        # drafts at the start of every frame — typing a new zoom and
        # letting the video advance now applies the value without
        # needing to press <Return>.
        _commit_list = getattr(self, "_deferred_commits", None)
        if _commit_list is None:
            _commit_list = []
            self._deferred_commits = _commit_list

        def _adj_row(parent, label, var, lo, hi, hint):
            r = tk.Frame(parent)
            r.pack(fill="x", padx=6, pady=1)
            tk.Label(r, text=label, font=(UI_FONT_FAMILY, 9, "bold"),
                     width=12, anchor="w").pack(side="left")
            _draft = tk.StringVar(value=str(var.get()))
            _entry = tk.Entry(r, textvariable=_draft, width=6,
                              font=(UI_FONT_FAMILY, 9))
            _entry.pack(side="left", padx=2)

            def _commit(*_):
                try:
                    _v = int(_draft.get())
                except Exception:
                    _draft.set(str(var.get()))
                    return
                _v = max(lo, min(hi, _v))
                if _v != var.get():
                    var.set(_v)
                # Reflect the clamped value back in the entry.
                if _draft.get() != str(_v):
                    _draft.set(str(_v))

            _entry.bind("<Return>", _commit)
            _entry.bind("<KP_Enter>", _commit)
            _entry.bind("<FocusOut>", _commit)
            # Register for video-tick auto-flush.
            _commit_list.append(_commit)

            # Keep the draft in sync when the IntVar changes from
            # OUTSIDE the entry (slider, config load, etc.).
            def _sync_draft(*_):
                if _draft.get() != str(var.get()):
                    _draft.set(str(var.get()))
            var.trace_add("write", _sync_draft)

            tk.Scale(r, variable=var, from_=lo, to=hi,
                     orient="horizontal", length=140,
                     showvalue=False).pack(side="left", padx=2)
            tk.Label(r, text=hint, font=(UI_FONT_FAMILY, 9),
                     fg="#c8c8c8", wraplength=300, justify="left"
                     ).pack(side="left", padx=4)
            return r

        _adj_row(lf, "Box scale %", rec["yolo_crop_scale"],
                 10, 400,
                 "100 = raw YOLO box.  150 = 50% bigger around centre.  "
                 "50 = half size.")
        _adj_row(lf, "Box pad px", rec["yolo_crop_pad"],
                 -200, 200,
                 "Pixels added on every side after scale. Negative trims.")
        _adj_row(lf, "Zoom %", rec["yolo_crop_zoom"],
                 25, 800,
                 "Resize the cropped area. 100 = no zoom. 400 = 4x. "
                 "Big zoom + Paste back keeps frame size; without "
                 "Paste back the output IS the bigger zoom.")

        # 23 May redesign: paste-back toggle removed. The output is
        # ALWAYS the original frame size (each detection's box pasted
        # back at its source location). Zoom is internal-only — used
        # by downstream detection processing on each crop. When YOLO
        # finds >1 detections, per-detection raw / mask / overlay
        # thumbnails are always published.
        tk.Label(lf,
                 text=("Output is ALWAYS at the original frame size. "
                       "Zoom only affects detection processing on each "
                       "crop. Multi-detection frames publish per-det "
                       "raw / mask / overlay thumbnails for inspection."),
                 font=(UI_FONT_FAMILY, 9, "italic"), fg="#aaa",
                 wraplength=420, justify="left"
                 ).pack(anchor="w", padx=6, pady=(2, 4))

        # -- Position toggles (only on Stage 1; Stage 2 is always
        # AFTER PM by definition, so hiding these keeps the Stage 2
        # panel small).
        if show_position_toggles:
            pos_lf = tk.LabelFrame(lf,
                                   text="Position in pipeline (Stage 1)",
                                   font=(UI_FONT_FAMILY, 9, "italic"),
                                   fg="#aaccaa")
            pos_lf.pack(fill="x", padx=4, pady=(2, 2))
            tk.Checkbutton(pos_lf,
                           text="YOLO infers on PM-processed view",
                           variable=rec["yolo_crop_yolo_after_pm"],
                           font=(UI_FONT_FAMILY, 9)
                           ).pack(anchor="w", padx=6)
            tk.Label(pos_lf,
                     text=("Off -> YOLO sees the raw view (auto = "
                           "rgb_raw / ir_raw). On -> YOLO sees the "
                           "PM-processed view (so a heavy blur step "
                           "before YOLO can stabilise tracking)."),
                     font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                     wraplength=460, justify="left"
                     ).pack(anchor="w", padx=20, pady=(0, 2))
            tk.Checkbutton(pos_lf,
                           text="Apply crop to PM-processed image",
                           variable=rec["yolo_crop_crop_after_pm"],
                           font=(UI_FONT_FAMILY, 9)
                           ).pack(anchor="w", padx=6)
            tk.Label(pos_lf,
                     text=("Off -> crop is applied to the raw input, "
                           "PM then runs on the cropped image. On -> "
                           "PM runs first on the full frame, then the "
                           "crop is applied to the PM output."),
                     font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                     wraplength=460, justify="left"
                     ).pack(anchor="w", padx=20, pady=(0, 2))

        # -- Class ticks (lazy: only build rows if YOLO model loaded) --
        # 26 May r13: track every YC class panel on self so when the
        # user switches YOLO models at runtime, every YC stage's
        # picker gets repopulated with the new model's class names.
        cls_lf = tk.LabelFrame(lf, text="YOLO classes to use",
                               font=(UI_FONT_FAMILY, 9, "italic"),
                               fg="#aaaaaa")
        cls_lf.pack(fill="x", padx=4, pady=(2, 2))
        self._fill_yc_class_panel(cls_lf, rec)

        # Register the (rec, cls_lf) pair so _load_yolo_model can
        # find it later and rebuild the ticks after a model swap.
        if not hasattr(self, "_yc_class_panels"):
            self._yc_class_panels = []
        self._yc_class_panels.append((rec, cls_lf))

        return lf

    def _fill_yc_class_panel(self, cls_lf, rec):
        """Wipe + rebuild the class-tick checkboxes inside `cls_lf`
        for the currently-loaded YOLO model. Called both at panel
        build time and after a model swap (via
        _refresh_all_yc_class_panels)."""
        try:
            for _c in list(cls_lf.winfo_children()):
                try: _c.destroy()
                except Exception: pass
        except Exception:
            pass
        try:
            ym = getattr(self, "yolo_model", None)
            if ym is not None:
                names = (ym.names if isinstance(ym.names, dict)
                         else dict(enumerate(ym.names)))
                row = tk.Frame(cls_lf); row.pack(fill="x", padx=4, pady=2)
                for cid, cname in names.items():
                    v = self._yolo_crop_class_var(rec, int(cid))
                    tk.Checkbutton(row, text=str(cname),
                                   variable=v,
                                   font=(UI_FONT_FAMILY, 9)
                                   ).pack(side="left", padx=4)
            else:
                tk.Label(cls_lf,
                         text="YOLO model not loaded -> every class used.",
                         font=(UI_FONT_FAMILY, 9), fg="#c8c8c8"
                         ).pack(anchor="w", padx=6, pady=2)
        except Exception:
            pass

    def _refresh_all_yc_class_panels(self):
        """Rebuild the class-tick rows in EVERY YC panel using the
        currently-loaded YOLO model. Called from _load_yolo_model
        after the model is swapped so YC1 / YC2 (main + branches)
        immediately reflect the new class list without the user
        needing to disable+re-enable each YC stage."""
        # Drop stale per-class BooleanVars whose class id doesn't
        # exist in the new model — otherwise old ticks linger in
        # serialised configs.
        try:
            ym = getattr(self, "yolo_model", None)
            if ym is not None:
                names = (ym.names if isinstance(ym.names, dict)
                         else dict(enumerate(ym.names)))
                valid_ids = set(int(cid) for cid in names.keys())
            else:
                valid_ids = None
        except Exception:
            valid_ids = None

        for rec, cls_lf in list(getattr(self, "_yc_class_panels",
                                        []) or []):
            try:
                if valid_ids is not None:
                    _cls = rec.get("yolo_crop_classes") or {}
                    for _stale in [k for k in list(_cls.keys())
                                   if int(k) not in valid_ids]:
                        try: del _cls[_stale]
                        except Exception: pass
                if cls_lf.winfo_exists():
                    self._fill_yc_class_panel(cls_lf, rec)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # YOLO-crop per-branch class tick state
    # ------------------------------------------------------------------
    def _yolo_crop_class_var(self, rec, cid):
        """Return / lazy-create the BooleanVar for class id `cid` on
        the yolo_crop branch `rec`. Default value follows the shared
        yolo_class_enabled[cid] (so a class disabled globally starts
        unticked here too). Empty dict = "every enabled class" by
        convention — same as per-step yolo_classes."""
        classes = rec.setdefault("yolo_crop_classes", {})
        v = classes.get(cid)
        if v is None:
            default = True
            try:
                shared = (getattr(self, "yolo_class_enabled", {}) or {}).get(cid)
                if shared is not None:
                    default = bool(shared.get())
            except Exception:
                pass
            v = tk.BooleanVar(value=default)
            classes[cid] = v
        return v

    def _on_remove_user_pipeline(self, rec):
        try:
            self.user_pipelines.remove(rec)
            if rec["frame"] is not None:
                # Forget the Notebook tab first so the ttk widget
                # state stays consistent, then destroy the frame.
                try:
                    self.user_pipelines_host.forget(rec["frame"])
                except Exception:
                    pass
                rec["frame"].destroy()
        except ValueError:
            pass
        # Defer the All-Masks rebuild + reprocess until Apply (F5)
        # so removing a branch doesn't trigger an expensive redraw.

    # ------------------------------------------------------------------
    # 'New Branch' setup dialog (modal)
    # ------------------------------------------------------------------
    def _open_branch_setup_dialog(self, rec, on_submit):
        dlg = tk.Toplevel(self.root)
        dlg.title("New Branch - pick type and detection settings")
        dlg.transient(self.root)
        dlg.grab_set()

        top = tk.Frame(dlg, padx=12, pady=10)
        top.pack(fill="both", expand=True)

        # -- Name + Colour --------------------------------------------
        row1 = tk.Frame(top)
        row1.pack(fill="x", pady=2)
        tk.Label(row1, text="Name:",
                 font=(UI_FONT_FAMILY, 9, "bold")).pack(side="left")
        tk.Entry(row1, textvariable=rec["name"], width=14,
                 font=(UI_FONT_FAMILY, 9)).pack(side="left", padx=4)
        tk.Label(row1, text="  Colour:",
                 font=(UI_FONT_FAMILY, 9)).pack(side="left")
        _br_swatch_d = tk.Label(row1, text="    ", width=3,
                                relief="solid", bd=1,
                                bg=rec["color"].get())
        _br_swatch_d.pack(side="left", padx=(4, 2))
        tk.Entry(row1, textvariable=rec["color"], width=9,
                 font=(UI_FONT_FAMILY, 9)).pack(side="left", padx=2)
        tk.Button(row1, text="Pick...", font=(UI_FONT_FAMILY, 9),
                  command=lambda v=rec["color"]: self._pick_color_for(
                      v, "Pick branch colour")
                  ).pack(side="left", padx=2)
        def _br_sync_swatch_d(*_a, _s=_br_swatch_d, _v=rec["color"]):
            hx = _v.get().strip()
            if hx and not hx.startswith("#"):
                hx = "#" + hx
            try:
                _s.config(bg=hx)
            except tk.TclError:
                pass
        rec["color"].trace_add("write", _br_sync_swatch_d)

        # -- Type radio buttons ---------------------------------------
        type_lf = tk.LabelFrame(top, text="Branch type",
                                font=(UI_FONT_FAMILY, 9, "bold"),
                                fg="#cc88ff")
        type_lf.pack(fill="x", pady=4)
        for label, val, hint in [
            ("RGB / HSV / LAB detection",
             "rgb",
             "H1/H2 + S + V (HSV) + a*/b* (LAB), same as the main RGB "
             "pipeline. Pick which channels to AND together."),
            ("IR threshold",
             "ir",
             "Greyscale IR threshold (lo / hi)."),
            ("Custom (any frame)",
             "custom",
             "Use any view (e.g. rgb_step3, ir_clahe, up_branch1) "
             "directly as the source. No detection."),
        ]:
            row = tk.Frame(type_lf)
            row.pack(fill="x", padx=4, pady=1)
            tk.Radiobutton(row, text=label, variable=rec["type"],
                           value=val,
                           font=(UI_FONT_FAMILY, 9, "bold"),
                           command=lambda: _refresh_panels()
                           ).pack(side="left")
            tk.Label(row, text=hint,
                     font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                     wraplength=420, justify="left"
                     ).pack(side="left", padx=4)

        # -- RGB / HSV / LAB detection panel --------------------------
        rgb_lf = tk.LabelFrame(top, text="RGB / HSV / LAB detection",
                               font=(UI_FONT_FAMILY, 9, "bold"))

        # Channel-mode dropdown.
        chrow = tk.Frame(rgb_lf)
        chrow.pack(fill="x", padx=6, pady=3)
        tk.Label(chrow, text="Channels to use:",
                 font=(UI_FONT_FAMILY, 9, "bold")).pack(side="left")
        ttk.Combobox(chrow, textvariable=rec["channels"],
                     values=CHANNEL_MODES,
                     width=8, state="readonly",
                     font=(UI_FONT_FAMILY, 9)).pack(side="left", padx=4)
        tk.Label(chrow,
                 text=("H=(H1 OR H2).  S, V, a, b each individual "
                       "(a/b = LAB).  Combo (e.g. HS, ab, HSVab) = "
                       "AND of those.  full = H AND S AND V."),
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8",
                 wraplength=480, justify="left"
                 ).pack(side="left", padx=4)

        # 26 May r6: branch H/S/V/LAB row uses deferred-commit Entry
        # for both lo and hi values so multi-digit typing isn't
        # clamped mid-keystroke by the linked Scale.
        _commit_list = getattr(self, "_deferred_commits", None)
        if _commit_list is None:
            _commit_list = []
            self._deferred_commits = _commit_list

        def _h_row(parent, label, lo_var, hi_var, lo_max):
            r = tk.Frame(parent)
            r.pack(fill="x", padx=6, pady=1)
            tk.Label(r, text=label, font=(UI_FONT_FAMILY, 9),
                     width=10, anchor="w").pack(side="left")
            tk.Label(r, text="lo", fg="#c8c8c8",
                     font=(UI_FONT_FAMILY, 8)).pack(side="left")
            self._deferred_int_entry(
                r, lo_var, 0, lo_max, width=5,
                font=(UI_FONT_FAMILY, 9),
                commit_list=_commit_list,
            ).pack(side="left", padx=2)
            tk.Scale(r, variable=lo_var, from_=0, to=lo_max,
                     orient="horizontal", length=140,
                     showvalue=False).pack(side="left")
            tk.Label(r, text="hi", fg="#c8c8c8",
                     font=(UI_FONT_FAMILY, 8)).pack(side="left")
            self._deferred_int_entry(
                r, hi_var, 0, lo_max, width=5,
                font=(UI_FONT_FAMILY, 9),
                commit_list=_commit_list,
            ).pack(side="left", padx=2)
            tk.Scale(r, variable=hi_var, from_=0, to=lo_max,
                     orient="horizontal", length=140,
                     showvalue=False).pack(side="left")
            return r

        _h1_r = _h_row(rgb_lf, "H1",   rec["h1_lo"], rec["h1_hi"], H_MAX)
        _h2_r = _h_row(rgb_lf, "H2",   rec["h2_lo"], rec["h2_hi"], H_MAX)
        _s_r  = _h_row(rgb_lf, "S",    rec["s_lo"],  rec["s_hi"],  255)
        _v_r  = _h_row(rgb_lf, "V",    rec["v_lo"],  rec["v_hi"],  255)
        _a_r  = _h_row(rgb_lf, "LAB a*", rec["a_lo"], rec["a_hi"], 255)
        _b_r  = _h_row(rgb_lf, "LAB b*", rec["b_lo"], rec["b_hi"], 255)

        # Show only the channel rows the Channels mode actually uses
        # (mode "H" -> just H1/H2, "ab" -> just LAB a*/b*, etc.), so the
        # panel never shows sliders that have no effect. Forget-all
        # then re-pack keeps the H1/H2/S/V/a/b order stable.
        def _refresh_branch_channels(*_):
            mode = rec["channels"].get() or "HSV"
            order = [
                (_h1_r, ("H" in mode) or mode == "full"),
                (_h2_r, ("H" in mode) or mode == "full"),
                (_s_r,  ("S" in mode) or mode == "full"),
                (_v_r,  ("V" in mode) or mode == "full"),
                (_a_r,  ("a" in mode)),
                (_b_r,  ("b" in mode)),
            ]
            for r, _ in order:
                r.pack_forget()
            for r, show in order:
                if show:
                    r.pack(fill="x", padx=6, pady=1)
        rec["channels"].trace_add("write", _refresh_branch_channels)
        _refresh_branch_channels()

        # -- IR detection panel ---------------------------------------
        ir_lf = tk.LabelFrame(top, text="IR threshold detection",
                              font=(UI_FONT_FAMILY, 9, "bold"))
        _h_row(ir_lf, "IR",   rec["ir_lo"], rec["ir_hi"], 255)

        # -- Custom-source panel --------------------------------------
        cust_lf = tk.LabelFrame(top, text="Custom source",
                                font=(UI_FONT_FAMILY, 9, "bold"))
        tk.Label(cust_lf,
                 text="Pick the source view via two cascading dropdowns:",
                 font=(UI_FONT_FAMILY, 8), fg="#c8c8c8"
                 ).pack(anchor="w", padx=6, pady=(4, 2))
        # Cascading From: / Step: picker — same UX as the combine and
        # Mask 2 pickers so behaviour is consistent everywhere.
        self._make_cascading_picker(
            cust_lf, rec["source"],
            pipeline_list=[],          # no in-pipeline shortcuts here
            label_from="From:", label_step="Step:",
            allow_none=False)

        # -- YOLO-crop Stage 1 (before PM) + Stage 2 (after PM) ------
        # Two-stage design: Stage 1 narrows the search before PM (e.g.
        # crop to a parent class like t-hook); Stage 2 drills inside
        # AFTER PM (e.g. find the child class red cable, only inside
        # what Stage 1 left). Each stage has its own class ticks +
        # mode + zoom etc.
        ycrop_lf  = self._build_yolo_crop_panel(
            top, rec,
            title="YOLO crop / zoom  -  Stage 1 (before PM)")
        ycrop2_lf = self._build_yolo_crop_panel(
            top, rec["yc2"],
            title="YOLO crop / zoom  -  Stage 2 (after PM)",
            show_position_toggles=False)
        # 26 May r7: re-arm wheel scrolling on the freshly-built
        # YC stage panels (header + lazy body wrappers) so hovering
        # them scrolls the main canvas.
        try:
            self._force_wheel_scroll_on_subtree(ycrop_lf)
            self._force_wheel_scroll_on_subtree(ycrop2_lf)
        except Exception:
            pass

        def _refresh_panels():
            t = rec["type"].get()
            for w in (rgb_lf, ir_lf, cust_lf):
                w.pack_forget()
            if t == "rgb":
                rgb_lf.pack(fill="x", pady=4)
            elif t == "ir":
                ir_lf.pack(fill="x", pady=4)
            else:
                cust_lf.pack(fill="x", pady=4)
        _refresh_panels()
        # Stage 2 sits just below Stage 1 in the dialog.
        ycrop2_lf.pack(fill="x", pady=2)
        # YOLO-crop panel is independent of the type selection — it
        # always sits at the bottom, ready to be toggled on for any
        # branch type.
        ycrop_lf.pack(fill="x", pady=4)

        # -- Buttons --------------------------------------------------
        btn = tk.Frame(top)
        btn.pack(fill="x", pady=(8, 0))

        def _cancel():
            dlg.destroy()

        def _submit():
            # If type=rgb, default the source to the branch's own _det
            # so the pipeline starts from the channel-detection mask.
            t = rec["type"].get()
            nm = rec["name"].get().strip() or "branch"
            if t == "rgb":
                rec["source"].set(f"up_{nm}_det")
            elif t == "ir":
                rec["source"].set(f"up_{nm}_det")
            # yolo_crop / custom: rec["source"] stays as whatever the
            # user picked (yolo_crop crops THAT source view).
            dlg.destroy()
            on_submit(rec)

        tk.Button(btn, text="[OK] Submit", bg="#225522", fg="white",
                  font=(UI_FONT_FAMILY, 9, "bold"),
                  width=12, command=_submit).pack(side="right", padx=4)
        tk.Button(btn, text="Cancel",
                  font=(UI_FONT_FAMILY, 9),
                  width=10, command=_cancel).pack(side="right")

    # ------------------------------------------------------------------
    # Build one branch's permanent UI block (after Submit)
    # ------------------------------------------------------------------
    def _build_user_pipeline_frame(self, rec):
        # Each branch is a tab in the User-Pipelines Notebook. The
        # tab label tracks the branch's name var (so renaming the
        # branch renames its tab live). The inner LabelFrame keeps
        # the type indicator visible inside the tab body.
        outer = tk.LabelFrame(self.user_pipelines_host,
                              text=f"  [{rec['type'].get()}]  ",
                              font=(UI_FONT_FAMILY, 9, "bold"),
                              fg="#cc88ff",
                              bd=0, relief="flat", padx=4, pady=3)
        rec["frame"] = outer
        _tab_title = rec["name"].get().strip() or f"branch{len(self.user_pipelines)}"
        self.user_pipelines_host.add(outer, text=_tab_title)
        # Show the new tab immediately so the user sees the branch
        # they just created instead of staying on the previous tab.
        try:
            self.user_pipelines_host.select(outer)
        except Exception:
            pass

        # Live tab-title rename when the user edits the Name entry.
        def _retitle_tab(*_a, _o=outer, _r=rec):
            try:
                nm = _r["name"].get().strip() or "branch"
                self.user_pipelines_host.tab(_o, text=nm)
            except Exception:
                pass
        rec["name"].trace_add("write", _retitle_tab)
        # Refresh the bracketed type indicator on type changes.
        def _retitle_type(*_a, _o=outer, _r=rec):
            try:
                _o.config(text=f"[{_r['type'].get()}]")
            except Exception:
                pass
        rec["type"].trace_add("write", _retitle_type)

        hdr = tk.Frame(outer)
        hdr.pack(fill="x", padx=3, pady=2)

        tk.Label(hdr, text="Name:",
                 font=(UI_FONT_FAMILY, 8)).pack(side="left")
        _name_entry = tk.Entry(hdr, textvariable=rec["name"], width=12,
                               font=(UI_FONT_FAMILY, 8))
        _name_entry.pack(side="left", padx=2)
        # Commit the rename when the user leaves the field or hits
        # Enter — this rewrites every reference to the branch so the
        # whole program stays wired (dynamic rename).
        _name_entry.bind("<FocusOut>",
                         lambda e, _r=rec: self._commit_branch_rename(_r))
        _name_entry.bind("<Return>",
                         lambda e, _r=rec: self._commit_branch_rename(_r))
        tk.Label(hdr, text=" -> up_<name>",
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8").pack(side="left")

        # Source view (read-only display in the header — full
        # cascading picker lives in its own row below).
        tk.Label(hdr, text="  Source:",
                 font=(UI_FONT_FAMILY, 8)).pack(side="left")
        tk.Label(hdr, textvariable=rec["source"],
                 font=(UI_FONT_FAMILY, 8, "bold"), fg="#aaccff",
                 width=22, anchor="w").pack(side="left", padx=2)

        tk.Label(hdr, text=" Colour:",
                 font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=(8, 0))
        _br_swatch = tk.Label(hdr, text="    ", width=3,
                              relief="solid", bd=1,
                              bg=rec["color"].get())
        _br_swatch.pack(side="left", padx=(2, 2))
        tk.Entry(hdr, textvariable=rec["color"], width=9,
                 font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=1)
        tk.Button(hdr, text="Pick...", font=(UI_FONT_FAMILY, 8),
                  command=lambda v=rec["color"]: self._pick_color_for(
                      v, "Pick branch colour")
                  ).pack(side="left", padx=1)
        def _br_sync_swatch(*_a, _s=_br_swatch, _v=rec["color"]):
            hx = _v.get().strip()
            if hx and not hx.startswith("#"):
                hx = "#" + hx
            try:
                _s.config(bg=hx)
            except tk.TclError:
                pass
        rec["color"].trace_add("write", _br_sync_swatch)

        tk.Button(hdr, text="[edit] Edit detection",
                  font=(UI_FONT_FAMILY, 8),
                  command=lambda r=rec: self._edit_branch_detection(r)
                  ).pack(side="right", padx=4)
        tk.Button(hdr, text="x Delete", fg="#ff4444",
                  font=(UI_FONT_FAMILY, 8, "bold"),
                  command=lambda r=rec: self._on_remove_user_pipeline(r)
                  ).pack(side="right", padx=4)

        # -- Inline Source picker (cascading From -> Step), so the
        # source can be re-pointed without opening the modal. --
        src_lf = tk.LabelFrame(outer, text="Source view (pick From -> Step)",
                               font=(UI_FONT_FAMILY, 9, "italic"), fg="#aaccff")
        src_lf.pack(fill="x", padx=3, pady=(0, 2))
        self._make_cascading_picker(
            src_lf, rec["source"],
            pipeline_list=[],
            label_from="From:", label_step="Step:",
            allow_none=False)

        # -- Per-branch options row (BG subtractor + Overlay output) --
        opt_row = tk.Frame(outer)
        opt_row.pack(fill="x", padx=6, pady=(0, 2))
        tk.Checkbutton(opt_row, text="Use BG sub",
                       variable=rec["use_bgsub"],
                       font=(UI_FONT_FAMILY, 8)).pack(side="left")
        # BG-sub channel: "auto" follows the branch's detection mode
        # (IR branch -> IR frame; RGB branch -> the channel its CHANNELS
        # mode relies on). "rgb"/"ir" use the full BGR frame, while a
        # single HSV channel ("H"/"S"/"V") or LAB channel ("L"/"a"/"b")
        # feeds JUST that channel into MOG2 — e.g. subtract saturation
        # or a* drift without colour / brightness noise interfering.
        ttk.Combobox(opt_row, textvariable=rec["bgsub_src"],
                     values=["auto", "rgb", "ir",
                             "H", "S", "V", "L", "a", "b"],
                     width=5, state="readonly",
                     font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=2)
        tk.Label(opt_row, text="hist:",
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8").pack(side="left", padx=(4, 0))
        tk.Spinbox(opt_row, textvariable=rec["bgsub_history"],
                   from_=10, to=10000, increment=50,
                   width=5, font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=1)
        tk.Label(opt_row, text="varTh:",
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8").pack(side="left", padx=(4, 0))
        tk.Spinbox(opt_row, textvariable=rec["bgsub_varth"],
                   from_=1, to=200, increment=1,
                   width=4, font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=1)
        tk.Button(opt_row, text="Reset BG", font=(UI_FONT_FAMILY, 9),
                  command=lambda r=rec: self._reset_branch_bgsub(r)
                  ).pack(side="left", padx=(2, 0))
        tk.Label(opt_row, text="   Output:",
                 font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=(12, 0))
        ttk.Combobox(opt_row, textvariable=rec["overlay"],
                     values=["mask", "overlay_rgb",
                             "overlay_hsv", "overlay_ir"],
                     width=14, state="readonly",
                     font=(UI_FONT_FAMILY, 8)).pack(side="left", padx=2)
        tk.Label(opt_row,
                 text="(mask -> coloured binary,  overlay_rgb/hsv/ir -> "
                      "paint mask onto the chosen base image)",
                 font=(UI_FONT_FAMILY, 9), fg="#c8c8c8"
                 ).pack(side="left", padx=4)

        # Compact detection summary row (read-only display).
        det_summary = tk.Label(outer, text=self._branch_summary(rec),
                               font=(UI_FONT_FAMILY, 9, "italic"),
                               fg="#aa88cc", anchor="w", justify="left")
        det_summary.pack(fill="x", padx=6)
        rec["det_summary"] = det_summary
        # Refresh summary text whenever any config var changes.
        for _key in ("type", "channels",
                     "h1_lo", "h1_hi", "h2_lo", "h2_hi",
                     "s_lo",  "s_hi",  "v_lo",  "v_hi",
                     "a_lo",  "a_hi",  "b_lo",  "b_hi",
                     "ir_lo", "ir_hi",
                     "source",
                     "use_bgsub", "bgsub_src", "overlay",
                     "yolo_crop_base_view", "yolo_crop_mode",
                     "yolo_crop_scale", "yolo_crop_pad",
                     "yolo_crop_zoom", "yolo_crop_paste_back",
                     "yolo_crop_input_kind", "use_yolo_crop"):
            rec[_key].trace_add(
                "write",
                lambda *a, r=rec, lbl=det_summary:
                    lbl.config(text=self._branch_summary(r)))

        # -- Inline detection sliders (type-aware) ---------------------
        # RGB-type branches see HSV sliders, IR-type branches see the
        # IR threshold slider, custom branches show nothing here.
        det_inline = tk.LabelFrame(outer, text="Detection (live)",
                                   font=(UI_FONT_FAMILY, 8, "bold"),
                                   fg="#aa88cc")
        det_inline.pack(fill="x", padx=3, pady=2)
        rec["det_inline_frame"] = det_inline

        _commit_list = getattr(self, "_deferred_commits", None)
        if _commit_list is None:
            _commit_list = []
            self._deferred_commits = _commit_list

        def _slider_row(parent, label, var, lo_max=255):
            """Compact slider row matching the Edit-detection modal."""
            r = tk.Frame(parent)
            r.pack(fill="x", padx=4, pady=0)
            tk.Label(r, text=label, font=(UI_FONT_FAMILY, 8),
                     width=8, anchor="w").pack(side="left")
            # 26 May r6: deferred-commit Entry instead of Spinbox.
            self._deferred_int_entry(
                r, var, 0, lo_max, width=5,
                font=(UI_FONT_FAMILY, 8),
                commit_list=_commit_list,
            ).pack(side="left", padx=2)
            tk.Scale(r, variable=var, from_=0, to=lo_max,
                     orient="horizontal", length=140,
                     showvalue=False).pack(side="left", padx=2)
            return r

        # Pre-blur Type/K/Sigma rows were removed — use the branch's
        # PM (Pre-morph) Steps panel below instead. A PM Blur step
        # gives the same behaviour with full ordering control, and
        # any other PM op (CLAHE, Gamma, Sharpen, etc.) is now
        # available too.
        tk.Label(det_inline,
                 text="Pre-blur moved to PM Steps  ->  scroll down "
                      "to 'Branch PM Steps' and click + Add PM Step.",
                 font=(UI_FONT_FAMILY, 9, "italic"), fg="#aaccaa",
                 anchor="w", justify="left", wraplength=460
                 ).pack(fill="x", padx=4, pady=(2, 2))

        # Build the HSV section (rgb-type)
        hsv_frame = tk.Frame(det_inline)
        # Channel-mode dropdown
        ch_row = tk.Frame(hsv_frame)
        ch_row.pack(fill="x", padx=4, pady=2)
        tk.Label(ch_row, text="Channels:", font=(UI_FONT_FAMILY, 8, "bold"),
                 width=10, anchor="w").pack(side="left")
        ttk.Combobox(ch_row, textvariable=rec["channels"],
                     values=CHANNEL_MODES,
                     width=8, state="readonly",
                     font=(UI_FONT_FAMILY, 8)).pack(side="left")
        # Build slider rows but keep references so we can show/hide
        # them based on the Channels mode (H mode -> only H rows,
        # S mode -> only S rows, etc.).
        h1_lo_r = _slider_row(hsv_frame, "H1 lo", rec["h1_lo"], lo_max=180)
        h1_hi_r = _slider_row(hsv_frame, "H1 hi", rec["h1_hi"], lo_max=180)
        h2_lo_r = _slider_row(hsv_frame, "H2 lo", rec["h2_lo"], lo_max=180)
        h2_hi_r = _slider_row(hsv_frame, "H2 hi", rec["h2_hi"], lo_max=180)
        s_lo_r  = _slider_row(hsv_frame, "S min", rec["s_lo"])
        s_hi_r  = _slider_row(hsv_frame, "S max", rec["s_hi"])
        v_lo_r  = _slider_row(hsv_frame, "V min", rec["v_lo"])
        v_hi_r  = _slider_row(hsv_frame, "V max", rec["v_hi"])
        a_lo_r  = _slider_row(hsv_frame, "a* min", rec["a_lo"])
        a_hi_r  = _slider_row(hsv_frame, "a* max", rec["a_hi"])
        b_lo_r  = _slider_row(hsv_frame, "b* min", rec["b_lo"])
        b_hi_r  = _slider_row(hsv_frame, "b* max", rec["b_hi"])

        h_rows = (h1_lo_r, h1_hi_r, h2_lo_r, h2_hi_r)
        s_rows = (s_lo_r, s_hi_r)
        v_rows = (v_lo_r, v_hi_r)
        a_rows = (a_lo_r, a_hi_r)
        b_rows = (b_lo_r, b_hi_r)

        def _refresh_channel_visibility(*_):
            mode = rec["channels"].get() or "HSV"
            groups = (
                (h_rows, ("H" in mode) or mode == "full"),
                (s_rows, ("S" in mode) or mode == "full"),
                (v_rows, ("V" in mode) or mode == "full"),
                (a_rows, ("a" in mode)),          # LAB channels (lower-case)
                (b_rows, ("b" in mode)),
            )
            # Forget all rows, then re-pack the visible ones in order so
            # the H/S/V/a/b layout stays stable when modes are switched.
            for rows, _show in groups:
                for r in rows:
                    r.pack_forget()
            for rows, show in groups:
                if show:
                    for r in rows:
                        r.pack(fill="x", padx=4, pady=0)
        rec["channels"].trace_add("write", _refresh_channel_visibility)
        _refresh_channel_visibility()

        # Build the IR section (ir-type)
        ir_frame = tk.Frame(det_inline)
        _slider_row(ir_frame, "IR lo", rec["ir_lo"])
        _slider_row(ir_frame, "IR hi", rec["ir_hi"])

        # Dedicated IR CLAHE — applied to the branch's IR gray feed
        # BEFORE PM steps and threshold (so the branch detection sees
        # contrast-enhanced input). Stacks with any PM-step CLAHE.
        tk.Label(ir_frame, text="-- IR CLAHE --",
                 font=(UI_FONT_FAMILY, 8, "bold"), fg="#aa88cc",
                 anchor="w").pack(fill="x", padx=4, pady=(4, 0))
        tk.Checkbutton(ir_frame, text="Use IR CLAHE",
                       variable=rec["use_clahe_ir"],
                       font=(UI_FONT_FAMILY, 8)).pack(anchor="w", padx=4)
        _bc_row1 = tk.Frame(ir_frame); _bc_row1.pack(fill="x", padx=4, pady=0)
        tk.Label(_bc_row1, text="Clip",
                 font=(UI_FONT_FAMILY, 8), width=8, anchor="w").pack(side="left")
        # 26 May r6: deferred-commit Entry — multi-digit typing OK.
        self._deferred_int_entry(
            _bc_row1, rec["clahe_ir_clip"], 1, 40, width=5,
            font=(UI_FONT_FAMILY, 8),
            commit_list=_commit_list,
        ).pack(side="left", padx=2)
        tk.Scale(_bc_row1, variable=rec["clahe_ir_clip"], from_=1, to=40,
                 orient="horizontal", length=120,
                 showvalue=False).pack(side="left", padx=2)
        _bc_row2 = tk.Frame(ir_frame); _bc_row2.pack(fill="x", padx=4, pady=0)
        tk.Label(_bc_row2, text="Tile",
                 font=(UI_FONT_FAMILY, 8), width=8, anchor="w").pack(side="left")
        self._deferred_int_entry(
            _bc_row2, rec["clahe_ir_tile"], 1, 32, width=5,
            font=(UI_FONT_FAMILY, 8),
            commit_list=_commit_list,
        ).pack(side="left", padx=2)
        tk.Scale(_bc_row2, variable=rec["clahe_ir_tile"], from_=1, to=32,
                 orient="horizontal", length=120,
                 showvalue=False).pack(side="left", padx=2)

        # Custom-type placeholder
        custom_frame = tk.Frame(det_inline)
        tk.Label(custom_frame,
                 text="Custom branch - no detection sliders. "
                      "The Source view is used directly as the input.",
                 font=(UI_FONT_FAMILY, 9, "italic"), fg="#c8c8c8",
                 wraplength=480, justify="left"
                 ).pack(anchor="w", padx=6, pady=4)

        # YOLO-crop inline panels — Stage 1 + Stage 2 stacked. Same
        # widgets / builder as the setup dialog so edits in either
        # spot reflect immediately in the live pipeline.
        yolo_crop_frame = tk.Frame(det_inline)
        self._build_yolo_crop_panel(
            yolo_crop_frame, rec,
            title="YOLO crop / zoom  -  Stage 1 (before PM)"
            ).pack(fill="x", padx=2, pady=2)
        self._build_yolo_crop_panel(
            yolo_crop_frame, rec["yc2"],
            title="YOLO crop / zoom  -  Stage 2 (after PM)",
            show_position_toggles=False
            ).pack(fill="x", padx=2, pady=2)
        # 26 May r7: re-arm wheel scrolling on the inline YC stack.
        try:
            self._force_wheel_scroll_on_subtree(yolo_crop_frame)
        except Exception:
            pass

        def _refresh_inline_det(*_):
            t = rec["type"].get()
            for fr in (hsv_frame, ir_frame, custom_frame):
                fr.pack_forget()
            if t == "rgb":
                hsv_frame.pack(fill="x")
            elif t == "ir":
                ir_frame.pack(fill="x")
            else:
                custom_frame.pack(fill="x")
        rec["type"].trace_add("write", _refresh_inline_det)
        _refresh_inline_det()
        # YOLO-crop panel sits below the type-specific panel and is
        # independent of branch type.
        yolo_crop_frame.pack(fill="x")

        # -- Branch PM (Pre-morph) Steps — image-stage pipeline ----
        # Runs in user order on the branch's SOURCE image before
        # HSV / IR detection. Same compact card UI as the main RGB
        # / IR PM panels. Use this for Blur, CLAHE, Gamma, Sharpen,
        # etc. The morph step cards below run on the binary mask.
        pre_steps_lf = tk.LabelFrame(
            outer, text="Branch PM Steps  (on source image, BEFORE detection)",
            font=(UI_FONT_FAMILY, 9, "bold"), fg="#88dd88")
        pre_steps_lf.pack(fill="x", padx=3, pady=(2, 1))
        rec["pre_steps_row"] = pre_steps_lf
        self._rebuild_pre_morph_pipeline_ui(pre_steps_lf, rec["pre_steps"])

        steps_lf = tk.LabelFrame(
            outer, text="Branch Morph Steps  (on mask, AFTER detection)",
            font=(UI_FONT_FAMILY, 9, "bold"), fg="#4488ff")
        steps_lf.pack(fill="x", padx=3, pady=(0, 2))
        rec["steps_row"] = steps_lf
        self._rebuild_pipeline_ui(steps_lf, rec["steps"])
        # A branch added live needs its freshly built widgets matched
        # to the active theme + font settings.
        if hasattr(self, "_restyle_subtree"):
            self._restyle_subtree(outer)

    def _branch_summary(self, rec):
        t = rec["type"].get()
        bg = (f"  bgsub({rec['bgsub_src'].get()}"
              f", h={rec['bgsub_history'].get()}"
              f", vT={rec['bgsub_varth'].get()})"
              if rec.get("use_bgsub") and rec["use_bgsub"].get()
              else "")
        ov = (f"  out={rec['overlay'].get()}"
              if rec.get("overlay") and rec["overlay"].get() != "mask"
              else "")
        _pre_n = len(rec.get("pre_steps") or [])
        pb = f"  pm={_pre_n}" if _pre_n else ""
        yc = ""
        if rec.get("use_yolo_crop") and rec["use_yolo_crop"].get():
            yc = (f"  YC[mode={rec['yolo_crop_mode'].get()},"
                  f" base={rec['yolo_crop_base_view'].get()},"
                  f" scale={rec['yolo_crop_scale'].get()}%,"
                  f" pad={rec['yolo_crop_pad'].get()},"
                  f" zoom={rec['yolo_crop_zoom'].get()}%]")
        suf = pb + bg + ov + yc
        if t == "rgb":
            ch = rec["channels"].get()
            return (f"  type=RGB  channels={ch}{suf}  "
                    f"H1=[{rec['h1_lo'].get()}..{rec['h1_hi'].get()}]  "
                    f"H2=[{rec['h2_lo'].get()}..{rec['h2_hi'].get()}]  "
                    f"S=[{rec['s_lo'].get()}..{rec['s_hi'].get()}]  "
                    f"V=[{rec['v_lo'].get()}..{rec['v_hi'].get()}]  "
                    f"-> up_{rec['name'].get()}_det")
        if t == "ir":
            return (f"  type=IR{suf}  "
                    f"thresh=[{rec['ir_lo'].get()}..{rec['ir_hi'].get()}]  "
                    f"-> up_{rec['name'].get()}_det")
        return (f"  type=Custom{suf}  source={rec['source'].get()}  "
                f"(no detection)")

    def _reset_branch_bgsub(self, rec):
        """Drop the branch's MOG2 instance so it's rebuilt next frame
        with the current params (and freshly-trained from this frame)."""
        rec["_backSub"]     = None
        rec["_backSub_sig"] = None
        self._refresh()

    def _edit_branch_detection(self, rec):
        """Re-open the setup dialog for an existing branch."""
        self._open_branch_setup_dialog(
            rec,
            on_submit=lambda r: (self._rebuild_all_masks_if_open(),
                                 self._refresh()))
