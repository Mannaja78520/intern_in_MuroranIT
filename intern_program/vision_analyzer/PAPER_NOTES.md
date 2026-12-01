# Vision Analyzer — notes for the SI preliminary paper

Last updated: 2026-09-08

These are drafting notes, not final paper prose. Rewrite in your own words / paper
style. Sourced from two places: (1) the code in `vision_analyzer/2026_06_16/`
(current revision), and (2) your "Cable Shape Detection Using RGB-D Camera for
Unmanned Pick and Place by Twin Drones with a Cable" slide deck (Project
Overview → System Overview → Experimental Setup → Vision Analyzer sections).

---

## 1. Background and purpose

**The larger project.** The system enables autonomous pick-and-place using
two drones carrying a suspended cargo load on a cable. The specific piece
this internship targets is estimating the **cable's state** from an RGB-D
camera (Intel RealSense D435i) to support the autonomous pickup operation —
detecting the cable, extracting the geometric information needed for pickup
(cable-cargo geometry, cable pitch), and feeding that into the rest of the
system (keypoint detection → cable-cargo geometric analysis → cable pitch
estimation).

**The problem that motivates the vision work.** During pickup, cable
oscillation caused by drone downwash makes it difficult to accurately
estimate the cable's position relative to the cargo. That uncertainty
directly threatens autonomous cable attachment and pickup performance — so
the vision pipeline has to stay accurate even while the cable is actively
moving, not just in a static frame.

**Why cable detection itself is hard** (this is the direct motivation for
building an interactive tool rather than hand-tuning constants once):
- The cable is thin — only a few pixels wide.
- Its color (red) straddles the HSV hue wraparound at both 0° and 180°,
  so naive single-range hue thresholds miss part of it.
- The cable is sometimes static (resting on the bar) and sometimes moving
  (approaching) — a single lighting/threshold assumption doesn't hold for
  both.
- Lighting changes affect saturation and value, so thresholds tuned in one
  lighting condition can silently fail in another.
- Scene noise compounds this: the T-hook itself moves in every frame, the
  background contains other red objects (net, connectors) that can be
  confused for the cable, camera shake causes large motion-mask spikes, and
  the drone's own downwash creates vibration.

**Purpose of Vision Analyzer.** Given that many independent, interacting
parameters (color space, threshold ranges, morphology, object-detector
region gating) all affect whether the cable is detected correctly under
these conditions, hand-editing constants in a script and re-running it to
check one frame is too slow and too blind to converge on a working
configuration. Vision Analyzer is the interactive tool built to solve that:
adjust the pipeline live against real recorded RGB/IR footage, see the
resulting mask immediately, and once a configuration works, export it as a
config file that the actual downstream pickup program consumes — so the
tuning tool and the deployed detector share exactly one implementation.

---

## 2. How it works

**What it is, in the project's own terms:** Input is video (RGB camera / IR
camera) or a still picture. The tool lets you adjust sliders and see the
resulting mask live. The output is a config JSON that other programs load
and run the same pipeline from.

**Overall flow:**
`RGB frame + IR frame → Pre-processing → Detection → Clean Mask → (User
Branches: extra parallel pipelines) → Combine Masks → Output`, where Output
is a 6-panel live preview GUI, a recording/screenshot, or an exported config
JSON / standalone `.py` script — the external choice of what happens next
(the "another main program" downstream) is up to the user.

**The pipeline is 3 stages per frame:**
1. **Pre-Morph (PM)** — runs on the raw image *before* detection; cleans up
   noise in the frame itself.
2. **Detection** — HSV / Lab / IR thresholding converts the (cleaned) image
   into a binary mask: cable pixels white, everything else black. This is
   the stage that has to deal with the hue-wraparound and lighting problems
   above.
3. **Morphology** — runs on the *mask* after detection: erode, dilate,
   close, open, a directional Gaussian blur with independent X/Y kernels,
   and AND/OR/XOR combination of masks. This fills gaps, removes noise dots,
   smooths the cable's shape, and merges the RGB and IR masks into one final
   clean mask.

**YOLO detection inside the pipeline.** Vision Analyzer's YOLO stage is not
tied to one model — it accepts any YOLO weights file (`.pt`) and any set of
classes, loaded through the Settings dialog. For this project it's loaded
with `drone_t_hook.pt` (classes: drone, T-hook), but the pipeline stage
itself is general-purpose: swap in a different model and it detects whatever
that model was trained on. The YOLO stage can be inserted at any point in
the 3-stage pipeline above (before PM, after PM, or per morphology step) in
one of three modes:
- **FOCUS** — keep only what's inside the box (e.g. zoom in on the T-hook so
  the color/threshold stage only has to look there).
- **SUBTRACT** — black out the box area (e.g. ignore the drone body so it
  can't be mistaken for the cable or the T-hook).
- **BOX ONLY** — just draw the boxes, for inspection.

Worth a line in the paper: Vision Analyzer isn't a drone/T-hook detector with
a UI bolted on — it's a general RGB/IR pipeline-tuning tool that this project
happens to configure with a drone + T-hook model. Swapping in a different
`.pt` file and class set would let the same tool tune a pipeline for a
completely different object. (I haven't confirmed whether the YOLO-Pose
Detection section of the deck actually reuses this same Vision Analyzer code
path or a separate script — worth checking before claiming that link in the
paper.)

**User branches.** Multiple pipelines can run in parallel on the same frame
(e.g. an RGB-mask branch and an IR-mask branch) and be combined into one
final mask — this is how you run multiple detection strategies at once and
merge the results rather than committing to a single strategy.

**What Vision Analyzer produces, and how it connects downstream:**

| Output | Format | Used by |
|---|---|---|
| Live 6-panel preview | GUI (6 views) | You, while tuning |
| Config file | `program_config.json` | The other main program |
| Recorded video | `.mp4` per view | Review / demo |
| Screenshot | `.png` | Report / slides |
| Standalone script | `.py` + `.png` flowchart | Deploy without the GUI |

The connection to the rest of the system is direct: tune sliders in Vision
Analyzer → save → the main pickup program loads `program_config.json`, reads
the cable-mask settings from it, and runs the *same* pipeline on live video —
no re-implementation, no drift between the tuned version and the deployed
version.

---

## 3. What I'd flag as most important / novel for the paper

Worth featuring:
- **The tool exists because the failure modes are numerous and interacting**
  (hue wraparound, lighting drift, moving T-hook, background clutter,
  downwash vibration) — framing Vision Analyzer as the answer to *that specific
  list* is stronger for the paper than describing it as a generic GUI. It
  ties the tool directly to your Problem Statement.
- **One config, two consumers.** The same `program_config.json` produced by
  interactive tuning is loaded and executed by the downstream pickup
  program — this is the core engineering contribution: there is exactly one
  implementation of the pipeline, not a GUI version and a separate
  "production" reimplementation that can drift apart.
- **The pipeline is explicitly 3 stages (PM → Detection → Morphology) with
  YOLO insertable at any of them, in one of three modes.** This is the
  clearest methodological point — it's a general recipe for combining a
  learned object detector with a classical color/threshold pipeline for a
  fine-grained sub-feature (the cable) whose signature only makes sense
  within a detected parent region.
- **Branches / parallel strategies merged into one mask.** Directly relevant
  to your planned October tape-color experiment: you'll be able to run an
  RGB-branch and an IR-branch (or two tape-color configs) side by side and
  compare, rather than testing one strategy at a time.

Probably skip or mention only in passing:
- The specific GUI mechanics (6-panel layout, deferred-commit number entries,
  Settings Apply/Cancel) — implementation/UX detail, not methodology.
- The directional Gaussian blur kernel split (X/Y) — a tuning knob, not a
  design contribution, unless you need a concrete example of a morphology
  parameter.
