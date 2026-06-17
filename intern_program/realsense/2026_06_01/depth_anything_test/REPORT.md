# Depth-Anything-V2 test — can it see depth on our clip?

Repo: https://github.com/DepthAnything/Depth-Anything-V2 (cloned into `repo/`)
Model: **Small / ViT-S** checkpoint (`checkpoints/depth_anything_v2_vits.pth`, 99 MB)
Run on `videos/realsense/recordings/20260427_152214/rgb.mp4`, GPU (RTX 5070 Ti).
Script: [test_depth.py](test_depth.py) → results in `outputs/`.

## Verdict: **YES, it sees depth.**

The monocular depth map is coherent and matches the scene geometry:

- the **ground plane** comes out as a clean near→far gradient (bright =
  near in the foreground, fading to dark far away);
- the **green tripod / T-hook structure** is clearly separated from the
  background wall (legs and post stand out in depth);
- consistent across all sampled frames (t = 5, 20, 31, 37, 50 s), depth
  std ≈ 1.8–2.1 over a 0.2–8.3 range, so there is real spatial structure,
  not a flat output.

See `outputs/depth_t*.png` (left = RGB, right = colourised depth).

## Important caveats for using it as a point cloud

1. **It is RELATIVE (affine-invariant inverse) depth, not metric.** The
   numbers are not millimetres. For a real-scale point cloud you need
   either:
   - the **Metric** variant (`Depth-Anything-V2-Metric`, indoor/outdoor
     fine-tunes) **+ the camera intrinsics** (fx, fy, cx, cy) to back-
     project to XYZ, or
   - a known reference length in-scene to fix the scale.

2. **Thin structures are NOT resolved.** The red **cable** (what we
   actually track) and the thin top bar are mostly washed out in the
   depth map — monocular depth blurs thin objects. The tripod legs show
   up, the cable does not.

## What this means for the project

- **For the SCENE / T-hook structure**: usable. With the Metric model +
  intrinsics you could get a believable point cloud of the hook and
  ground to reason about geometry (bar position, distances).
- **For the CABLE / wrap tracking**: depth alone is **not** enough — the
  cable is too thin to appear in the monocular depth. So depth would
  **complement** the colour pipeline (3D of the bar/structure), not
  replace the red-mask cable detection.

## Suggested next step (if you want to pursue point clouds)

Try the **metric** checkpoint and back-project with the RealSense
intrinsics we already record, then compare its bar distance to the V17
bar-in-crop estimate (~1.85 m on this clip). If they agree, depth is a
trustworthy 3D source for the structure. I can wire that up on request.
