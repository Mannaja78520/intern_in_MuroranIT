import numpy as np
import matplotlib.pyplot as plt
import re
import ast

# ==============================
# ファイルパス設定
# ==============================
LOG_E7_FILE  = r"/home/drone/drone_porsche/drone_new/15May/LogFile/LogE7_2026_05_15_Test2.txt"
LOG_E6_FILE  = r"/home/drone/drone_porsche/drone_new/15May/LogFile/LogE6_2026_05_15_Test2.txt"

# ★ モード選択: 'relative' または 'position'
PLAN_MODE = 'relative'   # ← ここを切り替えるだけでOK

PLAN_D1_RELATIVE = r"/home/drone/drone_porsche/drone_new/savefile/Drone1_relative_2026_05_15_Test2.txt"
PLAN_D2_RELATIVE = r"/home/drone/drone_porsche/drone_new/savefile/Drone2_relative_2026_05_15_Test2.txt"
PLAN_D1_POSITION = r"/home/drone/drone_porsche/drone_new/savefile/Drone1_position_2026_05_15_Test2.txt"
PLAN_D2_POSITION = r"/home/drone/drone_porsche/drone_new/savefile/Drone2_position_2026_05_15_Test2.txt"


# ==============================
# 実飛行ログ読み込み  (m → mm)
# ==============================
def load_flight_log(filepath):
    timestamps, xs, ys, zs = [], [], [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(',')
            if len(parts) < 4:
                continue
            try:
                t = float(parts[0])
                x = float(parts[1]) * 1000
                y = float(parts[2]) * 1000
                z = float(parts[3]) * 1000
                timestamps.append(t)
                xs.append(x); ys.append(y); zs.append(z)
            except ValueError:
                continue
    return np.array(timestamps), np.array(xs), np.array(ys), np.array(zs)


# ==============================
# 計画軌道【Relative モード】
#   各行: (dx, dy, dz, duration)  単位 m
#   ★ 修正済み simulation は relative[0] = (0,0,0) なので
#     cumsum がそのまま Crazyflie フレームの絶対座標になる
#   → * 1000 で mm に変換してプロット
# ==============================
def load_planned_relative(filepath):
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            nums = re.findall(r'[-+]?\d*\.?\d+', line)
            if len(nums) >= 3:
                rows.append([float(nums[0]), float(nums[1]), float(nums[2])])
    rel = np.array(rows)                    # (N,3)  単位 m
    abs_traj = np.cumsum(rel, axis=0) * 1000  # m → mm
    return abs_traj


# ==============================
# 計画軌道【Position モード】
#   各行: (x, y, z, duration)  単位 m  (離陸点を原点とした絶対座標)
#   ★ cumsum 不要 — そのまま * 1000 で mm に変換するだけ
# ==============================
def load_planned_position(filepath):
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip().rstrip(',')
            if not line:
                continue
            try:
                row = ast.literal_eval(line)
                if len(row) >= 3:
                    rows.append([float(row[0]), float(row[1]), float(row[2])])
            except Exception:
                nums = re.findall(r'[-+]?\d*\.?\d+', line)
                if len(nums) >= 3:
                    rows.append([float(nums[0]), float(nums[1]), float(nums[2])])
    pos = np.array(rows)          # (N,3)  単位 m
    abs_traj = pos * 1000         # m → mm  ★ cumsum しない
    return abs_traj


# ==============================
# データ読み込み
# ==============================
print(f"Plan mode: {PLAN_MODE}")
print("Loading flight logs...")
t1, x1, y1, z1 = load_flight_log(LOG_E7_FILE)
t2, x2, y2, z2 = load_flight_log(LOG_E6_FILE)
print(f"  LogE7 (Drone1): {len(x1)} points")
print(f"  LogE6 (Drone2): {len(x2)} points")

print("Loading planned trajectories...")
if PLAN_MODE == 'position':
    plan1 = load_planned_position(PLAN_D1_POSITION)
    plan2 = load_planned_position(PLAN_D2_POSITION)
else:
    plan1 = load_planned_relative(PLAN_D1_RELATIVE)
    plan2 = load_planned_relative(PLAN_D2_RELATIVE)
print(f"  Plan Drone1: {len(plan1)} points")
print(f"  Plan Drone2: {len(plan2)} points")


# ==============================
# 3D プロット
# ==============================
fig = plt.figure(figsize=(11, 8))
ax  = fig.add_subplot(111, projection='3d')

ax.plot(plan1[:, 0], plan1[:, 1], plan1[:, 2],
        color='blue',   linewidth=1.2, linestyle='--', alpha=0.5, label="Plan Drone1")
ax.plot(plan2[:, 0], plan2[:, 1], plan2[:, 2],
        color='orange', linewidth=1.2, linestyle='--', alpha=0.5, label="Plan Drone2")
ax.plot(x1, y1, z1, color='blue',   linewidth=1.5, label="Log E7 (Drone1)")
ax.plot(x2, y2, z2, color='orange', linewidth=1.5, label="Log E6 (Drone2)")

if len(x1): ax.scatter(x1[0], y1[0], z1[0], s=60, color='blue',   marker='o', zorder=5)
if len(x2): ax.scatter(x2[0], y2[0], z2[0], s=60, color='orange', marker='o', zorder=5)

ax.set_xlabel("X (mm)"); ax.set_ylabel("Y (mm)"); ax.set_zlabel("Z (mm)")
ax.set_title(f"3D Trajectory  (solid=actual, dashed=planned [{PLAN_MODE}])")
ax.legend(fontsize=8)
plt.tight_layout()

save3d = r"/home/drone/drone_porsche/drone_new/15May/flight3d_2026_05_15_Test2.png"
plt.savefig(save3d, dpi=150)
print(f"Saved: {save3d}")


# ==============================
# 2D 投影 (XY / XZ / YZ)
# ==============================
fig2, axes = plt.subplots(1, 3, figsize=(16, 5))

proj_cfg = [
    (axes[0], x1, y1, x2, y2, plan1[:,0], plan1[:,1], plan2[:,0], plan2[:,1],
     "X (mm)", "Y (mm)", "XY plane"),
    (axes[1], x1, z1, x2, z2, plan1[:,0], plan1[:,2], plan2[:,0], plan2[:,2],
     "X (mm)", "Z (mm)", "XZ plane"),
    (axes[2], y1, z1, y2, z2, plan1[:,1], plan1[:,2], plan2[:,1], plan2[:,2],
     "Y (mm)", "Z (mm)", "YZ plane"),
]

for ax2, a1, b1, a2, b2, pa1, pb1, pa2, pb2, xlabel, ylabel, title in proj_cfg:
    ax2.plot(pa1, pb1, color='blue',   linewidth=1.2, linestyle='--', alpha=0.4, label="Plan Drone1")
    ax2.plot(pa2, pb2, color='orange', linewidth=1.2, linestyle='--', alpha=0.4, label="Plan Drone2")
    ax2.plot(a1,  b1,  color='blue',   linewidth=1.5, label="Log E7 (Drone1)")
    ax2.plot(a2,  b2,  color='orange', linewidth=1.5, label="Log E6 (Drone2)")
    ax2.set_xlabel(xlabel); ax2.set_ylabel(ylabel); ax2.set_title(title)
    ax2.axis("equal"); ax2.grid(True); ax2.legend(fontsize=7)

plt.suptitle(f"2D Projections  (solid=actual log, dashed=planned [{PLAN_MODE}])",
             y=1.01, fontsize=11)
plt.tight_layout()

save2d = r"/home/drone/drone_porsche/drone_new/15May/flight2d_2026_05_15_Test2.png"
plt.savefig(save2d, dpi=150, bbox_inches='tight')
print(f"Saved: {save2d}")

plt.show()
print("Done.")
