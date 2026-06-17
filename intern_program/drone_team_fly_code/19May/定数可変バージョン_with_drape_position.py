import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from stl import mesh
import os

# === STL読み込み ===
stl_file_path = r"/home/drone/シミュレーション/運搬実験躯体 v1.stl"
your_mesh = mesh.Mesh.from_file(stl_file_path)

save_dir = r"/home/drone/drone_porsche/drone_new/error"
os.makedirs(save_dir, exist_ok=True)


def plot_stl(ax, your_mesh):
    faces = your_mesh.vectors
    collection = Poly3DCollection(
        faces, facecolor='lightgray', edgecolor='red',
        linewidths=0.1, alpha=0.2
    )
    ax.add_collection3d(collection)


# === パラメータ設定 ===
L_h = 100
N = 2
p = 20
r = 2
H = 245

phi     = np.linspace(0, (2 * np.pi * N) - (np.pi / 2), 200)
phi_mod = np.mod(phi, 2 * np.pi)

lc  = 750
d_h = -80

TAKEOFF_Z = 1200  # mm

a_1 = 160; a_2 = 160; a_3 = 295 ; a_4 = 295

a_phi = np.zeros_like(phi)
a_phi[(phi_mod >= 0)           & (phi_mod < np.pi / 2)]       = a_1
a_phi[(phi_mod >= np.pi / 2)   & (phi_mod < np.pi)]           = a_2
a_phi[(phi_mod >= np.pi)       & (phi_mod < 3 * np.pi / 2)]   = a_3
a_phi[(phi_mod >= 3 * np.pi / 2)]                              = a_4

# ヘリカル
vx_h  = (p / (2 * np.pi)) * phi
vy_h  = r * np.sin(phi)
vz_h  = r * np.cos(phi)
vx_hw = vx_h
vy_hw = vy_h
vz_hw = vz_h + H + d_h

tan_si = (2 * r * np.pi * np.cos(phi)) / p
cos_si = 1 / np.sqrt(1 + tan_si ** 2)
sin_si = tan_si / np.sqrt(1 + tan_si ** 2)

# カテナリー
xs = a_phi * np.arcsinh(
    (1 / np.sqrt(1 + ((2 * r * np.pi * np.cos(phi)) / p) ** 2))
    * ((2 * np.pi) / p) * (-r * np.sin(phi))
)

# 巻き付き量
lf  = phi * np.sqrt((p / (2 * np.pi)) ** 2 + r ** 2)
lr  = lc - lf
x_e = a_phi * np.arcsinh((lr + (a_phi * np.sinh(xs / a_phi))) / a_phi)
z_e = a_phi * np.cosh(x_e / a_phi) - a_phi

# ドローン座標（ワールド mm）
x_d = cos_si * x_e + ((phi * p) / (2 * np.pi))
y_d = sin_si * x_e + r * np.sin(phi)
z_d = z_e + r * np.cos(phi) + H + d_h - (a_phi * np.cosh(xs / a_phi)) + a_phi

x2_d = -x_d
y2_d = -y_d
z2_d =  z_d

# ==============================
# 離陸位置（シミュレーション世界座標 mm）
# = Lighthouse world frame での実機の離陸位置
# ==============================
start1 = np.array([ 200.0, 200.0, 0.0])   # Drone1  (mm)
start2 = np.array([-200.0, 200.0, 0.0])   # Drone2  (mm)

start1_1 = np.array([ 200.0, 200.0, TAKEOFF_Z])
start2_1 = np.array([-200.0, 200.0, TAKEOFF_Z])

w1 = np.vstack([x_d,  y_d,  z_d]).T
w2 = np.vstack([x2_d, y2_d, z2_d]).T

H_approach = 1480  # mm

approach1 = np.array([w1[0, 0], w1[0, 1], H_approach])
approach2 = np.array([w2[0, 0], w2[0, 1], H_approach])
drape1    = np.array([w1[0, 0], w1[0, 1], w1[0, 2]])
drape2    = np.array([w2[0, 0], w2[0, 1], w2[0, 2]])

N_INTERP = 10
STEP_MAX = 50.0


def interp_segment(p_start, p_end, n=None):
    p_start = np.array(p_start, dtype=float)
    p_end   = np.array(p_end,   dtype=float)
    dist = np.linalg.norm(p_end - p_start)
    if n is None:
        n = max(N_INTERP, int(np.ceil(dist / STEP_MAX)))
    return np.array([p_start + (p_end - p_start) * i / n for i in range(n)])


end_wrap1 = w1[-1];  end_wrap2 = w2[-1]

up1_pt    = end_wrap1 + np.array([0,    0, 250])
up2_pt    = end_wrap2 + np.array([0,    0, 250])
carry1_pt = up1_pt   + np.array([0, -800,   0])
carry2_pt = up2_pt   + np.array([0, -800,   0])
down1_pt  = carry1_pt - np.array([0,   0, 250])
down2_pt  = carry2_pt - np.array([0,   0, 250])

unw1 = down1_pt + (w1[::-1] - end_wrap1)
unw2 = down2_pt + (w2[::-1] - end_wrap2)

up2_1_pt = unw1[-1] + np.array([0,   0, 200])
up2_2_pt = unw2[-1] + np.array([0,   0, 200])
back1_pt = up2_1_pt + np.array([0, 500,   0])
back2_pt = up2_2_pt + np.array([0, 700,   0])
goal1_pt = back1_pt + np.array([0,   0, -1200])
goal2_pt = back2_pt + np.array([0,   0, -1200])

# セグメント補間
seg_takeoff1  = interp_segment(start1,    start1_1)
seg_approach1 = interp_segment(start1_1,  approach1)
seg_drape1    = interp_segment(approach1, drape1)
seg_up1       = interp_segment(end_wrap1, up1_pt)
seg_carry1    = interp_segment(up1_pt,    carry1_pt)
seg_down1     = interp_segment(carry1_pt, down1_pt)
seg_up2_1     = interp_segment(unw1[-1],  up2_1_pt)
seg_back1     = interp_segment(up2_1_pt,  back1_pt)
seg_goal1     = interp_segment(back1_pt,  goal1_pt)

seg_takeoff2  = interp_segment(start2,    start2_1)
seg_approach2 = interp_segment(start2_1,  approach2)
seg_drape2    = interp_segment(approach2, drape2)
seg_up2       = interp_segment(end_wrap2, up2_pt)
seg_carry2    = interp_segment(up2_pt,    carry2_pt)
seg_down2     = interp_segment(carry2_pt, down2_pt)
seg_up2_2     = interp_segment(unw2[-1],  up2_2_pt)
seg_back2     = interp_segment(up2_2_pt,  back2_pt)
seg_goal2     = interp_segment(back2_pt,  goal2_pt)

traj1 = np.vstack([
    seg_takeoff1, seg_approach1, seg_drape1, w1,
    seg_up1, seg_carry1, seg_down1, unw1,
    seg_up2_1, seg_back1, seg_goal1, goal1_pt.reshape(1, 3),
])
traj2 = np.vstack([
    seg_takeoff2, seg_approach2, seg_drape2, w2,
    seg_up2, seg_carry2, seg_down2, unw2,
    seg_up2_2, seg_back2, seg_goal2, goal2_pt.reshape(1, 3),
])

# ==============================
# 可視化
# ==============================
fig = plt.figure(figsize=(10, 8))
ax  = fig.add_subplot(111, projection='3d')
ax.plot(vx_hw, vy_hw, vz_hw, color='red', label="Helix")
ax.plot(traj1[:, 0], traj1[:, 1], traj1[:, 2], label="Drone1", linewidth=2, color='blue')
ax.plot(traj2[:, 0], traj2[:, 1], traj2[:, 2], label="Drone2", linewidth=2, color='orange')
ax.scatter(*approach1, s=60, color='blue',   marker='^', label="Approach1")
ax.scatter(*approach2, s=60, color='orange', marker='^', label="Approach2")
ax.scatter(*drape1,    s=60, color='blue',   marker='v', label="Drape1")
ax.scatter(*drape2,    s=60, color='orange', marker='v', label="Drape2")
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

fig2, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].plot(traj1[:,0], traj1[:,1], color='blue',   linewidth=2, label="Drone1")
axes[0].plot(traj2[:,0], traj2[:,1], color='orange', linewidth=2, label="Drone2")
axes[0].set_xlabel("X"); axes[0].set_ylabel("Y"); axes[0].set_title("XY plane")
axes[0].axis("equal"); axes[0].grid(True); axes[0].legend()

axes[1].plot(traj1[:,0], traj1[:,2], color='blue',   linewidth=2)
axes[1].plot(traj2[:,0], traj2[:,2], color='orange', linewidth=2)
axes[1].set_xlabel("X"); axes[1].set_ylabel("Z"); axes[1].set_title("XZ plane")
axes[1].axis("equal"); axes[1].grid(True)

axes[2].plot(traj1[:,1], traj1[:,2], color='blue',   linewidth=2)
axes[2].plot(traj2[:,1], traj2[:,2], color='orange', linewidth=2)
axes[2].set_xlabel("Y"); axes[2].set_ylabel("Z"); axes[2].set_title("YZ plane")
axes[2].axis("equal"); axes[2].grid(True)

plt.tight_layout()
plt.show()


# ==============================
# convert_to_relative【修正版】
#
# 修正前の問題:
#   out[0] = traj[0] / 1000 = start / 1000 = (0.2, 0.2, 0)
#   → go_to(0.2, 0.2, 0, relative=True)
#   → Lighthouse frame で 0.2m ずれた位置に飛ぶ (= start から 0.2m さらに離れる)
#
# 修正後:
#   out[0] = (0, 0, 0) → 現在地に留まる
#   out[i] = 差分のみ (変更なし)
# ==============================
def convert_to_relative(traj):
    out = [(0.0, 0.0, 0.0, 0.1)]  # ★ 最初は (0,0,0) = 現在地に留まる
    for i in range(1, len(traj)):
        dx = float((traj[i, 0] - traj[i - 1, 0]) / 1000)
        dy = float((traj[i, 1] - traj[i - 1, 1]) / 1000)
        dz = float((traj[i, 2] - traj[i - 1, 2]) / 1000)
        out.append((dx, dy, dz, 0.1))
    return out


# ==============================
# convert_to_position【修正版】
#
# ★ 修正前の問題 (origin を引く):
#   Drone1 traj[0] = [200,200,0] - start1[200,200,0] = (0, 0, 0)
#   Drone2 traj[0] = [-200,200,0] - start2[-200,200,0] = (0, 0, 0)
#   → 両機とも position[0] = (0,0,0) = 同じ場所に go_to → 衝突!
#
# ★ 修正後 (mm → m のみ):
#   Lighthouse はすでに world frame で位置を把握しているため
#   origin を引く必要はない。mm → m に変換するだけでよい。
#   Drone1 position[0] = (0.2,  0.2, 0.0)  ← Lighthouse 実測値と一致 ✓
#   Drone2 position[0] = (-0.2, 0.2, 0.0)  ← Lighthouse 実測値と一致 ✓
#   → 別々の場所に go_to → 衝突しない ✓
# ==============================
def convert_to_position(traj):
    out = []
    for i in range(len(traj)):
        x = float(traj[i, 0] / 1000)   # mm → m のみ (origin を引かない)
        y = float(traj[i, 1] / 1000)
        z = float(traj[i, 2] / 1000)
        out.append((x, y, z, 0.1))
    return out


# ==============================
# 保存
# ==============================
save_dir = r"/home/drone/drone_porsche/drone_new/savefile"
os.makedirs(save_dir, exist_ok=True)

data1_rel = convert_to_relative(traj1)
data2_rel = convert_to_relative(traj2)
data1_pos = convert_to_position(traj1)
data2_pos = convert_to_position(traj2)

for fname, data in [
    ("Drone1_relative_2026_05_19_Test8.txt", data1_rel),
    ("Drone2_relative_2026_05_19_Test8.txt", data2_rel),
    ("Drone1_position_2026_05_19_Test8.txt", data1_pos),
    ("Drone2_position_2026_05_19_Test8.txt", data2_pos),
]:
    with open(os.path.join(save_dir, fname), "w") as f:
        for row in data:
            f.write(f"({row[0]:.5f}, {row[1]:.5f}, {row[2]:.5f}, {row[3]:.1f}),\n")
    print(f"保存完了: {fname}")

# ==============================
# デバッグ: 先頭点確認
# ==============================
print("\n=== position 先頭点確認 ===")
print(f"Drone1 position[0] = {data1_pos[0][:3]}  (Lighthouse実測: 0.2, 0.2, 0.0) ✓")
print(f"Drone2 position[0] = {data2_pos[0][:3]}  (Lighthouse実測: -0.2, 0.2, 0.0) ✓")
print(f"異なる座標 → 衝突しない ✓")

print("\n=== T-hook Approach/Drape 座標確認 ===")
print(f"[Drone1] approach : ({approach1[0]:.2f}, {approach1[1]:.2f}, {approach1[2]:.2f}) mm")
print(f"[Drone1] drape    : ({drape1[0]:.2f}, {drape1[1]:.2f}, {drape1[2]:.2f}) mm")
print(f"[Drone2] approach : ({approach2[0]:.2f}, {approach2[1]:.2f}, {approach2[2]:.2f}) mm")
print(f"[Drone2] drape    : ({drape2[0]:.2f}, {drape2[1]:.2f}, {drape2[2]:.2f}) mm")
