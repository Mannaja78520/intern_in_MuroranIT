import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation
from stl import mesh
import os

# === STL読み込み ===
stl_file_path = r"/home/drone/シミュレーション/運搬実験躯体 v1.stl"
your_mesh = mesh.Mesh.from_file(stl_file_path)

# ==============================
# 保存先ディレクトリ（ここを変更するだけでOK）
# ==============================

save_dir = r"/home/drone/drone_porsche/drone_new/error"
os.makedirs(save_dir, exist_ok=True)


def plot_stl(ax, your_mesh):
    faces = your_mesh.vectors
    collection = Poly3DCollection(
        faces,
        facecolor='lightgray',
        edgecolor='red',
        linewidths=0.1,
        alpha=0.2
    )
    ax.add_collection3d(collection)

# === パラメータ設定 ===
L_h = 100
N = 2
p = 20
r = 2
H = 245

phi = np.linspace(0, (2 * np.pi * N) - (np.pi /2), 200)
phi_mod = np.mod(phi, 2*np.pi)

lc = 750

d_h = -100

# ==============================
# Takeoff height (mm) — T-hook を origin とした高さ
# ドローンがT-hookの真上に到達する高さ（離陸高さと同じ）
# ==============================
TAKEOFF_Z = 1200  # mm

# === 元の a は削除せずコメントアウト ===
# a = 500

# ==============================
# φ区間ごとの a 定義
# ==============================
a_1 = 170   # 0 ~ π/2
a_2 = 170   # π/2 ~ π
a_3 = 215   # π ~ 3π/2
a_4 = 215   # 3π/2 ~ 2π
# ==============================
# φ に依存する a(φ)
# ==============================
a_phi = np.zeros_like(phi)
T_phi = np.zeros_like(phi)


a_phi[(phi_mod >= 0) & (phi_mod < np.pi/2)] = a_1
a_phi[(phi_mod >= np.pi/2) & (phi_mod < np.pi)] = a_2
a_phi[(phi_mod >= np.pi) & (phi_mod < 3*np.pi/2)] = a_3
a_phi[(phi_mod >= 3*np.pi/2)] = a_4



# ==============================
# ヘリカル
# ==============================
vx_h = (p / (2 * np.pi)) * phi
vy_h = r * np.sin(phi)
vz_h = r * np.cos(phi)

vx_hw = vx_h
vy_hw = vy_h
vz_hw = vz_h + H +d_h

d_vx_h = p / (2 * np.pi)
d_vy_h = r * np.cos(phi)
d_vz_h = -r * np.sin(phi)

tan_si = (2 * r * np.pi * np.cos(phi)) / p
cos_si = 1 / np.sqrt(1 + tan_si**2)
sin_si = tan_si / np.sqrt(1 + tan_si**2)

# ==============================
# カテナリー
# ==============================
xs = a_phi * np.arcsinh(
    (1 / np.sqrt(1 + ((2 * r * np.pi * np.cos(phi)) / p)**2))
    * ((2 * np.pi) / p)
    * (-r * np.sin(phi))
)

vx_t = xs
vy_t = 0
vz_t = a_phi * np.cosh(xs / a_phi) - a_phi

d_vx_t = 1
d_vy_t = 0
d_vz_t = np.sinh(xs / a_phi)

# ==============================
# 巻き付き量
# ==============================
lf = phi * np.sqrt((p / (2 * np.pi))**2 + r**2)
lr = lc - lf

x_e = a_phi * np.arcsinh(
    (lr + (a_phi * np.sinh(xs / a_phi))) / a_phi
)

z_e = a_phi * np.cosh(x_e / a_phi) - a_phi

# ==============================
# ドローン座標（ワールド）
# ==============================
x_d = cos_si * x_e + ((phi * p) / (2 * np.pi))
y_d = sin_si * x_e + r * np.sin(phi)
z_d = (
    z_e
    + r * np.cos(phi)
    + H +d_h
    - (a_phi * np.cosh(xs / a_phi))
    + a_phi
)

x2_d = -x_d
y2_d = -y_d
z2_d = z_d

# ==============================
# 軌道構成
# ==============================
dalta_t = 0.1

start1 = np.array([200, 200, 0])
start2 = np.array([-200, 200, 0])

# 離陸後の高さ（同じ XY, Z=TAKEOFF_Z）
start1_1 = np.array([200, 200, TAKEOFF_Z])
start2_1 = np.array([-200, 200, TAKEOFF_Z])

w1 = np.vstack([x_d, y_d, z_d]).T
w2 = np.vstack([x2_d, y2_d, z2_d]).T

# ==============================
# T-hook アプローチ＆ドレープフェーズ
# ==============================
# H_approach: T-hook 真上に到達するときの高さ (mm)
# TAKEOFF_Z と分けることで、離陸高さとアプローチ高さを独立して調整できる
# 例: TAKEOFF_Z=1200 (離陸), H_approach=900 (T-hook 真上に来るときの高さ)
H_approach = 1480  # mm  ← ここを変更してアプローチ高さを調整

approach1 = np.array([w1[0, 0], w1[0, 1], H_approach])
approach2 = np.array([w2[0, 0], w2[0, 1], H_approach])

drape1 = np.array([w1[0, 0], w1[0, 1], w1[0, 2]])
drape2 = np.array([w2[0, 0], w2[0, 1], w2[0, 2]])

# ==============================
# 補間ユーティリティ
#   全セグメントを N_INTERP 点に等分割
#   始点を含み終点を含まない → vstack で重複しない
# ==============================
N_INTERP   = 10     # ← 全セグメントの最低分割数
STEP_MAX   = 50.0   # ← 1点あたりの最大移動距離 (mm)。小さいほど滑らか

def interp_segment(p_start, p_end, n=None):
    """
    p_start → p_end を補間して返す（終点は含まない）。
    n が None のとき: 距離 / STEP_MAX と N_INTERP の大きい方を自動採用。
    n を明示指定したときはその値を使う。
    """
    p_start = np.array(p_start, dtype=float)
    p_end   = np.array(p_end,   dtype=float)
    dist = np.linalg.norm(p_end - p_start)
    if n is None:
        n = max(N_INTERP, int(np.ceil(dist / STEP_MAX)))
    return np.array([
        p_start + (p_end - p_start) * i / n
        for i in range(n)
    ])

# ==============================
# 全 waypoint の定義
# ==============================
end_wrap1 = w1[-1]
end_wrap2 = w2[-1]

up1_pt    = end_wrap1 + np.array([0, 0, 250])
up2_pt    = end_wrap2 + np.array([0, 0, 250])

carry1_pt = up1_pt + np.array([0, -800, 0])
carry2_pt = up2_pt + np.array([0, -800, 0])

down1_pt  = carry1_pt - np.array([0, 0, 250])
down2_pt  = carry2_pt - np.array([0, 0, 250])

unw1 = down1_pt + (w1[::-1] - end_wrap1)
unw2 = down2_pt + (w2[::-1] - end_wrap2)

up2_1_pt  = unw1[-1] + np.array([0, 0, 200])
up2_2_pt  = unw2[-1] + np.array([0, 0, 200])

back1_pt  = up2_1_pt + np.array([0, 500, 0])
back2_pt  = up2_2_pt + np.array([0, 700, 0])

goal1_pt  = back1_pt + np.array([0, 0, -1200])
goal2_pt  = back2_pt + np.array([0, 0, -1200])

# ==============================
# Drone1: 全セグメントを N_INTERP 点に分割
# ==============================
# --- 離陸・アプローチ・ドレープ ---
seg_takeoff1  = interp_segment(start1,      start1_1)    # 地面 → 離陸高度
seg_approach1 = interp_segment(start1_1,    approach1)   # 離陸高度 → T-hook 真上（水平）
seg_drape1    = interp_segment(approach1,   drape1)      # T-hook 真上 → wrapping 開始高度（降下）
# --- 搬送フェーズ ---
seg_up1       = interp_segment(end_wrap1,   up1_pt)      # wrapping終了 → 上昇
seg_carry1    = interp_segment(up1_pt,      carry1_pt)   # 上昇完了 → 水平搬送
seg_down1     = interp_segment(carry1_pt,   down1_pt)    # 搬送完了 → 降下
# --- 帰還フェーズ ---
seg_up2_1     = interp_segment(unw1[-1],    up2_1_pt)    # unwrapping終了 → 上昇
seg_back1     = interp_segment(up2_1_pt,    back1_pt)    # 上昇完了 → 後退
seg_goal1     = interp_segment(back1_pt,    goal1_pt)    # 後退完了 → 着陸降下

# ==============================
# Drone2: 全セグメントを N_INTERP 点に分割
# ==============================
seg_takeoff2  = interp_segment(start2,      start2_1)
seg_approach2 = interp_segment(start2_1,    approach2)
seg_drape2    = interp_segment(approach2,   drape2)
seg_up2       = interp_segment(end_wrap2,   up2_pt)
seg_carry2    = interp_segment(up2_pt,      carry2_pt)
seg_down2     = interp_segment(carry2_pt,   down2_pt)
seg_up2_2     = interp_segment(unw2[-1],    up2_2_pt)
seg_back2     = interp_segment(up2_2_pt,    back2_pt)
seg_goal2     = interp_segment(back2_pt,    goal2_pt)

# エイリアス（可視化コードとの互換性）
up1    = up1_pt;    carry1 = carry1_pt; down1 = down1_pt
up2    = up2_pt;    carry2 = carry2_pt; down2 = down2_pt
up2_1  = up2_1_pt;  back1  = back1_pt;  goal1 = goal1_pt
up2_2  = up2_2_pt;  back2  = back2_pt;  goal2 = goal2_pt

# ==============================
# traj 組み立て — 全セグメント補間済み
# ==============================
traj1 = np.vstack([
    seg_takeoff1,     # 地面 → 離陸高度          (N_INTERP 点)
    seg_approach1,    # 離陸高度 → T-hook 真上    (N_INTERP 点)  ← 速すぎ問題を解消
    seg_drape1,       # T-hook 真上 → wrapping Z  (N_INTERP 点)  ← ロープ安定化
    w1,               # wrapping 軌道
    seg_up1,          # wrapping終了 → 上昇       (N_INTERP 点)
    seg_carry1,       # 上昇完了 → 水平搬送       (N_INTERP 点)
    seg_down1,        # 搬送完了 → 降下           (N_INTERP 点)
    unw1,             # unwrapping 軌道
    seg_up2_1,        # unwrapping終了 → 上昇     (N_INTERP 点)
    seg_back1,        # 上昇完了 → 後退           (N_INTERP 点)
    seg_goal1,        # 後退完了 → 着陸降下       (N_INTERP 点)
    goal1.reshape(1, 3),
])
traj2 = np.vstack([
    seg_takeoff2,
    seg_approach2,
    seg_drape2,
    w2,
    seg_up2,
    seg_carry2,
    seg_down2,
    unw2,
    seg_up2_2,
    seg_back2,
    seg_goal2,
    goal2.reshape(1, 3),
])

# ==============================
# 可視化
# ==============================
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot(vx_hw, vy_hw, vz_hw, color='red', label="Helix")
ax.plot(traj1[:,0], traj1[:,1], traj1[:,2], label="Drone1", linewidth=2, color='blue')
ax.plot(traj2[:,0], traj2[:,1], traj2[:,2], label="Drone2", linewidth=2, color='orange')

ax.scatter(w1[:,0], w1[:,1], w1[:,2], s=5, color='blue')
ax.scatter(w2[:,0], w2[:,1], w2[:,2], s=5, color='orange')

# approach/drape 点を強調表示
ax.scatter(*approach1, s=60, color='blue', marker='^', label="Approach1")
ax.scatter(*approach2, s=60, color='orange', marker='^', label="Approach2")
ax.scatter(*drape1, s=60, color='blue', marker='v', label="Drape1")
ax.scatter(*drape2, s=60, color='orange', marker='v', label="Drape2")

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
#ax.set_title("all pass")
#ax.legend()

# ==============================
# 2D 投影（XY, XZ, YZ 平面）
# ==============================
fig2, axes = plt.subplots(1, 3, figsize=(15, 5))

# ---- XY 平面 ----
axes[0].plot(vx_hw, vy_hw, color='red', label="Helix")
axes[0].plot(traj1[:,0], traj1[:,1], color='blue', linewidth=2, label="Drone1")
axes[0].plot(traj2[:,0], traj2[:,1], color='orange', linewidth=2, label="Drone2")
axes[0].scatter(w1[:,0], w1[:,1], s=5, color='blue')
axes[0].scatter(w2[:,0], w2[:,1], s=5, color='orange')
axes[0].scatter(approach1[0], approach1[1], s=60, color='blue', marker='^')
axes[0].scatter(approach2[0], approach2[1], s=60, color='orange', marker='^')
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")
axes[0].set_title("XY plane")
axes[0].axis("equal")
axes[0].grid(True)

# ---- XZ 平面 ----
axes[1].plot(vx_hw, vz_hw, color='red', label="Helix")
axes[1].plot(traj1[:,0], traj1[:,2], color='blue', linewidth=2, label="Drone1")
axes[1].plot(traj2[:,0], traj2[:,2], color='orange', linewidth=2, label="Drone2")
axes[1].scatter(w1[:,0], w1[:,2], s=5, color='blue')
axes[1].scatter(w2[:,0], w2[:,2], s=5, color='orange')
axes[1].set_xlabel("X")
axes[1].set_ylabel("Z")
axes[1].set_title("XZ plane")
axes[1].axis("equal")
axes[1].grid(True)

# ---- YZ 平面 ----
axes[2].plot(vy_hw, vz_hw, color='red', label="Helix")
axes[2].plot(traj1[:,1], traj1[:,2], color='blue', linewidth=2, label="Drone1")
axes[2].plot(traj2[:,1], traj2[:,2], color='orange', linewidth=2, label="Drone2")
axes[2].scatter(w1[:,1], w1[:,2], s=5, color='blue')
axes[2].scatter(w2[:,1], w2[:,2], s=5, color='orange')
axes[2].set_xlabel("Y")
axes[2].set_ylabel("Z")
axes[2].set_title("YZ plane")
axes[2].axis("equal")
axes[2].grid(True)

# 凡例は1つだけ表示
#axes[0].legend()

plt.tight_layout()
plt.show()


# ==============================
# 相対座標変換
# ==============================
def convert_to_relative(traj):
    out = []

    out.append((
        float(traj[0,0] / 1000),
        float(traj[0,1] / 1000),
        float(traj[0,2] / 1000),
        0.1
    ))

    for i in range(1, len(traj)):
        dx = float((traj[i,0] - traj[i-1,0]) / 1000)
        dy = float((traj[i,1] - traj[i-1,1]) / 1000)
        dz = float((traj[i,2] - traj[i-1,2]) / 1000)
        out.append((dx, dy, dz, 0.1))

    return out


# ==============================
# 保存
# ==============================
save_dir = r"/home/drone/drone_porsche/drone_new/savefile"
os.makedirs(save_dir, exist_ok=True)

data1 = convert_to_relative(traj1)
data2 = convert_to_relative(traj2)

with open(os.path.join(save_dir, "Drone1_relative_2026_05_15_Test2.txt"), "w") as f:
    for row in data1:
        f.write(
            f"({row[0]:.5f}, {row[1]:.5f}, {row[2]:.5f}, {row[3]:.1f}),\n"
        )

with open(os.path.join(save_dir, "Drone2_relative_2026_05_15_Test2.txt"), "w") as f:
    for row in data2:
        f.write(
            f"({row[0]:.5f}, {row[1]:.5f}, {row[2]:.5f}, {row[3]:.1f}),\n"
        )


print("相対座標保存完了")

# ==============================
# デバッグ用: approach/drape 点の座標確認
# ==============================
print("\n=== T-hook Approach/Drape 座標確認 ===")
print(f"[Drone1] approach : XY=({approach1[0]:.2f}, {approach1[1]:.2f})  Z={approach1[2]:.2f} mm")
print(f"[Drone1] drape    : XY=({drape1[0]:.2f}, {drape1[1]:.2f})  Z={drape1[2]:.2f} mm")
print(f"[Drone2] approach : XY=({approach2[0]:.2f}, {approach2[1]:.2f})  Z={approach2[2]:.2f} mm")
print(f"[Drone2] drape    : XY=({drape2[0]:.2f}, {drape2[1]:.2f})  Z={drape2[2]:.2f} mm")
print(f"[w1[0]] wrapping start : ({w1[0,0]:.2f}, {w1[0,1]:.2f}, {w1[0,2]:.2f}) mm")
print(f"[w2[0]] wrapping start : ({w2[0,0]:.2f}, {w2[0,1]:.2f}, {w2[0,2]:.2f}) mm")
