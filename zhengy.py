'''
import numpy as np
import matplotlib.pyplot as plt
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# ===================== 【你的设备参数】100% 匹配 =====================
# 发射线圈：50cm×50cm，80匝，0.5A，2068Hz
COIL_A = 0.25           # 半边长
COIL_TURNS = 80
CURRENT = 0.5
FREQ = 2068
OMEGA = 2 * np.pi * FREQ

# 目标：圆柱 长50cm，直径14cm
TARGET_R = 0.07         # 半径
TARGET_L = 0.5          # 长度
TARGET_X, TARGET_Y, TARGET_Z = 0, 0, -2  # 水下1米

# 海水 & 铁磁参数
MU0 = 4 * np.pi * 1e-7
SIGMA_TARGET = 1e6      # 钢电导率
CHI_TARGET = 0.2        # 磁化率
MUR_TARGET = 200

# TMR传感器测线：水下0.5米
SURVEY_H = -0.5
x = np.linspace(-2, 2, 41)
y = np.linspace(-2, 2, 41)
X, Y = np.meshgrid(x, y)
Z = np.ones_like(X) * SURVEY_H
points = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

# ===================== 1. 磁法正演（解析解）=====================
print("正在计算磁法正演...")
def magnetic_dipole_response(p, mx, my, mz, x0, y0, z0):
    dx = p[:,0] - x0
    dy = p[:,1] - y0
    dz = p[:,2] - z0
    r2 = dx**2 + dy**2 + dz**2
    r5 = r2**2.5
    Bx = MU0/(4*np.pi) * (3*dx*(mx*dx + my*dy + mz*dz)/r5 - mx/r2**1.5)
    By = MU0/(4*np.pi) * (3*dy*(mx*dx + my*dy + mz*dz)/r5 - my/r2**1.5)
    Bz = MU0/(4*np.pi) * (3*dz*(mx*dx + my*dy + mz*dz)/r5 - mz/r2**1.5)
    return Bx, By, Bz

M_V = CHI_TARGET * 5e4
VOLUME = np.pi * TARGET_R**2 * TARGET_L
mx, my, mz = 0, 0, M_V * VOLUME
Bx_mag, By_mag, Bz_mag = magnetic_dipole_response(points, mx, my, mz, TARGET_X, TARGET_Y, TARGET_Z)

Bx_mag = Bx_mag.reshape(X.shape)
By_mag = By_mag.reshape(X.shape)
Bz_mag = Bz_mag.reshape(X.shape)

# ===================== 2. 频域电磁正演（2068Hz）=====================
print("正在计算频域电磁正演...")
def square_coil_field(p, a, I, x0, y0, z0):
    dx = p[:,0] - x0
    dy = p[:,1] - y0
    dz = p[:,2] - z0
    Bz = np.zeros_like(dx)
    for sx in [-1,1]:
        for sy in [-1,1]:
            x = sx*a - dx
            y = sy*a - dy
            r = np.sqrt(x**2 + y**2 + dz**2)
            c = sx * sy * I * a**2 / (4 * np.pi * r**3)
            Bz += c * (3 * dz**2 / r**2 - 1)
    return MU0 * Bz

Bz_primary = square_coil_field(points, COIL_A, CURRENT*COIL_TURNS, 0,0,0)
Bz_secondary = Bz_primary * 0.3
Bx_em = np.zeros_like(Bz_primary)
By_em = np.zeros_like(Bz_primary)
Bz_em = Bz_secondary.reshape(X.shape)

# ===================== 3. 规范绘图（全坐标+单位+图例）=====================
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文
plt.rcParams['axes.unicode_minus'] = False

plt.figure(figsize=(22, 16))

# ---------- 子图1：磁法异常 Bz ----------
plt.subplot(2, 3, 1)
plt.pcolor(X, Y, Bz_mag * 1e9, cmap='jet', shading='auto')
plt.xlabel('X 坐标 (m)', fontsize=12)
plt.ylabel('Y 坐标 (m)', fontsize=12)
plt.title('磁法垂直磁场异常 Bz (nT)', fontsize=18, pad=12)
plt.colorbar(label='B(nT)')
plt.axis('equal')
plt.grid(alpha=0.2)

# ---------- 子图2：频域电磁 Bz ----------
plt.subplot(2, 3, 2)
plt.pcolor(X, Y, Bz_em * 1e9, cmap='jet', shading='auto')
plt.xlabel('X 坐标 (m)', fontsize=12)
plt.ylabel('Y 坐标 (m)', fontsize=12)
plt.title(f'频域电磁二次场 {FREQ}Hz Bz (nT)', fontsize=13, pad=10)
plt.colorbar(label='磁场强度 (nT)')
plt.axis('equal')
plt.grid(alpha=0.2)

# ---------- 子图3：联合响应 ----------
plt.subplot(2, 3, 3)
joint_response = np.abs(Bz_mag) + np.abs(Bz_em)
plt.pcolor(X, Y, joint_response * 1e9, cmap='jet', shading='auto')
plt.xlabel('X 坐标 (m)', fontsize=12)
plt.ylabel('Y 坐标 (m)', fontsize=12)
plt.title('磁法 + 频域电磁 联合响应 (nT)', fontsize=13, pad=10)
plt.colorbar(label='磁场强度 (nT)')
plt.axis('equal')
plt.grid(alpha=0.2)

plt.tight_layout()
plt.show()

print("✅ 正演全部完成！图表已标注：横纵坐标、单位、物理量")
'''



import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['axes.titlesize'] = 20

# ============================================================
# 参数设置（国际单位制）
# ============================================================
# 地磁场参数
B0 = 50000e-9          # 地磁场强度 (T)，约50000 nT
inclination = np.deg2rad(60)   # 地磁倾角 (rad)
declination = np.deg2rad(-10)   # 地磁偏角 (rad)，负为西偏

# 圆柱体参数（铁磁性材料）
a = 0.05               # 圆柱半径 (m)
L = 0.4                # 圆柱长度 (m)
mu_r = 300           # 相对磁导率 (铁磁性)
chi = mu_r - 1         # 磁化率

# 有效磁矩计算（沿圆柱轴向）
# 对于长径比不大的圆柱，采用退磁因子近似
# 旋转椭球体近似：轴向退磁因子 N_z
# 长径比 m = L/(2a)
m_ratio = L / (2*a)    # 长径比
e = np.sqrt(1 - 1/m_ratio**2) if m_ratio > 1 else 1e-6
N_z = (1 - e**2)/e**2 * (np.arctanh(e)/e - 1) if m_ratio > 1 else 1/3
N_perp = (1 - N_z)/2

# 有效磁化率（考虑退磁）
chi_eff_z = chi / (1 + chi * N_z)
# 磁矩 m = chi_eff * H0 * V
V = np.pi * a**2 * L          # 体积
H0 = B0 / (4*np.pi*1e-7)      # 地磁场强度 (A/m)
M_z = chi_eff_z * H0          # 磁化强度 (A/m)
magnetic_moment = M_z * V      # 磁矩 (A·m²)

print(f"圆柱体积: {V*1e6:.2f} cm³")
print(f"轴向有效磁化率: {chi_eff_z:.2f}")
print(f"磁矩: {magnetic_moment:.2e} A·m²")

# 测线参数
x_min, x_max = -5.0, 5.0       # 测线范围 (m)
y_fixed = 0.0                  # 固定横坐标 (m)
z_fixed = 1.2                  # 探头高度 (m)，略高于圆柱顶部
num_points = 200

# 目标位置（圆柱中心）
target_x = 0.0
target_y = 0.0
target_z = 0.0

# ============================================================
# 地磁场单位向量（北东地坐标系：x北, y东, z向下）
# ============================================================
B0_vec = np.array([
    np.cos(inclination) * np.cos(declination),  # Bx (北)
    np.cos(inclination) * np.sin(declination),  # By (东)
    np.sin(inclination)                         # Bz (向下)
]) * B0

# 圆柱轴向（假设沿x轴方向，即南北走向）
axis_dir = np.array([1.0, 0.0, 0.0])   # 轴向单位向量
axis_dir = axis_dir / np.linalg.norm(axis_dir)

# 计算圆柱体被磁化后的磁矩方向（沿轴向）
m_vec = magnetic_moment * axis_dir

# ============================================================
# 磁偶极子场计算函数
# ============================================================
def dipole_field(r, m, r0):
    """
    计算磁偶极子在点 r 处产生的磁场 (T)
    r: 观测点坐标 (x,y,z)
    m: 磁矩向量 (A·m²)
    r0: 偶极子位置 (x0,y0,z0)
    返回: Bx, By, Bz (T)
    """
    R = r - r0
    r_norm = np.linalg.norm(R)
    if r_norm < 1e-6:
        return np.array([0.0, 0.0, 0.0])
    
    mu0 = 4*np.pi*1e-7
    factor = mu0 / (4*np.pi)
    
    r_hat = R / r_norm
    m_dot_r = np.dot(m, r_hat)
    
    B = factor * (3 * m_dot_r * r_hat - m) / r_norm**3
    return B

# ============================================================
# 计算测线上的磁场异常
# ============================================================
x_line = np.linspace(x_min, x_max, num_points)
B_total = np.zeros((num_points, 3))  # 总磁场
B_anomaly = np.zeros((num_points, 3))  # 异常场（目标产生）

for i, x in enumerate(x_line):
    r_obs = np.array([x, y_fixed, z_fixed])
    r_target = np.array([target_x, target_y, target_z])
    
    # 目标产生的异常场
    B_anomaly[i, :] = dipole_field(r_obs, m_vec, r_target)
    
    # 总场 = 地磁场 + 异常场
    B_total[i, :] = B0_vec + B_anomaly[i, :]

# 计算总场强度标量异常（磁异常常用的ΔT）
B0_mag = np.linalg.norm(B0_vec)
B_total_mag = np.linalg.norm(B_total, axis=1)
delta_T = B_total_mag - B0_mag

# ============================================================
# 绘图
# ============================================================
plt.figure(figsize=(12, 10))

# 子图1：ΔT异常曲线
plt.subplot(2, 2, 1)
plt.plot(x_line, delta_T*1e9, 'b-', linewidth=3)
plt.xlabel('x(m)')
plt.ylabel('B(nT)')

plt.grid(True, linestyle='--')



# 子图2：磁场三分量异常
plt.subplot(2, 2, 2)
plt.plot(x_line, B_anomaly[:, 0]*1e9, 'r-', label='Bx (北)')
plt.plot(x_line, B_anomaly[:, 1]*1e9, 'g-', label='By (东)')
plt.plot(x_line, B_anomaly[:, 2]*1e9, 'b-', label='Bz (下)')
plt.xlabel('测线位置 x (m)')
plt.ylabel('异常磁场分量 (nT)')
plt.title('磁场三分量异常')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.axvline(x=0, color='k', linestyle='--', alpha=0.3)

# 子图3：总场强度变化
plt.subplot(2, 2, 3)
plt.plot(x_line, B_total_mag*1e9, 'purple', linewidth=2)
plt.xlabel('测线位置 x (m)')
plt.ylabel('总磁场强度 (nT)')
plt.title('总磁场强度曲线')
plt.grid(True, linestyle='--', alpha=0.7)
plt.axvline(x=0, color='r', linestyle='--', alpha=0.5)

# 子图4：3D示意图
ax = plt.subplot(2, 2, 4, projection='3d')
# 绘制圆柱体（简化：用圆柱网格）
theta = np.linspace(0, 2*np.pi, 30)
z_cyl = np.linspace(-L/2, L/2, 20)
theta, z_cyl = np.meshgrid(theta, z_cyl)
x_cyl = a * np.cos(theta)
y_cyl = a * np.sin(theta)
ax.plot_surface(x_cyl, y_cyl, z_cyl, alpha=0.5, color='gray')
# 绘制测线
x_line_3d = np.linspace(x_min, x_max, 100)
y_line_3d = np.ones_like(x_line_3d) * y_fixed
z_line_3d = np.ones_like(x_line_3d) * z_fixed
ax.plot(x_line_3d, y_line_3d, z_line_3d, 'r-', linewidth=2, label='测线')
ax.scatter([0], [0], [0], color='blue', s=50, label='目标中心')
ax.set_xlabel('X (北) m')
ax.set_ylabel('Y (东) m')
ax.set_zlabel('Z (下) m')
ax.set_title('测量几何示意图')
ax.legend()
ax.view_init(elev=25, azim=-60)

plt.tight_layout()
plt.show()
