'''
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7


def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def segment_field(P, r1, r2, I=1.0, nint=200):
    P = np.asarray(P, dtype=float)
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)

    dl = (r2 - r1) / nint
    B = np.zeros(3, dtype=float)

    for i in range(nint):
        rp = r1 + (i + 0.5) * dl
        R = P - rp
        r = np.linalg.norm(R)
        if r < 1e-12:
            continue
        B += mu0 / (4 * np.pi) * I * np.cross(dl, R) / (r ** 3)

    return B


def square_loop_field(P, side=0.5, N=80, I=0.5, nint=200):
    h = side / 2
    corners = [
        np.array([-h, -h, 0.0]),
        np.array([h, -h, 0.0]),
        np.array([h, h, 0.0]),
        np.array([-h, h, 0.0]),
    ]

    B = np.zeros(3, dtype=float)
    for i in range(4):
        B += segment_field(P, corners[i], corners[(i + 1) % 4], I=I * N, nint=nint)
    return B


def dipole_field_complex(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=complex)

    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)

    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
            3 * R * mdotr[:, None] / (r[:, None] ** 5)
            - m[None, :] / (r[:, None] ** 3)
    )
    return B


def prolate_demag_factors(length, radius):
    a = length / 2.0
    b = radius
    if a <= b:
        return 1 / 3, 1 / 3

    e = np.sqrt(1.0 - (b ** 2 / a ** 2))
    N_par = (1 - e ** 2) / (2 * e ** 3) * (np.log((1 + e) / (1 - e)) - 2 * e)
    N_perp = (1 - N_par) / 2
    return N_par, N_perp


def complex_polarizability_tensor(freq, sigma, mur, length, radius, axis):
    axis = unit_vector(axis)
    omega = 2 * np.pi * freq
    volume = np.pi * radius ** 2 * length

    N_par, N_perp = prolate_demag_factors(length, radius)

    chi = mur - 1.0
    chi_par = chi / (1.0 + N_par * chi)
    chi_perp = chi / (1.0 + N_perp * chi)

    tau_par = mu0 * sigma * radius ** 2 / 8.0
    tau_perp = mu0 * sigma * radius ** 2 / 16.0

    alpha_par = volume * (chi_par + 1j * omega * tau_par)
    alpha_perp = volume * (chi_perp + 1j * omega * tau_perp)

    I3 = np.eye(3)
    uu = np.outer(axis, axis)
    A = alpha_perp * I3 + (alpha_par - alpha_perp) * uu
    return A


def fdem_forward_3axis(rx_pts,
                       target_center,
                       target_axis,
                       side=0.5,
                       Nturns=80,
                       I=0.5,
                       freq=2068.0,
                       length=0.5,
                       radius=0.045,
                       sigma=1e6,
                       mur=50.0):
    rx_pts = np.atleast_2d(rx_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)

    Bp = square_loop_field(target_center, side=side, N=Nturns, I=I, nint=300)
    Hp = Bp / mu0

    A = complex_polarizability_tensor(freq, sigma, mur, length, radius, target_axis)
    m_em = A @ Hp

    Bs = dipole_field_complex(rx_pts, target_center, m_em)
    return Bs, m_em, Bp


if __name__ == "__main__":
    # 测量点路径
    x = np.linspace(-0.5, 1.5, 200)
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    rx = np.column_stack([x, y, z])

    # 目标参数
    target_center = np.array([0.8, 0.1, -0.6])
    target_axis = np.array([1.0, 0.0, 0.0])

    # 正演计算
    Bs, m_em, Bp = fdem_forward_3axis(
        rx_pts=rx,
        target_center=target_center,
        target_axis=target_axis,
        side=0.5,
        Nturns=80,
        I=0.5,
        freq=2068.0,
        length=0.5,
        radius=0.045,
        sigma=5e6,
        mur=80.0
    )

    # 计算 TMR 三分量幅值（直接取 Bs 的三个轴）
    tmr_x = np.abs(Bs[:, 0]) * 1e9
    tmr_y = np.abs(Bs[:, 1]) * 1e9
    tmr_z = np.abs(Bs[:, 2]) * 1e9

    # ---------------------- 只绘制 TMR 三分量幅值 ----------------------
    plt.figure(figsize=(10, 7))

    plt.plot(x, tmr_x, 'r-', linewidth=2.5, label='Bx')
    plt.plot(x, tmr_y, 'g-', linewidth=2.5, label='By')
    plt.plot(x, tmr_z, 'b-', linewidth=2.5, label='Bz')

    # 坐标轴标签字号 = 20
    plt.xlabel('x(m)', fontsize=20)
    plt.ylabel('B(nT)', fontsize=20)

    # 图表标题字号 = 22
    plt.title('TMR 传感器三分量磁场幅值', fontsize=22)

    # 刻度数字字号 = 20
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    plt.legend(fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()




import numpy as np
import matplotlib.pyplot as plt

mu0 = 4 * np.pi * 1e-7


def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n


def dipole_field(obs, src, m):
    """
    磁偶极子场
    obs: (..., 3)
    src: (3,)
    m:   (3,)
    return: (..., 3), 单位 T
    """
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=float)

    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)

    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
        3 * R * mdotr[:, None] / (r[:, None] ** 5)
        - m[None, :] / (r[:, None] ** 3)
    )
    return B


def cylinder_dipoles(center, axis, length, radius, M_vec, nseg=31):
    """
    将圆柱体离散成多个偶极子
    """
    center = np.asarray(center, dtype=float)
    axis = unit_vector(axis)
    M_vec = np.asarray(M_vec, dtype=float)

    volume = np.pi * radius**2 * length
    dV = volume / nseg
    dm = M_vec * dV

    s = np.linspace(-length / 2, length / 2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments = np.tile(dm, (nseg, 1))
    return positions, moments


def magnetic_forward_3axis(obs_pts,
                           target_center,
                           target_axis,
                           length=0.5,
                           radius=0.045,
                           M_amp=1000.0,
                           M_dir=None,
                           nseg=31):
    """
    三轴磁法正演
    返回 shape=(N,3): [Bx, By, Bz]
    """
    obs_pts = np.atleast_2d(obs_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    target_axis = unit_vector(target_axis)

    if M_dir is None:
        M_dir = target_axis
    M_dir = unit_vector(M_dir)

    # ✅ 关键修复：磁化强度矢量正确计算
    M_vec = M_amp * M_dir

    positions, moments = cylinder_dipoles(
        target_center, target_axis, length, radius, M_vec, nseg
    )

    B = np.zeros((obs_pts.shape[0], 3), dtype=float)
    for p, m in zip(positions, moments):
        B += dipole_field(obs_pts, p, m)

    return B


if __name__ == "__main__":
    # 测量点路径
    x = np.linspace(-0.5, 1.5, 200)
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    obs = np.column_stack([x, y, z])

    # 目标体参数
    target_center = np.array([0.8, 0.1, -0.6])
    target_axis = np.array([1.0, 0.0, 0.0])

    # 执行正演
    B = magnetic_forward_3axis(
        obs_pts=obs,
        target_center=target_center,
        target_axis=target_axis,
        length=0.5,
        radius=0.045,
        M_amp=300,      # ✅ 改这里！数值越小，磁场幅值越小
        M_dir=target_axis,
        nseg=31
    )

    # 绘图
    plt.figure(figsize=(8, 4))
    plt.plot(x, B[:, 0] * 1e9, label='Bx')
    plt.plot(x, B[:, 1] * 1e9, label='By')
    plt.plot(x, B[:, 2] * 1e9, label='Bz')
    plt.xlabel('x(m)')
    plt.ylabel('B(nT)')
    plt.title('3-axis magnetic forward response')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()






import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.linalg import svd
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False   # 解决负号显示问题
# ============== 正演函数 ==============
mu0 = 4 * np.pi * 1e-7

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n

def dipole_field(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=float)
    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
        3 * R * mdotr[:, None] / (r[:, None] ** 5)
        - m[None, :] / (r[:, None] ** 3)
    )
    return B

def cylinder_dipoles(center, axis, length, radius, M_vec, nseg=31):
    center = np.asarray(center, dtype=float)
    axis = unit_vector(axis)
    M_vec = np.asarray(M_vec, dtype=float)
    volume = np.pi * radius**2 * length
    dV = volume / nseg
    dm = M_vec * dV
    s = np.linspace(-length / 2, length / 2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments = np.tile(dm, (nseg, 1))
    return positions, moments

def magnetic_forward_3axis(obs_pts, target_center, target_axis, 
                           length=0.5, radius=0.045, 
                           M_amp=1000.0, M_dir=None, nseg=31):
    obs_pts = np.atleast_2d(obs_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    target_axis = unit_vector(target_axis)
    if M_dir is None:
        M_dir = target_axis
    M_dir = unit_vector(M_dir)
    M_vec = M_amp * M_dir
    positions, moments = cylinder_dipoles(
        target_center, target_axis, length, radius, M_vec, nseg
    )
    B = np.zeros((obs_pts.shape[0], 3), dtype=float)
    for p, m in zip(positions, moments):
        B += dipole_field(obs_pts, p, m)
    return B

# ============== 反演核心代码 ==============

class MagneticInversion:
    """磁法反演类"""
    
    def __init__(self, obs_points, obs_data, noise_std=None):
        """
        参数:
        - obs_points: 观测点坐标 (N, 3)
        - obs_data: 观测磁场数据 (N, 3)，单位T
        - noise_std: 噪声标准差，用于加权
        """
        self.obs_points = obs_points
        self.obs_data = obs_data
        self.N = obs_points.shape[0]
        
        # 数据权重（如果提供了噪声标准差）
        if noise_std is not None:
            self.weights = 1.0 / (noise_std ** 2)
        else:
            self.weights = np.ones(3)
    
    def forward_wrapper(self, params):
        """
        将参数向量转换为正演函数输入
        params: [cx, cy, cz, M_amp, M_dir_x, M_dir_y, M_dir_z, length, radius]
        注意：共9个参数（M_dir是三维向量）
        """
        center = params[0:3]
        M_amp = params[3]
        M_dir = params[4:7]  # 三维方向向量
        M_dir = M_dir / (np.linalg.norm(M_dir) + 1e-10)  # 归一化方向
        length = params[7]
        radius = params[8]
        target_axis = np.array([1.0, 0.0, 0.0])  # 假设轴方向已知
        
        B_sim = magnetic_forward_3axis(
            self.obs_points, center, target_axis,
            length=length, radius=radius,
            M_amp=M_amp, M_dir=M_dir, nseg=31
        )
        return B_sim
    
    def objective_function(self, params):
        """目标函数：加权最小二乘"""
        try:
            B_sim = self.forward_wrapper(params)
            residual = (self.obs_data - B_sim).flatten()
            # 使用L2范数
            return np.sum(residual ** 2)
        except Exception as e:
            # 如果正演失败，返回一个很大的值
            return 1e10
    
    def jacobian(self, params, eps=1e-6):
        """计算雅可比矩阵（数值差分）"""
        n_params = len(params)
        B0 = self.forward_wrapper(params).flatten()
        n_data = len(B0)
        J = np.zeros((n_data, n_params))
        
        for i in range(n_params):
            params_plus = params.copy()
            params_plus[i] += eps
            try:
                B_plus = self.forward_wrapper(params_plus).flatten()
                J[:, i] = (B_plus - B0) / eps
            except:
                # 如果差分失败，设为0
                J[:, i] = 0
            
        return J
    
    def gauss_newton(self, params0, max_iter=50, tol=1e-6, lambda_reg=0.01):
        """
        高斯-牛顿法反演
        lambda_reg: 正则化参数（Levenberg-Marquardt）
        """
        params = params0.copy()
        objective_history = []
        
        for iter_num in range(max_iter):
            # 计算当前目标函数值
            obj_val = self.objective_function(params)
            objective_history.append(obj_val)
            
            if iter_num > 0 and abs(objective_history[-1] - objective_history[-2]) < tol:
                print(f"收敛于迭代 {iter_num}")
                break
            
            # 计算雅可比矩阵和残差
            J = self.jacobian(params)
            residual = (self.obs_data - self.forward_wrapper(params)).flatten()
            
            # 法方程（带正则化）
            JtJ = J.T @ J
            Jtr = J.T @ residual
            
            # Levenberg-Marquardt 正则化
            trace_JtJ = np.trace(JtJ)
            if trace_JtJ > 0:
                JtJ_reg = JtJ + lambda_reg * trace_JtJ / len(params) * np.eye(len(params))
            else:
                JtJ_reg = JtJ + lambda_reg * np.eye(len(params))
            
            # 求解增量
            try:
                delta = np.linalg.solve(JtJ_reg, Jtr)
            except np.linalg.LinAlgError:
                # 如果矩阵奇异，使用伪逆
                delta = np.linalg.pinv(JtJ_reg) @ Jtr
            
            # 更新参数
            params_new = params + delta
            
            # 确保方向向量是单位向量
            params_new[4:7] = params_new[4:7] / (np.linalg.norm(params_new[4:7]) + 1e-10)
            
            # 检查收敛
            if np.linalg.norm(delta) < tol:
                print(f"收敛于迭代 {iter_num + 1}")
                params = params_new
                break
                
            params = params_new
            
        return params, objective_history
    
    def global_optimization(self, bounds, method='differential_evolution', **kwargs):
        """
        全局优化（用于初始值搜索）
        bounds: [(min, max), ...] 每个参数的边界
        """
        if method == 'differential_evolution':
            result = differential_evolution(
                self.objective_function, bounds,
                maxiter=kwargs.get('maxiter', 100),
                popsize=kwargs.get('popsize', 15),
                seed=42,
                disp=False
            )
        else:
            result = minimize(
                self.objective_function, 
                [b[0] for b in bounds],
                bounds=bounds,
                method=method
            )
        return result.x, result.fun


def generate_synthetic_data(true_params, obs_points, noise_std=0.1e-9):
    """生成合成观测数据用于测试"""
    # 临时创建一个反演实例来调用正演
    temp_inv = MagneticInversion(obs_points, np.zeros((obs_points.shape[0], 3)))
    B_true = temp_inv.forward_wrapper(true_params)
    noise = np.random.normal(0, noise_std, B_true.shape)
    B_obs = B_true + noise
    return B_true, B_obs


def plot_inversion_results(obs_points, true_params, inverted_params, 
                          obs_data, sim_data, objective_history):
    """可视化反演结果"""
    fig = plt.figure(figsize=(15, 10))
    
    # 创建子图布局
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.8])
    
    # 1. 磁场拟合对比
    ax1 = fig.add_subplot(gs[0, :])
    x = obs_points[:, 0]
    
    # 计算拟合误差
    error_Bx = np.std(obs_data[:, 0] - sim_data[:, 0]) * 1e9
    error_By = np.std(obs_data[:, 1] - sim_data[:, 1]) * 1e9
    error_Bz = np.std(obs_data[:, 2] - sim_data[:, 2]) * 1e9
    
    ax1.plot(x, obs_data[:, 0] * 1e9, 'ro', alpha=0.5, label='Bx观测', markersize=3)
    ax1.plot(x, sim_data[:, 0] * 1e9, 'r-', label=f'Bx拟合 (RMSE={error_Bx:.2f} nT)', linewidth=2)
    ax1.plot(x, obs_data[:, 1] * 1e9, 'go', alpha=0.5, label='By观测', markersize=3)
    ax1.plot(x, sim_data[:, 1] * 1e9, 'g-', label=f'By拟合 (RMSE={error_By:.2f} nT)', linewidth=2)
    ax1.plot(x, obs_data[:, 2] * 1e9, 'bo', alpha=0.5, label='Bz观测', markersize=3)
    ax1.plot(x, sim_data[:, 2] * 1e9, 'b-', label=f'Bz拟合 (RMSE={error_Bz:.2f} nT)', linewidth=2)
    
    ax1.set_xlabel('x (m)', fontsize=12)
    ax1.set_ylabel('B (nT)', fontsize=12)
    ax1.set_title('磁场数据拟合', fontsize=14)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. 参数对比表
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('off')
    
    param_names = ['cx (m)', 'cy (m)', 'cz (m)', 'M_amp (A/m)', 
                   'M_dir_x', 'M_dir_y', 'M_dir_z', 'length (m)', 'radius (m)']
    
    table_data = []
    for i, name in enumerate(param_names):
        true_val = true_params[i]
        inv_val = inverted_params[i]
        error = np.abs(true_val - inv_val)
        rel_error = error / (abs(true_val) + 1e-10) * 100
        
        # 格式化显示
        if i in [0,1,2,7,8]:  # 位置和尺寸参数
            true_str = f'{true_val:.4f}'
            inv_str = f'{inv_val:.4f}'
            err_str = f'{error:.4f}'
        else:  # 磁化参数
            true_str = f'{true_val:.2f}'
            inv_str = f'{inv_val:.2f}'
            err_str = f'{error:.2f}'
        
        table_data.append([name, true_str, inv_str, err_str, f'{rel_error:.1f}%'])
    
    # 创建表格
    table = ax2.table(cellText=table_data,
                      colLabels=['参数', '真实值', '反演值', '绝对误差', '相对误差'],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    # 3. 收敛曲线
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.semilogy(objective_history, 'b-', linewidth=2, marker='o', markersize=4)
    ax3.set_xlabel('迭代次数', fontsize=12)
    ax3.set_ylabel('目标函数值', fontsize=12)
    ax3.set_title('收敛曲线', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # 4. 残差分布
    ax4 = fig.add_subplot(gs[1, 2])
    residuals = (obs_data - sim_data).flatten() * 1e9
    ax4.hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    ax4.set_xlabel('残差 (nT)', fontsize=12)
    ax4.set_ylabel('频数', fontsize=12)
    ax4.set_title('残差分布', fontsize=14)
    ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ============== 主程序：反演测试 ==============
if __name__ == "__main__":
    print("=" * 70)
    print("磁法反演测试程序")
    print("=" * 70)
    
    # 1. 设置真实参数（用于生成合成数据）
    # 参数顺序: [cx, cy, cz, M_amp, M_dir_x, M_dir_y, M_dir_z, length, radius]
    true_params = np.array([
        0.8, 0.1, -0.6,    # 中心位置 (cx, cy, cz)
        300.0,             # 磁化强度 (A/m)
        1.0, 0.0, 0.0,     # 磁化方向 (单位向量: x, y, z)
        0.5,               # 长度 (m)
        0.045              # 半径 (m)
    ])
    
    print(f"\n真实参数:")
    print(f"  位置: ({true_params[0]:.2f}, {true_params[1]:.2f}, {true_params[2]:.2f}) m")
    print(f"  磁化强度: {true_params[3]:.1f} A/m")
    print(f"  磁化方向: ({true_params[4]:.1f}, {true_params[5]:.1f}, {true_params[6]:.1f})")
    print(f"  尺寸: 长={true_params[7]:.2f} m, 半径={true_params[8]:.3f} m")
    
    # 2. 生成观测点
    x = np.linspace(-0.5, 1.5, 80)  # 减少点数加快反演
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    obs_points = np.column_stack([x, y, z])
    
    print(f"\n观测设置:")
    print(f"  观测点数: {len(obs_points)}")
    print(f"  观测范围: x∈[{x[0]:.2f}, {x[-1]:.2f}] m")
    
    # 3. 生成合成观测数据（添加噪声）
    noise_level = 0.03e-9  # 0.03 nT 噪声
    B_true, B_obs = generate_synthetic_data(true_params, obs_points, noise_std=noise_level)
    
    print(f"  噪声水平: {noise_level * 1e9:.2f} nT")
    print(f"  最大信号: {np.max(np.abs(B_true)) * 1e9:.2f} nT")
    print(f"  信噪比: {20 * np.log10(np.max(np.abs(B_true)) / noise_level):.1f} dB")
    
    # 4. 初始化反演类
    inversion = MagneticInversion(obs_points, B_obs, noise_std=noise_level)
    
    # 5. 方法1：使用全局优化寻找初始值
    print("\n" + "=" * 70)
    print("步骤1: 全局优化搜索初始值 (差分进化算法)")
    print("=" * 70)
    
    # 设置参数边界
    bounds = [
        (-1.0, 2.0),      # cx
        (-1.0, 1.0),      # cy
        (-1.5, 0.5),      # cz
        (100, 500),       # M_amp
        (-1, 1),          # M_dir_x
        (-1, 1),          # M_dir_y
        (-1, 1),          # M_dir_z
        (0.2, 1.0),       # length
        (0.02, 0.1)       # radius
    ]
    
    print("正在进行全局搜索（可能需要1-2分钟）...")
    
    try:
        init_params, init_obj = inversion.global_optimization(
            bounds, method='differential_evolution', maxiter=30, popsize=10
        )
        
        # 归一化方向向量
        init_params[4:7] = init_params[4:7] / (np.linalg.norm(init_params[4:7]) + 1e-10)
        
        print(f"\n全局优化结果:")
        print(f"  目标函数值: {init_obj:.6e}")
        print(f"  初始参数: ")
        print(f"    位置: ({init_params[0]:.3f}, {init_params[1]:.3f}, {init_params[2]:.3f})")
        print(f"    磁化强度: {init_params[3]:.1f} A/m")
        print(f"    磁化方向: ({init_params[4]:.3f}, {init_params[5]:.3f}, {init_params[6]:.3f})")
        print(f"    长度: {init_params[7]:.3f} m")
        print(f"    半径: {init_params[8]:.4f} m")
        
    except Exception as e:
        print(f"全局优化失败: {e}")
        print("使用默认初始值...")
        init_params = np.array([0.5, 0.0, -0.5, 250, 0.8, 0.2, 0.0, 0.6, 0.06])
        init_obj = inversion.objective_function(init_params)
    
    # 6. 方法2：高斯-牛顿局部优化
    print("\n" + "=" * 70)
    print("步骤2: 高斯-牛顿局部优化")
    print("=" * 70)
    
    optimal_params, obj_history = inversion.gauss_newton(
        init_params, max_iter=30, lambda_reg=0.1
    )
    
    # 确保最终方向向量是单位向量
    optimal_params[4:7] = optimal_params[4:7] / (np.linalg.norm(optimal_params[4:7]) + 1e-10)
    
    print("\n" + "=" * 70)
    print("反演结果对比")
    print("=" * 70)
    
    param_names = ['cx', 'cy', 'cz', 'M_amp', 'M_dir_x', 'M_dir_y', 'M_dir_z', 'length', 'radius']
    units = ['m', 'm', 'm', 'A/m', '', '', '', 'm', 'm']
    
    print(f"\n{'参数':<12} {'真实值':<12} {'反演值':<12} {'绝对误差':<12} {'相对误差':<12}")
    print("-" * 70)
    
    for i, name in enumerate(param_names):
        true_val = true_params[i]
        inv_val = optimal_params[i]
        error = np.abs(true_val - inv_val)
        rel_error = error / (abs(true_val) + 1e-10) * 100
        
        if units[i]:
            print(f"{name + ' (' + units[i] + ')':<12} {true_val:>10.4f}  {inv_val:>10.4f}  "
                  f"{error:>10.4f}  {rel_error:>9.2f}%")
        else:
            print(f"{name:<12} {true_val:>10.4f}  {inv_val:>10.4f}  "
                  f"{error:>10.4f}  {rel_error:>9.2f}%")
    
    # 7. 计算最终拟合数据
    B_final = inversion.forward_wrapper(optimal_params)
    
    # 8. 计算最终拟合误差
    final_misfit = inversion.objective_function(optimal_params)
    final_rmse = np.sqrt(final_misfit / (len(obs_points) * 3)) * 1e9
    
    print(f"\n最终拟合统计:")
    print(f"  目标函数值: {final_misfit:.6e}")
    print(f"  RMSE: {final_rmse:.3f} nT")
    
    # 9. 可视化结果
    print("\n生成可视化图表...")
    plot_inversion_results(obs_points, true_params, optimal_params, 
                          B_obs, B_final, obj_history)
    
    print("\n反演完成！")






import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.linalg import svd
import matplotlib.gridspec as gridspec
from scipy.special import roots_legendre
import warnings
warnings.filterwarnings('ignore')

# ============== 字体设置 ==============
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============== 正演函数（来自你的代码）==============
mu0 = 4 * np.pi * 1e-7

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n

def segment_field(P, r1, r2, I=1.0, nint=200):
    P = np.asarray(P, dtype=float)
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    dl = (r2 - r1) / nint
    B = np.zeros(3, dtype=float)
    for i in range(nint):
        rp = r1 + (i + 0.5) * dl
        R = P - rp
        r = np.linalg.norm(R)
        if r < 1e-12:
            continue
        B += mu0 / (4 * np.pi) * I * np.cross(dl, R) / (r**3)
    return B

def square_loop_field(P, side=0.5, N=80, I=0.5, nint=200):
    h = side / 2
    corners = [
        np.array([-h, -h, 0.0]),
        np.array([h, -h, 0.0]),
        np.array([h,  h, 0.0]),
        np.array([-h,  h, 0.0]),
    ]
    B = np.zeros(3, dtype=float)
    for i in range(4):
        B += segment_field(P, corners[i], corners[(i + 1) % 4], I=I * N, nint=nint)
    return B

def dipole_field_complex(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=complex)
    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
        3 * R * mdotr[:, None] / (r[:, None] ** 5)
        - m[None, :] / (r[:, None] ** 3)
    )
    return B

def prolate_demag_factors(length, radius):
    a = length / 2.0
    b = radius
    if a <= b:
        return 1/3, 1/3
    e = np.sqrt(1.0 - (b**2 / a**2))
    N_par = (1 - e**2) / (2 * e**3) * (np.log((1 + e) / (1 - e)) - 2 * e)
    N_perp = (1 - N_par) / 2
    return N_par, N_perp

def complex_polarizability_tensor(freq, sigma, mur, length, radius, axis):
    axis = unit_vector(axis)
    omega = 2 * np.pi * freq
    volume = np.pi * radius**2 * length
    N_par, N_perp = prolate_demag_factors(length, radius)
    chi = mur - 1.0
    chi_par = chi / (1.0 + N_par * chi)
    chi_perp = chi / (1.0 + N_perp * chi)
    tau_par = mu0 * sigma * radius**2 / 8.0
    tau_perp = mu0 * sigma * radius**2 / 16.0
    alpha_par = volume * (chi_par + 1j * omega * tau_par)
    alpha_perp = volume * (chi_perp + 1j * omega * tau_perp)
    I3 = np.eye(3)
    uu = np.outer(axis, axis)
    A = alpha_perp * I3 + (alpha_par - alpha_perp) * uu
    return A

def fdem_forward_3axis(rx_pts, target_center, target_axis, side=0.5, Nturns=80, 
                       I=0.5, freq=2068.0, length=0.5, radius=0.045, sigma=1e6, mur=50.0):
    rx_pts = np.atleast_2d(rx_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    Bp = square_loop_field(target_center, side=side, N=Nturns, I=I, nint=300)
    Hp = Bp / mu0
    A = complex_polarizability_tensor(freq, sigma, mur, length, radius, target_axis)
    m_em = A @ Hp
    Bs = dipole_field_complex(rx_pts, target_center, m_em)
    return Bs, m_em, Bp

# ============== 反演类 ==============

class FDEMInversion:
    """FDEM反演类"""
    
    def __init__(self, obs_points, obs_data_complex, 
                 tx_side=0.5, tx_turns=80, tx_current=0.5, tx_freq=2068.0,
                 noise_std=None):
        """
        参数:
        - obs_points: 观测点坐标 (N, 3)
        - obs_data_complex: 复数观测磁场数据 (N, 3)，单位T
        - tx_side: 发射线圈边长
        - tx_turns: 线圈匝数
        - tx_current: 发射电流
        - tx_freq: 工作频率
        - noise_std: 噪声标准差
        """
        self.obs_points = obs_points
        self.obs_data = obs_data_complex
        self.tx_side = tx_side
        self.tx_turns = tx_turns
        self.tx_current = tx_current
        self.tx_freq = tx_freq
        self.N = obs_points.shape[0]
        
        # 数据权重
        if noise_std is not None:
            self.weights = 1.0 / (noise_std ** 2)
        else:
            # 默认权重：实部和虚部同等重要
            max_amp = np.max(np.abs(obs_data_complex))
            self.weights = 1.0 / (max_amp * 1e-3) ** 2 if max_amp > 0 else 1.0
    
    def forward_wrapper(self, params):
        """
        参数向量转正演输入
        params: [cx, cy, cz, length, radius, sigma, mur, axis_x, axis_y, axis_z]
        """
        center = params[0:3]
        length = params[3]
        radius = params[4]
        sigma = params[5]
        mur = params[6]
        axis = params[7:10]
        
        # 归一化轴方向
        axis_norm = np.linalg.norm(axis)
        if axis_norm > 0:
            axis = axis / axis_norm
        else:
            axis = np.array([1.0, 0.0, 0.0])
        
        # 目标体长轴方向（假设沿轴方向）
        target_axis = axis
        
        Bs, _, _ = fdem_forward_3axis(
            self.obs_points, center, target_axis,
            side=self.tx_side, Nturns=self.tx_turns, I=self.tx_current,
            freq=self.tx_freq, length=length, radius=radius,
            sigma=sigma, mur=mur
        )
        return Bs
    
    def objective_function(self, params):
        """目标函数：复数数据的加权最小二乘"""
        try:
            B_sim = self.forward_wrapper(params)
            # 将复数数据展开为实部和虚部
            residual_real = (self.obs_data.real - B_sim.real).flatten()
            residual_imag = (self.obs_data.imag - B_sim.imag).flatten()
            residual = np.concatenate([residual_real, residual_imag])
            
            # 加权
            weighted_residual = residual * np.sqrt(self.weights)
            return np.sum(weighted_residual ** 2)
        except Exception as e:
            return 1e10
    
    def objective_amplitude_only(self, params):
        """仅使用幅值的目标函数（更稳定）"""
        try:
            B_sim = self.forward_wrapper(params)
            amp_obs = np.abs(self.obs_data).flatten()
            amp_sim = np.abs(B_sim).flatten()
            residual = amp_obs - amp_sim
            return np.sum(residual ** 2)
        except:
            return 1e10
    
    def jacobian(self, params, eps=1e-6, use_amplitude=False):
        """计算雅可比矩阵"""
        n_params = len(params)
        
        if use_amplitude:
            B0 = np.abs(self.forward_wrapper(params)).flatten()
        else:
            B0_real = self.forward_wrapper(params).real.flatten()
            B0_imag = self.forward_wrapper(params).imag.flatten()
            B0 = np.concatenate([B0_real, B0_imag])
        
        n_data = len(B0)
        J = np.zeros((n_data, n_params))
        
        for i in range(n_params):
            params_plus = params.copy()
            params_plus[i] += eps
            try:
                if use_amplitude:
                    B_plus = np.abs(self.forward_wrapper(params_plus)).flatten()
                else:
                    B_plus_real = self.forward_wrapper(params_plus).real.flatten()
                    B_plus_imag = self.forward_wrapper(params_plus).imag.flatten()
                    B_plus = np.concatenate([B_plus_real, B_plus_imag])
                J[:, i] = (B_plus - B0) / eps
            except:
                J[:, i] = 0
        return J
    
    def gauss_newton_inversion(self, params0, max_iter=30, tol=1e-6, 
                               lambda_reg=0.01, use_amplitude=False):
        """高斯-牛顿反演"""
        params = params0.copy()
        objective_history = []
        
        for iter_num in range(max_iter):
            if use_amplitude:
                obj_val = self.objective_amplitude_only(params)
            else:
                obj_val = self.objective_function(params)
            objective_history.append(obj_val)
            
            if iter_num > 0 and abs(objective_history[-1] - objective_history[-2]) < tol:
                print(f"  收敛于迭代 {iter_num}")
                break
            
            J = self.jacobian(params, use_amplitude=use_amplitude)
            
            if use_amplitude:
                residual = (np.abs(self.obs_data).flatten() - 
                           np.abs(self.forward_wrapper(params)).flatten())
            else:
                B_sim = self.forward_wrapper(params)
                residual_real = (self.obs_data.real - B_sim.real).flatten()
                residual_imag = (self.obs_data.imag - B_sim.imag).flatten()
                residual = np.concatenate([residual_real, residual_imag])
            
            JtJ = J.T @ J
            Jtr = J.T @ residual
            
            # Levenberg-Marquardt 正则化
            trace_JtJ = np.trace(JtJ)
            if trace_JtJ > 0:
                JtJ_reg = JtJ + lambda_reg * trace_JtJ / len(params) * np.eye(len(params))
            else:
                JtJ_reg = JtJ + lambda_reg * np.eye(len(params))
            
            try:
                delta = np.linalg.solve(JtJ_reg, Jtr)
            except:
                delta = np.linalg.pinv(JtJ_reg) @ Jtr
            
            params_new = params + delta
            
            # 参数约束
            params_new[3] = np.clip(params_new[3], 0.1, 1.0)      # length
            params_new[4] = np.clip(params_new[4], 0.01, 0.1)     # radius
            params_new[5] = np.clip(params_new[5], 1e3, 1e8)      # sigma
            params_new[6] = np.clip(params_new[6], 1, 500)        # mur
            
            # 轴方向归一化
            axis_norm = np.linalg.norm(params_new[7:10])
            if axis_norm > 0:
                params_new[7:10] = params_new[7:10] / axis_norm
            
            if np.linalg.norm(delta) < tol:
                print(f"  收敛于迭代 {iter_num + 1}")
                params = params_new
                break
            
            params = params_new
        
        return params, objective_history
    
    def global_search(self, bounds, maxiter=50, popsize=15, use_amplitude=True):
        """全局搜索初始值"""
        if use_amplitude:
            result = differential_evolution(
                self.objective_amplitude_only, bounds,
                maxiter=maxiter, popsize=popsize, seed=42, disp=False
            )
        else:
            result = differential_evolution(
                self.objective_function, bounds,
                maxiter=maxiter, popsize=popsize, seed=42, disp=False
            )
        return result.x, result.fun


def generate_synthetic_data(true_params, obs_points, tx_params, noise_level=0.01e-9):
    """生成合成观测数据"""
    temp_inv = FDEMInversion(obs_points, np.zeros((obs_points.shape[0], 3), dtype=complex),
                             **tx_params)
    B_true = temp_inv.forward_wrapper(true_params)
    
    # 添加复数噪声
    noise_real = np.random.normal(0, noise_level, B_true.shape)
    noise_imag = np.random.normal(0, noise_level, B_true.shape)
    B_obs = B_true + noise_real + 1j * noise_imag
    
    return B_true, B_obs


def plot_inversion_results(obs_points, true_params, inv_params, 
                          obs_data, sim_data, objective_history):
    """可视化反演结果"""
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 0.7])
    
    x = obs_points[:, 0]
    
    # 1. 幅值拟合
    ax1 = fig.add_subplot(gs[0, :])
    amp_obs = np.abs(obs_data) * 1e9
    amp_sim = np.abs(sim_data) * 1e9
    
    ax1.plot(x, amp_obs[:, 0], 'ro', alpha=0.4, label='Bx观测', markersize=3)
    ax1.plot(x, amp_sim[:, 0], 'r-', label='Bx拟合', linewidth=2)
    ax1.plot(x, amp_obs[:, 1], 'go', alpha=0.4, label='By观测', markersize=3)
    ax1.plot(x, amp_sim[:, 1], 'g-', label='By拟合', linewidth=2)
    ax1.plot(x, amp_obs[:, 2], 'bo', alpha=0.4, label='Bz观测', markersize=3)
    ax1.plot(x, amp_sim[:, 2], 'b-', label='Bz拟合', linewidth=2)
    
    ax1.set_xlabel('x (m)', fontsize=12)
    ax1.set_ylabel('|B| (nT)', fontsize=12)
    ax1.set_title('磁场幅值拟合', fontsize=14)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. 参数对比
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('off')
    
    param_names = ['cx (m)', 'cy (m)', 'cz (m)', '长度 (m)', '半径 (m)',
                   'σ (S/m)', 'μr', '轴_x', '轴_y', '轴_z']
    
    table_data = []
    for i, name in enumerate(param_names):
        true_val = true_params[i]
        inv_val = inv_params[i]
        error = np.abs(true_val - inv_val)
        
        if i in [0,1,2,3,4]:
            # 位置和尺寸
            rel_error = error / (abs(true_val) + 1e-10) * 100
            table_data.append([name, f'{true_val:.4f}', f'{inv_val:.4f}', 
                              f'{error:.4f}', f'{rel_error:.1f}%'])
        elif i in [5,6]:
            # σ 和 μr
            rel_error = error / (abs(true_val) + 1e-10) * 100
            table_data.append([name, f'{true_val:.2e}', f'{inv_val:.2e}', 
                              f'{error:.2e}', f'{rel_error:.1f}%'])
        else:
            # 方向
            table_data.append([name, f'{true_val:.3f}', f'{inv_val:.3f}', 
                              f'{error:.3f}', ''])
    
    table = ax2.table(cellText=table_data,
                      colLabels=['参数', '真实值', '反演值', '绝对误差', '相对误差'],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)
    
    # 3. 收敛曲线
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.semilogy(objective_history, 'b-', linewidth=2, marker='o', markersize=4)
    ax3.set_xlabel('迭代次数', fontsize=12)
    ax3.set_ylabel('目标函数值', fontsize=12)
    ax3.set_title('收敛曲线', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # 4. 残差分布
    ax4 = fig.add_subplot(gs[1, 2])
    residuals = (np.abs(obs_data) - np.abs(sim_data)).flatten() * 1e9
    ax4.hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    ax4.set_xlabel('残差 (nT)', fontsize=12)
    ax4.set_ylabel('频数', fontsize=12)
    ax4.set_title('幅值残差分布', fontsize=14)
    ax4.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


# ============== 主程序 ==============
if __name__ == "__main__":
    print("=" * 70)
    print("FDEM 反演测试程序")
    print("=" * 70)
    
    # 1. 设置真实参数
    # 参数顺序: [cx, cy, cz, length, radius, sigma, mur, axis_x, axis_y, axis_z]
    true_params = np.array([
        0.8, 0.1, -0.6,    # 中心位置 (m)
        0.5,               # 长度 (m)
        0.045,             # 半径 (m)
        5e6,               # 电导率 (S/m)
        80.0,              # 相对磁导率
        1.0, 0.0, 0.0      # 长轴方向
    ])
    
    print("\n真实参数:")
    print(f"  位置: ({true_params[0]:.2f}, {true_params[1]:.2f}, {true_params[2]:.2f}) m")
    print(f"  尺寸: 长={true_params[3]:.2f} m, 半径={true_params[4]:.3f} m")
    print(f"  电导率: {true_params[5]:.2e} S/m")
    print(f"  相对磁导率: {true_params[6]:.1f}")
    print(f"  轴方向: ({true_params[7]:.1f}, {true_params[8]:.1f}, {true_params[9]:.1f})")
    
    # 2. 观测系统设置
    x = np.linspace(-0.5, 1.5, 60)  # 60个观测点
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    obs_points = np.column_stack([x, y, z])
    
    tx_params = {
        'tx_side': 0.5,
        'tx_turns': 80,
        'tx_current': 0.5,
        'tx_freq': 2068.0
    }
    
    print(f"\n观测设置:")
    print(f"  观测点数: {len(obs_points)}")
    print(f"  发射频率: {tx_params['tx_freq']} Hz")
    
    # 3. 生成合成数据
    noise_level = 0.02e-9  # 0.02 nT 噪声
    B_true, B_obs = generate_synthetic_data(true_params, obs_points, tx_params, noise_level)
    
    max_signal = np.max(np.abs(B_true)) * 1e9
    print(f"\n合成数据:")
    print(f"  噪声水平: {noise_level * 1e9:.2f} nT")
    print(f"  最大信号: {max_signal:.2f} nT")
    print(f"  信噪比: {20 * np.log10(max_signal / (noise_level * 1e9)):.1f} dB")
    
    # 4. 初始化反演
    inv = FDEMInversion(obs_points, B_obs, **tx_params, noise_std=noise_level)
    
    # 5. 全局搜索
    print("\n" + "=" * 70)
    print("步骤1: 全局搜索初始值")
    print("=" * 70)
    
    bounds = [
        (-0.5, 1.5),   # cx
        (-0.5, 0.5),   # cy
        (-1.0, 0.0),   # cz
        (0.2, 0.8),    # length
        (0.02, 0.08),  # radius
        (1e5, 1e7),    # sigma (对数尺度)
        (10, 200),     # mur
        (-1, 1),       # axis_x
        (-1, 1),       # axis_y
        (-1, 1)        # axis_z
    ]
    
    # 对电导率使用对数变换
    def bounds_log_transform(params):
        params_log = params.copy()
        params_log[5] = np.log10(params_log[5])
        return params_log
    
    print("正在进行全局搜索（可能需要2-3分钟）...")
    init_params, init_obj = inv.global_search(bounds, maxiter=30, popsize=12, use_amplitude=True)
    
    print(f"\n全局搜索结果:")
    print(f"  位置: ({init_params[0]:.3f}, {init_params[1]:.3f}, {init_params[2]:.3f})")
    print(f"  尺寸: 长={init_params[3]:.3f} m, 半径={init_params[4]:.4f} m")
    print(f"  σ={init_params[5]:.2e} S/m, μr={init_params[6]:.1f}")
    print(f"  方向: ({init_params[7]:.3f}, {init_params[8]:.3f}, {init_params[9]:.3f})")
    
    # 6. 局部优化
    print("\n" + "=" * 70)
    print("步骤2: 高斯-牛顿局部优化")
    print("=" * 70)
    
    opt_params, obj_hist = inv.gauss_newton_inversion(
        init_params, max_iter=25, lambda_reg=0.05, use_amplitude=True
    )
    
    # 7. 结果对比
    print("\n" + "=" * 70)
    print("反演结果对比")
    print("=" * 70)
    
    param_names_full = ['cx (m)', 'cy (m)', 'cz (m)', 'length (m)', 'radius (m)',
                        'sigma (S/m)', 'mur', 'axis_x', 'axis_y', 'axis_z']
    
    print(f"\n{'参数':<15} {'真实值':<15} {'反演值':<15} {'绝对误差':<15} {'相对误差':<12}")
    print("-" * 85)
    
    for i, name in enumerate(param_names_full):
        true_val = true_params[i]
        inv_val = opt_params[i]
        error = np.abs(true_val - inv_val)
        if true_val != 0:
            rel_error = error / abs(true_val) * 100
        else:
            rel_error = 0
        
        if i in [5]:  # sigma 用科学计数法
            print(f"{name:<15} {true_val:>12.2e}   {inv_val:>12.2e}   "
                  f"{error:>12.2e}   {rel_error:>9.2f}%")
        else:
            print(f"{name:<15} {true_val:>12.4f}   {inv_val:>12.4f}   "
                  f"{error:>12.4f}   {rel_error:>9.2f}%")
    
    # 8. 计算最终拟合
    B_final = inv.forward_wrapper(opt_params)
    final_misfit = inv.objective_amplitude_only(opt_params)
    final_rmse = np.sqrt(final_misfit / (len(obs_points) * 3)) * 1e9
    
    print(f"\n最终拟合统计:")
    print(f"  目标函数值: {final_misfit:.6e}")
    print(f"  RMSE: {final_rmse:.3f} nT")
    
    # 9. 可视化
    print("\n生成可视化图表...")
    plot_inversion_results(obs_points, true_params, opt_params, 
                          B_obs, B_final, obj_hist)
    
    print("\n反演完成！")






import numpy as np
import matplotlib.pyplot as plt
import torch

# ============================================================
# 1. 基本常数
# ============================================================
mu0 = 4e-7 * np.pi
pi = np.pi

# ============================================================
# 2. 用户参数（根据你的设备修改）
# ============================================================
# 发射线圈参数
coil_side = 0.50          # m, 50 cm x 50 cm
N_turns = 80
I_tx = 0.5                # A
freq = 2068.0             # Hz
omega = 2 * np.pi * freq

# TMR相对于线圈中心的位置（沿x方向，与你描述一致）
# 线圈半边长0.25 m，再向前20 cm
rx_offset_x = 0.45        # m
rx_offset_z = 0.0         # 与线圈同一水平面

# 背景海水电导率（可按现场改）
sigma_water = 3.2         # S/m

# ============================================================
# 3. 网格设置（2D x-z 剖面）
# ============================================================
nx = 60
nz = 40
x_min, x_max = -1.5, 1.5
z_min, z_max = 0.05, 2.0      # 深度向下为正，测点在z=0

x_edges = np.linspace(x_min, x_max, nx + 1)
z_edges = np.linspace(z_min, z_max, nz + 1)

dx = x_edges[1] - x_edges[0]
dz = z_edges[1] - z_edges[0]

xc = 0.5 * (x_edges[:-1] + x_edges[1:])
zc = 0.5 * (z_edges[:-1] + z_edges[1:])
XX, ZZ = np.meshgrid(xc, zc)   # shape: (nz, nx)

n_model = nx * nz
cell_area = dx * dz
cell_thickness_y = 0.20        # 假设剖面外延厚度，原型中可取常数
cell_volume = cell_area * cell_thickness_y

# ============================================================
# 4. 测线设置（ROV沿x移动）
# ============================================================
n_obs = 61
x_obs_center = np.linspace(-1.2, 1.2, n_obs)

# 观测点是TMR位置，不是线圈中心
x_obs = x_obs_center + rx_offset_x
z_obs = np.zeros_like(x_obs) + rx_offset_z

# ============================================================
# 5. 一次场近似：将方形线圈近似为等效磁偶极子
# ============================================================
# 方形线圈面积
A_coil = coil_side * coil_side
m_tx = N_turns * I_tx * A_coil   # 磁偶极矩近似 (A·m^2), 法向取z方向

def dipole_Bz(mx, mz, rx, rz):
    """
    简化：仅使用 z 向磁偶极子的 Bz 分量公式。
    假设偶极矩沿 z 方向，mx参数不使用，保留接口。
    """
    r2 = rx**2 + rz**2 + 1e-12
    r5 = r2**2.5
    Bz = mu0 / (4 * np.pi) * mz * (3 * rz**2 - r2) / r5
    return Bz

def primary_field_at_cells(x_tx_center):
    """
    计算每个发射位置下，地下各单元处的一次场 Bz。
    发射线圈中心位于 (x_tx_center, z=0)
    """
    rx = XX - x_tx_center
    rz = ZZ
    Bz = dipole_Bz(0.0, m_tx, rx, rz)
    H0 = Bz / mu0
    return H0

# ============================================================
# 6. 前向核：磁法
#    这里反演“有效磁化率”，并假设磁化方向与一次场主方向一致
# ============================================================
def build_mag_kernel():
    """
    Gmag: (n_obs, n_model)
    简化核：
      d_mag = Gmag @ chi
    其中 chi 为有效磁化率模型
    """
    G = np.zeros((n_obs, n_model), dtype=np.float64)

    for i in range(n_obs):
        # 发射线圈中心位置（ROV位置）
        x_tx = x_obs_center[i]

        # 单元受一次场激发后的磁化强度比例
        H0 = primary_field_at_cells(x_tx)  # (nz, nx)

        # 传感器到单元的几何关系
        rx = x_obs[i] - XX
        rz = z_obs[i] - ZZ   # 测点在0，单元在水下，故为负值
        r2 = rx**2 + rz**2 + 1e-12
        r5 = r2**2.5

        # 单元等效为z向磁偶极子后的Bz响应核
        # M = chi * H0
        kernel = mu0 / (4 * np.pi) * H0 * (3 * rz**2 - r2) / r5 * cell_volume

        G[i, :] = kernel.ravel()

    return G

# ============================================================
# 7. 前向核：频域电磁
#    这里构造一个“研究原型”复响应核
#    输出实部/虚部，对应同相/正交
# ============================================================
def skin_depth(sigma, f):
    return np.sqrt(2.0 / (mu0 * 2 * np.pi * f * sigma + 1e-20))

def build_em_kernel():
    """
    Gem: complex matrix, shape (n_obs, n_model)
    简化原型：
      d_em = Gem @ sigma_model

    核函数包含：
      - 一次场激励 H0
      - 距离衰减 1/r^3
      - 扩散型复指数 exp(-(1+j) r/delta)
    """
    delta_bg = skin_depth(sigma_water, freq)
    G = np.zeros((n_obs, n_model), dtype=np.complex128)

    for i in range(n_obs):
        x_tx = x_obs_center[i]
        H0 = primary_field_at_cells(x_tx)

        rx = x_obs[i] - XX
        rz = z_obs[i] - ZZ
        r = np.sqrt(rx**2 + rz**2 + 1e-12)

        # 简化复核
        # 注意：这里只是结构正确的原型，不是严格的海洋FDEM全波解
        kernel = (
            1j * omega * mu0
            * H0
            * np.exp(-(1.0 + 1.0j) * r / (delta_bg + 1e-12))
            / (r**3 + 1e-12)
            * cell_volume
        )

        G[i, :] = kernel.ravel()

    return G

# ============================================================
# 8. 生成或读取数据
# ============================================================
Gmag_np = build_mag_kernel()
Gem_np = build_em_kernel()

# ---- 如果你有实测数据，把这里替换掉 ----
# dmag_obs: shape (n_obs,)
# dem_inphase_obs: shape (n_obs,)
# dem_quad_obs: shape (n_obs,)

use_synthetic_demo = True

if use_synthetic_demo:
    chi_true = np.zeros((nz, nx))
    sigma_true = np.zeros((nz, nx)) + 0.02  # 背景较低（目标外）

    # 模拟一个 50 cm 长、直径 9 cm 的细长目标在剖面中的投影
    # 这里用一个椭圆体近似
    x0 = 0.15
    z0 = 0.75
    a = 0.25          # 长半轴 ~ 50 cm / 2
    b = 0.045         # 短半轴 ~ 9 cm / 2

    target_mask = ((XX - x0) / a) ** 2 + ((ZZ - z0) / b) ** 2 <= 1.0
    chi_true[target_mask] = 0.12
    sigma_true[target_mask] = 4.5

    dmag_true = Gmag_np @ chi_true.ravel()
    dem_true = Gem_np @ sigma_true.ravel()

    # 加噪声
    rng = np.random.default_rng(1234)
    dmag_obs = dmag_true + 0.03 * np.max(np.abs(dmag_true)) * rng.normal(size=n_obs)
    dem_inphase_obs = dem_true.real + 0.03 * np.max(np.abs(dem_true.real)) * rng.normal(size=n_obs)
    dem_quad_obs = dem_true.imag + 0.03 * np.max(np.abs(dem_true.imag)) * rng.normal(size=n_obs)
else:
    raise ValueError("请把 use_synthetic_demo=False 后，填入你的实测数据。")

# 数据拼接
dem_obs = np.hstack([dem_inphase_obs, dem_quad_obs])

# 数据权重
eps_mag = max(1e-12, 0.03 * np.max(np.abs(dmag_obs)))
eps_em_r = max(1e-12, 0.03 * np.max(np.abs(dem_inphase_obs)))
eps_em_i = max(1e-12, 0.03 * np.max(np.abs(dem_quad_obs)))

Wd_mag = 1.0 / eps_mag
Wd_em_r = 1.0 / eps_em_r
Wd_em_i = 1.0 / eps_em_i

# ============================================================
# 9. 转为 PyTorch
# ============================================================
device = "cpu"

Gmag = torch.tensor(Gmag_np, dtype=torch.float64, device=device)
Gem_r = torch.tensor(Gem_np.real, dtype=torch.float64, device=device)
Gem_i = torch.tensor(Gem_np.imag, dtype=torch.float64, device=device)

dmag_t = torch.tensor(dmag_obs, dtype=torch.float64, device=device)
dem_r_t = torch.tensor(dem_inphase_obs, dtype=torch.float64, device=device)
dem_i_t = torch.tensor(dem_quad_obs, dtype=torch.float64, device=device)

XX_t = torch.tensor(XX, dtype=torch.float64, device=device)
ZZ_t = torch.tensor(ZZ, dtype=torch.float64, device=device)

# ============================================================
# 10. 正则化
# ============================================================
def smoothness_2d(m, dx, dz):
    """
    一阶光滑约束
    """
    gx = (m[:, 1:] - m[:, :-1]) / dx
    gz = (m[1:, :] - m[:-1, :]) / dz
    return torch.sum(gx**2) + torch.sum(gz**2)

def cross_gradient_2d(m1, m2, dx, dz):
    """
    2D 交叉梯度:
    t = d(m1)/dx * d(m2)/dz - d(m1)/dz * d(m2)/dx
    """
    m1_dx = (m1[1:-1, 2:] - m1[1:-1, :-2]) / (2.0 * dx)
    m1_dz = (m1[2:, 1:-1] - m1[:-2, 1:-1]) / (2.0 * dz)

    m2_dx = (m2[1:-1, 2:] - m2[1:-1, :-2]) / (2.0 * dx)
    m2_dz = (m2[2:, 1:-1] - m2[:-2, 1:-1]) / (2.0 * dz)

    t = m1_dx * m2_dz - m1_dz * m2_dx
    return torch.sum(t**2)

def softplus_model(u, scale=1.0):
    """
    保证模型非负
    """
    return torch.nn.functional.softplus(u) * scale

# ============================================================
# 11. 初始化模型
# ============================================================
u_chi = torch.nn.Parameter(torch.full((nz, nx), -4.0, dtype=torch.float64, device=device))
u_sig = torch.nn.Parameter(torch.full((nz, nx), -2.5, dtype=torch.float64, device=device))

# 权重参数：需根据数据量级调
alpha_chi = 1e-2
alpha_sig = 1e-2
beta_cg   = 5e-1

optimizer = torch.optim.Adam([u_chi, u_sig], lr=0.05)

# ============================================================
# 12. 反演循环
# ============================================================
n_iter = 1500
loss_history = []

for it in range(n_iter):
    optimizer.zero_grad()

    chi = softplus_model(u_chi, scale=1.0)
    sigma = softplus_model(u_sig, scale=1.0)

    chi_vec = chi.reshape(-1)
    sigma_vec = sigma.reshape(-1)

    dmag_pred = Gmag @ chi_vec
    dem_r_pred = Gem_r @ sigma_vec
    dem_i_pred = Gem_i @ sigma_vec

    # 数据失配
    phi_d_mag = torch.sum(((dmag_pred - dmag_t) * Wd_mag) ** 2)
    phi_d_em = (
        torch.sum(((dem_r_pred - dem_r_t) * Wd_em_r) ** 2)
        + torch.sum(((dem_i_pred - dem_i_t) * Wd_em_i) ** 2)
    )

    # 模型光滑
    phi_m_chi = smoothness_2d(chi, dx, dz)
    phi_m_sig = smoothness_2d(sigma, dx, dz)

    # 交叉梯度
    phi_cg = cross_gradient_2d(chi, sigma, dx, dz)

    loss = phi_d_mag + phi_d_em + alpha_chi * phi_m_chi + alpha_sig * phi_m_sig + beta_cg * phi_cg
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if (it + 1) % 100 == 0:
        print(
            f"Iter {it+1:4d} | "
            f"Loss={loss.item():.4e} | "
            f"Mag={phi_d_mag.item():.4e} | "
            f"EM={phi_d_em.item():.4e} | "
            f"CG={phi_cg.item():.4e}"
        )

chi_inv = softplus_model(u_chi).detach().cpu().numpy()
sigma_inv = softplus_model(u_sig).detach().cpu().numpy()

dmag_pred_np = (Gmag @ torch.tensor(chi_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()
dem_r_pred_np = (Gem_r @ torch.tensor(sigma_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()
dem_i_pred_np = (Gem_i @ torch.tensor(sigma_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()

# ============================================================
# 13. 结果显示
# ============================================================
fig = plt.figure(figsize=(14, 10))

ax1 = plt.subplot(2, 3, 1)
plt.plot(loss_history)
plt.title("Objective Function")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.grid(True)

ax2 = plt.subplot(2, 3, 2)
plt.plot(x_obs_center, dmag_obs, "ko", ms=4, label="Obs")
plt.plot(x_obs_center, dmag_pred_np, "r-", lw=2, label="Pred")
plt.title("Magnetic Data Fit")
plt.xlabel("ROV x (m)")
plt.ylabel("Mag response")
plt.legend()
plt.grid(True)

ax3 = plt.subplot(2, 3, 3)
plt.plot(x_obs_center, dem_inphase_obs, "ko", ms=4, label="Obs In-phase")
plt.plot(x_obs_center, dem_r_pred_np, "r-", lw=2, label="Pred In-phase")
plt.plot(x_obs_center, dem_quad_obs, "bs", ms=4, label="Obs Quadrature")
plt.plot(x_obs_center, dem_i_pred_np, "m-", lw=2, label="Pred Quadrature")
plt.title("FDEM Data Fit")
plt.xlabel("ROV x (m)")
plt.ylabel("EM response")
plt.legend()
plt.grid(True)

ax4 = plt.subplot(2, 3, 4)
im4 = plt.imshow(
    chi_inv,
    extent=[x_min, x_max, z_max, z_min],
    aspect="auto",
    cmap="jet"
)
plt.colorbar(im4, ax=ax4, label="Susceptibility χ")
plt.title("Inverted χ")
plt.xlabel("x (m)")
plt.ylabel("z (m)")

ax5 = plt.subplot(2, 3, 5)
im5 = plt.imshow(
    sigma_inv,
    extent=[x_min, x_max, z_max, z_min],
    aspect="auto",
    cmap="turbo"
)
plt.colorbar(im5, ax=ax5, label="Conductivity σ (S/m)")
plt.title("Inverted σ")
plt.xlabel("x (m)")
plt.ylabel("z (m)")

if use_synthetic_demo:
    ax6 = plt.subplot(2, 3, 6)
    plt.contourf(XX, ZZ, target_mask.astype(float), levels=[-0.1, 0.5, 1.1], cmap="gray")
    plt.gca().invert_yaxis()
    plt.title("Synthetic Target")
    plt.xlabel("x (m)")
    plt.ylabel("z (m)")

plt.tight_layout()
plt.show()








import numpy as np
import matplotlib.pyplot as plt
import torch

# ============================================================
# 1. 正演函数（从你的代码中复制）
# ============================================================
mu0 = 4 * np.pi * 1e-7

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n

def segment_field(P, r1, r2, I=1.0, nint=200):
    P = np.asarray(P, dtype=float)
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    
    dl = (r2 - r1) / nint
    B = np.zeros(3, dtype=float)
    
    for i in range(nint):
        rp = r1 + (i + 0.5) * dl
        R = P - rp
        r = np.linalg.norm(R)
        if r < 1e-12:
            continue
        B += mu0 / (4 * np.pi) * I * np.cross(dl, R) / (r ** 3)
    
    return B

def square_loop_field(P, side=0.5, N=80, I=0.5, nint=200):
    h = side / 2
    corners = [
        np.array([-h, -h, 0.0]),
        np.array([h, -h, 0.0]),
        np.array([h, h, 0.0]),
        np.array([-h, h, 0.0]),
    ]
    
    B = np.zeros(3, dtype=float)
    for i in range(4):
        B += segment_field(P, corners[i], corners[(i + 1) % 4], I=I * N, nint=nint)
    return B

def dipole_field_complex(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=complex)
    
    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)
    
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
            3 * R * mdotr[:, None] / (r[:, None] ** 5)
            - m[None, :] / (r[:, None] ** 3)
    )
    return B

def prolate_demag_factors(length, radius):
    a = length / 2.0
    b = radius
    if a <= b:
        return 1/3, 1/3
    
    e = np.sqrt(1.0 - (b ** 2 / a ** 2))
    N_par = (1 - e ** 2) / (2 * e ** 3) * (np.log((1 + e) / (1 - e)) - 2 * e)
    N_perp = (1 - N_par) / 2
    return N_par, N_perp

def complex_polarizability_tensor(freq, sigma, mur, length, radius, axis):
    axis = unit_vector(axis)
    omega = 2 * np.pi * freq
    volume = np.pi * radius ** 2 * length
    
    N_par, N_perp = prolate_demag_factors(length, radius)
    
    chi = mur - 1.0
    chi_par = chi / (1.0 + N_par * chi)
    chi_perp = chi / (1.0 + N_perp * chi)
    
    tau_par = mu0 * sigma * radius ** 2 / 8.0
    tau_perp = mu0 * sigma * radius ** 2 / 16.0
    
    alpha_par = volume * (chi_par + 1j * omega * tau_par)
    alpha_perp = volume * (chi_perp + 1j * omega * tau_perp)
    
    I3 = np.eye(3)
    uu = np.outer(axis, axis)
    A = alpha_perp * I3 + (alpha_par - alpha_perp) * uu
    return A

def fdem_forward_3axis(rx_pts,
                       target_center,
                       target_axis,
                       side=0.5,
                       Nturns=80,
                       I=0.5,
                       freq=2068.0,
                       length=0.5,
                       radius=0.045,
                       sigma=1e6,
                       mur=50.0):
    rx_pts = np.atleast_2d(rx_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    
    Bp = square_loop_field(target_center, side=side, N=Nturns, I=I, nint=300)
    Hp = Bp / mu0
    
    A = complex_polarizability_tensor(freq, sigma, mur, length, radius, target_axis)
    m_em = A @ Hp
    
    Bs = dipole_field_complex(rx_pts, target_center, m_em)
    return Bs, m_em, Bp

def dipole_field(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=float)
    
    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)
    
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
        3 * R * mdotr[:, None] / (r[:, None] ** 5)
        - m[None, :] / (r[:, None] ** 3)
    )
    return B

def cylinder_dipoles(center, axis, length, radius, M_vec, nseg=31):
    center = np.asarray(center, dtype=float)
    axis = unit_vector(axis)
    M_vec = np.asarray(M_vec, dtype=float)
    
    volume = np.pi * radius**2 * length
    dV = volume / nseg
    dm = M_vec * dV
    
    s = np.linspace(-length / 2, length / 2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments = np.tile(dm, (nseg, 1))
    return positions, moments

def magnetic_forward_3axis(obs_pts,
                           target_center,
                           target_axis,
                           length=0.5,
                           radius=0.045,
                           M_amp=1000.0,
                           M_dir=None,
                           nseg=31):
    obs_pts = np.atleast_2d(obs_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    target_axis = unit_vector(target_axis)
    
    if M_dir is None:
        M_dir = target_axis
    M_dir = unit_vector(M_dir)
    
    M_vec = M_amp * M_dir
    
    positions, moments = cylinder_dipoles(
        target_center, target_axis, length, radius, M_vec, nseg
    )
    
    B = np.zeros((obs_pts.shape[0], 3), dtype=float)
    for p, m in zip(positions, moments):
        B += dipole_field(obs_pts, p, m)
    
    return B

# ============================================================
# 2. 系统参数
# ============================================================
# 发射线圈参数
coil_side = 0.50          # m, 50 cm x 50 cm
N_turns = 80
I_tx = 0.5                # A
freq = 2068.0             # Hz
omega = 2 * np.pi * freq

# TMR传感器位置（相对于线圈中心）
# 线圈半边长0.25 m，TMR在线圈前方20cm处
tmr_offset = 0.20         # m
coil_half_side = coil_side / 2
rx_offset_x = coil_half_side + tmr_offset  # 0.45 m
rx_offset_z = 0.0

# 目标物参数
target_length = 0.5       # 50 cm
target_radius = 0.045     # 9 cm / 2

# ============================================================
# 3. 网格设置
# ============================================================
nx = 40  # 减少网格数量加快计算
nz = 30
x_min, x_max = -1.5, 1.5
z_min, z_max = 0.05, 2.0

x_edges = np.linspace(x_min, x_max, nx + 1)
z_edges = np.linspace(z_min, z_max, nz + 1)

dx = x_edges[1] - x_edges[0]
dz = z_edges[1] - z_edges[0]

xc = 0.5 * (x_edges[:-1] + x_edges[1:])
zc = 0.5 * (z_edges[:-1] + z_edges[1:])
XX, ZZ = np.meshgrid(xc, zc)

n_model = nx * nz
cell_area = dx * dz
cell_thickness_y = 0.20
cell_volume = cell_area * cell_thickness_y

# ============================================================
# 4. 测线设置
# ============================================================
n_obs = 41  # 减少观测点数量
x_rov = np.linspace(-1.0, 1.0, n_obs)  # ROV位置（线圈中心）
x_obs = x_rov + rx_offset_x  # TMR位置
z_obs = np.zeros_like(x_rov) + rx_offset_z

# ============================================================
# 5. 构建核函数（简化版本，快速演示）
# ============================================================
def build_mag_kernel_fast():
    """快速构建磁法核函数"""
    G = np.zeros((n_obs, n_model), dtype=np.float64)
    
    print("构建磁法核函数...")
    for i in range(n_obs):
        if i % 10 == 0:
            print(f"  进度: {i}/{n_obs}")
        
        for j in range(n_model):
            rx = x_obs[i] - XX.ravel()[j]
            rz = z_obs[i] - ZZ.ravel()[j]
            r = np.sqrt(rx**2 + rz**2 + 1e-12)
            
            # 偶极子核函数（Bz分量）
            kernel = mu0 / (4 * np.pi) * (3 * rz**2 - r**2) / (r**5 + 1e-12) * cell_volume
            G[i, j] = kernel
    
    return G

def build_em_kernel_fast():
    """快速构建FDEM核函数"""
    sigma_water = 3.2  # S/m
    delta = np.sqrt(2.0 / (mu0 * omega * sigma_water + 1e-12))
    
    G = np.zeros((n_obs, n_model), dtype=np.complex128)
    
    print("构建FDEM核函数...")
    for i in range(n_obs):
        if i % 10 == 0:
            print(f"  进度: {i}/{n_obs}")
        
        for j in range(n_model):
            rx = x_obs[i] - XX.ravel()[j]
            rz = z_obs[i] - ZZ.ravel()[j]
            r = np.sqrt(rx**2 + rz**2 + 1e-12)
            
            # 简化FDEM核函数
            kernel = (1j * omega * mu0 * 
                     np.exp(-(1.0 + 1.0j) * r / delta) / 
                     (r**3 + 1e-12) * cell_volume)
            G[i, j] = kernel
    
    return G

# 构建核函数
print("=" * 60)
print("开始构建正演核函数...")
Gmag_np = build_mag_kernel_fast()
Gem_np = build_em_kernel_fast()
print("核函数构建完成！")
print("=" * 60)

# ============================================================
# 6. 生成合成数据
# ============================================================
# 真实模型
chi_true = np.zeros((nz, nx))
sigma_true = np.zeros((nz, nx)) + 0.02  # 背景电导率

# 目标位置
x0 = 0.15
z0 = 0.75
a = 0.25          # 长半轴
b = 0.045         # 短半轴

target_mask = ((XX - x0) / a) ** 2 + ((ZZ - z0) / b) ** 2 <= 1.0
chi_true[target_mask] = 0.12      # 磁化率
sigma_true[target_mask] = 4.5     # 电导率 (S/m)

# 正演计算
print("计算合成数据...")
dmag_true = Gmag_np @ chi_true.ravel()
dem_true = Gem_np @ sigma_true.ravel()

# 添加噪声
rng = np.random.default_rng(1234)
noise_level = 0.03
dmag_obs = dmag_true + noise_level * np.max(np.abs(dmag_true)) * rng.normal(size=n_obs)
dem_inphase_obs = dem_true.real + noise_level * np.max(np.abs(dem_true.real)) * rng.normal(size=n_obs)
dem_quad_obs = dem_true.imag + noise_level * np.max(np.abs(dem_true.imag)) * rng.normal(size=n_obs)

print(f"数据生成完成")
print(f"磁法数据范围: [{dmag_obs.min():.2e}, {dmag_obs.max():.2e}]")
print(f"FDEM实部范围: [{dem_inphase_obs.min():.2e}, {dem_inphase_obs.max():.2e}]")
print(f"FDEM虚部范围: [{dem_quad_obs.min():.2e}, {dem_quad_obs.max():.2e}]")

# 数据权重
eps_mag = max(1e-12, noise_level * np.max(np.abs(dmag_obs)))
eps_em_r = max(1e-12, noise_level * np.max(np.abs(dem_inphase_obs)))
eps_em_i = max(1e-12, noise_level * np.max(np.abs(dem_quad_obs)))

Wd_mag = 1.0 / eps_mag
Wd_em_r = 1.0 / eps_em_r
Wd_em_i = 1.0 / eps_em_i

# ============================================================
# 7. 转换为PyTorch张量
# ============================================================
device = "cpu"

Gmag = torch.tensor(Gmag_np, dtype=torch.float64, device=device)
Gem_r = torch.tensor(Gem_np.real, dtype=torch.float64, device=device)
Gem_i = torch.tensor(Gem_np.imag, dtype=torch.float64, device=device)

dmag_t = torch.tensor(dmag_obs, dtype=torch.float64, device=device)
dem_r_t = torch.tensor(dem_inphase_obs, dtype=torch.float64, device=device)
dem_i_t = torch.tensor(dem_quad_obs, dtype=torch.float64, device=device)

# ============================================================
# 8. 正则化函数
# ============================================================
def smoothness_2d(m, dx, dz):
    """一阶光滑约束"""
    gx = (m[:, 1:] - m[:, :-1]) / dx
    gz = (m[1:, :] - m[:-1, :]) / dz
    return torch.sum(gx**2) + torch.sum(gz**2)

def cross_gradient_2d(m1, m2, dx, dz):
    """2D交叉梯度约束"""
    # 确保有足够的网格点进行差分
    if m1.shape[0] < 3 or m1.shape[1] < 3:
        return torch.tensor(0.0, dtype=m1.dtype, device=m1.device)
    
    # 中心差分
    m1_dx = (m1[1:-1, 2:] - m1[1:-1, :-2]) / (2.0 * dx)
    m1_dz = (m1[2:, 1:-1] - m1[:-2, 1:-1]) / (2.0 * dz)
    
    m2_dx = (m2[1:-1, 2:] - m2[1:-1, :-2]) / (2.0 * dx)
    m2_dz = (m2[2:, 1:-1] - m2[:-2, 1:-1]) / (2.0 * dz)
    
    t = m1_dx * m2_dz - m1_dz * m2_dx
    return torch.sum(t**2)

def softplus_model(u, scale=1.0):
    """保证模型非负"""
    return torch.nn.functional.softplus(u) * scale

# ============================================================
# 9. 初始化模型
# ============================================================
u_chi = torch.nn.Parameter(torch.full((nz, nx), -4.0, dtype=torch.float64, device=device))
u_sig = torch.nn.Parameter(torch.full((nz, nx), -3.5, dtype=torch.float64, device=device))

# 正则化权重
alpha_chi = 1e-2   # 磁化率光滑权重
alpha_sig = 1e-2   # 电导率光滑权重
beta_cg = 5e-1     # 交叉梯度权重

optimizer = torch.optim.Adam([u_chi, u_sig], lr=0.05)

# 修复：移除verbose参数
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=100
)

# ============================================================
# 10. 反演循环
# ============================================================
n_iter = 1000  # 减少迭代次数加快演示
loss_history = []
phi_d_mag_history = []
phi_d_em_history = []
phi_cg_history = []

print("\n开始联合反演...")
print("-" * 60)

for it in range(n_iter):
    optimizer.zero_grad()
    
    # 转换为物理参数
    chi = softplus_model(u_chi, scale=1.0)
    sigma = softplus_model(u_sig, scale=1.0)
    
    chi_vec = chi.reshape(-1)
    sigma_vec = sigma.reshape(-1)
    
    # 正演计算
    dmag_pred = Gmag @ chi_vec
    dem_r_pred = Gem_r @ sigma_vec
    dem_i_pred = Gem_i @ sigma_vec
    
    # 数据失配
    phi_d_mag = torch.sum(((dmag_pred - dmag_t) * Wd_mag) ** 2)
    phi_d_em = (torch.sum(((dem_r_pred - dem_r_t) * Wd_em_r) ** 2) + 
                torch.sum(((dem_i_pred - dem_i_t) * Wd_em_i) ** 2))
    
    # 模型光滑约束
    phi_m_chi = smoothness_2d(chi, dx, dz)
    phi_m_sig = smoothness_2d(sigma, dx, dz)
    
    # 交叉梯度约束
    phi_cg = cross_gradient_2d(chi, sigma, dx, dz)
    
    # 总目标函数
    loss = (phi_d_mag + phi_d_em + 
            alpha_chi * phi_m_chi + alpha_sig * phi_m_sig +
            beta_cg * phi_cg)
    
    loss.backward()
    optimizer.step()
    
    # 记录历史
    loss_history.append(loss.item())
    phi_d_mag_history.append(phi_d_mag.item())
    phi_d_em_history.append(phi_d_em.item())
    phi_cg_history.append(phi_cg.item())
    
    # 更新学习率
    scheduler.step(loss)
    
    # 输出进度
    if (it + 1) % 100 == 0:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Iter {it+1:4d}/{n_iter} | "
              f"Loss={loss.item():.4e} | "
              f"Mag={phi_d_mag.item():.4e} | "
              f"EM={phi_d_em.item():.4e} | "
              f"CG={phi_cg.item():.4e} | "
              f"LR={current_lr:.2e}")

print("-" * 60)
print("反演完成！")

# 提取反演结果
chi_inv = softplus_model(u_chi).detach().cpu().numpy()
sigma_inv = softplus_model(u_sig).detach().cpu().numpy()

# 计算预测数据
dmag_pred_np = (Gmag @ torch.tensor(chi_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()
dem_r_pred_np = (Gem_r @ torch.tensor(sigma_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()
dem_i_pred_np = (Gem_i @ torch.tensor(sigma_inv.ravel(), dtype=torch.float64)).detach().cpu().numpy()

# ============================================================
# 11. 结果显示
# ============================================================
fig = plt.figure(figsize=(16, 12))

# 损失函数曲线
ax1 = plt.subplot(2, 3, 1)
plt.semilogy(loss_history, label='Total Loss', linewidth=2)
plt.semilogy(phi_d_mag_history, label='Magnetic', alpha=0.7)
plt.semilogy(phi_d_em_history, label='FDEM', alpha=0.7)
plt.semilogy(phi_cg_history, label='Cross Gradient', alpha=0.7)
plt.title('目标函数历史', fontsize=12)
plt.xlabel('迭代次数', fontsize=10)
plt.ylabel('损失值', fontsize=10)
plt.legend(fontsize=8)
plt.grid(True, alpha=0.3)

# 磁法数据拟合
ax2 = plt.subplot(2, 3, 2)
plt.plot(x_rov, dmag_obs * 1e9, 'ko', ms=4, label='观测数据', alpha=0.7)
plt.plot(x_rov, dmag_pred_np * 1e9, 'r-', lw=2, label='预测数据')
plt.title('磁法数据拟合', fontsize=12)
plt.xlabel('ROV x (m)', fontsize=10)
plt.ylabel('Bz (nT)', fontsize=10)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# FDEM数据拟合
ax3 = plt.subplot(2, 3, 3)
plt.plot(x_rov, dem_inphase_obs * 1e9, 'ko', ms=4, label='观测实部', alpha=0.7)
plt.plot(x_rov, dem_r_pred_np * 1e9, 'r-', lw=2, label='预测实部')
plt.plot(x_rov, dem_quad_obs * 1e9, 'bs', ms=4, label='观测虚部', alpha=0.7)
plt.plot(x_rov, dem_i_pred_np * 1e9, 'm-', lw=2, label='预测虚部')
plt.title('FDEM数据拟合', fontsize=12)
plt.xlabel('ROV x (m)', fontsize=10)
plt.ylabel('Bz (nT)', fontsize=10)
plt.legend(fontsize=8, loc='best')
plt.grid(True, alpha=0.3)

# 反演的磁化率
ax4 = plt.subplot(2, 3, 4)
im4 = plt.imshow(chi_inv, extent=[x_min, x_max, z_max, z_min], 
                 aspect='auto', cmap='jet', origin='upper')
plt.colorbar(im4, ax=ax4, label='磁化率 χ (SI)')
plt.title('反演磁化率', fontsize=12)
plt.xlabel('x (m)', fontsize=10)
plt.ylabel('z (m)', fontsize=10)
plt.gca().invert_yaxis()

# 反演的电导率
ax5 = plt.subplot(2, 3, 5)
im5 = plt.imshow(sigma_inv, extent=[x_min, x_max, z_max, z_min], 
                 aspect='auto', cmap='turbo', origin='upper')
plt.colorbar(im5, ax=ax5, label='电导率 σ (S/m)')
plt.title('反演电导率', fontsize=12)
plt.xlabel('x (m)', fontsize=10)
plt.ylabel('z (m)', fontsize=10)
plt.gca().invert_yaxis()

# 真实模型
ax6 = plt.subplot(2, 3, 6)
plt.contourf(XX, ZZ, target_mask.astype(float), levels=[-0.1, 0.5, 1.1], 
             cmap='gray', alpha=0.5)
plt.contour(XX, ZZ, target_mask.astype(float), levels=[0.5], 
            colors='r', linewidths=2)
plt.title('真实目标位置', fontsize=12)
plt.xlabel('x (m)', fontsize=10)
plt.ylabel('z (m)', fontsize=10)
plt.gca().invert_yaxis()
plt.text(0.5, 0.5, f'目标位置\nx={x0:.2f}m\nz={z0:.2f}m', 
         transform=ax6.transAxes, ha='center', fontsize=10,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.show()

# ============================================================
# 12. 输出反演结果统计
# ============================================================
print("\n反演结果统计:")
print(f"磁化率 - 最大值: {chi_inv.max():.4f}, 平均值: {chi_inv.mean():.4f}")
print(f"电导率 - 最大值: {sigma_inv.max():.2f} S/m, 平均值: {sigma_inv.mean():.2f} S/m")

# 计算反演误差
chi_error = np.abs(chi_inv - chi_true)
sigma_error = np.abs(sigma_inv - sigma_true)
print(f"\n反演误差:")
print(f"磁化率 - 均方根误差: {np.sqrt(np.mean(chi_error**2)):.4f}")
print(f"电导率 - 均方根误差: {np.sqrt(np.mean(sigma_error**2)):.2f} S/m")

# 目标区域反演效果
target_chi_inv = chi_inv[target_mask]
target_sigma_inv = sigma_inv[target_mask]
if len(target_chi_inv) > 0:
    print(f"\n目标区域反演值:")
    print(f"磁化率 - 均值: {target_chi_inv.mean():.4f} ± {target_chi_inv.std():.4f}")
    print(f"电导率 - 均值: {target_sigma_inv.mean():.2f} ± {target_sigma_inv.std():.2f} S/m")

print("\n程序运行完成！")
'''




