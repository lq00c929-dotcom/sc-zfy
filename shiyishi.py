'''
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7


# =====================================================================
#                        正 演 部 分
# =====================================================================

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


def fdem_forward_3axis(rx_pts, target_center, target_axis,
                       side=0.5, Nturns=80, I=0.5, freq=2068.0,
                       length=0.5, radius=0.045, sigma=1e6, mur=50.0):
    rx_pts = np.atleast_2d(rx_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    Bp = square_loop_field(target_center, side=side, N=Nturns, I=I, nint=300)
    Hp = Bp / mu0
    A = complex_polarizability_tensor(freq, sigma, mur, length, radius, target_axis)
    m_em = A @ Hp
    Bs = dipole_field_complex(rx_pts, target_center, m_em)
    return Bs, m_em, Bp


# =====================================================================
#                        反 演 类
# =====================================================================

class FDEMInversion:
    """
    频域电磁法反演类

    反演参数向量 p = [x0, y0, z0, theta, phi, log10(sigma), mur, length, radius]
    共9个参数:
        - x0, y0, z0       : 目标中心位置 (m)
        - theta             : 目标轴向极角 (rad), [0, pi]
        - phi               : 目标轴向方位角 (rad), [0, 2*pi]
        - log10(sigma)      : 电导率的对数 (S/m)
        - mur               : 相对磁导率
        - length            : 目标长度 (m)
        - radius            : 目标半径 (m)
    """

    def __init__(self, rx_pts, obs_data,
                 side=0.5, Nturns=80, I=0.5, freq=2068.0,
                 data_type='amplitude', noise_floor=1e-12,
                 invert_params=None):
        """
        参数:
        ------
        rx_pts       : (M, 3) 测量点坐标
        obs_data     : (M, 3) 观测数据 (复数形式的Bs)
        side         : 发射线圈边长
        Nturns       : 匝数
        I            : 电流
        freq         : 频率
        data_type    : 'amplitude' 用幅值反演, 'complex' 用实虚部反演
        noise_floor  : 噪声底限
        invert_params: 指定哪些参数参与反演的布尔列表
        """
        self.rx_pts = np.atleast_2d(rx_pts).astype(float)
        self.obs_data = obs_data
        self.side = side
        self.Nturns = Nturns
        self.I = I
        self.freq = freq
        self.data_type = data_type
        self.noise_floor = noise_floor
        self.npts = self.rx_pts.shape[0]

        self.param_names = [
            'x0', 'y0', 'z0', 'theta', 'phi',
            'log10(sigma)', 'mur', 'length', 'radius'
        ]
        self.nparam_full = 9

        if invert_params is None:
            self.invert_params = [True] * 9
        else:
            self.invert_params = invert_params

        self.nparam_inv = sum(self.invert_params)
        self.fixed_values = np.zeros(self.nparam_full)
        self.d_obs = self._build_data_vector(self.obs_data)
        self.history = {'iteration': [], 'misfit': [], 'params': []}

    # ---------- 内部工具 ----------
    def _build_data_vector(self, Bs):
        """将复数场数据转为实数反演向量"""
        if self.data_type == 'amplitude':
            return np.abs(Bs).ravel()
        elif self.data_type == 'complex':
            return np.concatenate([np.real(Bs).ravel(), np.imag(Bs).ravel()])
        else:
            raise ValueError(f"Unknown data_type: {self.data_type}")

    @staticmethod
    def _angles_to_axis(theta, phi):
        """球坐标角度转单位方向向量"""
        return np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])

    def _full_params_from_inv(self, p_inv):
        """从反演参数子集恢复完整参数向量"""
        p_full = self.fixed_values.copy()
        j = 0
        for i in range(self.nparam_full):
            if self.invert_params[i]:
                p_full[i] = p_inv[j]
                j += 1
        return p_full

    def _inv_params_from_full(self, p_full):
        """从完整参数向量提取反演参数子集"""
        return np.array([p_full[i] for i in range(self.nparam_full)
                         if self.invert_params[i]])

    # ---------- 正演 ----------
    def forward(self, p_full):
        """给定完整参数向量，计算正演响应"""
        x0, y0, z0, theta, phi, log_sigma, mur, length, radius = p_full
        sigma = 10.0 ** log_sigma
        target_center = np.array([x0, y0, z0])
        target_axis = self._angles_to_axis(theta, phi)
        Bs, _, _ = fdem_forward_3axis(
            self.rx_pts, target_center, target_axis,
            self.side, self.Nturns, self.I, self.freq,
            length, radius, sigma, mur)
        return Bs

    # ---------- 残差 ----------
    def residual(self, p_inv):
        """计算残差向量（用于 least_squares）"""
        p_full = self._full_params_from_inv(p_inv)
        try:
            Bs_pred = self.forward(p_full)
            d_pred = self._build_data_vector(Bs_pred)
        except Exception:
            return np.ones_like(self.d_obs) * 1e10

        weights = np.maximum(np.abs(self.d_obs), self.noise_floor)
        res = (d_pred - self.d_obs) / weights
        misfit = np.sqrt(np.mean(res ** 2))

        self.history['iteration'].append(len(self.history['iteration']))
        self.history['misfit'].append(misfit)
        self.history['params'].append(p_full.copy())
        return res

    def objective_scalar(self, p_inv):
        """标量目标函数（用于全局优化）"""
        return np.sum(self.residual(p_inv) ** 2)

    # ---------- 边界 ----------
    def set_fixed_params(self, p_full):
        """设置固定参数值"""
        self.fixed_values = np.array(p_full, dtype=float)

    def get_bounds(self):
        """返回反演参数的上下界 (lb, ub) 列表形式"""
        bounds_full = [
            (-3.0, 3.0),              # x0
            (-3.0, 3.0),              # y0
            (-3.0, 0.0),              # z0 (地下为负)
            (0.01, np.pi - 0.01),     # theta
            (0.0, 2 * np.pi),         # phi
            (3.0, 8.0),               # log10(sigma)
            (1.0, 500.0),             # mur
            (0.05, 2.0),              # length
            (0.005, 0.2),             # radius
        ]
        lb = [bounds_full[i][0] for i in range(9) if self.invert_params[i]]
        ub = [bounds_full[i][1] for i in range(9) if self.invert_params[i]]
        return (lb, ub)

    def get_bounds_de(self):
        """差分进化算法的边界格式 [(lb0,ub0), (lb1,ub1), ...]"""
        lb, ub = self.get_bounds()
        return list(zip(lb, ub))

    # ---------- LM局部反演 ----------
    def invert_levenberg_marquardt(self, p0_full, max_iter=100,
                                   ftol=1e-10, xtol=1e-10):
        """
        Levenberg-Marquardt 局部反演

        参数:
        ------
        p0_full : 初始模型（完整9参数）
        """
        print("=" * 70)
        print("       Levenberg-Marquardt 局部反演")
        print("=" * 70)

        self.set_fixed_params(p0_full)
        p0_inv = self._inv_params_from_full(p0_full)
        lb, ub = self.get_bounds()
        self.history = {'iteration': [], 'misfit': [], 'params': []}

        t0 = time.time()
        result = least_squares(
            self.residual, p0_inv, bounds=(lb, ub),
            method='trf', max_nfev=max_iter * self.nparam_inv,
            ftol=ftol, xtol=xtol, verbose=2)
        t1 = time.time()

        p_opt_full = self._full_params_from_inv(result.x)
        print(f"\n反演耗时: {t1 - t0:.2f} s")
        print(f"终止原因: {result.message}")
        print(f"目标函数值: {result.cost:.6e}")
        return p_opt_full, result

    # ---------- 差分进化全局反演 ----------
    def invert_differential_evolution(self, p0_full=None,
                                      max_iter=200, popsize=25,
                                      tol=1e-8, seed=42):
        """
        差分进化全局反演

        参数:
        ------
        p0_full : 初始模型（用于设置固定参数）
        """
        print("=" * 70)
        print("       差分进化全局反演")
        print("=" * 70)

        if p0_full is not None:
            self.set_fixed_params(p0_full)

        bounds_de = self.get_bounds_de()
        self.history = {'iteration': [], 'misfit': [], 'params': []}

        t0 = time.time()
        result = differential_evolution(
            self.objective_scalar, bounds=bounds_de,
            maxiter=max_iter, popsize=popsize,
            tol=tol, seed=seed, disp=True, polish=True)
        t1 = time.time()

        p_opt_full = self._full_params_from_inv(result.x)
        print(f"\n反演耗时: {t1 - t0:.2f} s")
        print(f"最小目标函数值: {result.fun:.6e}")
        return p_opt_full, result

    # ---------- 两阶段反演 ----------
    def invert_two_stage(self, p0_full,
                         de_maxiter=80, de_popsize=15,
                         lm_maxiter=200):
        """
        两阶段反演：先差分进化全局搜索，再LM局部精化
        """
        print("*" * 70)
        print("       两阶段反演策略")
        print("*" * 70)

        print("\n>>> 第一阶段：差分进化全局搜索 <<<")
        p_de, res_de = self.invert_differential_evolution(
            p0_full, max_iter=de_maxiter, popsize=de_popsize)

        print("\n>>> 第二阶段：LM 局部精化 <<<")
        p_opt, res_lm = self.invert_levenberg_marquardt(
            p_de, max_iter=lm_maxiter)

        return p_opt, (res_de, res_lm)

    # ---------- 结果打印 ----------
    def print_results(self, p_true, p_inv):
        """打印反演结果对比"""
        print("\n" + "=" * 80)
        print(f"{'参数':<15s} {'真实值':>15s} {'反演值':>15s} {'相对误差(%)':>15s}")
        print("-" * 80)

        names = ['x0(m)', 'y0(m)', 'z0(m)', 'theta(deg)', 'phi(deg)',
                 'log10(σ)', 'μr', 'length(m)', 'radius(m)']

        for i in range(9):
            pt = p_true[i]
            pi_ = p_inv[i]
            if i in (3, 4):  # 角度转度显示
                pt_d = np.degrees(pt)
                pi_d = np.degrees(pi_)
            else:
                pt_d = pt
                pi_d = pi_

            rel = abs(pi_ - pt) / max(abs(pt), 1e-12) * 100
            tag = " (固定)" if not self.invert_params[i] else ""
            print(f"{names[i]:<15s} {pt_d:>15.6f} {pi_d:>15.6f} {rel:>14.4f}%{tag}")

        print("=" * 80)
        print(f"电导率: 真实={10 ** p_true[5]:.2e} S/m, "
              f"反演={10 ** p_inv[5]:.2e} S/m")

    # ---------- 绘图：收敛曲线 ----------
    def plot_convergence(self):
        """绘制收敛曲线"""
        if not self.history['misfit']:
            print("无迭代记录")
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogy(self.history['iteration'], self.history['misfit'],
                    'b.-', linewidth=1.5)
        ax.set_xlabel('迭代次数', fontsize=20)
        ax.set_ylabel('RMS 残差', fontsize=20)
        ax.set_title('反演收敛曲线', fontsize=22)
        ax.tick_params(labelsize=18)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ---------- 绘图：数据拟合对比 ----------
    def plot_data_comparison(self, p_true, p_inv, x_coords):
        """绘制观测数据与反演拟合对比"""
        Bs_true = self.forward(p_true)
        Bs_inv = self.forward(p_inv)

        fig, axes = plt.subplots(3, 2, figsize=(16, 14))
        comp_names = ['Bx', 'By', 'Bz']
        colors_obs = ['red', 'green', 'blue']
        colors_inv = ['darkred', 'darkgreen', 'darkblue']

        for i in range(3):
            # 幅值对比
            ax = axes[i, 0]
            obs_amp = np.abs(Bs_true[:, i]) * 1e9
            inv_amp = np.abs(Bs_inv[:, i]) * 1e9

            ax.plot(x_coords, obs_amp, color=colors_obs[i], linestyle='-',
                    linewidth=2.5, label=f'{comp_names[i]} 观测')
            ax.plot(x_coords, inv_amp, color=colors_inv[i], linestyle='--',
                    linewidth=2, label=f'{comp_names[i]} 反演')

            ax.set_ylabel(f'{comp_names[i]} 幅值 (nT)', fontsize=18)
            ax.legend(fontsize=14)
            ax.tick_params(labelsize=16)
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.set_title('幅值对比', fontsize=20)

            # 残差
            ax2 = axes[i, 1]
            residual_val = inv_amp - obs_amp
            ax2.plot(x_coords, residual_val, color='black', linestyle='-',
                     linewidth=1.5)
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.set_ylabel(f'{comp_names[i]} 残差 (nT)', fontsize=18)
            ax2.tick_params(labelsize=16)
            ax2.grid(True, alpha=0.3)
            if i == 0:
                ax2.set_title('残差分布', fontsize=20)

        axes[2, 0].set_xlabel('x (m)', fontsize=18)
        axes[2, 1].set_xlabel('x (m)', fontsize=18)
        plt.suptitle('观测数据 vs 反演拟合', fontsize=22)
        plt.tight_layout()
        plt.show()

    # ---------- 绘图：参数收敛过程 ----------
    def plot_param_evolution(self, p_true):
        """绘制参数随迭代的变化"""
        if not self.history['params']:
            print("无迭代记录")
            return

        arr = np.array(self.history['params'])
        niter = arr.shape[0]
        active = [i for i in range(9) if self.invert_params[i]]
        n = len(active)

        ncols = 3
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
        if nrows == 1:
            axes = axes[None, :]

        names = ['x0', 'y0', 'z0', 'θ(rad)', 'φ(rad)',
                 'log₁₀(σ)', 'μr', 'length', 'radius']

        for k, idx in enumerate(active):
            r, c = divmod(k, ncols)
            axes[r, c].plot(range(niter), arr[:, idx], color='blue',
                            linestyle='-', linewidth=1)
            axes[r, c].axhline(y=p_true[idx], color='red', linestyle='--',
                               linewidth=2, label='真实值')
            axes[r, c].set_title(names[idx], fontsize=16)
            axes[r, c].set_xlabel('迭代', fontsize=14)
            axes[r, c].legend(fontsize=12)
            axes[r, c].tick_params(labelsize=12)
            axes[r, c].grid(True, alpha=0.3)

        # 隐藏多余子图
        for k in range(n, nrows * ncols):
            r, c = divmod(k, ncols)
            axes[r, c].set_visible(False)

        plt.suptitle('参数收敛过程', fontsize=20)
        plt.tight_layout()
        plt.show()


# =====================================================================
#                        辅 助 函 数
# =====================================================================

def add_noise(Bs, snr_db=40):
    """给复数场数据添加高斯白噪声"""
    sig_pow = np.mean(np.abs(Bs) ** 2)
    noise_pow = sig_pow / (10 ** (snr_db / 10))
    std = np.sqrt(noise_pow / 2)
    noise = std * (np.random.randn(*Bs.shape) + 1j * np.random.randn(*Bs.shape))
    return Bs + noise


def params_to_full(x0, y0, z0, theta, phi, sigma, mur, length, radius):
    """将物理参数转为反演参数向量（sigma取对数）"""
    return np.array([x0, y0, z0, theta, phi,
                     np.log10(sigma), mur, length, radius])


# =====================================================================
#                          主 程 序
# =====================================================================

if __name__ == "__main__":
    np.random.seed(2024)

    # ================== 1. 定义真实模型 ==================
    true_center = np.array([0.8, 0.1, -0.6])
    true_axis = np.array([1.0, 0.0, 0.0])  # 沿x轴

    # 将轴向转为球坐标角度
    ax_u = unit_vector(true_axis)
    true_theta = np.arccos(np.clip(ax_u[2], -1, 1))
    true_phi = np.arctan2(ax_u[1], ax_u[0])
    if true_phi < 0:
        true_phi += 2 * np.pi

    true_sigma = 5e6
    true_mur = 80.0
    true_length = 0.5
    true_radius = 0.045

    p_true = params_to_full(
        true_center[0], true_center[1], true_center[2],
        true_theta, true_phi,
        true_sigma, true_mur, true_length, true_radius)

    print("=" * 60)
    print("真实参数向量:")
    print(f"  位置: ({true_center[0]}, {true_center[1]}, {true_center[2]}) m")
    print(f"  轴向: theta={np.degrees(true_theta):.1f}°, phi={np.degrees(true_phi):.1f}°")
    print(f"  电导率: {true_sigma:.2e} S/m")
    print(f"  磁导率: {true_mur}")
    print(f"  几何: length={true_length} m, radius={true_radius} m")
    print("=" * 60)

    # ================== 2. 生成合成观测数据 ==================
    x = np.linspace(-0.5, 1.5, 80)  # 80个测量点
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    rx = np.column_stack([x, y, z])

    print("\n正在计算正演数据...")
    t_fwd_start = time.time()
    Bs_true, _, _ = fdem_forward_3axis(
        rx_pts=rx,
        target_center=true_center,
        target_axis=true_axis,
        side=0.5, Nturns=80, I=0.5, freq=2068.0,
        length=true_length, radius=true_radius,
        sigma=true_sigma, mur=true_mur)
    t_fwd_end = time.time()
    print(f"正演计算完成，耗时: {t_fwd_end - t_fwd_start:.2f} s")

    # 添加噪声 (信噪比 40 dB)
    Bs_noisy = add_noise(Bs_true, snr_db=40)

    print(f"观测点数: {len(x)}")
    print(f"最大信号幅值: {np.max(np.abs(Bs_true)) * 1e9:.4f} nT")

    # 绘制合成观测数据
    fig_obs, ax_obs = plt.subplots(figsize=(8, 6))
    ax_obs.plot(x, np.abs(Bs_noisy[:, 0]) * 1e9, color='red', linewidth=3, label='Bx')
    ax_obs.plot(x, np.abs(Bs_noisy[:, 1]) * 1e9, color='green', linewidth=3, label='By')
    ax_obs.plot(x, np.abs(Bs_noisy[:, 2]) * 1e9, color='blue', linewidth=3, label='Bz')
    ax_obs.set_xlabel('x (m)', fontsize=22)
    ax_obs.set_ylabel('B (nT)', fontsize=22)
    ax_obs.set_title('合成观测数据（含噪声 SNR=40dB）', fontsize=22)
    ax_obs.tick_params(labelsize=20)
    ax_obs.legend(fontsize=18)
    ax_obs.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ================== 3. 构建反演对象 ==================
    # 选择反演哪些参数
    # 这里反演位置(3) + 姿态(2) + 物性(2) = 7个参数
    # 固定几何参数 length 和 radius
    invert_mask = [
        True,   # x0
        True,   # y0
        True,   # z0
        True,   # theta
        True,   # phi
        True,   # log10(sigma)
        True,   # mur
        False,  # length (固定)
        False,  # radius (固定)
    ]

    inv = FDEMInversion(
        rx_pts=rx,
        obs_data=Bs_noisy,
        side=0.5,
        Nturns=80,
        I=0.5,
        freq=2068.0,
        data_type='amplitude',
        noise_floor=1e-12,
        invert_params=invert_mask)

    # ================== 4. 设置初始模型（故意偏离真值） ==================
    p0 = params_to_full(
        x0=0.5,            # 真实 0.8
        y0=0.0,            # 真实 0.1
        z0=-0.4,           # 真实 -0.6
        theta=np.pi / 3,   # 真实 pi/2
        phi=0.5,           # 真实 0.0
        sigma=1e6,         # 真实 5e6
        mur=50.0,          # 真实 80
        length=true_length,  # 固定
        radius=true_radius   # 固定
    )

    print("\n初始模型参数:")
    print(f"  位置: (0.5, 0.0, -0.4) m  [真实: (0.8, 0.1, -0.6)]")
    print(f"  theta: {np.degrees(np.pi/3):.1f}°  [真实: {np.degrees(true_theta):.1f}°]")
    print(f"  phi: {np.degrees(0.5):.1f}°  [真实: {np.degrees(true_phi):.1f}°]")
    print(f"  sigma: 1e6 S/m  [真实: 5e6]")
    print(f"  mur: 50  [真实: 80]")

    inv.set_fixed_params(p0)

    # ================== 5. 选择反演策略并执行 ==================
    print("\n" + "*" * 70)
    print("  请选择反演策略:")
    print("  1 - 仅 Levenberg-Marquardt 局部反演（快速，依赖初始值）")
    print("  2 - 仅差分进化全局反演（鲁棒，较慢）")
    print("  3 - 两阶段反演：差分进化 + LM精化（推荐）")
    print("*" * 70)

    # 默认使用两阶段反演（可修改 choice 值切换策略）
    choice = 3

    if choice == 1:
        # ---- 方式一：仅LM局部反演 ----
        p_opt, result = inv.invert_levenberg_marquardt(
            p0, max_iter=200, ftol=1e-12, xtol=1e-12)

    elif choice == 2:
        # ---- 方式二：仅差分进化全局反演 ----
        p_opt, result = inv.invert_differential_evolution(
            p0, max_iter=100, popsize=20, tol=1e-10, seed=42)

    elif choice == 3:
        # ---- 方式三：两阶段反演（推荐） ----
        p_opt, results = inv.invert_two_stage(
            p0,
            de_maxiter=60,
            de_popsize=15,
            lm_maxiter=200)

    # ================== 6. 输出反演结果 ==================
    print("\n\n")
    print("#" * 70)
    print("                    反 演 结 果 汇 总")
    print("#" * 70)

    inv.print_results(p_true, p_opt)

    # 额外输出物理量对比
    print("\n--- 物理量还原 ---")
    sigma_inv = 10 ** p_opt[5]
    axis_inv = FDEMInversion._angles_to_axis(p_opt[3], p_opt[4])
    print(f"目标位置: ({p_opt[0]:.4f}, {p_opt[1]:.4f}, {p_opt[2]:.4f}) m")
    print(f"         真实: ({true_center[0]:.4f}, {true_center[1]:.4f}, {true_center[2]:.4f}) m")
    print(f"位置误差: {np.linalg.norm(p_opt[:3] - p_true[:3]) * 100:.2f} cm")
    print(f"目标轴向: ({axis_inv[0]:.4f}, {axis_inv[1]:.4f}, {axis_inv[2]:.4f})")
    print(f"         真实: ({ax_u[0]:.4f}, {ax_u[1]:.4f}, {ax_u[2]:.4f})")
    cos_angle = np.clip(np.dot(axis_inv, ax_u), -1, 1)
    print(f"轴向偏差: {np.degrees(np.arccos(abs(cos_angle))):.2f}°")
    print(f"电导率: {sigma_inv:.2e} S/m  (真实: {true_sigma:.2e} S/m)")
    print(f"磁导率: {p_opt[6]:.2f}  (真实: {true_mur:.2f})")

    # ================== 7. 绘制结果图 ==================

    # 7.1 收敛曲线
    inv.plot_convergence()

    # 7.2 数据拟合对比
    inv.plot_data_comparison(p_true, p_opt, x)

    # 7.3 参数收敛过程
    inv.plot_param_evolution(p_true)

    # 7.4 综合对比图：观测 vs 初始模型 vs 反演结果
    print("\n绘制综合对比图...")
    Bs_init = inv.forward(p0)
    Bs_final = inv.forward(p_opt)

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    comp_names = ['Bx', 'By', 'Bz']
    colors = ['red', 'green', 'blue']

    for i in range(3):
        ax = axes[i]
        obs_amp = np.abs(Bs_noisy[:, i]) * 1e9
        init_amp = np.abs(Bs_init[:, i]) * 1e9
        final_amp = np.abs(Bs_final[:, i]) * 1e9

        ax.plot(x, obs_amp, color=colors[i], linestyle='-',
                linewidth=3, label=f'{comp_names[i]} 观测', alpha=0.7)
        ax.plot(x, init_amp, color='gray', linestyle=':',
                linewidth=2.5, label=f'{comp_names[i]} 初始模型')
        ax.plot(x, final_amp, color='black', linestyle='--',
                linewidth=2.5, label=f'{comp_names[i]} 反演结果')

        ax.set_ylabel(f'{comp_names[i]} (nT)', fontsize=22)
        ax.legend(fontsize=20, loc='upper right')
        ax.tick_params(labelsize=20)
        ax.grid(True, alpha=0.3)

    axes[0].set_title('综合对比：观测 vs 初始模型 vs 反演结果', fontsize=22)
    axes[2].set_xlabel('x (m)', fontsize=22)
    plt.tight_layout()
    plt.show()

    # 7.5 反演前后残差直方图
    res_init = np.abs(Bs_noisy) - np.abs(Bs_init)
    res_final = np.abs(Bs_noisy) - np.abs(Bs_final)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(res_init.ravel() * 1e9, bins=30, color='gray',
                 edgecolor='black', alpha=0.7)
    axes[0].set_title('反演前残差分布', fontsize=20)
    axes[0].set_xlabel('残差 (nT)', fontsize=18)
    axes[0].set_ylabel('频数', fontsize=18)
    axes[0].tick_params(labelsize=16)
    rms_init = np.sqrt(np.mean((res_init * 1e9) ** 2))
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].text(0.95, 0.95, f'RMS={rms_init:.4f} nT',
                 transform=axes[0].transAxes, fontsize=14,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    axes[1].hist(res_final.ravel() * 1e9, bins=30, color='steelblue',
                 edgecolor='black', alpha=0.7)
    axes[1].set_title('反演后残差分布', fontsize=20)
    axes[1].set_xlabel('残差 (nT)', fontsize=18)
    axes[1].set_ylabel('频数', fontsize=18)
    axes[1].tick_params(labelsize=16)
    rms_final = np.sqrt(np.mean((res_final * 1e9) ** 2))
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].text(0.95, 0.95, f'RMS={rms_final:.4f} nT',
                 transform=axes[1].transAxes, fontsize=14,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('残差直方图对比', fontsize=22)
    plt.tight_layout()
    plt.show()

    # ================== 8. 灵敏度分析（可选） ==================
    print("\n\n" + "=" * 70)
    print("                    灵 敏 度 分 析")
    print("=" * 70)

    # 对每个反演参数施加小扰动，观察数据变化
    active_indices = [i for i in range(9) if invert_mask[i]]
    active_names = ['x0', 'y0', 'z0', 'θ', 'φ', 'log₁₀σ', 'μr']
    perturbation = 0.01  # 1% 扰动

    Bs_ref = inv.forward(p_opt)
    d_ref = np.abs(Bs_ref).ravel()

    sensitivity = np.zeros(len(active_indices))

    for k, idx in enumerate(active_indices):
        p_pert = p_opt.copy()
        dp = max(abs(p_opt[idx]) * perturbation, 1e-6)
        p_pert[idx] += dp

        Bs_pert = inv.forward(p_pert)
        d_pert = np.abs(Bs_pert).ravel()

        # 灵敏度 = ||∂d/∂p|| * |p|
        sens = np.linalg.norm((d_pert - d_ref) / dp) * abs(p_opt[idx])
        sensitivity[k] = sens

    # 归一化灵敏度
    sens_norm = sensitivity / np.max(sensitivity) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(active_names, sens_norm,
                  color=['#e74c3c', '#2ecc71', '#3498db',
                         '#f39c12', '#9b59b6', '#1abc9c', '#e67e22'],
                  edgecolor='black', linewidth=1.2)

    # 在柱子上标注数值
    for bar, val in zip(bars, sens_norm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=14,
                fontweight='bold')

    ax.set_ylabel('归一化灵敏度 (%)', fontsize=20)
    ax.set_title('各参数灵敏度分析', fontsize=22)
    ax.tick_params(labelsize=18)
    ax.set_ylim(0, 120)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()

    print("\n灵敏度排序（从高到低）:")
    sort_idx = np.argsort(sens_norm)[::-1]
    for rank, si in enumerate(sort_idx):
        print(f"  {rank + 1}. {active_names[si]:<10s} : {sens_norm[si]:.2f}%")

    print("\n" + "=" * 70)
    print("                 反 演 程 序 执 行 完 毕")
    print("=" * 70)




'''
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

mu0 = 4 * np.pi * 1e-7


# ==========================================
# 1. 正演函数
# ==========================================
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

    volume = np.pi * radius ** 2 * length
    dV = volume / nseg
    dm = M_vec * dV

    s = np.linspace(-length / 2, length / 2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments = np.tile(dm, (nseg, 1))
    return positions, moments


def magnetic_forward_3axis(obs_pts, target_center, target_axis,
                           length=0.5, radius=0.045, M_amp=1000.0,
                           M_dir=None, nseg=31):
    obs_pts = np.atleast_2d(obs_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    target_axis = unit_vector(target_axis)

    if M_dir is None:
        M_dir = target_axis
    M_dir = unit_vector(M_dir)

    M_vec = M_amp * M_dir
    positions, moments = cylinder_dipoles(
        target_center, target_axis, length, radius, M_vec, nseg)

    B = np.zeros((obs_pts.shape[0], 3), dtype=float)
    for p, m in zip(positions, moments):
        B += dipole_field(obs_pts, p, m)
    return B


# ==========================================
# 2. 反演相关函数
# ==========================================
def objective_function(p, obs_pts, B_observed, length, radius, nseg):
    """
    目标函数（计算残差）
    p: 待反演参数 [x, y, z, Mx, My, Mz]
    """
    cx, cy, cz, mx, my, mz = p
    target_center = np.array([cx, cy, cz])

    M_amp = np.linalg.norm([mx, my, mz])
    if M_amp < 1e-9:
        target_axis = np.array([1.0, 0.0, 0.0])
    else:
        target_axis = np.array([mx, my, mz]) / M_amp

    B_pred = magnetic_forward_3axis(
        obs_pts=obs_pts,
        target_center=target_center,
        target_axis=target_axis,
        length=length,
        radius=radius,
        M_amp=M_amp,
        M_dir=target_axis,
        nseg=nseg
    )

    residual = (B_pred - B_observed) * 1e9
    return residual.flatten()


def objective_scalar(p, obs_pts, B_observed, length, radius, nseg):
    """标量目标函数（用于差分进化）"""
    res = objective_function(p, obs_pts, B_observed, length, radius, nseg)
    return np.sum(res ** 2)


# ==========================================
# 3. 反演结果分析函数
# ==========================================
def print_inversion_results(true_center, true_axis, true_M_amp,
                            inv_center, inv_axis, inv_M_amp):
    """打印反演结果对比"""
    print("\n" + "=" * 65)
    print("                   反 演 结 果 对 比")
    print("=" * 65)
    print(f"{'参数':<18s} {'真实值':>15s} {'反演值':>15s} {'误差':>12s}")
    print("-" * 65)

    # 位置
    labels = ['中心 X (m)', '中心 Y (m)', '中心 Z (m)']
    for i in range(3):
        err = abs(inv_center[i] - true_center[i])
        print(f"{labels[i]:<18s} {true_center[i]:>15.4f} "
              f"{inv_center[i]:>15.4f} {err:>11.4f} m")

    # 位置总误差
    pos_err = np.linalg.norm(inv_center - true_center)
    print(f"{'位置总误差':<18s} {'':>15s} {'':>15s} {pos_err*100:>10.2f} cm")
    print("-" * 65)

    # 磁化强度
    M_err = abs(inv_M_amp - true_M_amp) / true_M_amp * 100
    print(f"{'磁化强度 (A/m)':<18s} {true_M_amp:>15.2f} "
          f"{inv_M_amp:>15.2f} {M_err:>10.2f} %")

    # 磁化方向
    cos_angle = np.clip(np.abs(np.dot(true_axis, inv_axis)), 0, 1)
    angle_err = np.degrees(np.arccos(cos_angle))
    print(f"{'磁化方向 X':<18s} {true_axis[0]:>15.4f} {inv_axis[0]:>15.4f}")
    print(f"{'磁化方向 Y':<18s} {true_axis[1]:>15.4f} {inv_axis[1]:>15.4f}")
    print(f"{'磁化方向 Z':<18s} {true_axis[2]:>15.4f} {inv_axis[2]:>15.4f}")
    print(f"{'方向偏差 (°)':<18s} {'':>15s} {'':>15s} {angle_err:>10.2f} °")

    # 磁矩
    vol = np.pi * 0.045 ** 2 * 0.5
    moment_true = true_M_amp * vol
    moment_inv = inv_M_amp * vol
    moment_err = abs(moment_inv - moment_true) / moment_true * 100
    print("-" * 65)
    print(f"{'磁矩 (A·m²)':<18s} {moment_true:>15.6f} "
          f"{moment_inv:>15.6f} {moment_err:>10.2f} %")
    print("=" * 65)

    return pos_err, angle_err, M_err


def plot_obs_data(x, B_obs):
    """绘制观测数据"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, B_obs[:, 0] * 1e9, 'r-', linewidth=3, label='Bx')
    ax.plot(x, B_obs[:, 1] * 1e9, 'g-', linewidth=3, label='By')
    ax.plot(x, B_obs[:, 2] * 1e9, 'b-', linewidth=3, label='Bz')
    ax.set_xlabel('x(m)', fontsize=24)
    ax.set_ylabel('B(nT)', fontsize=24)
    ax.set_title('合成观测数据（含噪声）', fontsize=24)
    ax.tick_params(labelsize=24)
    ax.legend(fontsize=23)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_inversion_fit(x, B_obs, B_inv, title='反演拟合结果'):
    """绘制反演拟合对比图"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10),
                             gridspec_kw={'height_ratios': [3, 1]},
                             sharex=True)

    # 上图：数据对比
    ax1 = axes[0]
    ax1.plot(x, B_obs[:, 0] * 1e9, 'ro', markersize=3, alpha=0.5,
             label='观测 Bx')
    ax1.plot(x, B_obs[:, 1] * 1e9, 'go', markersize=3, alpha=0.5,
             label='观测 By')
    ax1.plot(x, B_obs[:, 2] * 1e9, 'bo', markersize=3, alpha=0.5,
             label='观测 Bz')

    ax1.plot(x, B_inv[:, 0] * 1e9, 'r-', linewidth=2.5, label='反演 Bx')
    ax1.plot(x, B_inv[:, 1] * 1e9, 'g-', linewidth=2.5, label='反演 By')
    ax1.plot(x, B_inv[:, 2] * 1e9, 'b-', linewidth=2.5, label='反演 Bz')

    ax1.set_ylabel('B(nT)', fontsize=20)
    ax1.set_title(title, fontsize=18)
    ax1.tick_params(labelsize=20)
    ax1.legend(fontsize=18, ncol=2)
    ax1.grid(True, alpha=0.3)

    # 下图：残差
    ax2 = axes[1]
    res = (B_inv - B_obs) * 1e9
    ax2.plot(x, res[:, 0], 'r-', linewidth=1.5, label='Bx 残差')
    ax2.plot(x, res[:, 1], 'g-', linewidth=1.5, label='By 残差')
    ax2.plot(x, res[:, 2], 'b-', linewidth=1.5, label='Bz 残差')
    ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)

    rms = np.sqrt(np.mean(res ** 2))
    ax2.set_ylabel('残差', fontsize=20)
    ax2.set_xlabel('x(m)', fontsize=20)
    ax2.tick_params(labelsize=16)
    ax2.legend(fontsize=18)
    ax2.grid(True, alpha=0.3)
    #ax2.set_title(f'残差分布 (RMS = {rms:.4f} nT)', fontsize=16)
    ax2.set_title(f'残差分布 ', fontsize=16)
    plt.tight_layout()
    plt.show()
    return rms


def plot_three_compare(x, B_obs, B_init, B_inv):
    """绘制观测、初始模型、反演结果三线对比"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    comp = ['Bx', 'By', 'Bz']
    colors = ['red', 'green', 'blue']

    for i in range(3):
        ax = axes[i]
        ax.plot(x, B_obs[:, i] * 1e9, color=colors[i], linestyle='-',
                linewidth=3, alpha=0.6, label=f'{comp[i]} 观测')
        ax.plot(x, B_init[:, i] * 1e9, color='gray', linestyle=':',
                linewidth=2.5, label=f'{comp[i]} 初始模型')
        ax.plot(x, B_inv[:, i] * 1e9, color='black', linestyle='--',
                linewidth=2.5, label=f'{comp[i]} 反演结果')
        ax.set_ylabel(f'{comp[i]} (nT)', fontsize=22)
        ax.legend(fontsize=18, loc='upper right')
        ax.tick_params(labelsize=20)
        ax.grid(True, alpha=0.3)

    axes[0].set_title('观测-初始模型-反演结果', fontsize=20)
    axes[2].set_xlabel('x(m)', fontsize=22)
    plt.tight_layout()
    plt.show()


def plot_residual_histogram(B_obs, B_init, B_inv):
    """绘制反演前后残差直方图"""
    res_init = (B_init - B_obs) * 1e9
    res_final = (B_inv - B_obs) * 1e9

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    rms0 = np.sqrt(np.mean(res_init ** 2))
    axes[0].hist(res_init.ravel(), bins=40, color='gray',
                 edgecolor='black', alpha=0.7)
    axes[0].set_title('反演前残差分布', fontsize=18)
    axes[0].set_xlabel('残差', fontsize=16)
    axes[0].set_ylabel('频数', fontsize=16)
    axes[0].tick_params(labelsize=14)
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].text(0.95, 0.95, f'RMS={rms0:.3f} nT',
                 transform=axes[0].transAxes, fontsize=13,
                 va='top', ha='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    rms1 = np.sqrt(np.mean(res_final ** 2))
    axes[1].hist(res_final.ravel(), bins=40, color='steelblue',
                 edgecolor='black', alpha=0.7)
    axes[1].set_title('反演后残差分布', fontsize=18)
    axes[1].set_xlabel('残差', fontsize=16)
    axes[1].set_ylabel('频数', fontsize=16)
    axes[1].tick_params(labelsize=14)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1].text(0.95, 0.95, f'RMS={rms1:.3f} nT',
                 transform=axes[1].transAxes, fontsize=13,
                 va='top', ha='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('残差直方图对比', fontsize=20)
    plt.tight_layout()
    plt.show()

    print(f"反演前 RMS: {rms0:.4f} nT")
    print(f"反演后 RMS: {rms1:.4f} nT")
    print(f"改善倍数: {rms0 / max(rms1, 1e-15):.1f} 倍")


def sensitivity_analysis(p_opt, obs_pts, B_obs, length, radius, nseg):
    """灵敏度分析"""
    param_names = ['X₀', 'Y₀', 'Z₀', 'Mx', 'My', 'Mz']
    B_ref = magnetic_forward_3axis(
        obs_pts, p_opt[:3], unit_vector(p_opt[3:6]),
        length, radius, np.linalg.norm(p_opt[3:6]),
        unit_vector(p_opt[3:6]), nseg).ravel()

    perturbation = 0.01
    sens = np.zeros(6)

    for j in range(6):
        p_pert = p_opt.copy()
        dp = max(abs(p_opt[j]) * perturbation, 1e-6)
        p_pert[j] += dp

        M_amp_p = np.linalg.norm(p_pert[3:6])
        if M_amp_p < 1e-9:
            axis_p = np.array([1.0, 0.0, 0.0])
        else:
            axis_p = p_pert[3:6] / M_amp_p

        B_pert = magnetic_forward_3axis(
            obs_pts, p_pert[:3], axis_p,
            length, radius, M_amp_p, axis_p, nseg).ravel()

        sens[j] = np.linalg.norm((B_pert - B_ref) / dp) * abs(p_opt[j])

    sens_norm = sens / np.max(sens) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    colors_bar = ['#e74c3c', '#2ecc71', '#3498db',
                  '#f39c12', '#9b59b6', '#1abc9c']
    bars = ax.bar(param_names, sens_norm, color=colors_bar,
                  edgecolor='black', linewidth=1.2)
    for bar, val in zip(bars, sens_norm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom',
                fontsize=13, fontweight='bold')
    ax.set_ylabel('归一化灵敏度 (%)', fontsize=18)
    ax.set_title('各参数灵敏度分析', fontsize=20)
    ax.tick_params(labelsize=16)
    ax.set_ylim(0, 120)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()

    print("\n灵敏度排序（从高到低）:")
    sort_idx = np.argsort(sens_norm)[::-1]
    for rank, si in enumerate(sort_idx):
        print(f"  {rank + 1}. {param_names[si]:<6s} : {sens_norm[si]:.2f}%")


# ==========================================
# 4. 主程序
# ==========================================
if __name__ == "__main__":
    total_start = time.time()

    # ==========================================================
    # 第一步：定义真实模型，生成合成观测数据
    # ==========================================================
    print("=" * 65)
    print("       磁法三轴正演-反演程序")
    print("=" * 65)

    # 测量点
    x = np.linspace(-0.5, 1.5, 100)
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    obs = np.column_stack([x, y, z])

    # 真实目标体参数
    true_center = np.array([0.8, 0.1, -0.6])
    true_axis = np.array([1.0, 0.0, 0.0])
    true_M_amp = 300.0
    true_length = 0.5
    true_radius = 0.045
    nseg = 31

    true_M_vec = true_M_amp * unit_vector(true_axis)
    true_params = np.concatenate([true_center, true_M_vec])

    print("\n>>> 真实模型参数:")
    print(f"    中心坐标: ({true_center[0]}, {true_center[1]}, {true_center[2]}) m")
    print(f"    磁化方向: ({true_axis[0]}, {true_axis[1]}, {true_axis[2]})")
    print(f"    磁化强度: {true_M_amp} A/m")
    print(f"    几何尺寸: L={true_length} m, R={true_radius} m")
    print(f"    离散段数: {nseg}")

    # 正演计算
    print("\n正在生成正演数据...")
    t0 = time.time()
    B_true = magnetic_forward_3axis(
        obs_pts=obs, target_center=true_center, target_axis=true_axis,
        length=true_length, radius=true_radius,
        M_amp=true_M_amp, nseg=nseg)
    print(f"正演完成，耗时: {time.time()-t0:.3f} s")

    # 添加噪声
    noise_std = 2e-9  # 2 nT
    np.random.seed(42)
    B_obs = B_true + np.random.normal(0, noise_std, B_true.shape)

    print(f"已添加高斯噪声，标准差 = {noise_std*1e9:.1f} nT")
    print(f"信号峰值: {np.max(np.abs(B_true))*1e9:.2f} nT")
    print(f"信噪比: {20*np.log10(np.max(np.abs(B_true))/noise_std):.1f} dB")

    # 绘制观测数据
    plot_obs_data(x, B_obs)

    # ==========================================================
    # 第二步：方法一 —— 仅 LM 局部反演
    # ==========================================================
    print("\n" + "=" * 65)
    print("  方法一：Levenberg-Marquardt 局部反演")
    print("=" * 65)

    p_guess_lm = np.array([0.5, 0.0, -0.3, 100.0, 100.0, 0.0])

    print(f"\n初始猜测:")
    print(f"  中心: ({p_guess_lm[0]}, {p_guess_lm[1]}, {p_guess_lm[2]}) m")
    print(f"  磁化矢量: ({p_guess_lm[3]}, {p_guess_lm[4]}, {p_guess_lm[5]}) A/m")

    bounds_lm = (
        [-2.0, -2.0, -3.0, -2000.0, -2000.0, -2000.0],
        [2.0, 2.0, -0.05, 2000.0, 2000.0, 2000.0]
    )

    t0 = time.time()
    result_lm = least_squares(
        objective_function,
        x0=p_guess_lm,
        args=(obs, B_obs, true_length, true_radius, nseg),
        bounds=bounds_lm,
        method='trf',
        loss='soft_l1',
        max_nfev=5000,
        ftol=1e-12,
        xtol=1e-12,
        verbose=1
    )
    t_lm = time.time() - t0

    p_lm = result_lm.x
    inv_center_lm = p_lm[:3]
    inv_M_vec_lm = p_lm[3:6]
    inv_M_amp_lm = np.linalg.norm(inv_M_vec_lm)
    inv_axis_lm = inv_M_vec_lm / inv_M_amp_lm

    print(f"\nLM反演耗时: {t_lm:.2f} s")
    print(f"优化状态: {result_lm.message}")
    print(f"目标函数值: {result_lm.cost:.6e}")
    print(f"函数评估次数: {result_lm.nfev}")

    pos_err_lm, ang_err_lm, M_err_lm = print_inversion_results(
        true_center, unit_vector(true_axis), true_M_amp,
        inv_center_lm, inv_axis_lm, inv_M_amp_lm)

    # 计算反演预测数据
    B_inv_lm = magnetic_forward_3axis(
        obs_pts=obs, target_center=inv_center_lm,
        target_axis=inv_axis_lm,
        length=true_length, radius=true_radius,
        M_amp=inv_M_amp_lm, nseg=nseg)

    # 初始模型预测数据
    M_amp_init = np.linalg.norm(p_guess_lm[3:6])
    if M_amp_init < 1e-9:
        axis_init = np.array([1.0, 0.0, 0.0])
    else:
        axis_init = p_guess_lm[3:6] / M_amp_init

    B_init = magnetic_forward_3axis(
        obs_pts=obs, target_center=p_guess_lm[:3],
        target_axis=axis_init,
        length=true_length, radius=true_radius,
        M_amp=M_amp_init, nseg=nseg)

    # 绘图
    rms_lm = plot_inversion_fit(x, B_obs, B_inv_lm, 'LM反演拟合结果')
    plot_three_compare(x, B_obs, B_init, B_inv_lm)

    # ==========================================================
    # 第三步：方法二 —— 差分进化全局反演
    # ==========================================================
    print("\n" + "=" * 65)
    print("  方法二：差分进化全局反演")
    print("=" * 65)

    bounds_de = [
        (-2.0, 2.0),       # x
        (-2.0, 2.0),       # y
        (-3.0, -0.05),     # z
        (-2000, 2000),     # Mx
        (-2000, 2000),     # My
        (-2000, 2000),     # Mz
    ]

    print("\n正在进行差分进化全局搜索...")
    t0 = time.time()
    result_de = differential_evolution(
        objective_scalar,
        bounds=bounds_de,
        args=(obs, B_obs, true_length, true_radius, nseg),
        maxiter=150,
        popsize=20,
        tol=1e-10,
        seed=42,
        disp=True,
        polish=True
    )
    t_de = time.time() - t0

    p_de = result_de.x
    inv_center_de = p_de[:3]
    inv_M_vec_de = p_de[3:6]
    inv_M_amp_de = np.linalg.norm(inv_M_vec_de)
    inv_axis_de = inv_M_vec_de / inv_M_amp_de

    print(f"\nDE反演耗时: {t_de:.2f} s")
    print(f"最小目标函数值: {result_de.fun:.6e}")

    pos_err_de, ang_err_de, M_err_de = print_inversion_results(
        true_center, unit_vector(true_axis), true_M_amp,
        inv_center_de, inv_axis_de, inv_M_amp_de)

    B_inv_de = magnetic_forward_3axis(
        obs_pts=obs, target_center=inv_center_de,
        target_axis=inv_axis_de,
        length=true_length, radius=true_radius,
        M_amp=inv_M_amp_de, nseg=nseg)

    rms_de = plot_inversion_fit(x, B_obs, B_inv_de, '差分进化反演拟合结果')

    # ==========================================================
    # 第四步：方法三 —— 两阶段混合反演 (DE + LM)
    # ==========================================================
    print("\n" + "=" * 65)
    print("  方法三：两阶段混合反演 (DE全局搜索 + LM局部精化)")
    print("=" * 65)

    # 第一阶段：差分进化（少量迭代快速搜索）
    print("\n>>> 第一阶段：差分进化快速全局搜索 <<<")
    t0 = time.time()
    result_de2 = differential_evolution(
        objective_scalar,
        bounds=bounds_de,
        args=(obs, B_obs, true_length, true_radius, nseg),
        maxiter=60,
        popsize=15,
        tol=1e-8,
        seed=123,
        disp=True,
        polish=False  # 不做polish，留给LM
    )
    t_de2 = time.time() - t0
    print(f"DE阶段耗时: {t_de2:.2f} s")
    print(f"DE最优目标函数: {result_de2.fun:.6e}")

    # 第二阶段：LM精化
    print("\n>>> 第二阶段：LM局部精化 <<<")
    t0 = time.time()
    result_hybrid = least_squares(
        objective_function,
        x0=result_de2.x,
        args=(obs, B_obs, true_length, true_radius, nseg),
        bounds=bounds_lm,
        method='trf',
        loss='soft_l1',
        max_nfev=5000,
        ftol=1e-14,
        xtol=1e-14,
        verbose=1
    )
    t_lm2 = time.time() - t0
    print(f"LM阶段耗时: {t_lm2:.2f} s")

    p_hybrid = result_hybrid.x
    inv_center_hyb = p_hybrid[:3]
    inv_M_vec_hyb = p_hybrid[3:6]
    inv_M_amp_hyb = np.linalg.norm(inv_M_vec_hyb)
    inv_axis_hyb = inv_M_vec_hyb / inv_M_amp_hyb

    print(f"\n两阶段总耗时: {t_de2 + t_lm2:.2f} s")
    print(f"最终目标函数值: {result_hybrid.cost:.6e}")

    pos_err_hyb, ang_err_hyb, M_err_hyb = print_inversion_results(
        true_center, unit_vector(true_axis), true_M_amp,
        inv_center_hyb, inv_axis_hyb, inv_M_amp_hyb)

    B_inv_hyb = magnetic_forward_3axis(
        obs_pts=obs, target_center=inv_center_hyb,
        target_axis=inv_axis_hyb,
        length=true_length, radius=true_radius,
        M_amp=inv_M_amp_hyb, nseg=nseg)

    rms_hyb = plot_inversion_fit(x, B_obs, B_inv_hyb, '两阶段混合反演拟合结果')
    plot_three_compare(x, B_obs, B_init, B_inv_hyb)

    # ==========================================================
    # 第五步：三种方法对比汇总
    # ==========================================================
    print("\n" + "#" * 65)
    print("           三种反演方法对比汇总")
    print("#" * 65)

    print(f"\n{'指标':<20s} {'LM局部':>14s} {'DE全局':>14s} {'DE+LM混合':>14s}")
    print("-" * 65)
    print(f"{'位置误差 (cm)':<20s} {pos_err_lm*100:>14.3f} "
          f"{pos_err_de*100:>14.3f} {pos_err_hyb*100:>14.3f}")
    print(f"{'方向偏差 (°)':<20s} {ang_err_lm:>14.3f} "
          f"{ang_err_de:>14.3f} {ang_err_hyb:>14.3f}")
    print(f"{'磁化误差 (%)':<20s} {M_err_lm:>14.3f} "
          f"{M_err_de:>14.3f} {M_err_hyb:>14.3f}")
    print(f"{'RMS残差 (nT)':<20s} {rms_lm:>14.4f} "
          f"{rms_de:>14.4f} {rms_hyb:>14.4f}")
    print(f"{'耗时 (s)':<20s} {t_lm:>14.2f} "
          f"{t_de:>14.2f} {t_de2+t_lm2:>14.2f}")
    print("-" * 65)

    # 找最佳方法
    methods = ['LM算法', 'DE算法', 'DE+LM']
    rms_list = [rms_lm, rms_de, rms_hyb]
    best_idx = np.argmin(rms_list)
    print(f"\n最佳方法: {methods[best_idx]} (RMS = {rms_list[best_idx]:.4f} nT)")

    # 汇总柱状图
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    bar_colors = ['#3498db', '#e74c3c', '#2ecc71']

    axes[0].bar(methods, [pos_err_lm * 100, pos_err_de * 100, pos_err_hyb * 100],
                color=bar_colors, edgecolor='black')
    axes[0].set_ylabel('位置误差(cm)', fontsize=14)
    axes[0].set_title('位置误差', fontsize=16)
    axes[0].tick_params(labelsize=12)
    axes[0].grid(True, alpha=0.3, axis='y')

    axes[1].bar(methods, [ang_err_lm, ang_err_de, ang_err_hyb],
                color=bar_colors, edgecolor='black')
    axes[1].set_ylabel('方向偏差(°)', fontsize=14)
    axes[1].set_title('方向偏差', fontsize=16)
    axes[1].tick_params(labelsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')

    axes[2].bar(methods, [M_err_lm, M_err_de, M_err_hyb],
                color=bar_colors, edgecolor='black')
    axes[2].set_ylabel('磁化误差(%)', fontsize=14)
    axes[2].set_title('磁化强度误差', fontsize=16)
    axes[2].tick_params(labelsize=12)
    axes[2].grid(True, alpha=0.3, axis='y')

    axes[3].bar(methods, [rms_lm, rms_de, rms_hyb],
                color=bar_colors, edgecolor='black')
    axes[3].set_ylabel('RMS', fontsize=14)
    axes[3].set_title('数据拟合RMS', fontsize=16)
    axes[3].tick_params(labelsize=12)
    axes[3].grid(True, alpha=0.3, axis='y')

    plt.suptitle('三种反演方法性能对比', fontsize=20)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 第六步：残差直方图（用最佳反演结果）
    # ==========================================================
    print("\n绘制残差直方图...")
    all_B_inv = [B_inv_lm, B_inv_de, B_inv_hyb]
    B_best = all_B_inv[best_idx]
    plot_residual_histogram(B_obs, B_init, B_best)

    # ==========================================================
    # 第七步：灵敏度分析（用最佳反演结果）
    # ==========================================================
    print("\n进行灵敏度分析...")
    all_p = [p_lm, p_de, p_hybrid]
    p_best = all_p[best_idx]
    sensitivity_analysis(p_best, obs, B_obs, true_length, true_radius, nseg)

    # ==========================================================
    # 第八步：不同噪声水平的反演测试
    # ==========================================================
    print("\n" + "=" * 65)
    print("       不同噪声水平的反演性能测试")
    print("=" * 65)

    noise_levels = [0.5e-9, 1e-9, 2e-9, 5e-9, 10e-9]  # nT
    pos_errors = []
    ang_errors = []
    M_errors = []
    rms_errors = []

    for nl in noise_levels:
        np.random.seed(42)
        B_test = B_true + np.random.normal(0, nl, B_true.shape)

        # 用两阶段方法反演
        res_de_t = differential_evolution(
            objective_scalar,
            bounds=bounds_de,
            args=(obs, B_test, true_length, true_radius, nseg),
            maxiter=60, popsize=15, tol=1e-8,
            seed=42, disp=False, polish=False)

        res_lm_t = least_squares(
            objective_function,
            x0=res_de_t.x,
            args=(obs, B_test, true_length, true_radius, nseg),
            bounds=bounds_lm,
            method='trf', loss='soft_l1',
            max_nfev=3000, ftol=1e-12, xtol=1e-12, verbose=0)

        p_t = res_lm_t.x
        center_t = p_t[:3]
        M_vec_t = p_t[3:6]
        M_amp_t = np.linalg.norm(M_vec_t)
        axis_t = M_vec_t / M_amp_t

        # 计算误差
        pe = np.linalg.norm(center_t - true_center) * 100
        cos_a = np.clip(np.abs(np.dot(axis_t, unit_vector(true_axis))), 0, 1)
        ae = np.degrees(np.arccos(cos_a))
        me = abs(M_amp_t - true_M_amp) / true_M_amp * 100

        B_pred_t = magnetic_forward_3axis(
            obs, center_t, axis_t, true_length, true_radius,
            M_amp_t, axis_t, nseg)
        rms_t = np.sqrt(np.mean((B_pred_t - B_test) ** 2)) * 1e9

        pos_errors.append(pe)
        ang_errors.append(ae)
        M_errors.append(me)
        rms_errors.append(rms_t)

        print(f"  噪声={nl*1e9:.1f} nT: 位置误差={pe:.3f}cm, "
              f"方向偏差={ae:.3f}°, 磁化误差={me:.2f}%, RMS={rms_t:.4f} nT")

    # 绘制噪声测试结果
    noise_nT = [nl * 1e9 for nl in noise_levels]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(noise_nT, pos_errors, 'bo-', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('噪声标准差', fontsize=14)
    axes[0, 0].set_ylabel('位置误差(cm)', fontsize=14)
    axes[0, 0].set_title('位置误差-噪声', fontsize=16)
    axes[0, 0].tick_params(labelsize=12)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(noise_nT, ang_errors, 'rs-', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('噪声标准差', fontsize=14)
    axes[0, 1].set_ylabel('方向偏差(°)', fontsize=14)
    axes[0, 1].set_title('方向偏差-噪声', fontsize=16)
    axes[0, 1].tick_params(labelsize=12)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(noise_nT, M_errors, 'g^-', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel('噪声标准差', fontsize=14)
    axes[1, 0].set_ylabel('磁化误差 (%)', fontsize=14)
    axes[1, 0].set_title('磁化强度误差-噪声', fontsize=16)
    axes[1, 0].tick_params(labelsize=12)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(noise_nT, rms_errors, 'mD-', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel('噪声标准差', fontsize=14)
    axes[1, 1].set_ylabel('RMS残差', fontsize=14)
    axes[1, 1].set_title('RMS残差-噪声', fontsize=16)
    axes[1, 1].tick_params(labelsize=12)
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle('不同噪声水平下的反演性能', fontsize=20)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 第九步：不同初始值的鲁棒性测试
    # ==========================================================
    print("\n" + "=" * 65)
    print("       多组随机初始值的鲁棒性测试")
    print("=" * 65)

    n_tests = 8
    np.random.seed(2024)
    test_pos_errors = []
    test_ang_errors = []
    test_M_errors = []
    test_rms = []
    test_times = []

    for t in range(n_tests):
        # 随机初始值
        p0_rand = np.array([
            np.random.uniform(-1.0, 1.5),       # x
            np.random.uniform(-1.0, 1.0),        # y
            np.random.uniform(-2.5, -0.1),       # z
            np.random.uniform(-1000, 1000),       # Mx
            np.random.uniform(-1000, 1000),       # My
            np.random.uniform(-1000, 1000),       # Mz
        ])

        try:
            t0_t = time.time()

            # 两阶段反演
            res_de_r = differential_evolution(
                objective_scalar,
                bounds=bounds_de,
                args=(obs, B_obs, true_length, true_radius, nseg),
                maxiter=50, popsize=12, tol=1e-8,
                seed=t * 7 + 1, disp=False, polish=False)

            res_lm_r = least_squares(
                objective_function,
                x0=res_de_r.x,
                args=(obs, B_obs, true_length, true_radius, nseg),
                bounds=bounds_lm,
                method='trf', loss='soft_l1',
                max_nfev=3000, ftol=1e-12, xtol=1e-12, verbose=0)

            t_test = time.time() - t0_t

            p_r = res_lm_r.x
            c_r = p_r[:3]
            Mv_r = p_r[3:6]
            Ma_r = np.linalg.norm(Mv_r)
            ax_r = Mv_r / Ma_r

            pe_r = np.linalg.norm(c_r - true_center) * 100
            cos_r = np.clip(np.abs(np.dot(ax_r, unit_vector(true_axis))), 0, 1)
            ae_r = np.degrees(np.arccos(cos_r))
            me_r = abs(Ma_r - true_M_amp) / true_M_amp * 100

            B_r = magnetic_forward_3axis(
                obs, c_r, ax_r, true_length, true_radius, Ma_r, ax_r, nseg)
            rms_r = np.sqrt(np.mean((B_r - B_obs) ** 2)) * 1e9

            test_pos_errors.append(pe_r)
            test_ang_errors.append(ae_r)
            test_M_errors.append(me_r)
            test_rms.append(rms_r)
            test_times.append(t_test)

            print(f"  测试{t+1}: 位置误差={pe_r:.3f}cm, "
                  f"方向偏差={ae_r:.3f}°, 磁化误差={me_r:.2f}%, "
                  f"RMS={rms_r:.4f}nT, 耗时={t_test:.1f}s")

        except Exception as e:
            print(f"  测试{t+1}: 失败 - {e}")
            test_pos_errors.append(np.nan)
            test_ang_errors.append(np.nan)
            test_M_errors.append(np.nan)
            test_rms.append(np.nan)
            test_times.append(np.nan)

    # 统计结果
    valid = ~np.isnan(test_pos_errors)
    if np.any(valid):
        ep = np.array(test_pos_errors)[valid]
        ea = np.array(test_ang_errors)[valid]
        em = np.array(test_M_errors)[valid]
        er = np.array(test_rms)[valid]
        et = np.array(test_times)[valid]

        print(f"\n成功率: {np.sum(valid)}/{n_tests}")
        print(f"位置误差: 均值={np.mean(ep):.3f}cm, "
              f"最大={np.max(ep):.3f}cm, 最小={np.min(ep):.3f}cm")
        print(f"方向偏差: 均值={np.mean(ea):.3f}°, "
              f"最大={np.max(ea):.3f}°, 最小={np.min(ea):.3f}°")
        print(f"磁化误差: 均值={np.mean(em):.2f}%, "
              f"最大={np.max(em):.2f}%, 最小={np.min(em):.2f}%")
        print(f"平均耗时: {np.mean(et):.1f} s")

    # 鲁棒性测试图
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    test_ids = range(1, n_tests + 1)

    axes[0].bar(test_ids, test_pos_errors,
                color='steelblue', edgecolor='black')
    axes[0].set_xlabel('测试编号', fontsize=14)
    axes[0].set_ylabel('位置误差(cm)', fontsize=14)
    axes[0].set_title('位置误差', fontsize=16)
    axes[0].tick_params(labelsize=12)
    axes[0].grid(True, alpha=0.3, axis='y')

    axes[1].bar(test_ids, test_ang_errors,
                color='coral', edgecolor='black')
    axes[1].set_xlabel('测试编号', fontsize=14)
    axes[1].set_ylabel('方向偏差 (°)', fontsize=14)
    axes[1].set_title('方向偏差', fontsize=16)
    axes[1].tick_params(labelsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')

    axes[2].bar(test_ids, test_M_errors,
                color='mediumpurple', edgecolor='black')
    axes[2].set_xlabel('测试编号', fontsize=14)
    axes[2].set_ylabel('磁化误差(%)', fontsize=14)
    axes[2].set_title('磁化强度误差', fontsize=16)
    axes[2].tick_params(labelsize=12)
    axes[2].grid(True, alpha=0.3, axis='y')

    plt.suptitle('多组随机初始值鲁棒性测试', fontsize=18)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 总结
    # ==========================================================
    total_time = time.time() - total_start
    print("\n" + "=" * 65)
    print(f"       程 序 执 行 完 毕    总耗时: {total_time:.1f} s")
    print("=" * 65)








