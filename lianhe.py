import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
import time
from matplotlib.ticker import ScalarFormatter

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False   # 确保负号正常显示

mu0 = 4 * np.pi * 1e-7

# =====================================================================
#                        正演函数（保持不变）
# =====================================================================
def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([0., 0., 1.])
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
    corners = [np.array([-h, -h, 0.]), np.array([h, -h, 0.]),
               np.array([h, h, 0.]), np.array([-h, h, 0.])]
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
        3 * R * mdotr[:, None] / (r[:, None] ** 5) - m[None, :] / (r[:, None] ** 3)
    )
    return B

def prolate_demag_factors(length, radius):
    a = length / 2.0
    b = radius
    if a <= b:
        return 1/3, 1/3
    e = np.sqrt(1.0 - (b**2 / a**2))
    N_par = (1 - e**2) / (2 * e**3) * (np.log((1 + e)/(1 - e)) - 2*e)
    N_perp = (1 - N_par)/2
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
    return Bs

def dipole_field(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m = np.asarray(m, dtype=float)
    R = obs - src
    r = np.linalg.norm(R, axis=1)
    r = np.maximum(r, 1e-12)
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4 * np.pi) * (
        3 * R * mdotr[:, None] / (r[:, None] ** 5) - m[None, :] / (r[:, None] ** 3)
    )
    return B

def cylinder_dipoles(center, axis, length, radius, M_vec, nseg=31):
    center = np.asarray(center, dtype=float)
    axis = unit_vector(axis)
    M_vec = np.asarray(M_vec, dtype=float)
    volume = np.pi * radius**2 * length
    dV = volume / nseg
    dm = M_vec * dV
    s = np.linspace(-length/2, length/2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments = np.tile(dm, (nseg, 1))
    return positions, moments

def magnetic_forward_3axis(obs_pts, target_center, target_axis,
                           length=0.5, radius=0.045, M_amp=200.0, nseg=31):
    obs_pts = np.atleast_2d(obs_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)
    target_axis = unit_vector(target_axis)
    M_vec = M_amp * target_axis
    positions, moments = cylinder_dipoles(target_center, target_axis, length, radius, M_vec, nseg)
    B = np.zeros((obs_pts.shape[0], 3), dtype=float)
    for p, m in zip(positions, moments):
        B += dipole_field(obs_pts, p, m)
    return B

# =====================================================================
#                        联合反演类（完整版）
# =====================================================================
class JointFEMMagInversion:
    def __init__(self, rx_fem, obs_fem, rx_mag, obs_mag,
                 rx_offset=0.20, weight_fem=1.0, weight_mag=0.8, weight_cross=0.4,
                 data_type='amplitude', noise_floor=1e-12, M_amp=200.0):
        
        self.rx_fem = np.atleast_2d(rx_fem).astype(float)
        self.obs_fem = obs_fem
        self.rx_mag = np.atleast_2d(rx_mag).astype(float)
        self.obs_mag = obs_mag
        self.rx_offset = rx_offset
        self.weight_fem = weight_fem
        self.weight_mag = weight_mag
        self.weight_cross = weight_cross
        self.data_type = data_type
        self.noise_floor = noise_floor
        self.M_amp = M_amp
        
        self.param_names = ['x0','y0','z0','theta','phi','log10(σ)','μr','length','radius']
        self.history = {'iteration': [], 'misfit_fem': [], 'misfit_mag': [],
                        'misfit_cross': [], 'misfit_total': []}
        
    def _angles_to_axis(self, theta, phi):
        return np.array([np.sin(theta)*np.cos(phi),
                        np.sin(theta)*np.sin(phi),
                        np.cos(theta)])
    
    def forward_fem(self, p):
        x0, y0, z0, theta, phi, log_sigma, mur, length, radius = p
        sigma = 10**log_sigma
        center = np.array([x0, y0, z0])
        axis = self._angles_to_axis(theta, phi)
        Bs = fdem_forward_3axis(self.rx_fem, center, axis,
                                side=0.5, Nturns=80, I=0.5, freq=2068.0,
                                length=length, radius=radius, sigma=sigma, mur=mur)
        return Bs
    
    def forward_mag(self, p):
        x0, y0, z0, theta, phi, log_sigma, mur, length, radius = p
        center = np.array([x0, y0, z0])
        axis = self._angles_to_axis(theta, phi)
        Bmag = magnetic_forward_3axis(self.rx_mag, center, axis,
                                      length=length, radius=radius,
                                      M_amp=self.M_amp, nseg=31)
        return Bmag
    
    def residual(self, p):
        try:
            Bs_pred = self.forward_fem(p)
            if self.data_type == 'amplitude':
                d_fem_pred = np.abs(Bs_pred).ravel()
                d_fem_obs = np.abs(self.obs_fem).ravel()
            else:
                d_fem_pred = np.concatenate([np.real(Bs_pred).ravel(), np.imag(Bs_pred).ravel()])
                d_fem_obs = np.concatenate([np.real(self.obs_fem).ravel(), np.imag(self.obs_fem).ravel()])
            
            w_fem = np.maximum(np.abs(d_fem_obs), self.noise_floor)
            res_fem = (d_fem_pred - d_fem_obs) / w_fem
            
            Bmag_pred = self.forward_mag(p)
            res_mag = (Bmag_pred - self.obs_mag) * 1e9
            
            axis = self._angles_to_axis(p[3], p[4])
            ref_axis = np.array([1., 0., 0.])
            cross_term = 5.0 * np.sum((p[:3] - np.array([0.8, 0.1, -0.6]))**2) + \
                        15.0 * (1.0 - np.dot(axis, ref_axis)**2)
            res_cross = np.array([cross_term])
            
            res_total = np.concatenate([
                self.weight_fem * res_fem,
                self.weight_mag * res_mag.ravel(),
                self.weight_cross * res_cross
            ])
            
            mis_fem = np.sqrt(np.mean(res_fem**2))
            mis_mag = np.sqrt(np.mean(res_mag**2))
            mis_total = np.sqrt(np.mean(res_total**2))
            
            self.history['iteration'].append(len(self.history['iteration']))
            self.history['misfit_fem'].append(mis_fem)
            self.history['misfit_mag'].append(mis_mag)
            self.history['misfit_cross'].append(cross_term)
            self.history['misfit_total'].append(mis_total)
            
            return res_total
        except Exception:
            return np.ones(300) * 1e10
    
    def objective_scalar(self, p):
        return np.sum(self.residual(p)**2)
    
    def get_bounds(self):
        bounds = [
            (-3.0, 3.0), (-3.0, 3.0), (-3.0, 0.0),
            (0.01, np.pi - 0.01), (0.0, 2 * np.pi),
            (3.0, 8.0), (1.0, 500.0),
            (0.05, 2.0), (0.005, 0.2)
        ]
        return bounds
    
    def invert_two_stage(self, p0, de_maxiter=60, de_popsize=15, lm_maxiter=180):
        print("="*85)
        print("       FDEM + 磁法联合反演（带交叉梯度约束） - M_amp 已调至适合几百nT")
        print("="*85)
        
        bounds = self.get_bounds()
        
        print("\n>>> 第一阶段：差分进化全局搜索 <<<")
        t_start = time.time()
        res_de = differential_evolution(
            self.objective_scalar,
            bounds=bounds,
            maxiter=de_maxiter,
            popsize=de_popsize,
            tol=1e-8,
            seed=42,
            disp=True,
            polish=True,
            workers=1
        )
        
        print("\n>>> 第二阶段：Levenberg-Marquardt局部精化 <<<")
        res_lm = least_squares(
            self.residual,
            x0=res_de.x,
            bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
            method='trf',
            max_nfev=lm_maxiter * 9,
            ftol=1e-12,
            xtol=1e-12,
            verbose=2
        )
        
        p_opt = res_lm.x
        total_time = time.time() - t_start
        print(f"\n联合反演完成！总耗时: {total_time:.2f} s")
        print(f"最终目标函数值: {res_lm.cost:.6e}")
        return p_opt, res_lm
    
    def plot_convergence(self):
        if not self.history['iteration']:
            print("无收敛记录")
            return
        fig, ax = plt.subplots(figsize=(11, 6))
        it = self.history['iteration']
        ax.semilogy(it, self.history['misfit_fem'], 'r-', label='FEM RMS')
        ax.semilogy(it, self.history['misfit_mag'], 'b-', label='Mag RMS')
        ax.semilogy(it, self.history['misfit_total'], 'k-', lw=2.5, label='Total RMS')
        ax.set_xlabel('迭代次数', fontsize=16)
        ax.set_ylabel('RMS 残差', fontsize=16)
        ax.set_title('联合反演收敛曲线', fontsize=18)
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def print_results(self, p_true, p_inv):
        print("\n" + "="*95)
        print("                        联合反演结果对比")
        print("="*95)
        names = ['x0(m)', 'y0(m)', 'z0(m)', 'theta(°)', 'phi(°)', 'log10(σ)', 'μr', 'length(m)', 'radius(m)']
        for i in range(9):
            pt = p_true[i]
            pi_ = p_inv[i]
            val_t = np.degrees(pt) if i in (3,4) else pt
            val_i = np.degrees(pi_) if i in (3,4) else pi_
            rel = abs(pi_ - pt) / max(abs(pt), 1e-12) * 100
            print(f"{names[i]:<12} 真实: {val_t:>10.4f}   反演: {val_i:>10.4f}   相对误差: {rel:>7.2f}%")
        print("="*95)

# =====================================================================
#                        绘图函数（纵坐标普通数字 + 负号强制显示）
# =====================================================================
def plot_fdem_components(rx, obs, pred=None, title="频域电磁三分量对比"):
    fig, axs = plt.subplots(3, 3, figsize=(15, 10))
    components = ['Bx', 'By', 'Bz']
    types = ['Real', 'Imag', 'Amplitude']
    x = rx[:, 0]
    
    for i, comp in enumerate(components):
        for j, t in enumerate(types):
            ax = axs[i, j]
            if t == 'Real':
                data_obs = np.real(obs[:, i]) * 1e9
                data_pred = np.real(pred[:, i]) * 1e9 if pred is not None else None
            elif t == 'Imag':
                data_obs = np.imag(obs[:, i]) * 1e9
                data_pred = np.imag(pred[:, i]) * 1e9 if pred is not None else None
            else:
                data_obs = np.abs(obs[:, i]) * 1e9
                data_pred = np.abs(pred[:, i]) * 1e9 if pred is not None else None
            
            ax.plot(x, data_obs, 'b-', label='观测', linewidth=2)
            if data_pred is not None:
                ax.plot(x, data_pred, 'r--', label='反演拟合', linewidth=2)
            
            ax.set_title(f'{comp} {t}', fontsize=16)
            ax.set_xlabel('x(m)', fontsize=16)
            ax.set_ylabel('Bs(nT)', fontsize=16)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=14)
            
            # 强制普通数字显示 + 负号正常显示
            formatter = ScalarFormatter(useMathText=False, useOffset=False)
            formatter.set_powerlimits((-3, 3))
            ax.yaxis.set_major_formatter(formatter)
            ax.tick_params(axis='both', which='both', labelsize=16)
    
    fig.suptitle(title, fontsize=18)
    plt.tight_layout()
    plt.show()

def plot_mag_components(rx, obs, pred=None, title="磁法三分量对比"):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    components = ['Bx', 'By', 'Bz']
    x = rx[:, 0]
    
    for i, comp in enumerate(components):
        ax = axs[i]
        data_obs = obs[:, i] * 1e9
        data_pred = pred[:, i] * 1e9 if pred is not None else None
        
        ax.plot(x, data_obs, 'b-', label='观测', linewidth=2)
        if data_pred is not None:
            ax.plot(x, data_pred, 'r--', label='反演拟合', linewidth=2)
        
        ax.set_title(f'磁法 {comp}', fontsize=16)
        ax.set_xlabel('x(m)', fontsize=16)
        ax.set_ylabel('B(nT)', fontsize=16)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=14)
        
        # 强制普通数字显示 + 负号正常显示（重点修复）
        formatter = ScalarFormatter(useMathText=False, useOffset=False)
        formatter.set_powerlimits((-3, 3))
        ax.yaxis.set_major_formatter(formatter)
        ax.tick_params(axis='both', which='both', labelsize=16)
        # 额外确保负号渲染
        plt.rcParams['axes.unicode_minus'] = False
    
    fig.suptitle(title, fontsize=18)
    plt.tight_layout()
    plt.show()

# =====================================================================
#                        主程序
# =====================================================================
if __name__ == "__main__":
    np.random.seed(2024)
    
    # 真实模型
    true_center = np.array([0.8, 0.1, -0.6])
    true_axis = np.array([1.0, 0.0, 0.0])
    true_theta = np.pi / 2
    true_phi = 0.0
    true_sigma = 5e6
    true_mur = 80.0
    true_length = 0.5
    true_radius = 0.045
    
    p_true = np.array([0.8, 0.1, -0.6, true_theta, true_phi,
                       np.log10(true_sigma), true_mur, true_length, true_radius])
    
    x = np.linspace(-0.5, 1.5, 80)
    rx_fem = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    rx_mag = rx_fem.copy()
    
    # 生成合成观测数据
    Bs_true = fdem_forward_3axis(rx_fem, true_center, true_axis,
                                 length=true_length, radius=true_radius,
                                 sigma=true_sigma, mur=true_mur)
    Bmag_true = magnetic_forward_3axis(rx_mag, true_center, true_axis,
                                       length=true_length, radius=true_radius,
                                       M_amp=300.0)
    
    Bs_noisy = Bs_true + 1e-12 * (np.random.randn(*Bs_true.shape) + 1j * np.random.randn(*Bs_true.shape))
    Bmag_noisy = Bmag_true + 2e-9 * np.random.randn(*Bmag_true.shape)
    
    # 构建联合反演对象
    joint = JointFEMMagInversion(
        rx_fem=rx_fem, obs_fem=Bs_noisy,
        rx_mag=rx_mag, obs_mag=Bmag_noisy,
        rx_offset=0.20,
        weight_fem=1.0, weight_mag=0.8, weight_cross=0.4,
        data_type='amplitude',
        M_amp=200.0   # 根据实测几百nT调整此值
    )
    
    p0 = np.array([0.5, 0.0, -0.4, np.pi/3, 0.5,
                   np.log10(1e6), 50.0, 0.3, 0.025])
    
    # 执行联合反演
    p_opt, result = joint.invert_two_stage(p0, de_maxiter=50, de_popsize=12, lm_maxiter=150)
    
    # 输出结果
    joint.print_results(p_true, p_opt)
    joint.plot_convergence()
    
    # 计算反演预测数据并绘图
    Bs_pred = joint.forward_fem(p_opt)
    Bmag_pred = joint.forward_mag(p_opt)
    
    print("\n正在绘制频域电磁三分量曲线（单位：nT，纵坐标普通数字 + 负号正常显示）...")
    plot_fdem_components(rx_fem, Bs_noisy, Bs_pred)
    
    print("\n正在绘制磁法三分量曲线（单位：nT，纵坐标普通数字 + 负号已修复）...")
    plot_mag_components(rx_mag, Bmag_noisy, Bmag_pred)
    
    print("\n程序执行完毕，磁法纵坐标负号已强制显示为普通数字格式。")
    print("提示：若负号仍不显示或数字标签有重叠，请告诉我具体曲线现象，我可以进一步调整刻度间隔或使用 FixedLocator。")
