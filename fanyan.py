"""
水下铁磁性目标频域电磁（FDEM）与磁法联合正演模拟
设备参数：50×50cm发射线圈，80匝，0.5A电流，2068Hz频率
目标：50cm长，直径14cm的铁磁性圆柱体
传感器：TMR磁传感器
"""
'''
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LogNorm
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class UnderwaterMetalTargetSimulator:
    """
    水下金属目标频域电磁与磁法联合正演模拟器
    """
    
    def __init__(self):
        # 物理常数
        self.mu0 = 4 * np.pi * 1e-7  # 真空磁导率 (H/m)
        self.eps0 = 8.854e-12  # 真空介电常数 (F/m)
        
        # 设备参数
        self.coil_size = 0.5  # 线圈边长 (m)
        self.coil_turns = 80  # 线圈匝数
        self.coil_current = 0.5  # 电流 (A)
        self.frequency = 2068  # 发射频率 (Hz)
        self.omega = 2 * np.pi * self.frequency  # 角频率 (rad/s)
        
        # 计算磁矩
        self.coil_area = self.coil_size ** 2
        self.magnetic_moment = self.coil_turns * self.coil_current * self.coil_area  # Am²
        
        # 目标参数（铁磁性圆柱体）
        self.target_length = 0.5  # 长度 (m)
        self.target_diameter = 0.09  # 直径 (m)
        self.target_radius = self.target_diameter / 2  # 半径 (m)
        self.target_volume = np.pi * self.target_radius**2 * self.target_length  # 体积 (m³)
        
        # 物性参数
        self.target_conductivity = 1e6  # 电导率 (S/m) - 钢材
        self.target_permeability_rel = 300  # 相对磁导率
        self.target_permeability = self.target_permeability_rel * self.mu0  # 绝对磁导率
        
        # 背景参数（淡水）
        self.water_conductivity = 4  # 电导率 (S/m) - 淡水，海水为3-5
        self.water_permeability_rel = 1  # 相对磁导率
        self.water_permeability = self.water_permeability_rel * self.mu0
        
        # 地磁场参数（北京地区）
        self.earth_field_magnitude = 53800e-9  # 地磁场强度 (T) = 55000 nT
        self.earth_field_inclination = 54  # 磁倾角 (度)
        self.earth_field_declination = -10  # 磁偏角 (度)
        
        # 计算地磁场分量 (北东地坐标系)
        self.Bx_earth = self.earth_field_magnitude * np.cos(np.radians(self.earth_field_inclination)) * \
                        np.cos(np.radians(self.earth_field_declination))
        self.By_earth = self.earth_field_magnitude * np.cos(np.radians(self.earth_field_inclination)) * \
                        np.sin(np.radians(self.earth_field_declination))
        self.Bz_earth = self.earth_field_magnitude * np.sin(np.radians(self.earth_field_inclination))
        
        print("=" * 60)
        print("水下金属目标探测系统参数")
        print("=" * 60)
        print(f"发射线圈: {self.coil_size}×{self.coil_size} m, {self.coil_turns}匝, {self.coil_current}A")
        print(f"磁矩: {self.magnetic_moment:.2f} Am²")
        print(f"发射频率: {self.frequency} Hz")
        print(f"目标尺寸: 长{self.target_length}m, 直径{self.target_diameter}m")
        print(f"目标电导率: {self.target_conductivity:.1e} S/m")
        print(f"目标相对磁导率: {self.target_permeability_rel}")
        print(f"背景电导率: {self.water_conductivity} S/m")
        print(f"地磁场强度: {self.earth_field_magnitude*1e9:.0f} nT")
        print(f"地磁场倾角: {self.earth_field_inclination}°, 偏角: {self.earth_field_declination}°")
        print("=" * 60)
        
    def calculate_skin_depth(self):
        """计算趋肤深度"""
        # 在目标中的趋肤深度
        delta_target = np.sqrt(2 / (self.omega * self.mu0 * self.target_conductivity))
        # 在水中的趋肤深度
        if self.water_conductivity > 0:
            delta_water = np.sqrt(2 / (self.omega * self.mu0 * self.water_conductivity))
        else:
            delta_water = np.inf
        
        return delta_target, delta_water
    
    def calculate_demagnetization_factor(self):
        """计算退磁因子（椭球体近似）"""
        # 将圆柱体近似为旋转椭球体
        a = self.target_length / 2  # 半长轴 (m)
        b = self.target_radius  # 半短轴 (m)
        
        # 计算偏心率
        if a > b:  # 长椭球
            e = np.sqrt(1 - (b**2)/(a**2))
            # 沿长轴的退磁因子
            Nz = (1 - e**2)/e**3 * (np.arctanh(e) - e)
            # 沿短轴的退磁因子
            Nx = Ny = (1 - Nz)/2
        else:  # 扁椭球
            e = np.sqrt(1 - (a**2)/(b**2))
            Nz = (1 + e**2)/e**3 * (e - np.arctan(e))
            Nx = Ny = (1 - Nz)/2
            
        return Nx, Ny, Nz
    
    def calculate_magnetic_polarization(self, B_external):
        """计算磁化强度（考虑退磁效应）"""
        Nx, Ny, Nz = self.calculate_demagnetization_factor()
        
        # 磁化率
        chi = self.target_permeability_rel - 1
        
        # 考虑退磁效应的有效磁化率
        chi_eff_x = chi / (1 + Nx * chi)
        chi_eff_y = chi / (1 + Ny * chi)
        chi_eff_z = chi / (1 + Nz * chi)
        
        # 磁化强度
        Mx = chi_eff_x * B_external[0] / self.mu0
        My = chi_eff_y * B_external[1] / self.mu0
        Mz = chi_eff_z * B_external[2] / self.mu0
        
        return np.array([Mx, My, Mz])
    
    def magnetic_field_dipole(self, position, dipole_moment, observation_point):
        """
        计算磁偶极子产生的磁场
        
        参数:
            position: 偶极子位置 (3,)
            dipole_moment: 磁偶极矩 (3,)
            observation_point: 观测点位置 (3,)
        
        返回:
            B: 磁场矢量 (3,)
        """
        r_vec = observation_point - position
        r = np.linalg.norm(r_vec)
        
        if r < 1e-6:  # 避免除以零
            return np.zeros(3)
        
        r_hat = r_vec / r
        
        # 偶极子磁场公式: B = (μ0/4π) * [3(m·r̂)r̂ - m] / r³
        m_dot_r = np.dot(dipole_moment, r_hat)
        B = (self.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_hat - dipole_moment) / (r**3)
        
        return B
    
    def calculate_em_response_approximate(self, target_position, sensor_position):
        """
        计算频域电磁响应（偶极子近似）
        适用于小目标、远场条件
        
        返回:
            H_secondary: 二次磁场矢量 (复数)
        """
        # 目标中心到传感器的距离
        r_vec = sensor_position - target_position
        r = np.linalg.norm(r_vec)
        
        if r < 1e-6:
            return np.zeros(3, dtype=complex)
        
        # 计算发射线圈在目标位置产生的一次磁场
        # 将发射线圈近似为磁偶极子位于线圈中心
        coil_position = np.array([0, 0, 0])  # 假设线圈中心在原点
        H_primary = self.magnetic_field_dipole(coil_position, 
                                               np.array([0, 0, self.magnetic_moment]), 
                                               target_position) / self.mu0
        
        # 目标对一次磁场的响应（频域）
        # 对于导电导磁目标，其响应是频率的函数
        # 使用简化的频域响应模型
        
        # 计算电磁感应数
        p = r * np.sqrt(self.omega * self.mu0 * self.target_conductivity / 2)
        
        # 目标的极化率（简化模型）
        # 对于小目标，二次场正比于体积和对比度
        volume = self.target_volume
        chi_m = self.target_permeability_rel - 1
        
        # 频域响应函数
        # 实部（同相）和虚部（正交）响应
        # 基于感应数p的经验公式
        if p < 3:
            # 低频近似
            response_inphase = chi_m * (1 - p**4/30)
            response_quad = chi_m * (p**2/3 - p**4/21)
        else:
            # 高频近似
            response_inphase = chi_m * (1 - 1/p)
            response_quad = chi_m * (1/p)
        
        # 复数响应
        complex_response = response_inphase + 1j * response_quad
        
        # 二次磁场
        H_secondary = complex_response * H_primary * volume
        
        return H_secondary
    
    def calculate_em_response_full(self, target_position, sensor_positions):
        """
        计算精确的频域电磁响应（基于体积分方程）
        
        参数:
            target_position: 目标中心位置 (3,)
            sensor_positions: 传感器位置数组 (N, 3)
        
        返回:
            H_secondary: 二次磁场数组 (N, 3, complex)
        """
        N_sensors = len(sensor_positions)
        H_secondary = np.zeros((N_sensors, 3), dtype=complex)
        
        # 离散化目标为多个小偶极子
        # 沿长度方向离散
        n_segments = 20  # 离散段数
        segment_length = self.target_length / n_segments
        segment_volume = self.target_volume / n_segments
        
        # 计算每个小段的中心位置
        segment_centers = []
        for i in range(n_segments):
            z_offset = -self.target_length/2 + (i + 0.5) * segment_length
            center = target_position + np.array([0, 0, z_offset])
            segment_centers.append(center)
        
        # 计算每个小段的响应并叠加
        for i, seg_center in enumerate(segment_centers):
            # 计算一次磁场
            coil_position = np.array([0, 0, 0])
            H_primary = self.magnetic_field_dipole(coil_position,
                                                   np.array([0, 0, self.magnetic_moment]),
                                                   seg_center) / self.mu0
            
            # 计算该小段的响应
            # 考虑趋肤深度效应
            delta_target, _ = self.calculate_skin_depth()
            skin_effect = np.exp(-segment_length / delta_target) if delta_target > 0 else 1
            
            # 复磁化率
            chi_m_complex = (self.target_permeability_rel - 1) * (1 - 1j * self.target_conductivity / 
                                                                   (self.omega * self.target_permeability))
            
            # 感应数
            r = np.linalg.norm(seg_center - coil_position)
            p = r * np.sqrt(self.omega * self.mu0 * self.target_conductivity / 2)
            
            # 频域响应函数
            if p < 2:
                response = chi_m_complex * (1 - p**2/5 + 1j * p**2/3)
            else:
                response = chi_m_complex * (1/p + 1j/p)
            
            # 该小段的二次场贡献
            H_seg = response * H_primary * segment_volume * skin_effect
            
            # 传播到传感器位置
            for j, sensor_pos in enumerate(sensor_positions):
                r_vec = sensor_pos - seg_center
                r = np.linalg.norm(r_vec)
                if r > 1e-6:
                    # 自由空间格林函数（简化）
                    propagation_factor = np.exp(-1j * np.sqrt(self.omega**2 * self.mu0 * self.eps0) * r) / (4 * np.pi * r)
                    H_secondary[j] += H_seg * propagation_factor * segment_volume
        
        return H_secondary
    
    def calculate_magnetic_anomaly(self, target_position, sensor_positions):
        """
        计算静态磁异常（磁法响应）
        
        参数:
            target_position: 目标中心位置 (3,)
            sensor_positions: 传感器位置数组 (N, 3)
        
        返回:
            B_anomaly: 磁异常数组 (N, 3)
        """
        N_sensors = len(sensor_positions)
        B_anomaly = np.zeros((N_sensors, 3))
        
        # 计算目标处的总磁场（地磁场）
        B_earth_at_target = np.array([self.Bx_earth, self.By_earth, self.Bz_earth])
        
        # 计算磁化强度（考虑退磁效应）
        M = self.calculate_magnetic_polarization(B_earth_at_target)
        
        # 磁偶极矩
        m = M * self.target_volume
        
        # 计算每个传感器位置的磁异常
        for i, sensor_pos in enumerate(sensor_positions):
            B_anomaly[i] = self.magnetic_field_dipole(target_position, m, sensor_pos)
        
        return B_anomaly
    
    def generate_survey_line(self, start_point, end_point, n_points):
        """
        生成测线
        
        参数:
            start_point: 起点坐标 (3,)
            end_point: 终点坐标 (3,)
            n_points: 测点数
        
        返回:
            survey_points: 测点坐标数组 (n_points, 3)
        """
        survey_points = np.linspace(start_point, end_point, n_points)
        return survey_points
    
    def generate_grid_survey(self, x_range, y_range, z, n_x, n_y):
        """
        生成网格测线
        
        参数:
            x_range: [xmin, xmax]
            y_range: [ymin, ymax]
            z: 固定深度
            n_x: x方向点数
            n_y: y方向点数
        
        返回:
            X, Y, points: 网格坐标和点数组
        """
        x = np.linspace(x_range[0], x_range[1], n_x)
        y = np.linspace(y_range[0], y_range[1], n_y)
        X, Y = np.meshgrid(x, y)
        
        points = np.zeros((n_x * n_y, 3))
        points[:, 0] = X.flatten()
        points[:, 1] = Y.flatten()
        points[:, 2] = z
        
        return X, Y, points
    
    def run_simulation(self, target_position, survey_points, target_depth=0.2):
        """
        运行完整模拟
        
        参数:
            target_position: 目标位置 (3,)
            survey_points: 测点坐标 (N, 3)
            target_depth: 目标埋深 (m)
        
        返回:
            results: 包含所有模拟结果的字典
        """
        # 调整目标深度
        target_position[2] = -target_depth
        
        # 计算FDEM响应
        print("正在计算频域电磁响应...")
        H_fdem = self.calculate_em_response_full(target_position, survey_points)
        
        # 计算磁异常
        print("正在计算磁异常...")
        B_mag = self.calculate_magnetic_anomaly(target_position, survey_points)
        
        # 计算总磁场
        B_total = np.zeros_like(B_mag)
        for i in range(len(survey_points)):
            B_total[i] = np.array([self.Bx_earth, self.By_earth, self.Bz_earth]) + B_mag[i]
        
        # 计算总场异常
        total_field_anomaly = np.linalg.norm(B_total, axis=1) - self.earth_field_magnitude
        
        # 计算FDEM响应的幅值和相位
        H_amplitude = np.abs(H_fdem)
        H_phase = np.angle(H_fdem, deg=True)
        
        results = {
            'survey_points': survey_points,
            'target_position': target_position,
            'H_fdem': H_fdem,
            'H_amplitude': H_amplitude,
            'H_phase': H_phase,
            'B_mag': B_mag,
            'B_total': B_total,
            'total_field_anomaly': total_field_anomaly
        }
        
        return results
    
    def plot_results(self, results, target_position):
        """
        绘制模拟结果
        """
        survey_points = results['survey_points']
        n_points = len(survey_points)
        
        # 创建图形
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        # 1. 磁异常总场
        ax1 = axes[0, 0]
        distances = np.sqrt(np.sum((survey_points[:, :2] - target_position[:2])**2, axis=1))
        ax1.plot(distances, results['total_field_anomaly'] * 1e9, 'b-', linewidth=2)
        ax1.axvline(x=0, color='r', linestyle='--', label='目标位置')
        ax1.set_xlabel('水平距离 (m)')
        ax1.set_ylabel('B(nT)')
        ax1.set_title('总场磁异常')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 2. FDEM响应幅值
        ax2 = axes[0, 1]
        ax2.semilogy(distances, results['H_amplitude'][:, 2], 'r-', linewidth=2, label='垂直分量')
        ax2.semilogy(distances, results['H_amplitude'][:, 0], 'g-', linewidth=2, label='水平分量')
        ax2.axvline(x=0, color='k', linestyle='--', label='目标位置')
        ax2.set_xlabel('水平距离 (m)')
        ax2.set_ylabel('二次场幅值 (A/m)')
        ax2.set_title('FDEM响应幅值')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 3. FDEM响应相位
        ax3 = axes[1, 0]
        ax3.plot(distances, results['H_phase'][:, 2], 'r-', linewidth=2, label='垂直分量')
        ax3.plot(distances, results['H_phase'][:, 0], 'g-', linewidth=2, label='水平分量')
        ax3.axvline(x=0, color='k', linestyle='--', label='目标位置')
        ax3.set_xlabel('水平距离 (m)')
        ax3.set_ylabel('相位 (度)')
        ax3.set_title('FDEM响应相位')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # 4. 磁异常分量
        ax4 = axes[1, 1]
        ax4.plot(distances, results['B_mag'][:, 0] * 1e9, 'r-', linewidth=2, label='Bx')
        ax4.plot(distances, results['B_mag'][:, 1] * 1e9, 'g-', linewidth=2, label='By')
        ax4.plot(distances, results['B_mag'][:, 2] * 1e9, 'b-', linewidth=2, label='Bz')
        ax4.axvline(x=0, color='k', linestyle='--', label='目标位置')
        ax4.set_xlabel('水平距离 (m)')
        ax4.set_ylabel('B(nT)')
        ax4.set_title('磁异常三分量')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 打印统计信息
        print("\n" + "=" * 60)
        print("模拟结果统计")
        print("=" * 60)
        print(f"最大磁异常: {np.max(np.abs(results['total_field_anomaly']))*1e9:.2f} nT")
        print(f"最大FDEM响应幅值: {np.max(results['H_amplitude'][:, 2]):.2e} A/m")
        print(f"信噪比估算:")
        print(f"  - TMR传感器噪声水平: ~1 pT = 1e-12 T")
        print(f"  - 磁异常信号: {np.max(np.abs(results['total_field_anomaly']))*1e12:.2f} pT")
        print(f"  - 信噪比: {np.max(np.abs(results['total_field_anomaly']))/1e-12:.2f}")
        print("=" * 60)
    
    def plot_2d_profile(self, results, target_position):
        """
        绘制2D剖面图（用于移动测量模拟）
        """
        survey_points = results['survey_points']
        n_points = len(survey_points)
        
        # 计算沿测线的位置
        if n_points > 1:
            along_track = np.cumsum(np.sqrt(np.sum(np.diff(survey_points, axis=0)**2, axis=1)))
            along_track = np.concatenate([[0], along_track])
        else:
            along_track = np.array([0])
        
        fig, axes = plt.subplots(3, 1, figsize=(20, 16))
        
        # 总场磁异常
        ax1 = axes[0]
        ax1.plot(along_track, results['total_field_anomaly'] * 1e9, 'b-', linewidth=2)
        ax1.fill_between(along_track, 0, results['total_field_anomaly'] * 1e9, alpha=0.3)
        # 找到目标位置对应的测线位置
        target_idx = np.argmin(np.linalg.norm(survey_points[:, :2] - target_position[:2], axis=1))
        if target_idx < len(along_track):
            ax1.axvline(x=along_track[target_idx], color='r', linestyle='--', label='目标位置')
        ax1.set_xlabel('测线距离 (m)')
        ax1.set_ylabel('B(nT)')
        ax1.set_title('总场磁异常剖面')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # FDEM响应幅值
        ax2 = axes[1]
        ax2.semilogy(along_track, results['H_amplitude'][:, 2], 'r-', linewidth=2, label='垂直分量')
        ax2.semilogy(along_track, results['H_amplitude'][:, 0], 'g-', linewidth=2, label='水平分量')
        if target_idx < len(along_track):
            ax2.axvline(x=along_track[target_idx], color='k', linestyle='--', label='目标位置')
        ax2.set_xlabel('测线距离 (m)')
        ax2.set_ylabel('二次场幅值 (A/m)')
        ax2.set_title('FDEM响应幅值剖面')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # FDEM响应相位
        ax3 = axes[2]
        ax3.plot(along_track, results['H_phase'][:, 2], 'r-', linewidth=2, label='垂直分量')
        ax3.plot(along_track, results['H_phase'][:, 0], 'g-', linewidth=2, label='水平分量')
        if target_idx < len(along_track):
            ax3.axvline(x=along_track[target_idx], color='k', linestyle='--', label='目标位置')
        ax3.set_xlabel('测线距离 (m)')
        ax3.set_ylabel('相位 (度)')
        ax3.set_title('FDEM响应相位剖面')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_3d_view(self, results, target_position):
        """
        绘制3D视图
        """
        survey_points = results['survey_points']
        
        fig = plt.figure(figsize=(20, 16))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制测点
        scatter = ax.scatter(survey_points[:, 0], survey_points[:, 1], survey_points[:, 2], 
                  c=results['total_field_anomaly'] * 1e9, cmap='RdBu_r', s=50, alpha=0.6)
        
        # 绘制目标（圆柱体简化表示）
        # 创建圆柱体的点
        theta = np.linspace(0, 2*np.pi, 20)
        z_cylinder = np.linspace(-self.target_length/2, self.target_length/2, 20)
        theta_grid, z_grid = np.meshgrid(theta, z_cylinder)
        x_cylinder = target_position[0] + self.target_radius * np.cos(theta_grid)
        y_cylinder = target_position[1] + self.target_radius * np.sin(theta_grid)
        z_cylinder_3d = target_position[2] + z_grid
        
        ax.plot_surface(x_cylinder, y_cylinder, z_cylinder_3d, alpha=0.5, color='red')
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title('3D探测视图')
        
        # 添加colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=10)
        cbar.set_label('B(nT)')
        
        plt.show()

# ============================================================================
# 主程序：运行模拟
# ============================================================================

def main():
    """主函数"""
    
    # 创建模拟器
    simulator = UnderwaterMetalTargetSimulator()
    
    # 计算趋肤深度
    delta_target, delta_water = simulator.calculate_skin_depth()
    print(f"\n趋肤深度:")
    print(f"  目标中: {delta_target*1000:.2f} mm")
    print(f"  水中: {delta_water:.2f} m")
    
    # 设置目标位置
    target_position = np.array([0, 0, 0])  # 初始位置
    
    # 生成测线（沿X方向）
    start_point = np.array([-1.0, 0, -0.1])  # 起点
    end_point = np.array([1.0, 0, -0.1])     # 终点
    n_points = 51
    survey_line = simulator.generate_survey_line(start_point, end_point, n_points)
    
    # 运行模拟
    print("\n" + "=" * 60)
    print("开始模拟...")
    print("=" * 60)
    results_line = simulator.run_simulation(target_position.copy(), survey_line, target_depth=0.2)
    
    # 绘制结果
    simulator.plot_results(results_line, results_line['target_position'])
    simulator.plot_2d_profile(results_line, results_line['target_position'])
    
    # 生成网格测线并模拟（可选）
    print("\n生成网格测线进行2D探测...")
    x_range = [-0.8, 0.8]
    y_range = [-0.8, 0.8]
    z_fixed = -0.1
    n_x = 31
    n_y = 31
    X, Y, grid_points = simulator.generate_grid_survey(x_range, y_range, z_fixed, n_x, n_y)
    
    # 运行网格测线模拟
    results_grid = simulator.run_simulation(target_position.copy(), grid_points, target_depth=0.2)
    
    # 绘制网格结果
    fig, axes = plt.subplots(1, 2, figsize=(20, 16))
    
    # 磁异常图
    ax1 = axes[0]
    Z_mag = results_grid['total_field_anomaly'].reshape(n_x, n_y) * 1e9
    im1 = ax1.contourf(X, Y, Z_mag, levels=20, cmap='RdBu_r')
    ax1.scatter(0, 0, color='red', s=100, marker='x', label='目标位置')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('B(nT)')
    ax1.grid(True, alpha=0.3)
    plt.colorbar(im1, ax=ax1)
    ax1.legend()
    
    # FDEM响应图（垂直分量幅值）
    ax2 = axes[1]
    Z_fdem = results_grid['H_amplitude'][:, 2].reshape(n_x, n_y)
    im2 = ax2.contourf(X, Y, Z_fdem, levels=20, cmap='viridis')
    ax2.scatter(0, 0, color='red', s=100, marker='x', label='目标位置')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('FDEM响应幅值 (垂直分量, A/m)')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(im2, ax=ax2)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 绘制3D视图
    simulator.plot_3d_view(results_line, results_line['target_position'])
    
    # 输出数据保存建议
    print("\n" + "=" * 60)
    print("数据保存建议")
    print("=" * 60)
    print("可以将模拟数据保存为以下格式供后续反演使用:")
    print("  1. FDEM数据: 实部、虚部、幅值、相位")
    print("  2. 磁法数据: 总场异常、三分量异常")
    print("  3. 坐标信息: 测点位置、目标位置")
    print("\n示例保存代码:")
    print("  np.savez('simulation_data.npz',")
    print("           survey_points=results_line['survey_points'],")
    print("           H_fdem_real=np.real(results_line['H_fdem']),")
    print("           H_fdem_imag=np.imag(results_line['H_fdem']),")
    print("           magnetic_anomaly=results_line['total_field_anomaly'])")
    print("=" * 60)

if __name__ == "__main__":
    main()
'''


import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero vector")
    return v / n

# ========================
# 绘制带坐标体系的3D场景图
# ========================
def plot_3d_scene_with_coords():
    # 创建3D画布
    fig = plt.figure(figsize=(12, 9), dpi=120)
    ax = fig.add_subplot(111, projection='3d')

    # ========== 1. 目标参数（与原代码完全一致） ==========
    target_center = np.array([0.8, 0.1, -0.6])  # 圆柱中心 (x,y,z)
    target_axis = np.array([1.0, 0.0, 0.0])     # 圆柱轴线方向（沿x轴）
    length = 0.5       # 圆柱长度 0.5m
    radius = 0.045     # 圆柱半径 0.045m（直径9cm）
    depth = -target_center[2]  # 埋深 0.6m

    # 圆柱轴线单位向量
    axis_u = unit_vector(target_axis)
    # 圆柱两端点（三维坐标）
    p_start = target_center - axis_u * length / 2
    p_end = target_center + axis_u * length / 2

    # ========== 2. 构建圆柱局部坐标系（用于绘制3D圆柱） ==========
    # 构造垂直于轴线的两个正交单位向量v、w
    if np.abs(axis_u[2]) < 0.9:
        v = np.array([-axis_u[1], axis_u[0], 0.0])
    else:
        v = np.array([0.0, -axis_u[2], axis_u[1]])
    v = unit_vector(v)
    w = np.cross(axis_u, v)
    w = unit_vector(w)

    # ========== 3. 绘制3D圆柱体 ==========
    # 圆周角度采样
    theta = np.linspace(0, 2 * np.pi, 50)
    # 圆柱侧面网格点
    s = np.linspace(0, length, 2)
    theta_grid, s_grid = np.meshgrid(theta, s)
    x_cyl = (p_start[0] + s_grid * axis_u[0] 
             + radius * np.cos(theta_grid) * v[0] 
             + radius * np.sin(theta_grid) * w[0])
    y_cyl = (p_start[1] + s_grid * axis_u[1] 
             + radius * np.cos(theta_grid) * v[1] 
             + radius * np.sin(theta_grid) * w[1])
    z_cyl = (p_start[2] + s_grid * axis_u[2] 
             + radius * np.cos(theta_grid) * v[2] 
             + radius * np.sin(theta_grid) * w[2])
    # 绘制圆柱侧面
    ax.plot_surface(x_cyl, y_cyl, z_cyl, color='#ff4b4b', alpha=0.7, 
                    edgecolor='#d62728', linewidth=0.5, label='Target Cylinder')
    # 绘制圆柱中心轴线
    ax.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]], [p_start[2], p_end[2]], 
            color='#d62728', linewidth=3, label='Cylinder Axis')
    # 标注圆柱中心
    ax.scatter(target_center[0], target_center[1], target_center[2], 
               color='#d62728', s=100, zorder=10, 
               label=f'Target Center\n({target_center[0]:.1f}, {target_center[1]:.1f}, {target_center[2]:.1f})m')
    # 标注埋深
    ax.text(target_center[0], target_center[1], target_center[2]+0.08, 
            f'Depth: {depth:.1f}m', fontsize=10, fontweight='bold', 
            color='#d62728', ha='center')

    # ========== 4. 绘制观测平面（z=0） ==========
    # 平面网格范围（覆盖观测线+目标区域）
    x_plane = np.linspace(-0.6, 1.6, 20)
    y_plane = np.linspace(-0.5, 0.5, 20)
    X, Y = np.meshgrid(x_plane, y_plane)
    Z = np.zeros_like(X)
    # 绘制半透明观测平面
    ax.plot_surface(X, Y, Z, color='#87ceeb', alpha=0.3, 
                    edgecolor='#1f77b4', linewidth=0.3, label='Observation Plane (z=0)')

    # ========== 5. 绘制观测测线 ==========
    x_obs = np.linspace(-0.5, 1.5, 200)
    y_obs = np.zeros_like(x_obs)
    z_obs = np.zeros_like(x_obs)
    ax.plot(x_obs, y_obs, z_obs, color='#1f77b4', linewidth=2.5, 
            label='Observation Line (y=0, z=0)', zorder=5)
    # 标注观测线起止点
    ax.text(-0.5, 0, 0.03, '(-0.5, 0, 0)', fontsize=9, ha='center', va='bottom')
    ax.text(1.5, 0, 0.03, '(1.5, 0, 0)', fontsize=9, ha='center', va='bottom')

    # ========== 6. 绘制完整3D坐标体系 ==========
    # 坐标轴范围
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(-0.8, 0.2)
    # 坐标轴标签
    ax.set_xlabel('X (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Y (m)', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_zlabel('Z (m)', fontsize=12, fontweight='bold', labelpad=10)
    # 坐标轴刻度
    ax.set_xticks(np.arange(-0.5, 1.6, 0.25))
    ax.set_yticks(np.arange(-0.5, 0.6, 0.25))
    ax.set_zticks(np.arange(-0.8, 0.3, 0.2))
    ax.tick_params(labelsize=11)
    # 坐标原点标注
    ax.scatter(0, 0, 0, color='black', s=60, zorder=10)
    ax.text(0.02, 0.02, 0.03, 'O(0,0,0)', fontsize=10, fontweight='bold', color='black')
    # 绘制坐标轴箭头（增强坐标体系可视化）
    arrow_len = 0.2
    # X轴箭头
    ax.quiver(0, 0, 0, arrow_len, 0, 0, color='black', linewidth=2, arrow_length_ratio=0.15)
    ax.text(arrow_len+0.02, 0, 0, 'X', fontsize=12, fontweight='bold', color='black')
    # Y轴箭头
    ax.quiver(0, 0, 0, 0, arrow_len, 0, color='black', linewidth=2, arrow_length_ratio=0.15)
    ax.text(0, arrow_len+0.02, 0, 'Y', fontsize=12, fontweight='bold', color='black')
    # Z轴箭头
    ax.quiver(0, 0, 0, 0, 0, arrow_len, color='black', linewidth=2, arrow_length_ratio=0.15)
    ax.text(0, 0, arrow_len+0.02, 'Z', fontsize=12, fontweight='bold', color='black')

    # ========== 7. 图题、图例、视角 ==========
   # ax.set_title('3D Scene: Target Cylinder, Observation Plane & Coordinate System', 
    #             fontsize=13, fontweight='bold', pad=20)
   # ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    # 调整视角（ele:仰角, azim:方位角，可根据需要修改）
    ax.view_init(elev=30, azim=-60)
    # 保持坐标轴等比例，避免图形变形
    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_3d_scene_with_coords()
