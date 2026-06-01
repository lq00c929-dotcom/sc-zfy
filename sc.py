
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

def get_butter_filter(f_pass, f_stop, fs):
    """
    设计 Butterworth 低通滤波器
    """
    gpass = 1   # dB
    gstop = 80  # dB
    
    nyq = 0.5 * fs
    wp = f_pass / nyq
    ws = f_stop / nyq
    
    # 自动选择最小阶数
    order, wn = signal.buttord(wp, ws, gpass, gstop)
    
    # 使用 SOS 格式提高数值稳定性
    sos = signal.butter(order, wn, btype='low', output='sos')
    return sos

def main():
    # --- 参数设置 ---
    fs = 25000.0        # 采样频率
    f_pass = 1.0        # 通带频率 (Hz)
    f_stop = 3.0        # 阻带频率 (Hz)
    cut_start_sec = 10  # 开始截去秒数
    cut_end_sec = 6     # 结束截去秒数
    filename = '17.txt'  

    # --- 读取数据 ---
    try:
        data = np.loadtxt(filename)
    except Exception as e:
        print(f"读取文件失败: {e}，将生成模拟数据。")
        t_temp = np.linspace(0, 100, int(100 * fs))
        # 生成带直流偏移和噪声的模拟信号
        data = np.zeros((len(t_temp), 4))
        data[:, 1:4] = np.random.normal(0, 0.1, (len(t_temp), 3)) + [5000, -2000, 10000]
        data_raw = data[:, 1:4]
    else:
        data_raw = data[:, 1:4]

    n_len = len(data_raw)
    t_axis = np.arange(n_len) / fs

    # --- 灵敏度校准 ---
    sen = 10.0           
    calib = sen / 1e5    
    data_calib = data_raw / calib

    # --- 创建并应用滤波器 ---
    sos = get_butter_filter(f_pass, f_stop, fs)
    
    # 滤波处理
    ma_signal = np.zeros_like(data_calib)
    for i in range(3):
        ma_signal[:, i] = signal.sosfilt(sos, data_calib[:, i])

    # --- 数据截取 ---
    cut_start_samples = int(round(cut_start_sec * fs))
    cut_end_samples = int(round(cut_end_sec * fs))
    
    if cut_start_samples + cut_end_samples >= n_len:
        raise ValueError("截取时间太长，数据长度不足！")

    start_idx = cut_start_samples
    end_idx = n_len - cut_end_samples

    t_cut = t_axis[start_idx:end_idx]
    ma_signal_cut = ma_signal[start_idx:end_idx, :].copy() # 复制一份用于后续处理

    # --- 去均值处理 (Zero-mean) ---
    # 对截取后的每个轴分别减去均值
    for i in range(3):
        mean_val = np.mean(ma_signal_cut[:, i])
        ma_signal_cut[:, i] = ma_signal_cut[:, i] - mean_val
        print(f"通道 {i+1} 已去均值，原始均值为: {mean_val:.2f} nT")

    # 计算去均值后的总磁异常场强 (TMI)
    ma_tmi_cut = np.sqrt(np.sum(ma_signal_cut**2, axis=1))

    # --- 绘制结果 ---
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False

    # 创建画布：包含两个子图（三轴合一，以及 TMI）
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)

    # 图 1: 三轴磁异常整合图
    colors = ['r', 'g', 'b']
    labels = ['X轴', 'Y轴', 'Z轴']
    for i in range(3):
        ax1.plot(t_cut, ma_signal_cut[:, i], color=colors[i], lw=2, label=labels[i], alpha=0.8)
    
    ax1.set_title('三轴磁异常信号', fontsize=22)
    ax1.set_xlabel('Time(s)', fontsize=20)
    ax1.set_ylabel('B(nT)', fontsize=20)
    ax1.tick_params(labelsize=18)

    ax1.legend(fontsize=18)
    ax1.grid(True, alpha=0.3)

    # 图 2: 总磁异常场强 (TMI)
    ax2.plot(t_cut, ma_tmi_cut, color='m', lw=2, label='TMI')
    ax2.set_title('总磁异常场强 (TMI)', fontsize=22)
    ax2.set_xlabel('Time(s)', fontsize=20)
    ax2.set_ylabel('B(nT)', fontsize=20)
    ax2.tick_params(labelsize=18)
    ax2.legend(fontsize=18)
    ax2.grid(True, alpha=0.3)

    plt.show()

if __name__ == "__main__":
    main()







import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, detrend
from scipy.fft import fft, fftshift
import pandas as pd

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 巴特沃斯低通滤波器
def Get_Butter_Filter(Fpass, Fstop, fs, order=4):
    nyquist = fs / 2
    Wn = Fstop / nyquist
    b, a = butter(order, Wn, btype='low')
    return b, a

# 锁相放大器（提取二次场）
def lock_in_amplifier(signal, fs, f_ref, b, a, cut_start_sec=10, cut_end_sec=6):
    N_cut1 = int(np.floor(cut_start_sec * fs))
    N_cut2 = int(np.floor(cut_end_sec * fs))
    
    # 去直流
    signal = signal - np.mean(signal[:N_cut1])
    
    # 时间轴
    t_axis = np.arange(len(signal)) / fs
    
    # 正交参考
    ref_cos = np.cos(2 * np.pi * f_ref * t_axis)
    ref_sin = np.sin(2 * np.pi * f_ref * t_axis)
    
    # 混频
    I_mix = signal * ref_cos
    Q_mix = signal * ref_sin
    
    # 滤波
    I_filtered = filtfilt(b, a, I_mix)
    Q_filtered = filtfilt(b, a, Q_mix)
    
    # 幅值
    amplitude = 2 * np.sqrt(I_filtered**2 + Q_filtered**2)
    
    # 裁剪瞬态
    amplitude = amplitude[N_cut1:-N_cut2] if len(amplitude) > N_cut1 + N_cut2 else amplitude[N_cut1:]
    
    return amplitude

# ==================== 参数 ====================
fs = 25000
f0 = 2068
Fpass = 1
Fstop = 3
cut_start_seconds = 10
cut_end_seconds = 10
start_cut_time = 1.0
sen = 10
calib = sen / 1e5
Name = ['TMR传感器 X轴', 'TMR传感器 Y轴', 'TMR传感器 Z轴']
axis_names = ['X轴', 'Y轴', 'Z轴']

# ==================== 读取数据 ====================
print("正在读取数据...")
Filename = '17.txt'
data = pd.read_csv(Filename, header=None, delim_whitespace=True)
data = data.values

# 提取XYZ三轴
data_raw = data[:, 1:4]
data_calib = data_raw / calib
N_len = len(data_calib)
t_axis = np.arange(N_len) / fs

print(f"数据长度: {N_len} 个点 ({N_len/fs:.2f} 秒)")





# --- 2. 绘制原始信号 ---
fig1, axs = plt.subplots(3, 1, figsize=(12, 8))
for i in range(3):
    axs[i].plot(t_axis, data_calib[:, i], linewidth=1.5)
    axs[i].set_title(f'{axis_names[i]} - 原始信号', fontsize=22)
    axs[i].set_xlabel('Time(s)', fontsize=18)
    axs[i].set_ylabel('B (nT)', fontsize=18)
    axs[i].grid(True)
    axs[i].tick_params(labelsize=16)
plt.tight_layout()
plt.show()

# ==================== 2. 提取三轴二次场信号 ====================
print("\n提取二次场信号...")
b, a = Get_Butter_Filter(Fpass, Fstop, fs)

# 自动检测激励频率
f_SIG_list = []
f_axis0 = (np.arange(N_len) - N_len // 2) * (fs / N_len)
for se in range(3):
    sig_fft = fftshift(np.abs(fft(data_calib[:, se]) * 2 / N_len))
    index_f = np.argmin(np.abs(f_axis0 - f0))
    index_range = np.arange(max(0, index_f - 5*fs), min(len(sig_fft), index_f + 5*fs + 1))
    index_out = index_range[np.argmax(sig_fft[index_range])]
    f_SIG = f_axis0[index_out]
    f_SIG_list.append(f_SIG)

# 锁相提取
start_cut_samples_extra = int(start_cut_time * fs)
Data1 = np.zeros((0, 3))

for se in range(3):
    print(f"处理 {Name[se]}...")
    sig_processed = data_calib[start_cut_samples_extra:, se]
    amplitude = lock_in_amplifier(sig_processed, fs, f_SIG_list[se], b, a,
                                 cut_start_sec=10, cut_end_sec=6)
    amplitude = detrend(amplitude)
    
    t_start = start_cut_samples_extra + int(10 * fs)
    t_axis_0 = t_axis[t_start:t_start+len(amplitude)] - t_axis[int(10 * fs)]
    
    if se == 0:
        Data1 = np.zeros((len(amplitude), 3))
        t_axis_0_collected = t_axis_0
    Data1[:, se] = amplitude

# ==================== 3. 绘制二次场信号 ====================
print("\n绘制二次场信号...")

# 3.1 三轴叠加图
plt.figure(figsize=(14, 8))
colors = ['b', 'r', 'g']
for se in range(3):
    plt.plot(t_axis_0_collected, Data1[:, se], colors[se],
             linewidth=2.5, label=axis_names[se])

plt.title('TMR传感器三轴二次场信号', fontsize=26)
plt.xlabel('Time(s)', fontsize=22)
plt.ylabel('B(nT)', fontsize=22)
plt.legend(fontsize=22)
plt.grid(True)
plt.tick_params(labelsize=20)
y_min, y_max = np.min(Data1), np.max(Data1)
y_range = y_max - y_min
plt.ylim([y_min - 0.1*y_range, y_max + 0.1*y_range])
plt.tight_layout()
plt.show()

# 3.2 三轴子图
fig, axs = plt.subplots(1, 3, figsize=(18, 6))
for se, (ax, color, name) in enumerate(zip(axs, colors, axis_names)):
    ax.plot(t_axis_0_collected, Data1[:, se], color, linewidth=2)
    ax.set_title(f'{name}二次场信号', fontsize=22)
    ax.set_xlabel('Time(s)', fontsize=18)
    ax.set_ylabel('B(nT)', fontsize=18)
    ax.grid(True)
    ax.tick_params(labelsize=16)

plt.tight_layout()
plt.show()

print("\n处理完成！")






'''

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
from scipy.signal import butter, filtfilt, detrend
from scipy.fft import fft, fftshift
import pandas as pd
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

mu0 = 4 * np.pi * 1e-7

# =====================================================================
#                   实 测 数 据 处 理 部 分
# =====================================================================

def get_butter_filter(Fpass, Fstop, fs, order=4):
    nyquist = fs / 2
    Wn = Fstop / nyquist
    b, a = butter(order, Wn, btype='low')
    return b, a


def lock_in_amplifier(signal, fs, f_ref, b, a,
                      cut_start_sec=10, cut_end_sec=6):
    N_cut1 = int(np.floor(cut_start_sec * fs))
    N_cut2 = int(np.floor(cut_end_sec * fs))
    signal = signal - np.mean(signal[:N_cut1])
    t_axis = np.arange(len(signal)) / fs

    ref_cos = np.cos(2 * np.pi * f_ref * t_axis)
    ref_sin = np.sin(2 * np.pi * f_ref * t_axis)

    I_mix = signal * ref_cos
    Q_mix = signal * ref_sin

    I_filtered = filtfilt(b, a, I_mix)
    Q_filtered = filtfilt(b, a, Q_mix)

    amplitude = 2 * np.sqrt(I_filtered ** 2 + Q_filtered ** 2)
    amplitude = (amplitude[N_cut1:-N_cut2]
                 if len(amplitude) > N_cut1 + N_cut2
                 else amplitude[N_cut1:])
    return amplitude


def process_measured_data(filename,
                          fs=25000, f0=2068,
                          Fpass=1, Fstop=3,
                          cut_start_seconds=10, cut_end_seconds=6,
                          start_cut_time=1.0,
                          sen=10, calib_divisor=1e5):
    """
    读取实测数据文件，提取三轴二次场信号幅值。

    参数
    ----
    filename         : 数据文件路径（空白符分隔，第2-4列为XYZ）
    fs               : 采样率 (Hz)
    f0               : 激励频率参考值 (Hz)
    Fpass / Fstop    : 低通滤波通/阻带 (Hz)
    cut_start_seconds: 锁相放大器起始截断 (s)
    cut_end_seconds  : 锁相放大器末端截断 (s)
    start_cut_time   : 文件开头额外截断 (s)
    sen              : 传感器灵敏度 (nT/V 折算系数分子)
    calib_divisor    : 标定除数

    返回
    ----
    Data1          : (M, 3) 二次场幅值数组 (nT)
    t_axis_out     : (M,)   对应时间轴 (s, 以信号起点为0)
    """
    print(f"正在读取数据: {filename}")
    data = pd.read_csv(filename, header=None, sep=r'\s+')
    data = data.values

    data_raw = data[:, 1:4]
    calib = sen / calib_divisor
    data_calib = data_raw / calib          # 单位: nT
    N_len = len(data_calib)
    t_axis = np.arange(N_len) / fs
    print(f"数据长度: {N_len} 点 ({N_len / fs:.2f} s)")

    # 绘制原始信号
    fig, axs = plt.subplots(3, 1, figsize=(12, 8))
    axis_names = ['X轴', 'Y轴', 'Z轴']
    for i in range(3):
        axs[i].plot(t_axis, data_calib[:, i], linewidth=1.2)
        axs[i].set_title(f'{axis_names[i]} - 原始信号', fontsize=20)
        axs[i].set_xlabel('Time (s)', fontsize=16)
        axs[i].set_ylabel('B (nT)', fontsize=16)
        axs[i].grid(True, alpha=0.4)
        axs[i].tick_params(labelsize=14)
    plt.tight_layout()
    plt.show()

    # 自动检测激励频率
    b_filt, a_filt = get_butter_filter(Fpass, Fstop, fs)
    f_axis0 = (np.arange(N_len) - N_len // 2) * (fs / N_len)
    f_SIG_list = []
    for se in range(3):
        sig_fft = fftshift(np.abs(fft(data_calib[:, se]) * 2 / N_len))
        index_f = np.argmin(np.abs(f_axis0 - f0))
        window = 5 * fs  # ±5Hz 搜索窗口（单位：样点数，此处应为频率分辨率内）
        index_range = np.arange(
            max(0, index_f - int(window)),
            min(len(sig_fft), index_f + int(window) + 1))
        index_out = index_range[np.argmax(sig_fft[index_range])]
        f_SIG_list.append(f_axis0[index_out])
    print(f"检测到激励频率: {f_SIG_list[0]:.4f} Hz")

    # 锁相提取
    start_cut_samples_extra = int(start_cut_time * fs)
    Data1 = None
    t_axis_out = None

    for se in range(3):
        print(f"  处理 {axis_names[se]}...")
        sig_proc = data_calib[start_cut_samples_extra:, se]
        amplitude = lock_in_amplifier(
            sig_proc, fs, f_SIG_list[se], b_filt, a_filt,
            cut_start_sec=cut_start_seconds,
            cut_end_sec=cut_end_seconds)
        amplitude = detrend(amplitude)

        t_start = start_cut_samples_extra + int(cut_start_seconds * fs)
        t_out = t_axis[t_start:t_start + len(amplitude)] - t_axis[int(cut_start_seconds * fs)]

        if se == 0:
            Data1 = np.zeros((len(amplitude), 3))
            t_axis_out = t_out
        Data1[:, se] = amplitude

    # 绘制二次场
    plt.figure(figsize=(14, 6))
    colors = ['r', 'g', 'b']
    for se in range(3):
        plt.plot(t_axis_out, Data1[:, se], colors[se],
                 linewidth=2, label=axis_names[se])
    plt.title('TMR传感器三轴二次场信号', fontsize=24)
    plt.xlabel('Time (s)', fontsize=20)
    plt.ylabel('B (nT)', fontsize=20)
    plt.legend(fontsize=18)
    plt.grid(True, alpha=0.4)
    plt.tick_params(labelsize=16)
    plt.tight_layout()
    plt.show()

    fig2, axs2 = plt.subplots(1, 3, figsize=(18, 5))
    for se in range(3):
        axs2[se].plot(t_axis_out, Data1[:, se], colors[se], linewidth=2)
        axs2[se].set_title(f'{axis_names[se]} 二次场', fontsize=20)
        axs2[se].set_xlabel('Time (s)', fontsize=16)
        axs2[se].set_ylabel('B (nT)', fontsize=16)
        axs2[se].grid(True, alpha=0.4)
        axs2[se].tick_params(labelsize=14)
    plt.tight_layout()
    plt.show()

    return Data1, t_axis_out


def time_to_space(Data1, t_axis, v_target,
                  x_center_time=None, peak_channel=0):
    """
    将时间轴转换为空间位置轴（目标沿 x 轴匀速运动）。

    参数
    ----
    Data1          : (M, 3) 二次场数组 (nT)
    t_axis         : (M,)   时间轴 (s)
    v_target       : 目标运动速度 (m/s)，正方向为 +x
    x_center_time  : 对应目标位于传感器正下方时的时刻 (s)。
                     若为 None，则自动取 peak_channel 通道幅值最大处。
    peak_channel   : 自动检测峰值时使用的通道 (0=X, 1=Y, 2=Z)

    返回
    ----
    x_coords : (M,) 目标相对传感器的 x 坐标 (m)
    Data1    : 原样返回（未修改）
    """
    if x_center_time is None:
        idx_peak = np.argmax(np.abs(Data1[:, peak_channel]))
        x_center_time = t_axis[idx_peak]
        print(f"自动检测峰值时刻: t = {x_center_time:.4f} s (通道 {peak_channel})")

    x_coords = v_target * (t_axis - x_center_time)
    return x_coords


# =====================================================================
#                        正 演 部 分
# =====================================================================

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("零向量")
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
        np.array([h,  h, 0.0]),
        np.array([-h,  h, 0.0]),
    ]
    B = np.zeros(3, dtype=float)
    for i in range(4):
        B += segment_field(P, corners[i], corners[(i + 1) % 4],
                           I=I * N, nint=nint)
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
    N_par = ((1 - e ** 2) / (2 * e ** 3) *
             (np.log((1 + e) / (1 - e)) - 2 * e))
    N_perp = (1 - N_par) / 2
    return N_par, N_perp


def complex_polarizability_tensor(freq, sigma, mur, length, radius, axis):
    axis = unit_vector(axis)
    omega = 2 * np.pi * freq
    volume = np.pi * radius ** 2 * length
    N_par, N_perp = prolate_demag_factors(length, radius)
    chi = mur - 1.0
    chi_par  = chi / (1.0 + N_par  * chi)
    chi_perp = chi / (1.0 + N_perp * chi)
    tau_par  = mu0 * sigma * radius ** 2 / 8.0
    tau_perp = mu0 * sigma * radius ** 2 / 16.0
    alpha_par  = volume * (chi_par  + 1j * omega * tau_par)
    alpha_perp = volume * (chi_perp + 1j * omega * tau_perp)
    I3 = np.eye(3)
    uu = np.outer(axis, axis)
    A = alpha_perp * I3 + (alpha_par - alpha_perp) * uu
    return A


def fdem_forward_3axis(rx_pts, target_center, target_axis,
                       side=0.5, Nturns=80, I=5, freq=2068.0,
                       length=0.37, radius=0.07,
                       sigma=1e6, mur=50.0):
    """
    计算频域电磁法三轴二次场。

    坐标约定（与实验装置一致）
    --------------------------
    传感器位于原点 (0, 0, 0)。
    发射线圈中心位于 (x_tx, 0, 0)，其中 x_tx = 1.4 m（线圈边到传感器距离）。
    目标物沿 x 轴运动，在各测量点中心正下方 z = -1.0 m 处穿过。
    """
    rx_pts = np.atleast_2d(rx_pts).astype(float)
    target_center = np.asarray(target_center, dtype=float)

    # 发射线圈中心（与传感器同一水平面，沿 x 轴偏移 1.65 m）
    # 注意：square_loop_field 原点即线圈中心，需将 target_center
    # 转换到以线圈中心为原点的坐标系
    tx_center = np.array([1.55, 0.0, 0.0])
    target_in_tx = target_center - tx_center   # 目标相对线圈坐标
    Bp = square_loop_field(target_in_tx, side=side, N=Nturns, I=I, nint=300)
    Hp = Bp / mu0

    A = complex_polarizability_tensor(
        freq, sigma, mur, length, radius, target_axis)
    m_em = A @ Hp

    # 目标到传感器的二次场（传感器在原点）
    Bs = dipole_field_complex(rx_pts, target_center, m_em)
    return Bs, m_em, Bp


# =====================================================================
#                   建立"测量点-目标位置"关系
# =====================================================================

def build_rx_and_target(x_coords, depth=1.0, tx_offset_x=1.4):
    """
    根据目标 x 坐标序列构建"等效测量点"数组。

    实验中传感器固定在原点，目标沿 x 轴匀速运动。
    正演时等效为：目标固定在 (0, 0, -depth)，传感器沿 -x 轴扫描。
    （两者相对位移相同）

    参数
    ----
    x_coords  : (M,) 目标相对传感器的 x 坐标 (m)
    depth     : 目标埋深 (m，正值)
    tx_offset_x: 发射线圈中心相对传感器的 x 偏移 (m)

    返回
    ----
    rx_pts_eq    : (M, 3) 等效接收点坐标（传感器在原点，目标运动等效为传感器反向运动）
    target_fixed : (3,)   固定目标中心坐标
    """
    # 传感器始终在原点，但等效为传感器在 -x_coords 处
    rx_pts_eq = np.column_stack([
        -x_coords,
        np.zeros_like(x_coords),
        np.zeros_like(x_coords)
    ])
    target_fixed = np.array([0.0, 0.0, -depth])
    return rx_pts_eq, target_fixed


# =====================================================================
#                        反 演 类
# =====================================================================

class FDEMInversionMeasured:
    """
    频域电磁法反演类（适配实测数据）

    坐标系：传感器原点，目标在 (x0, y0, z0)，z0 < 0 为地下。
    发射线圈中心固定在 (1.4, 0, 0)（由实验装置决定）。

    反演参数向量 p = [x0, y0, z0, theta, phi, log10(sigma), mur, length, radius]
        - x0, y0, z0       : 目标中心位置 (m)（目标在正下方时 x0≈0）
        - theta             : 目标轴极角 (rad), [0, pi]
        - phi               : 目标轴方位角 (rad), [0, 2*pi]
        - log10(sigma)      : 电导率对数
        - mur               : 相对磁导率
        - length            : 目标长度 (m)
        - radius            : 目标半径 (m)
    """

    def __init__(self, rx_pts, obs_data_nT,
                 side=0.5, Nturns=80, I=5, freq=2068.0,
                 tx_offset_x=1.55,
                 data_type='amplitude', noise_floor=1e-3,
                 invert_params=None):
        """
        参数
        ----
        rx_pts       : (M, 3) 等效接收点坐标（见 build_rx_and_target）
        obs_data_nT  : (M, 3) 观测二次场幅值 (nT，实数)
        tx_offset_x  : 发射线圈中心 x 偏移 (m)
        data_type    : 'amplitude' 幅值反演（实测数据用此项）
        noise_floor  : 噪声下限 (nT)
        invert_params: 9 元素布尔列表，指定哪些参数参与反演
        """
        self.rx_pts = np.atleast_2d(rx_pts).astype(float)
        # obs_data 转为复数格式（幅值→纯实数复数）
        self.obs_data_nT = obs_data_nT.astype(float)
        # 转换为 T（SI单位）供正演使用
        self.obs_data_T = obs_data_nT * 1e-9
        self.side = side
        self.Nturns = Nturns
        self.I = I
        self.freq = freq
        self.tx_offset_x = tx_offset_x
        self.data_type = data_type
        self.noise_floor = noise_floor * 1e-9   # → T
        self.npts = self.rx_pts.shape[0]

        self.param_names = [
            'x0', 'y0', 'z0', 'theta', 'phi',
            'log10(sigma)', 'mur', 'length', 'radius'
        ]
        self.nparam_full = 9

        self.invert_params = (invert_params
                              if invert_params is not None
                              else [True] * 9)
        self.nparam_inv = sum(self.invert_params)
        self.fixed_values = np.zeros(self.nparam_full)

        self.d_obs = self._build_data_vector_T(self.obs_data_T)
        self.history = {'iteration': [], 'misfit': [], 'params': []}

    # ---------- 内部工具 ----------
    def _build_data_vector_T(self, Bs_T):
        """将场数据转为反演向量（单位 T）"""
        if self.data_type == 'amplitude':
            return np.abs(Bs_T).ravel()
        elif self.data_type == 'complex':
            return np.concatenate([np.real(Bs_T).ravel(),
                                   np.imag(Bs_T).ravel()])
        else:
            raise ValueError(f"Unknown data_type: {self.data_type}")

    @staticmethod
    def _angles_to_axis(theta, phi):
        return np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])

    def _full_params_from_inv(self, p_inv):
        p_full = self.fixed_values.copy()
        j = 0
        for i in range(self.nparam_full):
            if self.invert_params[i]:
                p_full[i] = p_inv[j]
                j += 1
        return p_full

    def _inv_params_from_full(self, p_full):
        return np.array([p_full[i] for i in range(self.nparam_full)
                         if self.invert_params[i]])

    # ---------- 正演 ----------
    def forward(self, p_full):
        x0, y0, z0, theta, phi, log_sigma, mur, length, radius = p_full
        sigma = 10.0 ** log_sigma
        target_center = np.array([x0, y0, z0])
        target_axis = self._angles_to_axis(theta, phi)

        # 发射线圈中心
        tx_center = np.array([self.tx_offset_x, 0.0, 0.0])

        # 目标相对线圈坐标（用于计算一次场）
        target_in_tx = target_center - tx_center
        Bp = square_loop_field(target_in_tx,
                               side=self.side, N=self.Nturns, I=self.I,
                               nint=300)
        Hp = Bp / mu0

        A = complex_polarizability_tensor(
            self.freq, sigma, mur, length, radius, target_axis)
        m_em = A @ Hp

        Bs = dipole_field_complex(self.rx_pts, target_center, m_em)
        return Bs

    # ---------- 残差 ----------
    def residual(self, p_inv):
        p_full = self._full_params_from_inv(p_inv)
        try:
            Bs_pred = self.forward(p_full)
            d_pred = self._build_data_vector_T(Bs_pred)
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
        return np.sum(self.residual(p_inv) ** 2)

    # ---------- 边界 ----------
    def set_fixed_params(self, p_full):
        self.fixed_values = np.array(p_full, dtype=float)

    def get_bounds(self):
        bounds_full = [
            (-5.0,  5.0),              # x0 (m) 目标运动范围
            (-1.0,  1.0),              # y0 (m)
            (-3.0, -0.1),              # z0 (m) 地下
            (0.01, np.pi - 0.01),      # theta
            (0.0, 2 * np.pi),          # phi
            (3.0,  8.0),               # log10(sigma)
            (1.0, 500.0),              # mur
            (0.05, 2.0),               # length (m)
            (0.005, 0.2),              # radius (m)
        ]
        lb = [bounds_full[i][0] for i in range(9) if self.invert_params[i]]
        ub = [bounds_full[i][1] for i in range(9) if self.invert_params[i]]
        return lb, ub

    def get_bounds_de(self):
        lb, ub = self.get_bounds()
        return list(zip(lb, ub))

    # ---------- LM 局部反演 ----------
    def invert_levenberg_marquardt(self, p0_full, max_iter=200,
                                   ftol=1e-10, xtol=1e-10):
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
            method='trf',
            max_nfev=max_iter * self.nparam_inv,
            ftol=ftol, xtol=xtol, verbose=2)
        t1 = time.time()
        p_opt_full = self._full_params_from_inv(result.x)
        print(f"\n反演耗时: {t1 - t0:.2f} s | 目标函数: {result.cost:.4e}")
        return p_opt_full, result

    # ---------- 差分进化全局反演 ----------
    def invert_differential_evolution(self, p0_full=None,
                                       max_iter=200, popsize=25,
                                       tol=1e-8, seed=42):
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
        print(f"\n反演耗时: {t1 - t0:.2f} s | 最小目标函数: {result.fun:.4e}")
        return p_opt_full, result

    # ---------- 两阶段反演 ----------
    def invert_two_stage(self, p0_full,
                         de_maxiter=80, de_popsize=15,
                         lm_maxiter=200):
        print("*" * 70)
        print("       两阶段反演策略（差分进化 + LM 精化）")
        print("*" * 70)
        print("\n>>> 第一阶段：差分进化全局搜索 <<<")
        p_de, res_de = self.invert_differential_evolution(
            p0_full, max_iter=de_maxiter, popsize=de_popsize)
        print("\n>>> 第二阶段：LM 局部精化 <<<")
        p_opt, res_lm = self.invert_levenberg_marquardt(p_de, max_iter=lm_maxiter)
        return p_opt, (res_de, res_lm)

    # ---------- 结果打印 ----------
    def print_results(self, p_inv, p_ref=None):
        print("\n" + "=" * 80)
        names = ['x0(m)', 'y0(m)', 'z0(m)', 'theta(deg)', 'phi(deg)',
                 'log10(σ)', 'μr', 'length(m)', 'radius(m)']
        if p_ref is not None:
            print(f"{'参数':<15s} {'参考值':>15s} {'反演值':>15s} {'相对误差(%)':>15s}")
            print("-" * 80)
            for i in range(9):
                pt = p_ref[i]
                pi_ = p_inv[i]
                pt_d = np.degrees(pt) if i in (3, 4) else pt
                pi_d = np.degrees(pi_) if i in (3, 4) else pi_
                rel = abs(pi_ - pt) / max(abs(pt), 1e-12) * 100
                tag = " (固定)" if not self.invert_params[i] else ""
                print(f"{names[i]:<15s} {pt_d:>15.6f} {pi_d:>15.6f} {rel:>14.4f}%{tag}")
        else:
            print(f"{'参数':<15s} {'反演值':>20s}")
            print("-" * 50)
            for i in range(9):
                pi_d = np.degrees(p_inv[i]) if i in (3, 4) else p_inv[i]
                tag = " (固定)" if not self.invert_params[i] else ""
                print(f"{names[i]:<15s} {pi_d:>20.6f}{tag}")
        print("=" * 80)
        print(f"电导率反演值: {10 ** p_inv[5]:.4e} S/m")
        axis_inv = self._angles_to_axis(p_inv[3], p_inv[4])
        print(f"目标轴向向量: ({axis_inv[0]:.4f}, {axis_inv[1]:.4f}, {axis_inv[2]:.4f})")

    # ---------- 绘图 ----------
    def plot_convergence(self):
        if not self.history['misfit']:
            print("无迭代记录")
            return
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.semilogy(self.history['iteration'], self.history['misfit'], 'b.-', lw=1.5)
        ax.set_xlabel('迭代次数', fontsize=18)
        ax.set_ylabel('RMS 残差', fontsize=18)
        ax.set_title('反演收敛曲线', fontsize=20)
        ax.tick_params(labelsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    def plot_data_comparison(self, p_inv, x_coords, p_ref=None):
        """绘制观测数据与反演拟合对比（x_coords 为目标 x 坐标，m）"""
        Bs_inv = self.forward(p_inv)
        Bs_ref = self.forward(p_ref) if p_ref is not None else None

        comp_names = ['Bx', 'By', 'Bz']
        colors_obs = ['red', 'green', 'blue']
        colors_inv = ['darkred', 'darkgreen', 'darkblue']

        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        for i in range(3):
            obs_amp = self.obs_data_nT[:, i]
            inv_amp = np.abs(Bs_inv[:, i]) * 1e9

            ax = axes[i, 0]
            ax.plot(x_coords, obs_amp, color=colors_obs[i], lw=2.5,
                    label=f'{comp_names[i]} 观测')
            if Bs_ref is not None:
                ref_amp = np.abs(Bs_ref[:, i]) * 1e9
                ax.plot(x_coords, ref_amp, color='gray', lw=2,
                        ls=':', label=f'{comp_names[i]} 参考模型')
            ax.plot(x_coords, inv_amp, color=colors_inv[i], lw=2,
                    ls='--', label=f'{comp_names[i]} 反演')
            ax.set_ylabel(f'{comp_names[i]} (nT)', fontsize=16)
            ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=13)
            if i == 0:
                ax.set_title('幅值对比', fontsize=18)

            ax2 = axes[i, 1]
            residual_val = inv_amp - obs_amp
            ax2.plot(x_coords, residual_val, 'k-', lw=1.5)
            ax2.axhline(0, color='gray', ls='--', alpha=0.5)
            ax2.set_ylabel(f'{comp_names[i]} 残差 (nT)', fontsize=16)
            ax2.grid(True, alpha=0.3)
            ax2.tick_params(labelsize=13)
            if i == 0:
                ax2.set_title('残差分布', fontsize=18)

        axes[2, 0].set_xlabel('目标 x 坐标 (m)', fontsize=16)
        axes[2, 1].set_xlabel('目标 x 坐标 (m)', fontsize=16)
        plt.suptitle('实测数据 vs 反演拟合对比', fontsize=20)
        plt.tight_layout()
        plt.show()

    def plot_param_evolution(self):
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
            axes[r, c].plot(range(niter), arr[:, idx], 'b-', lw=1)
            axes[r, c].set_title(names[idx], fontsize=14)
            axes[r, c].set_xlabel('迭代', fontsize=12)
            axes[r, c].grid(True, alpha=0.3)
            axes[r, c].tick_params(labelsize=11)
        for k in range(n, nrows * ncols):
            r, c = divmod(k, ncols)
            axes[r, c].set_visible(False)
        plt.suptitle('参数收敛过程（实测反演）', fontsize=18)
        plt.tight_layout()
        plt.show()


# =====================================================================
#                     辅 助 函 数
# =====================================================================

def params_to_full(x0, y0, z0, theta, phi, sigma, mur, length, radius):
    return np.array([x0, y0, z0, theta, phi,
                     np.log10(sigma), mur, length, radius])


# =====================================================================
#                          主 程 序
# =====================================================================

if __name__ == "__main__":
    np.random.seed(2024)

    # ====================================================================
    # 配置区（根据实际情况修改）
    # ====================================================================

    # ---- 数据文件 ----
    FILENAME = '8.txt'          # 数据文件路径

    # ---- 采集参数 ----
    FS = 25000                  # 采样率 (Hz)
    F0 = 2068                   # 激励频率 (Hz)
    SEN = 10                    # 传感器灵敏度系数
    CALIB_DIV = 1e5             # 标定除数

    # ---- 实验装置参数 ----
    SIDE    = 0.5               # 发射线圈边长 (m)
    NTURNS  = 80                # 匝数
    CURRENT = 5               # 电流 (A)
    FREQ    = 2068.0            # 频率 (Hz)
    TX_OFFSET_X = 1.55           # 发射线圈中心到传感器的 x 距离 (m)

    # ---- 目标已知参数（用于初始模型）----
    TRUE_LENGTH = 0.37          # 目标长度 (m)
    TRUE_RADIUS = 0.07         # 底面半径 (m)  (直径 8.8 cm)
    TRUE_DEPTH  = 1.0           # 目标埋深 (m，正值)

    # ---- 目标运动参数 ----
    # 目标沿 x 轴匀速运动，需要知道速度才能将时间轴转为空间坐标
    # 若速度未知，可先估计峰值时刻然后手动指定，或设为 1 m/s 用时间轴作图后再调整
    TARGET_VELOCITY = 0.5       # 目标运动速度 (m/s)，请根据实验修改

    # ---- 反演策略 ----
    # 1 = 仅 LM  |  2 = 仅差分进化  |  3 = 两阶段（推荐）
    INVERSION_STRATEGY = 2

    # ====================================================================
    # 1. 读取并处理实测数据
    # ====================================================================
    Data1, t_axis = process_measured_data(
        filename=FILENAME,
        fs=FS, f0=F0,
        sen=SEN, calib_divisor=CALIB_DIV)

    # ====================================================================
    # 2. 时间轴 → 空间坐标（目标 x 位置）
    # ====================================================================
    print("\n将时间轴转换为目标空间坐标...")
    x_target = time_to_space(Data1, t_axis,
                              v_target=TARGET_VELOCITY,
                              peak_channel=0)
    print(f"目标 x 坐标范围: [{x_target.min():.2f}, {x_target.max():.2f}] m")

    # ====================================================================
    # 3. 建立等效接收点（传感器固定，目标运动等效为传感器反向移动）
    # ====================================================================
    # 此处传感器在原点，目标在 (x_target[i], 0, -depth) 处
    # 正演中：目标固定在 (0,0,-depth)，传感器在 (-x_target[i], 0, 0)
    # 两种方法等效，这里直接用目标移动正演（更直觉）：
    # 对每个测量时刻 i，目标中心为 (x_target[i], 0, -depth)，传感器在 (0,0,0)

    rx_pts_fixed = np.zeros((len(x_target), 3))   # 传感器始终在原点
    # 目标位置序列（正演时逐点计算）已由 x_target 给出

    # ====================================================================
    # 4. 构建反演对象
    # ====================================================================
    # 对实测数据：观测幅值即 Data1，不含虚部，用 amplitude 模式
    # 已知目标几何参数，可固定 length 和 radius 以减少参数维度

    invert_mask = [
        True,   # x0  （注意：正演时 x0 即目标在传感器坐标系下的 x 位置，近似为 0）
        True,   # y0
        True,   # z0  （深度）
        True,   # theta（轴极角）
        True,   # phi （轴方位角）
        True,   # log10(sigma)
        True,   # mur
        False,  # length（已知，固定）
        False,  # radius（已知，固定）
    ]

    # ---- 注意 ----
    # 实测数据中目标是运动的，正演模型每个测量点对应不同目标位置。
    # 这里采用"逐点正演求和"的方式：将每个时刻的目标位置单独计算，
    # 反演 x0 代表目标经过传感器正下方时的 x 偏差（理论上为 0），
    # 实际运动由 x_target 编码进 rx_pts。
    #
    # 简化处理：将目标固定在 (0, y0, z0)，接收点等效移动。
    rx_pts_eq = np.column_stack([
        -x_target,                  # 等效传感器 x 坐标
        np.zeros_like(x_target),
        np.zeros_like(x_target)
    ])

    inv = FDEMInversionMeasured(
        rx_pts=rx_pts_eq,
        obs_data_nT=Data1,
        side=SIDE,
        Nturns=NTURNS,
        I=CURRENT,
        freq=FREQ,
        tx_offset_x=TX_OFFSET_X,
        data_type='amplitude',
        noise_floor=0.5,           # 噪声下限 (nT)，根据实测信噪比调整
        invert_params=invert_mask)

    # ====================================================================
    # 5. 设置初始模型
    # ====================================================================
    # 目标轴向：长轴沿传感器 y 轴 → (0,1,0) → theta=pi/2, phi=pi/2
    init_theta = np.pi / 2
    init_phi   = np.pi / 2

    p0 = params_to_full(
        x0=2,            # 目标过正下方时 x≈0
        y0=1,
        z0=-TRUE_DEPTH,    # 初始深度用真实值
        theta=init_theta,
        phi=init_phi,
        sigma=1e6,         # 初始电导率猜测
        mur=50.0,          # 初始磁导率猜测
        length=TRUE_LENGTH,
        radius=TRUE_RADIUS
    )

    inv.set_fixed_params(p0)

    print("\n" + "=" * 60)
    print("初始模型:")
    print(f"  位置: (x0={p0[0]:.2f}, y0={p0[1]:.2f}, z0={p0[2]:.2f}) m")
    print(f"  轴向: theta={np.degrees(p0[3]):.1f}°, phi={np.degrees(p0[4]):.1f}°")
    print(f"  电导率初值: {10**p0[5]:.2e} S/m")
    print(f"  磁导率初值: {p0[6]:.1f}")
    print(f"  几何(固定): length={p0[7]:.3f} m, radius={p0[8]:.3f} m")
    print("=" * 60)

    # ====================================================================
    # 6. 执行反演
    # ====================================================================
    if INVERSION_STRATEGY == 1:
        p_opt, result = inv.invert_levenberg_marquardt(
            p0, max_iter=300, ftol=1e-12, xtol=1e-12)

    elif INVERSION_STRATEGY == 2:
        p_opt, result = inv.invert_differential_evolution(
            p0, max_iter=150, popsize=20, tol=1e-10, seed=42)

    elif INVERSION_STRATEGY == 3:
        p_opt, results = inv.invert_two_stage(
            p0,
            de_maxiter=80,
            de_popsize=15,
            lm_maxiter=300)

    # ====================================================================
    # 7. 输出反演结果
    # ====================================================================
    print("\n\n" + "#" * 70)
    print("                反 演 结 果 汇 总（实测数据）")
    print("#" * 70)

    # 参考模型（已知的先验信息）
    p_ref = params_to_full(
        x0=0.0, y0=0.0, z0=-TRUE_DEPTH,
        theta=init_theta, phi=init_phi,
        sigma=1e6, mur=100.0,
        length=TRUE_LENGTH, radius=TRUE_RADIUS)

    inv.print_results(p_opt, p_ref=None)   # 无真值，不传 p_ref

    sigma_inv  = 10 ** p_opt[5]
    axis_inv   = FDEMInversionMeasured._angles_to_axis(p_opt[3], p_opt[4])

    print(f"\n目标位置反演: x={p_opt[0]:.4f} m, y={p_opt[1]:.4f} m, "
          f"z={p_opt[2]:.4f} m")
    print(f"目标深度反演: {-p_opt[2]:.4f} m (参考: {TRUE_DEPTH:.2f} m)")
    print(f"目标轴向反演: ({axis_inv[0]:.4f}, {axis_inv[1]:.4f}, {axis_inv[2]:.4f})")
    print(f"电导率反演:   {sigma_inv:.4e} S/m")
    print(f"磁导率反演:   {p_opt[6]:.2f}")

    # ====================================================================
    # 8. 绘制结果
    # ====================================================================
    inv.plot_convergence()
    inv.plot_data_comparison(p_opt, x_target, p_ref=p0)
    inv.plot_param_evolution()

    print("\n" + "=" * 70)
    print("           反 演 程 序 执 行 完 毕（实测数据）")
    print("=" * 70)









import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import minimize, differential_evolution
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

mu0 = 4 * np.pi * 1e-7

# =====================================================================
#               实 测 数 据 处 理 部 分
# =====================================================================

def get_butter_filter(f_pass, f_stop, fs):
    nyq = 0.5 * fs
    wp = f_pass / nyq
    ws = f_stop / nyq
    order, wn = signal.buttord(wp, ws, 1, 80)
    sos = signal.butter(order, wn, btype='low', output='sos')
    return sos


def process_magnetic_data(filename, fs=25000.0, f_pass=1.0, f_stop=3.0,
                          cut_start_sec=10, cut_end_sec=6,
                          sen=10.0, calib_divisor=1e5):
    """
    读取实测磁场数据，完成滤波、截取、去均值，返回三轴磁异常信号。

    返回
    ----
    ma_signal_cut : (M, 3) 三轴磁异常 (nT)
    t_cut         : (M,)   对应时间轴 (s)
    """
    print(f"正在读取数据: {filename}")
    try:
        data = np.loadtxt(filename)
    except Exception as e:
        raise RuntimeError(f"读取文件失败: {e}")

    data_raw = data[:, 1:4]
    n_len = len(data_raw)
    t_axis = np.arange(n_len) / fs
    print(f"数据长度: {n_len} 点 ({n_len/fs:.2f} s)")

    # 灵敏度校准
    calib = sen / calib_divisor
    data_calib = data_raw / calib   # 单位: nT

    # 绘制原始信号
    fig, axs = plt.subplots(3, 1, figsize=(12, 8))
    axis_names = ['X轴', 'Y轴', 'Z轴']
    colors = ['r', 'g', 'b']
    for i in range(3):
        axs[i].plot(t_axis, data_calib[:, i], color=colors[i], lw=1.2)
        axs[i].set_title(f'{axis_names[i]} 原始信号', fontsize=18)
        axs[i].set_xlabel('Time (s)', fontsize=14)
        axs[i].set_ylabel('B (nT)', fontsize=14)
        axs[i].grid(True, alpha=0.4)
        axs[i].tick_params(labelsize=12)
    plt.suptitle('原始磁场信号', fontsize=20)
    plt.tight_layout()
    plt.show()

    # 低通滤波
    sos = get_butter_filter(f_pass, f_stop, fs)
    ma_signal = np.zeros_like(data_calib)
    for i in range(3):
        ma_signal[:, i] = signal.sosfilt(sos, data_calib[:, i])

    # 截取数据
    cut_start = int(round(cut_start_sec * fs))
    cut_end   = int(round(cut_end_sec * fs))
    if cut_start + cut_end >= n_len:
        raise ValueError("截取时间过长，数据不足！")
    t_cut          = t_axis[cut_start: n_len - cut_end]
    ma_signal_cut  = ma_signal[cut_start: n_len - cut_end, :].copy()

    # 去均值
    for i in range(3):
        mean_val = np.mean(ma_signal_cut[:, i])
        ma_signal_cut[:, i] -= mean_val
        print(f"通道 {axis_names[i]} 去均值，原均值: {mean_val:.2f} nT")

    # 总磁异常 TMI
    ma_tmi = np.sqrt(np.sum(ma_signal_cut**2, axis=1))

    # 绘制磁异常信号
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)
    for i in range(3):
        ax1.plot(t_cut, ma_signal_cut[:, i], color=colors[i],
                 lw=2, label=axis_names[i], alpha=0.85)
    ax1.set_title('三轴磁异常信号（实测）', fontsize=22)
    ax1.set_xlabel('Time (s)', fontsize=18)
    ax1.set_ylabel('B (nT)', fontsize=18)
    ax1.legend(fontsize=16); ax1.grid(True, alpha=0.3); ax1.tick_params(labelsize=14)

    ax2.plot(t_cut, ma_tmi, color='m', lw=2, label='TMI')
    ax2.set_title('总磁异常场强 (TMI)', fontsize=22)
    ax2.set_xlabel('Time (s)', fontsize=18)
    ax2.set_ylabel('B (nT)', fontsize=18)
    ax2.legend(fontsize=16); ax2.grid(True, alpha=0.3); ax2.tick_params(labelsize=14)
    plt.show()

    return ma_signal_cut, t_cut


def time_to_space(ma_signal, t_cut, v_target, peak_channel=2):
    """
    将时间轴转换为目标 x 坐标（目标匀速沿 x 轴运动）。

    参数
    ----
    ma_signal    : (M, 3) 磁异常数据
    t_cut        : (M,)   时间轴
    v_target     : 目标速度 (m/s)
    peak_channel : 用于自动检测峰值的通道（默认 Z 轴=2，信号最强）

    返回
    ----
    x_target : (M,) 目标相对传感器的 x 坐标 (m)
    """
    idx_peak   = np.argmax(np.abs(ma_signal[:, peak_channel]))
    t_peak     = t_cut[idx_peak]
    x_target   = v_target * (t_cut - t_peak)
    print(f"峰值时刻: t = {t_peak:.3f} s → 对应 x = 0")
    print(f"x 坐标范围: [{x_target.min():.2f}, {x_target.max():.2f}] m")
    return x_target


# =====================================================================
#                         正 演 部 分
# =====================================================================

def unit_vector(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def dipole_field(obs, src, m):
    obs = np.atleast_2d(obs).astype(float)
    src = np.asarray(src, dtype=float)
    m   = np.asarray(m,   dtype=float)
    R   = obs - src
    r   = np.maximum(np.linalg.norm(R, axis=1), 1e-12)
    mdotr = np.sum(R * m[None, :], axis=1)
    B = mu0 / (4*np.pi) * (
        3 * R * mdotr[:, None] / r[:, None]**5
        - m[None, :] / r[:, None]**3)
    return B


def cylinder_dipoles(center, axis, length, radius, M_vec, nseg=31):
    center = np.asarray(center, dtype=float)
    axis   = unit_vector(axis)
    M_vec  = np.asarray(M_vec,  dtype=float)
    volume = np.pi * radius**2 * length
    dV     = volume / nseg
    dm     = M_vec * dV
    s      = np.linspace(-length/2, length/2, nseg)
    positions = center[None, :] + s[:, None] * axis[None, :]
    moments   = np.tile(dm, (nseg, 1))
    return positions, moments


def magnetic_forward_moving(x_target, target_y=0.0, target_z=-1.0,
                             target_axis=None, sensor_pos=None,
                             length=0.37, radius=0.07,
                             M_amp=1000.0, M_dir=None,
                             nseg=31):
    """
    逐点正演：目标沿 x 轴运动，每个位置独立计算传感器处的磁场。

    坐标系
    ------
    传感器固定在 sensor_pos（默认原点）。
    目标轴向：沿 y 轴（target_axis = [0,1,0]）。
    目标在 x_target[i] 处时，传感器接收到的磁场即为输出。

    参数
    ----
    x_target    : (M,) 目标 x 坐标序列 (m)
    target_y    : 目标 y 坐标（固定）
    target_z    : 目标 z 坐标（固定，负值为地下）
    target_axis : (3,) 目标长轴方向，默认 [0,1,0]（沿 y 轴）
    M_amp       : 磁化强度幅值 (A/m)
    M_dir       : (3,) 磁化方向，默认与轴向一致

    返回
    ----
    B : (M, 3) 三轴磁场 (T)
    """
    if target_axis is None:
        target_axis = np.array([1.0, 0.0, 0.0])#改改改改
    if sensor_pos is None:
        sensor_pos = np.array([0.0, 0.0, 0.0])
    if M_dir is None:
        M_dir = unit_vector(target_axis)
    else:
        M_dir = unit_vector(M_dir)

    target_axis = unit_vector(target_axis)
    M_vec = M_amp * M_dir

    M = len(x_target)
    B = np.zeros((M, 3))

    for i, xt in enumerate(x_target):
        target_pos = np.array([xt, target_y, target_z])
        positions, moments = cylinder_dipoles(
            target_pos, target_axis, length, radius, M_vec, nseg)
        Bi = np.zeros(3)
        for p, m in zip(positions, moments):
            Bi += dipole_field(sensor_pos[None, :], p, m)[0]
        B[i, :] = Bi

    return B   # 单位 T


# =====================================================================
#                         反 演 类
# =====================================================================

class MagneticInversionMeasured:
    """
    磁法反演类（实测数据，运动目标）

    反演参数 p = [x_off, y0, z0, M_amp,
                  M_dir_x, M_dir_y, M_dir_z,
                  length, radius]
        x_off   : 目标过传感器正下方时的 x 偏差 (m)
        y0      : 目标 y 坐标 (m)
        z0      : 目标深度 z < 0 (m)
        M_amp   : 磁化强度 (A/m)
        M_dir   : 磁化方向单位向量（三分量）
        length  : 目标长度 (m)
        radius  : 目标半径 (m)
    """

    def __init__(self, x_target, obs_data_nT,
                 target_axis_fixed=None,
                 length_fixed=None, radius_fixed=None,
                 noise_floor=0.5, nseg=31):
        """
        参数
        ----
        x_target        : (M,) 目标 x 坐标 (m)
        obs_data_nT     : (M, 3) 观测磁异常 (nT)
        target_axis_fixed: (3,) 若已知长轴方向则固定；否则 None（此时从磁化方向推断）
        length_fixed    : 若已知长度则固定（m），否则 None
        radius_fixed    : 若已知半径则固定（m），否则 None
        noise_floor     : 噪声下限 (nT)，用于加权
        nseg            : 积分段数
        """
        self.x_target   = np.asarray(x_target)
        self.obs_nT     = obs_data_nT.astype(float)
        self.obs_T      = obs_data_nT * 1e-9
        self.noise_floor_T = noise_floor * 1e-9
        self.nseg       = nseg

        # 固定参数
        self.target_axis_fixed = (unit_vector(target_axis_fixed)
                                  if target_axis_fixed is not None else None)
        self.length_fixed = length_fixed
        self.radius_fixed = radius_fixed

        self.history = {'iter': [], 'obj': [], 'params': []}

    # ---- 解包参数 ----
    def _unpack(self, p):
        """
        p = [x_off, y0, z0, M_amp, M_dir_x, M_dir_y, M_dir_z, (length), (radius)]
        括号内参数若已固定则不出现在 p 中。
        """
        x_off  = p[0]
        y0     = p[1]
        z0     = p[2]
        M_amp  = p[3]
        M_dir  = unit_vector(p[4:7])
        idx    = 7
        length = self.length_fixed if self.length_fixed is not None else p[idx]; idx += (0 if self.length_fixed is not None else 1)
        radius = self.radius_fixed if self.radius_fixed is not None else p[idx]
        t_axis = self.target_axis_fixed if self.target_axis_fixed is not None else M_dir
        return x_off, y0, z0, M_amp, M_dir, length, radius, t_axis

    def _param_len(self):
        n = 7  # x_off, y0, z0, M_amp, M_dir(3)
        if self.length_fixed is None: n += 1
        if self.radius_fixed is None: n += 1
        return n

    # ---- 正演 ----
    def forward(self, p):
        x_off, y0, z0, M_amp, M_dir, length, radius, t_axis = self._unpack(p)
        x_tgt = self.x_target - x_off
        B = magnetic_forward_moving(
            x_tgt, target_y=y0, target_z=z0,
            target_axis=t_axis,
            length=length, radius=radius,
            M_amp=M_amp, M_dir=M_dir,
            nseg=self.nseg)
        return B   # T

    # ---- 目标函数 ----
    def objective(self, p):
        try:
            B_pred = self.forward(p)
            res    = (self.obs_T - B_pred).flatten()
            w      = np.maximum(np.abs(self.obs_T.flatten()), self.noise_floor_T)
            val    = np.sum((res / w) ** 2)
        except Exception:
            val = 1e12
        self.history['iter'].append(len(self.history['iter']))
        self.history['obj'].append(val)
        self.history['params'].append(np.array(p).copy())
        return val

    # ---- 雅可比（数值差分）----
    def jacobian(self, p, eps=1e-6):
        B0 = self.forward(p).flatten()
        n  = len(p)
        J  = np.zeros((len(B0), n))
        for i in range(n):
            pp = p.copy(); pp[i] += eps
            try:
                J[:, i] = (self.forward(pp).flatten() - B0) / eps
            except Exception:
                pass
        return J

    # ---- 高斯-牛顿 ----
    def gauss_newton(self, p0, max_iter=50, tol=1e-8, lam=0.05):
        print("="*60 + "\n  高斯-牛顿局部优化\n" + "="*60)
        p = np.array(p0, dtype=float)
        self.history = {'iter': [], 'obj': [], 'params': []}
        obj_hist = []

        for k in range(max_iter):
            obj_val = self.objective(p)
            obj_hist.append(obj_val)
            print(f"  迭代 {k:3d}  目标函数 = {obj_val:.6e}")

            J   = self.jacobian(p)
            res = (self.obs_T - self.forward(p)).flatten()
            JtJ = J.T @ J
            Jtr = J.T @ res
            tr  = np.trace(JtJ)
            reg = lam * (tr / len(p) if tr > 0 else 1.0) * np.eye(len(p))
            try:
                dp = np.linalg.solve(JtJ + reg, Jtr)
            except np.linalg.LinAlgError:
                dp = np.linalg.pinv(JtJ + reg) @ Jtr

            p_new = p + dp
            p_new[4:7] = unit_vector(p_new[4:7])   # 归一化方向向量

            if np.linalg.norm(dp) < tol:
                print(f"  收敛（迭代 {k+1}）")
                p = p_new
                break
            if len(obj_hist) > 1 and abs(obj_hist[-1] - obj_hist[-2]) < tol:
                print(f"  目标函数收敛（迭代 {k+1}）")
                p = p_new
                break
            p = p_new

        return p, obj_hist

    # ---- 差分进化全局搜索 ----
    def global_de(self, bounds, maxiter=80, popsize=12, seed=42):
        print("="*60 + "\n  差分进化全局搜索\n" + "="*60)
        self.history = {'iter': [], 'obj': [], 'params': []}
        res = differential_evolution(
            self.objective, bounds,
            maxiter=maxiter, popsize=popsize,
            seed=seed, disp=True, polish=True)
        p_opt = np.array(res.x)
        p_opt[4:7] = unit_vector(p_opt[4:7])
        print(f"  最优目标函数值: {res.fun:.6e}")
        return p_opt, res.fun

    # ---- 两阶段反演 ----
    def two_stage(self, bounds, de_iter=60, de_pop=12,
                  gn_iter=50, gn_lam=0.05):
        print("*"*60 + "\n  两阶段磁法反演\n" + "*"*60)
        print("\n>>> 第一阶段：差分进化全局搜索 <<<")
        p_de, _ = self.global_de(bounds, maxiter=de_iter, popsize=de_pop)
        print("\n>>> 第二阶段：高斯-牛顿局部精化 <<<")
        p_opt, obj_hist = self.gauss_newton(p_de, max_iter=gn_iter, lam=gn_lam)
        return p_opt, obj_hist

    # ---- 打印结果 ----
    def print_results(self, p_opt):
        x_off, y0, z0, M_amp, M_dir, length, radius, t_axis = self._unpack(p_opt)
        print("\n" + "="*60)
        print("  反 演 结 果")
        print("="*60)
        print(f"  目标位置偏差 x_off = {x_off:.4f} m")
        print(f"  目标 y 坐标        = {y0:.4f} m")
        print(f"  目标深度 z0        = {z0:.4f} m  (深度 {-z0:.4f} m)")
        print(f"  磁化强度 M_amp     = {M_amp:.2f} A/m")
        print(f"  磁化方向           = ({M_dir[0]:.4f}, {M_dir[1]:.4f}, {M_dir[2]:.4f})")
        print(f"  目标轴向           = ({t_axis[0]:.4f}, {t_axis[1]:.4f}, {t_axis[2]:.4f})")
        print(f"  目标长度           = {length:.4f} m"
              + (" (固定)" if self.length_fixed is not None else ""))
        print(f"  目标半径           = {radius:.4f} m"
              + (" (固定)" if self.radius_fixed is not None else ""))
        print("="*60)

    # ---- 绘图 ----
    def plot_results(self, p_opt, p0=None, obj_hist=None):
        B_inv = self.forward(p_opt) * 1e9
        B_p0  = self.forward(p0) * 1e9 if p0 is not None else None
        obs   = self.obs_nT

        comp   = ['Bx', 'By', 'Bz']
        c_obs  = ['red', 'green', 'blue']
        c_inv  = ['darkred', 'darkgreen', 'darkblue']

        fig = plt.figure(figsize=(16, 14))
        gs  = gridspec.GridSpec(3, 2, figure=fig,
                                height_ratios=[1, 1, 1],
                                hspace=0.45, wspace=0.35)

        # 三轴拟合对比
        for i in range(3):
            ax = fig.add_subplot(gs[i, 0])
            ax.plot(self.x_target, obs[:, i],   color=c_obs[i], lw=2.5,
                    label=f'{comp[i]} 观测')
            if B_p0 is not None:
                ax.plot(self.x_target, B_p0[:, i], 'gray', lw=2, ls=':',
                        label='初始模型')
            ax.plot(self.x_target, B_inv[:, i], color=c_inv[i], lw=2, ls='--',
                    label=f'{comp[i]} 反演')
            rmse = np.sqrt(np.mean((B_inv[:, i] - obs[:, i])**2))
            ax.set_ylabel(f'{comp[i]} (nT)', fontsize=14)
            ax.set_title(f'{comp[i]} 拟合', fontsize=14)
            ax.legend(fontsize=11); ax.grid(True, alpha=0.3); ax.tick_params(labelsize=12)
            if i == 2:
                ax.set_xlabel('目标 x 坐标 (m)', fontsize=14)

        # 收敛曲线
        ax_c = fig.add_subplot(gs[0, 1])
        if obj_hist and len(obj_hist) > 1:
            ax_c.semilogy(obj_hist, 'b.-', lw=1.5)
            ax_c.set_xlabel('迭代次数', fontsize=13)
            ax_c.set_ylabel('目标函数', fontsize=13)
            ax_c.set_title('收敛曲线', fontsize=14)
            ax_c.grid(True, alpha=0.3); ax_c.tick_params(labelsize=11)
        else:
            ax_c.text(0.5, 0.5, '无收敛记录', ha='center', va='center',
                      fontsize=14, transform=ax_c.transAxes)
            ax_c.set_title('收敛曲线', fontsize=14)

        # 残差直方图
        ax_r = fig.add_subplot(gs[1, 1])
        residuals = (obs - B_inv).flatten()
        ax_r.hist(residuals, bins=25, color='skyblue', edgecolor='k', alpha=0.8)
        ax_r.axvline(0, color='r', ls='--', lw=2)
        ax_r.set_xlabel('残差 (nT)', fontsize=13)
        ax_r.set_ylabel('频数', fontsize=13)
        ax_r.set_title('残差分布', fontsize=14)
        ax_r.grid(True, alpha=0.3); ax_r.tick_params(labelsize=11)

        # 参数结果文本框
        ax_t = fig.add_subplot(gs[2, 1])
        ax_t.axis('off')
        x_off, y0, z0, M_amp, M_dir, length, radius, t_axis = self._unpack(p_opt)
        txt = (
            f"反 演 结 果 汇 总\n"
            f"{'─'*32}\n"
            f"目标 x 偏差:  {x_off:+.4f} m\n"
            f"目标 y 坐标:  {y0:+.4f} m\n"
            f"目标深度:     {-z0:.4f} m\n"
            f"磁化强度:     {M_amp:.2f} A/m\n"
            f"磁化方向:     [{M_dir[0]:.3f}, {M_dir[1]:.3f}, {M_dir[2]:.3f}]\n"
            f"目标轴向:     [{t_axis[0]:.3f}, {t_axis[1]:.3f}, {t_axis[2]:.3f}]\n"
            f"目标长度:     {length:.4f} m\n"
            f"目标半径:     {radius:.4f} m\n"
            f"总 RMSE:      {np.sqrt(np.mean((obs-B_inv)**2)):.4f} nT"
        )
        ax_t.text(0.05, 0.95, txt, transform=ax_t.transAxes,
                  fontsize=12, va='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.suptitle('磁法反演结果', fontsize=20, y=1.01)
        plt.show()


# =====================================================================
#                            主 程 序
# =====================================================================

if __name__ == "__main__":

    # ================================================================
    #  配 置 区（根据实验修改）
    # ================================================================

    FILENAME        = '1.txt'       # 数据文件
    FS              = 25000.0       # 采样率 (Hz)
    F_PASS          = 1.0           # 低通滤波通带 (Hz)
    F_STOP          = 3.0           # 低通滤波阻带 (Hz)
    CUT_START_SEC   = 10            # 截去起始段 (s)
    CUT_END_SEC     = 6             # 截去末尾段 (s)
    SEN             = 10.0          # 传感器灵敏度
    CALIB_DIV       = 1e5           # 标定除数

    # 目标已知几何参数（实验给定）
    TRUE_LENGTH     = 0.37          # 目标长度 (m)
    TRUE_RADIUS     = 0.07         # 底面半径 (m)（直径 8.8 cm）
    TRUE_DEPTH      = 1.0           # 目标经过时的深度 (m)

    # 目标运动参数
    # 【重要】请根据实验记录填写目标运动速度，若未知先设 1.0 m/s
    TARGET_VELOCITY = 0.4           # 目标运动速度 (m/s)
    PEAK_CHANNEL    = 2             # 用于定峰值的通道（2=Z 轴，信号通常最强）

    # 信号截取范围（只保留目标经过传感器附近的数据段）
    X_RANGE         = 3.0           # |x| < X_RANGE (m) 内的数据参与反演

    # 子采样间隔（加速正演；测试时可设 10，正式反演设 2~5）
    SUBSAMPLE       = 20

    # 反演策略: 1=高斯-牛顿  2=差分进化  3=两阶段（推荐）
    STRATEGY        = 2

    # ================================================================
    #  1. 读取并处理实测数据
    # ================================================================
    ma_signal, t_cut = process_magnetic_data(
        FILENAME, fs=FS, f_pass=F_PASS, f_stop=F_STOP,
        cut_start_sec=CUT_START_SEC, cut_end_sec=CUT_END_SEC,
        sen=SEN, calib_divisor=CALIB_DIV)

    # ================================================================
    #  2. 时间轴 → 目标 x 坐标
    # ================================================================
    print("\n时间轴转空间坐标...")
    x_target = time_to_space(ma_signal, t_cut,
                              v_target=TARGET_VELOCITY,
                              peak_channel=PEAK_CHANNEL)

    # ================================================================
    #  3. 子采样 + 空间截取（只取目标附近）
    # ================================================================
    idx_sub  = np.arange(0, len(x_target), SUBSAMPLE)
    x_sub    = x_target[idx_sub]
    data_sub = ma_signal[idx_sub, :]

    mask     = np.abs(x_sub) < X_RANGE
    x_sub    = x_sub[mask]
    data_sub = data_sub[mask, :]
    print(f"用于反演的数据点数: {len(x_sub)}")
    print(f"最大信号幅值: Bx={np.max(np.abs(data_sub[:,0])):.3f}  "
          f"By={np.max(np.abs(data_sub[:,1])):.3f}  "
          f"Bz={np.max(np.abs(data_sub[:,2])):.3f} nT")

    # ================================================================
    #  4. 构建反演对象（固定几何参数，目标轴向固定为 y 轴）
    # ================================================================
    inv = MagneticInversionMeasured(
        x_target         = x_sub,
        obs_data_nT      = data_sub,
        target_axis_fixed = np.array([1.0, 0.0, 0.0]),  # 长轴沿 y 轴 #改改改改
        length_fixed     = TRUE_LENGTH,    # 长度已知，固定
        radius_fixed     = TRUE_RADIUS,    # 半径已知，固定
        noise_floor      = 0.5,            # nT
        nseg             = 7)             # 积分段数（越大越精确越慢）

    # ================================================================
    #  5. 初始模型
    #     p = [x_off, y0, z0, M_amp, M_dir_x, M_dir_y, M_dir_z]
    #     （length、radius 已固定，不在参数向量中）
    # ================================================================
    p0 = np.array([
        0,            # x_off：目标过正下方偏差，初始设 0
        0,            # y0：目标 y 坐标
        -TRUE_DEPTH,    # z0：目标深度（负值）
        500.0,          # M_amp：磁化强度初值 (A/m)
        1.0, 0.0, 0.0   # M_dir：磁化方向初值（沿 y 轴）#改改改改
    ])

    print("\n初始模型:")
    print(f"  z0={p0[2]:.2f} m, M_amp={p0[3]:.1f} A/m, "
          f"M_dir=({p0[4]:.1f},{p0[5]:.1f},{p0[6]:.1f})")

    # 验证初始模型量级
    B_init = inv.forward(p0) * 1e9
    print(f"\n初始模型最大响应: {np.max(np.abs(B_init)):.4f} nT")
    print(f"观测数据最大值:   {np.max(np.abs(data_sub)):.4f} nT")
    print("（两者应在同一量级，若相差>10倍请检查速度或深度设置）")

    # ================================================================
    #  6. 参数边界
    #     顺序: [x_off, y0, z0, M_amp, M_dir_x, M_dir_y, M_dir_z]
    # ================================================================
    bounds = [
        (-3.0,  3.0),    # x_off (m)
        (-2.0,  2.0),    # y0 (m)
        (-3.0, -0.1),    # z0 (m)
        (1.0, 1000.0),  # M_amp (A/m)
        (-1.0,  1.0),    # M_dir_x
        (-1.0,  1.0),    # M_dir_y
        (-1.0,  1.0),    # M_dir_z
    ]

    # ================================================================
    #  7. 执行反演
    # ================================================================
    obj_hist = []

    if STRATEGY == 1:
        p_opt, obj_hist = inv.gauss_newton(p0, max_iter=60, lam=0.05)

    elif STRATEGY == 2:
        p_opt, _ = inv.global_de(bounds, maxiter=100, popsize=15)

    elif STRATEGY == 3:
        p_opt, obj_hist = inv.two_stage(
            bounds,
            de_iter=30, de_pop=8,
            gn_iter=50, gn_lam=0.05)

    # ================================================================
    #  8. 输出与可视化
    # ================================================================
    inv.print_results(p_opt)
    inv.plot_results(p_opt, p0=p0, obj_hist=obj_hist)

    print("\n" + "="*60)
    print("  磁法反演程序执行完毕（实测数据）")
    print("="*60)











import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution, minimize_scalar
from scipy.signal import butter, filtfilt
import pandas as pd
import time
import os
from functools import lru_cache
from multiprocessing import Pool, cpu_count

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7

# ===================================================================
#                       实 验 几 何 常 量
# ===================================================================
COIL_SIDE     = 0.50
N_TURNS       = 80
I_CURRENT     = 5.0
FREQ          = 2068.0
SENSOR_X      = 1.55
SENSOR_POS    = np.array([SENSOR_X, 0., 0.])
TARGET_LENGTH = 0.37
TARGET_RADIUS = 0.07
NI_TOTAL      = N_TURNS * I_CURRENT

# ===================================================================
#   线圈磁场：完全向量化批量计算
# ===================================================================
def _make_corners(side):
    h = side / 2
    return np.array([[-h,-h,0.], [h,-h,0.], [h,h,0.], [-h,h,0.]])

_CORNERS_DEFAULT = _make_corners(COIL_SIDE)

def square_loop_B_batch(P_batch, side=COIL_SIDE, NI=NI_TOTAL, nint=50):
    if P_batch.ndim == 1:
        P_batch = P_batch[None, :]
    K = P_batch.shape[0]

    corners = _make_corners(side)
    k_arr   = np.arange(nint) + 0.5
    coeff   = mu0 / (4 * np.pi) * NI

    B = np.zeros((K, 3))
    for i in range(4):
        r1 = corners[i]
        r2 = corners[(i+1) % 4]
        dl = (r2 - r1) / nint

        rp = r1[None, :] + k_arr[:, None] * dl[None, :]
        R  = P_batch[None, :, :] - rp[:, None, :]
        r3 = (R * R).sum(axis=-1, keepdims=True) ** 1.5
        dlR = np.cross(dl[None, None, :], R)
        B += coeff * (dlR / r3).sum(axis=0)

    return B

def precompute_Hp(x_targets, y0, z0, side=COIL_SIDE, NI=NI_TOTAL):
    P = np.column_stack([x_targets, np.full(len(x_targets), y0), np.full(len(x_targets), z0)])
    return square_loop_B_batch(P, side=side, NI=NI) / mu0

# ===================================================================
#   验证线圈场
# ===================================================================
def _validate_coil_field():
    def _ref_single(P, nint=2000):
        h = COIL_SIDE / 2
        corners = [np.array([-h,-h,0.]),np.array([h,-h,0.]),np.array([h,h,0.]),np.array([-h,h,0.])]
        B = np.zeros(3)
        for i in range(4):
            r1,r2=corners[i],corners[(i+1)%4]; dl=(r2-r1)/nint
            k_arr=np.arange(nint)+0.5
            rp=r1[None,:]+k_arr[:,None]*dl[None,:]
            R=P[None,:]-rp; r=np.linalg.norm(R,axis=1,keepdims=True)
            B+=(mu0/(4*np.pi)*NI_TOTAL*np.cross(dl[None,:],R)/r**3).sum(axis=0)
        return B

    pts = np.array([[1.55,0.,-1.0],[1.0,0.2,-0.8],[2.0,0.,-1.5]])
    B_batch = square_loop_B_batch(pts)
    ok = True
    for i, P in enumerate(pts):
        Bn  = _ref_single(P)
        err = np.linalg.norm(B_batch[i]-Bn) / (np.linalg.norm(Bn)+1e-30) * 100
        if err > 0.1:
            print(f"  [警告] 线圈场误差{err:.3f}% at {P}"); ok=False
    if ok:
        print("  [✓] 线圈场验证通过（误差<0.1%，批量接口）")

print("验证线圈场...")
_validate_coil_field()

# ===================================================================
#   退磁因子
# ===================================================================
def unit_vec(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

@lru_cache(maxsize=256)
def _demag_cached(seg_length, radius):
    a_half  = seg_length / 2.0
    aspect  = a_half / radius
    if aspect >= 1.0:
        if a_half <= radius * 1.001:
            return 1/3, 1/3
        e  = np.sqrt(1 - (radius/a_half)**2)
        Np = (1-e**2)/(2*e**3) * (np.log((1+e)/(1-e)) - 2*e)
        return Np, (1-Np)/2
    else:
        c, a = a_half, radius
        if c >= a * 0.999:
            return 1/3, 1/3
        e  = np.sqrt(1 - (c/a)**2)
        Nc = (1-e**2)/e**3 * (np.arcsin(e)/e - np.sqrt(1-e**2))
        return Nc, (1-Nc)/2

# ===================================================================
#   极化张量
# ===================================================================
def polarizability_tensor_segment(freq, sigma, mur, seg_length, radius, axis):
    axis  = unit_vec(np.asarray(axis, float))
    omega = 2 * np.pi * freq
    vol   = np.pi * radius**2 * seg_length

    Np, Nt = _demag_cached(seg_length, radius)

    chi = mur - 1
    cp  = chi / (1 + Np * chi)
    ct  = chi / (1 + Nt * chi)

    delta = np.sqrt(2.0 / (mu0 * sigma * omega)) if sigma > 0 else np.inf
    if delta < radius:
        tp = mu0 * sigma * radius**2 / 8.0 * (radius / delta)
        tt = mu0 * sigma * radius**2 / 16.0 * (radius / delta)
    else:
        tp = mu0 * sigma * radius**2 / 8.0
        tt = mu0 * sigma * radius**2 / 16.0

    ap = vol * (cp + 1j * omega * tp)
    at = vol * (ct + 1j * omega * tt)

    uu = np.outer(axis, axis)
    return at * np.eye(3) + (ap - at) * uu

# ===================================================================
#   完全向量化正演核心
# ===================================================================
def forward_distributed(x_targets, y0, z0, sigma, mur, axis, phi_ref,
                         freq=FREQ, length=TARGET_LENGTH, radius=TARGET_RADIUS,
                         side=COIL_SIDE, NI=NI_TOTAL, sensor=SENSOR_POS, N_SEG=9):
    axis_v     = unit_vec(np.asarray(axis, float))
    M          = len(x_targets)
    seg_length = length / N_SEG
    seg_offsets = (np.arange(N_SEG) - (N_SEG-1)/2.0) * seg_length

    A_seg = polarizability_tensor_segment(freq, sigma, mur, seg_length, radius, axis_v)

    seg_x = x_targets[None, :] + seg_offsets[:, None] * axis_v[0]
    seg_y = y0 + seg_offsets * axis_v[1]
    seg_z = z0 + seg_offsets * axis_v[2]

    P_all = np.empty((N_SEG * M, 3))
    P_all[:, 0] = seg_x.ravel()
    P_all[:, 1] = np.repeat(seg_y, M)
    P_all[:, 2] = np.repeat(seg_z, M)

    B_all  = square_loop_B_batch(P_all, side=side, NI=NI)
    Hp_all = B_all / mu0
    Hp_all = Hp_all.reshape(N_SEG, M, 3)

    m_all = Hp_all.astype(complex) @ A_seg.T

    tc = np.stack([seg_x, np.broadcast_to(seg_y[:, None], (N_SEG, M)), np.broadcast_to(seg_z[:, None], (N_SEG, M))], axis=-1)
    R   = sensor - tc
    r2  = (R * R).sum(axis=-1, keepdims=True)
    r5  = r2 ** 2.5
    r3  = r2 ** 1.5

    mR  = (m_all * R).sum(axis=-1, keepdims=True)
    Bs  = mu0 / (4*np.pi) * (3 * R * mR / r5 - m_all / r3)
    Bs_total = Bs.sum(axis=0)

    return (Bs_total * np.exp(1j * phi_ref)).real * 1e9

def forward_vec(x_targets, y0, z0, sigma, mur, axis, phi_ref,
                freq=FREQ, length=TARGET_LENGTH, radius=TARGET_RADIUS,
                side=COIL_SIDE, NI=NI_TOTAL, sensor=SENSOR_POS, Hp_cache=None, N_SEG=9):
    return forward_distributed(x_targets, y0, z0, sigma, mur, axis, phi_ref,
                                freq=freq, length=length, radius=radius,
                                side=side, NI=NI, sensor=sensor, N_SEG=N_SEG)

# ===================================================================
#   正演模型自检
# ===================================================================
def _validate_forward_model():
    print("\n[正演模型对比] 单偶极子 vs 9段分布式（向量化）")
    x_test = np.linspace(0.8, 2.3, 80)
    y0, z0 = 0., -1.0
    sigma, mur = 3e6, 80.
    axis = np.array([1., 0., 0.])

    def _single_dipole(x_targets, y0, z0, sigma, mur, axis, phi_ref=0.):
        axis_v = unit_vec(np.asarray(axis, float))
        M = len(x_targets)
        Np, Nt = _demag_cached(TARGET_LENGTH/2, TARGET_RADIUS)
        chi = mur-1; cp=chi/(1+Np*chi); ct=chi/(1+Nt*chi)
        omega=2*np.pi*FREQ; vol=np.pi*TARGET_RADIUS**2*TARGET_LENGTH
        tp=mu0*sigma*TARGET_RADIUS**2/8; tt=mu0*sigma*TARGET_RADIUS**2/16
        ap=vol*(cp+1j*omega*tp); at=vol*(ct+1j*omega*tt)
        A=at*np.eye(3)+(ap-at)*np.outer(axis_v,axis_v)
        P=np.column_stack([x_targets,np.zeros(M),np.full(M,z0)])
        Hp=square_loop_B_batch(P)/mu0
        m=Hp.astype(complex)@A.T
        tc=np.column_stack([x_targets,np.zeros(M),np.full(M,z0)])
        R=SENSOR_POS-tc; r2=(R*R).sum(axis=1,keepdims=True)
        mR=(m*R).sum(axis=1,keepdims=True)
        Bs=mu0/(4*np.pi)*(3*R*mR/r2**2.5-m/r2**1.5)
        return (Bs*np.exp(1j*phi_ref)).real*1e9

    t0 = time.time()
    B_s = _single_dipole(x_test, y0, z0, sigma, mur, axis)
    t1 = time.time()
    B_9 = forward_vec(x_test, y0, z0, sigma, mur, axis, 0., N_SEG=9)
    t2 = time.time()
    print(f"  单偶极子: {(t1-t0)*1000:.1f}ms  |  9段向量化: {(t2-t1)*1000:.1f}ms")

    for i, nm in enumerate(['Bx','By','Bz']):
        pk_s = np.max(np.abs(B_s[:,i])); pk_9 = np.max(np.abs(B_9[:,i]))
        diff = abs(pk_9-pk_s)/(pk_s+1e-10)*100
        print(f"  {nm}: 单偶极子={pk_s:.3f}nT  9段={pk_9:.3f}nT  差异={diff:.1f}%")

_validate_forward_model()

# ===================================================================
#   数据读取 & 预处理
# ===================================================================
def butter_lp(fc, fs, order=4):
    b, a = butter(order, fc / (fs/2), btype='low')
    return b, a

def lock_in(sig, fs, fref, b, a, skip_s=10, tail_s=6):
    N1  = int(skip_s * fs);  N2 = int(tail_s * fs)
    sig = sig - np.mean(sig[:N1])
    t   = np.arange(len(sig)) / fs
    Ir  = filtfilt(b, a, sig * np.cos(2*np.pi*fref*t))
    Qi  = filtfilt(b, a, sig * np.sin(2*np.pi*fref*t))
    z   = 2 * (Ir + 1j*Qi)
    return z[N1:-N2] if len(z) > N1+N2 else z[N1:]

def detect_freq(sig, fs, f0):
    N   = len(sig)
    fax = (np.arange(N) - N//2) * (fs/N)
    sp  = np.abs(np.fft.fftshift(np.fft.fft(sig)) * 2/N)
    i0  = np.argmin(np.abs(fax - f0))
    rng = np.arange(max(0, i0-int(5*fs)), min(N, i0+int(5*fs)+1))
    return fax[rng[np.argmax(sp[rng])]]

def remove_baseline(sig, n_edge=300):
    n    = min(n_edge, len(sig) // 8)
    base = np.median(np.concatenate([sig[:n], sig[-n:]]))
    return sig - base

def load_and_process(filename, fs=25000, f0=2068, sen=10, start_cut=1.0, skip_s=10, tail_s=6):
    calib   = sen / 1e5
    raw     = pd.read_csv(filename, header=None, sep=r'\s+').values
    dc      = raw[:, 1:4] / calib
    N       = len(dc);  t = np.arange(N) / fs
    print(f"数据: {N}点, {N/fs:.1f}s")

    b, a  = butter_lp(3, fs)
    skip  = int(start_cut * fs)
    re_list, im_list, t_out = [], [], None

    for ch in range(3):
        fref = detect_freq(dc[:, ch], fs, f0)
        print(f"  第{ch+1}轴检测频率: {fref:.2f}Hz")
        z = lock_in(dc[skip:, ch], fs, fref, b, a, skip_s, tail_s)
        re_list.append(remove_baseline(z.real))
        im_list.append(remove_baseline(z.imag))
        if ch == 0:
            n0    = skip + int(skip_s * fs)
            t_out = t[n0:n0+len(z.real)] - t[int(skip_s * fs)]

    M       = min(len(r) for r in re_list)
    data_re = np.column_stack([r[:M] for r in re_list])
    data_im = np.column_stack([r[:M] for r in im_list])
    t_out   = t_out[:M]
    return data_re, data_im, t_out

# ===================================================================
#   速度 & 峰值时刻估计
# ===================================================================
def estimate_velocity_and_peak(data_re, t_axis, depth_guess=1.0):
    amp  = np.sqrt(np.sum(data_re**2, axis=1))
    pi   = np.argmax(amp)
    pv   = amp[pi];  half = pv / 2;  t_pk = t_axis[pi]

    left  = np.where(amp[:pi] < half)[0]
    right = np.where(amp[pi:] < half)[0]
    if len(left) == 0 or len(right) == 0:
        print("  无法估计速度，使用默认值"); return None, t_pk

    fwhm = t_axis[pi + right[0]] - t_axis[left[-1]]
    if TARGET_LENGTH / depth_guess > 0.25:
        fwhm_eff = np.sqrt(max(fwhm**2 - (TARGET_LENGTH/2)**2, fwhm**2*0.5))
        fwhm = fwhm_eff
    v_est = 1.155 * depth_guess / fwhm
    print(f"  合矢量峰值={pv:.2f}nT，FWHM={fwhm:.3f}s → 估计速度={v_est:.4f}m/s")
    print(f"  峰值时刻 t_peak={t_pk:.3f}s")
    return v_est, t_pk

# ===================================================================
#   轴向诊断
# ===================================================================
def diagnose_axis(data_re, x_target, z0=-1.0, phi_ref=0.0):
    print("\n[轴向诊断] 观测峰值比 vs 各轴向理论值")
    obs_pk = [np.max(np.abs(data_re[:, i])) for i in range(3)]
    print(f"  观测: Bx={obs_pk[0]:.2f}  By={obs_pk[1]:.2f}  Bz={obs_pk[2]:.2f} nT")

    test_axes = {
        'x轴(θ=90°,φ=0°)': np.array([1.,0.,0.]),
        'y轴(θ=90°,φ=90°)': np.array([0.,1.,0.]),
        'z轴(θ=0°)': np.array([0.,0.,1.]),
        '45°xy': np.array([1.,1.,0.])/np.sqrt(2),
        '45°xz': np.array([1.,0.,1.])/np.sqrt(2),
        '45°yz': np.array([0.,1.,1.])/np.sqrt(2),
    }
    best_rms = np.inf
    obs_flat = data_re.ravel()

    for name, ax in test_axes.items():
        pred = forward_vec(x_target, 0.0, z0, 3e6, 80, ax, phi_ref)
        pf   = pred.ravel()
        pp   = np.dot(pf, pf)
        if pp < 1e-30: continue
        k    = np.dot(pf, obs_flat) / pp
        rms  = np.sqrt(np.mean((pf*k - obs_flat)**2))
        if rms < best_rms:
            best_rms=rms
    return

# ===================================================================
#   相位估计
# ===================================================================
def estimate_phi_ref(obs_re, x_target, z0=-1.0, sigma=3e6, mur=80, axis=None):
    if axis is None:
        axis = np.array([0., 1., 0.])
    axis_v    = unit_vec(np.asarray(axis, float))
    obs_flat  = obs_re.ravel()
    obs_scale = np.std(obs_flat) + 1e-30

    def cost(phi):
        pred = forward_vec(x_target, 0.0, z0, sigma, mur, axis_v, phi)
        pf   = pred.ravel()
        pp   = np.dot(pf, pf)
        if pp < 1e-30: return 1e10
        k = np.dot(pf, obs_flat) / pp
        return np.sum((pf*k - obs_flat)**2) / obs_scale**2

    phis  = np.linspace(0, 2*np.pi, 360)
    costs = np.array([cost(p) for p in phis])
    phi0  = phis[np.argmin(costs)]
    res   = minimize_scalar(cost, bounds=(phi0-0.1, phi0+0.1), method='bounded')
    phi_opt = res.x % (2*np.pi)
    print(f"  最优参考相位: φ={np.degrees(phi_opt):.1f}°")
    return phi_opt

# ===================================================================
#   网格扫描（并行版，修复多进程报错）
# ===================================================================
def _grid_worker(args):
    (z0, theta, phi_ax, sigmas, murs, x_target, obs_flat, obs_scale, phi_ref,
     freq, length, radius, side, NI, sensor, N_SEG) = args

    axis_v = np.array([np.sin(theta)*np.cos(phi_ax), np.sin(theta)*np.sin(phi_ax), np.cos(theta)])
    seg_length  = length / N_SEG
    seg_offsets = (np.arange(N_SEG) - (N_SEG-1)/2.0) * seg_length
    M = len(x_target)

    seg_x = x_target[None, :] + seg_offsets[:, None] * axis_v[0]
    seg_y = 0 + seg_offsets * axis_v[1]
    seg_z_arr = z0 + seg_offsets * axis_v[2]

    P_all = np.empty((N_SEG * M, 3))
    P_all[:, 0] = seg_x.ravel()
    P_all[:, 1] = np.repeat(seg_y, M)
    P_all[:, 2] = np.repeat(seg_z_arr, M)

    B_all  = square_loop_B_batch(P_all, side=side, NI=NI)
    Hp_all = (B_all / mu0).reshape(N_SEG, M, 3)

    seg_y_bc = np.broadcast_to(seg_y[:, None], (N_SEG, M))
    seg_z_bc = np.broadcast_to(seg_z_arr[:, None], (N_SEG, M))
    tc = np.stack([seg_x, seg_y_bc, seg_z_bc], axis=-1)
    R  = sensor - tc
    r2 = (R*R).sum(axis=-1, keepdims=True)
    r5 = r2 ** 2.5
    r3 = r2 ** 1.5

    local_results = []
    for sig in sigmas:
        for mr in murs:
            A_seg = polarizability_tensor_segment(freq, sig, mr, seg_length, radius, axis_v)
            m_all = Hp_all.astype(complex) @ A_seg.T
            mR    = (m_all * R).sum(axis=-1, keepdims=True)
            Bs    = mu0/(4*np.pi) * (3*R*mR/r5 - m_all/r3)
            Bs_t  = (Bs.sum(axis=0) * np.exp(1j*phi_ref)).real * 1e9

            pf = Bs_t.ravel()
            pp = np.dot(pf, pf)
            if pp < 1e-30: continue
            k   = np.dot(pf, obs_flat) / pp
            rms = np.sqrt(np.mean((pf*k - obs_flat)**2)) / obs_scale
            local_results.append((rms, z0, theta, phi_ax, sig, mr, k))
    return local_results

def grid_scan(x_target, obs_re, depths, sigmas, murs, thetas, phi_axes,
              phi_ref=0.0, top_n=5, N_SEG=9, n_jobs=2):

    obs_flat  = obs_re.ravel()
    obs_scale = np.std(obs_flat) + 1e-30
    total     = len(depths)*len(thetas)*len(phi_axes)

    tasks = []
    for z0 in depths:
        for theta in thetas:
            for phi_ax in phi_axes:
                tasks.append((z0, theta, phi_ax, sigmas, murs,
                               x_target, obs_flat, obs_scale, phi_ref,
                               FREQ, TARGET_LENGTH, TARGET_RADIUS,
                               COIL_SIDE, NI_TOTAL, SENSOR_POS, N_SEG))

    print(f"\n网格扫描 {total}个组合，并行进程=2")
    t0 = time.time()

    with Pool(processes=2) as pool:
        nested = pool.map(_grid_worker, tasks)
    all_results = [item for sub in nested for item in sub]

    dt = time.time() - t0
    print(f"网格扫描耗时: {dt:.1f}s")
    all_results.sort(key=lambda x: x[0])
    best_params = all_results[0][1:]
    return best_params, all_results

# ===================================================================
#   反演类
# ===================================================================
class MovingTargetInversionV9:
    def __init__(self, x_target, obs_re, phi_ref=0.0,
                 side=COIL_SIDE, Nturns=N_TURNS, I=I_CURRENT, freq=FREQ,
                 length=TARGET_LENGTH, radius=TARGET_RADIUS,
                 sensor_pos=None, noise_floor=0.5, N_SEG=9):
        self.x_target    = np.asarray(x_target, float)
        self.obs_re      = np.asarray(obs_re,    float)
        self.phi_ref     = phi_ref
        self.side        = side
        self.NI          = Nturns * I
        self.freq        = freq
        self.length      = length
        self.radius      = radius
        self.sensor_pos  = np.asarray(sensor_pos or SENSOR_POS, float)
        self.noise_floor = noise_floor
        self.N_SEG       = N_SEG
        self.M           = len(x_target)

        self.pnames = ['y0','z0','theta','phi_axis','log10σ','mur','log10_k']
        self.nparam = 7
        self.mask   = [True]*7
        self.fixed  = np.array([0., -1., np.pi/2, np.pi/2, 6., 80., 0.])
        self.d_obs  = self.obs_re.ravel()
        self.history= {'iter':[],'rms':[],'params':[]}

    def set_mask(self,  m): self.mask  = list(m)
    def set_fixed(self, v): self.fixed = np.asarray(v, float)

    def _to_full(self, p_inv):
        pf = self.fixed.copy(); j = 0
        for i in range(self.nparam):
            if self.mask[i]: pf[i] = p_inv[j]; j += 1
        return pf

    def _to_inv(self, pf):
        return np.array([pf[i] for i in range(self.nparam) if self.mask[i]])

    def get_bounds(self):
        all_b = [(-3.,3.), (-5.,-0.1), (0.01,np.pi-0.01),
                 (0.,2*np.pi), (2.,8.), (1.,500.), (-4.,4.)]
        lb = [all_b[i][0] for i in range(7) if self.mask[i]]
        ub = [all_b[i][1] for i in range(7) if self.mask[i]]
        return lb, ub

    def forward(self, pf):
        y0,z0,theta,phi_ax,lgsig,mur,lgk = pf
        sigma = 10.**lgsig;  k = 10.**lgk
        axis  = np.array([np.sin(theta)*np.cos(phi_ax), np.sin(theta)*np.sin(phi_ax), np.cos(theta)])
        Bs = forward_vec(self.x_target, y0, z0, sigma, mur, axis,
                         self.phi_ref, self.freq, self.length, self.radius,
                         side=self.side, NI=self.NI, sensor=self.sensor_pos, N_SEG=self.N_SEG)
        return Bs * k

    def residual(self, p_inv):
        pf = self._to_full(p_inv)
        try:
            d_pred = self.forward(pf).ravel()
        except Exception:
            return np.ones_like(self.d_obs) * 1e10
        w   = np.maximum(np.abs(self.d_obs), self.noise_floor)
        res = (d_pred - self.d_obs) / w
        rms = np.sqrt(np.mean(res**2))
        self.history['iter'].append(len(self.history['iter']))
        self.history['rms'].append(rms)
        self.history['params'].append(pf.copy())
        return res

    def objective(self, p_inv):
        return np.sum(self.residual(p_inv)**2)

    def invert_lm(self, p0_full, max_iter=600, ftol=1e-14, xtol=1e-14):
        print("="*60+"\n  LM 精细反演\n"+"="*60)
        self.set_fixed(p0_full)
        p0 = self._to_inv(p0_full)
        lb, ub = self.get_bounds()
        self.history = {'iter':[],'rms':[],'params':[]}
        t0 = time.time()
        res = least_squares(self.residual, p0, bounds=(lb,ub), method='trf',
                            max_nfev=max_iter*sum(self.mask), ftol=ftol, xtol=xtol, gtol=1e-14, verbose=2)
        dt = time.time()-t0
        popt = self._to_full(res.x)
        print(f"耗时:{dt:.1f}s | cost={res.cost:.4e}")
        return popt, res

    def invert_de(self, p0_full=None, maxiter=300, popsize=20, seed=42, ds=2):
        print("="*60+"\n  差分进化\n"+"="*60)
        if p0_full is not None: self.set_fixed(p0_full)
        lb, ub = self.get_bounds()
        idx = np.arange(0, self.M, ds)
        xd  = self.x_target[idx]
        od  = self.obs_re[idx].ravel()

        freq_     = self.freq
        length_   = self.length
        radius_   = self.radius
        side_     = self.side
        NI_       = self.NI
        sensor_   = self.sensor_pos
        phi_ref_  = self.phi_ref
        fixed_    = self.fixed.copy()
        mask_     = list(self.mask)
        nparam_   = self.nparam
        nf_       = self.noise_floor
        N_SEG_    = self.N_SEG

        def obj(p_inv):
            pf = fixed_.copy(); j = 0
            for i in range(nparam_):
                if mask_[i]: pf[i] = p_inv[j]; j += 1
            y0,z0,theta,phi_ax,lgsig,mur,lgk = pf
            sigma=10.**lgsig; k=10.**lgk
            axis=np.array([np.sin(theta)*np.cos(phi_ax), np.sin(theta)*np.sin(phi_ax), np.cos(theta)])
            pred = forward_vec(xd, y0, z0, sigma, mur, axis, phi_ref_,
                               freq_, length_, radius_, side=side_, NI=NI_, sensor=sensor_, N_SEG=N_SEG_).ravel() * k
            w  = np.maximum(np.abs(od), nf_)
            return np.sum(((pred-od)/w)**2)

        t0 = time.time()
        res = differential_evolution(obj, list(zip(lb,ub)), maxiter=maxiter, popsize=popsize, tol=1e-10, seed=seed, disp=True, polish=True, workers=1)
        dt = time.time()-t0
        popt = self._to_full(res.x)
        print(f"耗时:{dt:.1f}s | fun={res.fun:.4e}")
        return popt, res

    def invert_two_stage(self, p0_full, de_iter=120, de_pop=20, lm_iter=600, de_ds=2):
        print("★"*60+"\n  两阶段反演 DE→LM\n"+"★"*60)
        p_de,_ = self.invert_de(p0_full, maxiter=de_iter, popsize=de_pop, ds=de_ds)
        popt,res = self.invert_lm(p_de, max_iter=lm_iter)
        return popt, res

    def print_results(self, popt):
        y0,z0,theta,phi_a,lgsig,mur,lgk = popt
        print("\n"+"="*60+"\n        反 演 结 果\n"+"="*60)
        print(f"  深度: {abs(z0):.3f} m")
        print(f"  电导率: {10**lgsig:.2e} S/m")
        print(f"  磁导率: {mur:.1f}")
        print("="*60)


# ===================================================================
#                           绘 图 函 数
# ===================================================================
def plot_raw_data(dc, t, fs, filename):
    """绘制原始数据图"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    titles = ['X轴 (探测线圈)', 'Y轴 (探测线圈)', 'Z轴 (探测线圈)']
    for i, ax in enumerate(axes):
        ax.plot(t, dc[:, i], 'b-', linewidth=0.5)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('电压 (V)')
        ax.set_title(titles[i])
        ax.grid(True, alpha=0.3)
        ax.set_xlim([t[0], t[-1]])
    
    plt.suptitle(f'原始数据 - {filename}', fontsize=14)
    plt.tight_layout()
    return fig

def plot_raw_data_fft(dc, fs, filename):
    """绘制原始数据频谱图"""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    titles = ['X轴频谱', 'Y轴频谱', 'Z轴频谱']
    
    N = len(dc)
    freq = np.fft.rfftfreq(N, 1/fs)
    
    for i, ax in enumerate(axes):
        fft_data = np.fft.rfft(dc[:, i])
        amp = np.abs(fft_data) * 2 / N
        ax.semilogy(freq, amp, 'b-', linewidth=0.5)
        ax.set_xlabel('频率 (Hz)')
        ax.set_ylabel('幅值 (V)')
        ax.set_title(titles[i])
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 5000])
        ax.axvline(x=2068, color='r', linestyle='--', label='参考频率 2068 Hz')
        ax.legend()
    
    plt.suptitle(f'原始数据频谱 - {filename}', fontsize=14)
    plt.tight_layout()
    return fig

def plot_lockin_results(data_re, data_im, t_axis, filename):
    """绘制锁相解调结果"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    titles = ['Bx (nT)', 'By (nT)', 'Bz (nT)']
    
    # 实部
    for i in range(3):
        axes[0, i].plot(t_axis, data_re[:, i], 'b-', linewidth=1)
        axes[0, i].set_xlabel('时间 (s)')
        axes[0, i].set_ylabel('实部 (nT)')
        axes[0, i].set_title(f'实部 - {titles[i]}')
        axes[0, i].grid(True, alpha=0.3)
    
    # 虚部
    for i in range(3):
        axes[1, i].plot(t_axis, data_im[:, i], 'r-', linewidth=1)
        axes[1, i].set_xlabel('时间 (s)')
        axes[1, i].set_ylabel('虚部 (nT)')
        axes[1, i].set_title(f'虚部 - {titles[i]}')
        axes[1, i].grid(True, alpha=0.3)
    
    plt.suptitle(f'锁相解调信号 - {filename}', fontsize=14)
    plt.tight_layout()
    return fig

def plot_velocity_estimation(data_re, t_axis, v_est, t_peak):
    """绘制速度估计图"""
    amp = np.sqrt(np.sum(data_re**2, axis=1))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(t_axis, amp, 'b-', linewidth=1.5, label='合成幅值')
    ax.axvline(x=t_peak, color='r', linestyle='--', label=f'峰值时刻 t={t_peak:.3f}s')
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('合成幅值 (nT)')
    ax.set_title(f'速度估计: v={v_est:.4f} m/s' if v_est else '速度估计')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 标记半高宽
    half_max = np.max(amp) / 2
    ax.axhline(y=half_max, color='g', linestyle=':', label=f'半高宽 = {half_max:.1f} nT')
    ax.legend()
    
    plt.tight_layout()
    return fig

def plot_inversion_fit(inv, popt, x_ds, re_ds, t_axis_ds=None):
    """绘制反演拟合结果"""
    pred = inv.forward(popt)
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    titles = ['Bx (nT)', 'By (nT)', 'Bz (nT)']
    colors = ['blue', 'red', 'green']
    
    if t_axis_ds is None:
        t_axis_ds = np.arange(len(x_ds))
        xlabel = '数据点索引'
    else:
        xlabel = '时间 (s)'
    
    for i, ax in enumerate(axes):
        ax.plot(t_axis_ds, re_ds[:, i], 'o', markersize=3, color=colors[i], 
                alpha=0.6, label='观测数据')
        ax.plot(t_axis_ds, pred[:, i], '-', linewidth=1.5, color=colors[i], 
                label='反演拟合')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('磁场 (nT)')
        ax.set_title(titles[i])
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 计算拟合优度
    residuals = pred - re_ds
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((re_ds - np.mean(re_ds, axis=0))**2)
    r2 = 1 - ss_res / ss_tot
    overall_r2 = np.mean(r2)
    
    plt.suptitle(f'反演拟合结果 (R² = {overall_r2:.4f})', fontsize=14)
    plt.tight_layout()
    return fig

def plot_residuals(inv, popt, x_ds, re_ds, t_axis_ds=None):
    """绘制残差图"""
    pred = inv.forward(popt)
    residuals = pred - re_ds
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    titles = ['Bx 残差', 'By 残差', 'Bz 残差']
    
    if t_axis_ds is None:
        t_axis_ds = np.arange(len(x_ds))
        xlabel = '数据点索引'
    else:
        xlabel = '时间 (s)'
    
    for i, ax in enumerate(axes):
        ax.plot(t_axis_ds, residuals[:, i], 'b-', linewidth=0.8)
        ax.axhline(y=0, color='r', linestyle='--', linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('残差 (nT)')
        ax.set_title(titles[i])
        ax.grid(True, alpha=0.3)
        
        # 添加残差统计信息
        rms = np.sqrt(np.mean(residuals[:, i]**2))
        ax.text(0.02, 0.95, f'RMS = {rms:.3f} nT', transform=ax.transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('拟合残差', fontsize=20)
    plt.tight_layout()
    return fig

def plot_iteration_history(inv):
    """绘制反演迭代历史"""
    if len(inv.history['iter']) == 0:
        print("无迭代历史数据")
        return None
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # RMS 历史
    axes[0].semilogy(inv.history['iter'], inv.history['rms'], 'b-', linewidth=1.5)
    axes[0].set_xlabel('迭代次数')
    axes[0].set_ylabel('RMS 误差')
    axes[0].set_title('收敛曲线')
    axes[0].grid(True, alpha=0.3)
    
    # 参数历史
    params_history = np.array(inv.history['params'])
    n_params = params_history.shape[1]
    param_names = inv.pnames
    
    for i in range(min(n_params, 7)):  # 最多显示7个参数
        axes[1].semilogy(inv.history['iter'], np.abs(params_history[:, i]), 
                         '-', linewidth=1, label=param_names[i])
    axes[1].set_xlabel('迭代次数')
    axes[1].set_ylabel('参数值')
    axes[1].set_title('参数演化历史')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='best', fontsize=16)
    
    plt.suptitle('反演迭代历史', fontsize=20)
    plt.tight_layout()
    return fig

def plot_comparison_3d(pred, obs, title="观测 vs 预测"):
    """绘制3D分量对比图"""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(obs[:, 0], obs[:, 1], obs[:, 2], c='blue',linewidth=1.5,  marker='o', s=20, 
               alpha=0.6, label='观测数据')
    ax.scatter(pred[:, 0], pred[:, 1], pred[:, 2], c='red',linewidth=1.5,  marker='^', s=20, 
               alpha=0.6, label='预测数据')
    
    ax.set_xlabel('Bx (nT)', fontsize=20)
    ax.set_ylabel('By (nT)', fontsize=20)
    ax.set_zlabel('Bz (nT)', fontsize=20)
    ax.tick_params(labelsize=18)
    ax.set_title(title)
    ax.legend(fontsize=18)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_all_figures(data_re, data_im, t_axis, x_ds, re_ds, inv, popt, 
                     raw_dc=None, fs=None, filename="data", t_axis_ds=None):
    """绘制所有图表"""
    # 创建图形保存目录
    save_dir = "figures"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 1. 锁相信号
    fig1 = plot_lockin_results(data_re, data_im, t_axis, filename)
    fig1.savefig(os.path.join(save_dir, f"{filename}_lockin.png"), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    # 2. 速度估计（如果有）
    v_est, t_peak = estimate_velocity_and_peak(data_re, t_axis, 1.0)
    if v_est is not None:
        fig2 = plot_velocity_estimation(data_re, t_axis, v_est, t_peak)
        fig2.savefig(os.path.join(save_dir, f"{filename}_velocity.png"), dpi=150, bbox_inches='tight')
        plt.close(fig2)
    
    # 3. 反演拟合
    fig3 = plot_inversion_fit(inv, popt, x_ds, re_ds, t_axis_ds)
    fig3.savefig(os.path.join(save_dir, f"{filename}_inversion_fit.png"), dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    # 4. 残差
    fig4 = plot_residuals(inv, popt, x_ds, re_ds, t_axis_ds)
    fig4.savefig(os.path.join(save_dir, f"{filename}_residuals.png"), dpi=150, bbox_inches='tight')
    plt.close(fig4)
    
    # 5. 迭代历史
    fig5 = plot_iteration_history(inv)
    if fig5:
        fig5.savefig(os.path.join(save_dir, f"{filename}_history.png"), dpi=150, bbox_inches='tight')
        plt.close(fig5)
    
    # 6. 3D对比
    pred = inv.forward(popt)
    fig6 = plot_comparison_3d(pred, re_ds, f"观测 vs 预测 - {filename}")
    fig6.savefig(os.path.join(save_dir, f"{filename}_3d_comparison.png"), dpi=150, bbox_inches='tight')
    plt.close(fig6)
    
    print(f"\n图表已保存到目录: {save_dir}/")


# ===================================================================
#                           主 程 序
# ===================================================================
if __name__ == "__main__":
    np.random.seed(42)

    DATA_FILE        = '8.txt'
    SEN              = 10
    TARGET_VELOCITY  = None
    DEPTH_GUESS      = 1.0
    INVERSION_MODE   = 3
    SIGNAL_RANGE_SEC = None
    N_DS             = 150
    N_SEG            = 9

    # ==================== 加载数据 ====================
    print("="*60+"\n  Step 1: 读取数据\n"+"="*60)
    try:
        data_re, data_im, t_axis = load_and_process(DATA_FILE, sen=SEN)
        use_real_data = True
    except FileNotFoundError:
        print(f"[未找到{DATA_FILE}，使用模拟数据]")
        t_axis = np.linspace(0, 20, 1000)
        v_sim=0.25; z_sim=-1.0
        x_sim=v_sim*(t_axis-10.)+SENSOR_X
        ax_sim=np.array([1.,0.,0.])
        B_sim = forward_vec(x_sim, 0., z_sim, 3e6, 80., ax_sim, np.pi/4, N_SEG=9)
        data_re = B_sim + np.random.randn(*B_sim.shape)*np.max(np.abs(B_sim))*0.02
        data_im = np.zeros_like(data_re)
        use_real_data = False
    
    # 绘制锁相信号图
    fig_lockin = plot_lockin_results(data_re, data_im, t_axis, DATA_FILE)
    plt.show()
    
    if SIGNAL_RANGE_SEC is not None:
        t0s,t1s=SIGNAL_RANGE_SEC
        mk=(t_axis>=t0s)&(t_axis<=t1s)
        t_axis=t_axis[mk]; data_re=data_re[mk]; data_im=data_im[mk]

    # ==================== 速度估计 ====================
    print("\n"+"="*60+"\n  Step 3: 速度估计\n"+"="*60)
    v_est, t_peak = estimate_velocity_and_peak(data_re, t_axis, DEPTH_GUESS)
    if TARGET_VELOCITY is None:
        TARGET_VELOCITY = v_est if v_est is not None else 0.3
    print(f"  → 使用速度: {TARGET_VELOCITY:.4f} m/s")
    
    # 绘制速度估计图
    fig_vel = plot_velocity_estimation(data_re, t_axis, v_est, t_peak)
    plt.show()

    # ==================== 准备反演数据 ====================
    x_target = TARGET_VELOCITY*(t_axis - t_peak) + SENSOR_X
    step  = max(1, len(x_target)//N_DS)
    x_ds  = x_target[::step]
    re_ds = data_re[::step]
    t_ds  = t_axis[::step]
    print(f"\n反演用点数: {len(x_ds)}")

    # ==================== 轴向诊断 ====================
    print("\n"+"="*60+"\n  Step 6: 轴向诊断\n"+"="*60)
    diagnose_axis(re_ds, x_ds, z0=-DEPTH_GUESS, phi_ref=0.0)

    # ==================== 网格扫描 ====================
    print("\n"+"="*60+"\n  Step 7: 网格扫描（并行）\n"+"="*60)
    depths_g  = [-0.5,-0.8,-1.0,-1.2,-1.5,-2.0]
    sigmas_g  = [1e5,1e6,3e6,1e7]
    murs_g    = [10,50,80,150]
    thetas_g  = [np.pi/4,np.pi/2,3*np.pi/4]
    phi_ax_g  = [0.,np.pi/4,np.pi/2,np.pi]

    (z0b,thb,phb,sigb,mrb,kb), _ = grid_scan(
        x_ds, re_ds, depths_g, sigmas_g, murs_g, thetas_g, phi_ax_g, phi_ref=0.0, N_SEG=N_SEG)

    # ==================== 相位估计 ====================
    print("\n"+"="*60+"\n  Step 8: 相位估计\n"+"="*60)
    ax_best = np.array([np.sin(thb)*np.cos(phb), np.sin(thb)*np.sin(phb), np.cos(thb)])
    phi_ref = estimate_phi_ref(re_ds, x_ds, z0=z0b, sigma=sigb, mur=mrb, axis=ax_best)

    print("\n用新phi_ref重新扫描...")
    (z0b,thb,phb,sigb,mrb,kb), _ = grid_scan(
        x_ds, re_ds, depths_g, sigmas_g, murs_g, thetas_g, phi_ax_g, phi_ref=phi_ref, N_SEG=N_SEG)

    # ==================== 初始模型 ====================
    print("\n"+"="*60+"\n  Step 9: 初始模型\n"+"="*60)
    if kb < 0:
        phi_ref = (phi_ref + np.pi) % (2*np.pi)
        kb = -kb

    p0 = np.array([0.0, z0b, thb, phb, np.log10(max(sigb,1.)), float(mrb), np.log10(max(abs(kb),1e-8))])
    inv = MovingTargetInversionV9(x_target=x_ds, obs_re=re_ds, phi_ref=phi_ref, N_SEG=N_SEG)
    inv.set_mask([True]*7)
    inv.set_fixed(p0)

    pred0  = inv.forward(p0)
    obs_pk = np.max(np.abs(re_ds))
    pr_pk  = np.max(np.abs(pred0))
    ratio  = obs_pk / (pr_pk + 1e-30)
    if ratio > 2 or ratio < 0.5:
        p0[6] += np.log10(ratio)
        inv.set_fixed(p0)

    # ==================== 反演 ====================
    print("\n"+"="*60+f"\n  Step 10: 反演（模式{INVERSION_MODE}）\n"+"="*60)
    if   INVERSION_MODE==1: popt,res=inv.invert_lm(p0)
    elif INVERSION_MODE==2: popt,res=inv.invert_de(p0,maxiter=300,popsize=20)
    elif INVERSION_MODE==3: popt,res=inv.invert_two_stage(p0,de_iter=120,de_pop=20,lm_iter=600)

    inv.print_results(popt)
    
    # ==================== 绘制反演结果图 ====================
    print("\n"+"="*60+"\n  Step 11: 绘制结果图\n"+"="*60)
    
    # 绘制拟合结果
    fig_fit = plot_inversion_fit(inv, popt, x_ds, re_ds, t_ds)
    plt.show()
    
    # 绘制残差
    fig_res = plot_residuals(inv, popt, x_ds, re_ds, t_ds)
    plt.show()
    
    # 绘制迭代历史
    fig_hist = plot_iteration_history(inv)
    if fig_hist:
        plt.show()
    
    # 绘制3D对比
    pred = inv.forward(popt)
    fig_3d = plot_comparison_3d(pred, re_ds, "观测 vs 预测")
    plt.show()
    
    # 保存所有图表
    plot_all_figures(data_re, data_im, t_axis, x_ds, re_ds, inv, popt, 
                     t_axis_ds=t_ds, filename=DATA_FILE.replace('.txt', ''))
    
    print("\n"+"="*60+"\n  完成\n"+"="*60)









#可用
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution, minimize_scalar
from scipy.signal import butter, filtfilt
import pandas as pd
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7

# ===================================================================
#                       实 验 几 何 常 量
# ===================================================================
COIL_SIDE     = 0.50
N_TURNS       = 80
I_CURRENT     = 5.0
FREQ          = 2068.0
SENSOR_X      = 1.55
SENSOR_POS    = np.array([SENSOR_X, 0., 0.])
TARGET_LENGTH = 0.37
TARGET_RADIUS = 0.07
NI_TOTAL      = N_TURNS * I_CURRENT

# ===================================================================
#   线圈磁场：向量化数值积分
# ===================================================================

def square_loop_B_vec(P, side=COIL_SIDE, NI=NI_TOTAL, nint=50):
    h = side / 2
    corners = [np.array([-h,-h,0.]), np.array([h,-h,0.]),
                np.array([h,h,0.]),  np.array([-h,h,0.])]
    B = np.zeros(3)
    k_arr = np.arange(nint) + 0.5
    for i in range(4):
        r1, r2 = corners[i], corners[(i+1)%4]
        dl = (r2-r1)/nint
        rp = r1[None,:] + k_arr[:,None]*dl[None,:]
        R  = P[None,:] - rp
        r  = np.linalg.norm(R, axis=1, keepdims=True)
        dB = mu0/(4*np.pi)*NI*np.cross(dl[None,:], R)/r**3
        B += dB.sum(axis=0)
    return B

def _validate_coil_field():
    def _ref(P, nint=2000):
        h = COIL_SIDE/2
        corners=[np.array([-h,-h,0.]),np.array([h,-h,0.]),
                 np.array([h,h,0.]),np.array([-h,h,0.])]
        B=np.zeros(3)
        for i in range(4):
            r1,r2=corners[i],corners[(i+1)%4]; dl=(r2-r1)/nint
            k_arr=np.arange(nint)+0.5
            rp=r1[None,:]+k_arr[:,None]*dl[None,:]
            R=P[None,:]-rp; r=np.linalg.norm(R,axis=1,keepdims=True)
            B+=(mu0/(4*np.pi)*NI_TOTAL*np.cross(dl[None,:],R)/r**3).sum(axis=0)
        return B
    ok=True
    for P in [np.array([1.55,0.,-1.0]),np.array([1.0,0.2,-0.8]),np.array([2.0,0.,-1.5])]:
        Ba=square_loop_B_vec(P); Bn=_ref(P)
        err=np.linalg.norm(Ba-Bn)/(np.linalg.norm(Bn)+1e-30)*100
        if err>0.1: print(f"  [警告] 线圈场误差{err:.3f}% at {P}"); ok=False
    if ok: print("  [✓] 线圈场验证通过（误差<0.1%）")

print("验证线圈场...")
_validate_coil_field()

# ===================================================================
#   正 演 核 心：分布偶极子模型
# ===================================================================

def unit_vec(v):
    n = np.linalg.norm(v)
    return v/n if n>1e-12 else v

def demag(length, radius):
    a,b = length/2, radius
    if a<=b: return 1/3,1/3
    e  = np.sqrt(1-(b/a)**2)
    Np = (1-e**2)/(2*e**3)*(np.log((1+e)/(1-e))-2*e)
    return Np,(1-Np)/2

def polarizability_scalar(freq, sigma, mur, seg_length, radius):
    omega = 2*np.pi*freq
    vol   = np.pi*radius**2*seg_length
    Np,Nt = demag(seg_length, radius)
    chi = mur-1
    cp  = chi/(1+Np*chi);  ct = chi/(1+Nt*chi)
    tp  = mu0*sigma*radius**2/8
    tt  = mu0*sigma*radius**2/16
    ap  = vol*(cp+1j*omega*tp)
    at  = vol*(ct+1j*omega*tt)
    return ap, at

def forward_distributed_vec(x_targets, y0, z0, sigma, mur, axis, phi_ref,
                              freq=FREQ, length=TARGET_LENGTH, radius=TARGET_RADIUS,
                              side=COIL_SIDE, NI=NI_TOTAL, sensor=SENSOR_POS,
                              n_seg=12):
    """
    向量化分布偶极子正演。
    返回 (M,3) nT（已旋转phi_ref取实部）。
    """
    axis    = unit_vec(np.asarray(axis, float))
    M       = len(x_targets)
    seg_len = length/n_seg
    ap, at  = polarizability_scalar(freq, sigma, mur, seg_len, radius)
    uu      = np.outer(axis, axis)
    A       = at*np.eye(3) + (ap-at)*uu   # (3,3) complex

    offsets = np.linspace(-length/2, length/2, n_seg, endpoint=False)
    offsets += seg_len/2   # 子元素中点偏移 (n_seg,)
    d_seg   = np.outer(offsets, axis)   # (n_seg,3)

    B_all = np.zeros((M, 3), dtype=complex)

    for j in range(n_seg):
        dx, dy, dz = d_seg[j]
        x_seg = x_targets + dx
        y_seg = y0 + dy
        z_seg = z0 + dz

        Hp_j = np.zeros((M, 3))
        for i in range(M):
            Hp_j[i] = square_loop_B_vec(
                np.array([x_seg[i], y_seg, z_seg]), side=side, NI=NI)/mu0

        m_j  = Hp_j.astype(complex) @ A.T   # (M,3) complex

        tc   = np.column_stack([x_seg, np.full(M,y_seg), np.full(M,z_seg)])
        R    = sensor - tc                   # (M,3)
        r    = np.linalg.norm(R, axis=1)
        mR   = np.sum(m_j*R, axis=1)

        Bs_j = mu0/(4*np.pi)*(
            3*R*mR[:,None]/r[:,None]**5 - m_j/r[:,None]**3)
        B_all += Bs_j

    return (B_all * np.exp(1j*phi_ref)).real * 1e9   # (M,3) nT

# ===================================================================
#   数 据 读 取 & 预 处 理
# ===================================================================

def butter_lp(fc, fs, order=4):
    b,a = butter(order, fc/(fs/2), btype='low')
    return b,a

def lock_in(sig, fs, fref, b, a, skip_s=10, tail_s=6):
    N1=int(skip_s*fs); N2=int(tail_s*fs)
    sig=sig-np.mean(sig[:N1])
    t=np.arange(len(sig))/fs
    Ir=filtfilt(b,a, sig*np.cos(2*np.pi*fref*t))
    Qi=filtfilt(b,a, sig*np.sin(2*np.pi*fref*t))
    z=2*(Ir+1j*Qi)
    return z[N1:-N2] if len(z)>N1+N2 else z[N1:]

def detect_freq(sig, fs, f0):
    N=len(sig)
    fax=(np.arange(N)-N//2)*(fs/N)
    sp=np.abs(np.fft.fftshift(np.fft.fft(sig))*2/N)
    i0=np.argmin(np.abs(fax-f0))
    rng=np.arange(max(0,i0-int(5*fs)), min(N,i0+int(5*fs)+1))
    return fax[rng[np.argmax(sp[rng])]]

def remove_baseline_robust(sig, x_coord, far_frac=0.25):
    """
    【改进】用信号两端 far_frac 比例的点拟合一条直线作为基线，
    比简单取首尾均值对有漂移的数据更鲁棒。
    同时去除线性趋势（处理目标经过期间的缓慢漂移）。
    """
    N    = len(sig)
    n_far = max(10, int(N * far_frac))
    # 取首尾各 far_frac 的点
    idx_far = np.concatenate([np.arange(n_far), np.arange(N-n_far, N)])
    x_far   = x_coord[idx_far]
    s_far   = sig[idx_far]
    # 拟合一阶多项式（线性基线）
    coeffs  = np.polyfit(x_far, s_far, 1)
    baseline = np.polyval(coeffs, x_coord)
    return sig - baseline, baseline

def load_and_process(filename, fs=25000, f0=2068, sen=10,
                     start_cut=1.0, skip_s=10, tail_s=6):
    calib = sen/1e5
    raw   = pd.read_csv(filename, header=None, sep=r'\s+').values
    dc    = raw[:,1:4]/calib
    N=len(dc); t=np.arange(N)/fs
    print(f"数据: {N}点, {N/fs:.1f}s")

    fig,axs=plt.subplots(3,1,figsize=(13,8))
    for i,nm in enumerate(['X','Y','Z']):
        axs[i].plot(t, dc[:,i], lw=0.8)
        axs[i].set_title(f'{nm}轴原始信号',fontsize=14)
        axs[i].set_ylabel('B(nT)',fontsize=12); axs[i].grid(True)
    axs[2].set_xlabel('Time(s)',fontsize=12)
    plt.tight_layout(); plt.show()

    b,a  = butter_lp(3, fs)
    skip = int(start_cut*fs)
    re_list, im_list, t_out = [], [], None

    for ch in range(3):
        fref = detect_freq(dc[:,ch], fs, f0)
        print(f"  第{ch+1}轴检测频率: {fref:.2f}Hz")
        z = lock_in(dc[skip:,ch], fs, fref, b, a, skip_s, tail_s)
        re_list.append(z.real.copy())
        im_list.append(z.imag.copy())
        if ch==0:
            n0    = skip+int(skip_s*fs)
            t_out = t[n0:n0+len(z.real)] - t[int(skip_s*fs)]

    M       = min(len(r) for r in re_list)
    data_re = np.column_stack([r[:M] for r in re_list])
    data_im = np.column_stack([r[:M] for r in im_list])
    t_out   = t_out[:M]

    # ── 用时间轴做线性基线去除（各轴独立）
    print("  [基线去除] 对锁相输出各轴做线性基线拟合...")
    for ch in range(3):
        data_re[:,ch], bl = remove_baseline_robust(data_re[:,ch], t_out)
        print(f"    {['X','Y','Z'][ch]}轴基线斜率={bl[-1]-bl[0]:.3f}nT/总时长")

    fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True)
    for i,nm in enumerate(['X','Y','Z']):
        c=['r','g','b'][i]
        axs[i].plot(t_out, data_re[:,i], c, lw=2,  label='同相(基线已去)')
        axs[i].plot(t_out, data_im[:,i], c, lw=1.2, ls='--', alpha=0.6, label='正交')
        axs[i].set_ylabel(f'{nm}(nT)',fontsize=13)
        axs[i].legend(fontsize=11); axs[i].grid(True)
    axs[0].set_title('锁相输出（线性基线已去除）',fontsize=15)
    axs[2].set_xlabel('Time(s)',fontsize=12)
    plt.tight_layout(); plt.show()

    return data_re, data_im, t_out

# ===================================================================
#   速 度 & 峰 值 时 刻 估 计
# ===================================================================

def estimate_velocity_and_peak(data_re, t_axis, depth_guess=1.0):
    amp  = np.sqrt(np.sum(data_re**2, axis=1))
    pi   = np.argmax(amp)
    pv   = amp[pi]; half=pv/2; t_pk=t_axis[pi]
    left  = np.where(amp[:pi]<half)[0]
    right = np.where(amp[pi:]<half)[0]
    if len(left)==0 or len(right)==0:
        print("  无法估计速度，使用默认值")
        return None, t_pk
    fwhm  = t_axis[pi+right[0]] - t_axis[left[-1]]
    v_est = 1.155*depth_guess/fwhm
    print(f"  合矢量峰值={pv:.2f}nT，FWHM={fwhm:.3f}s")
    print(f"  假设深度={depth_guess}m → 估计速度={v_est:.4f}m/s")
    print(f"  峰值时刻 t_peak={t_pk:.3f}s")
    for i,nm in enumerate(['Bx','By','Bz']):
        print(f"    {nm} 峰值={np.max(np.abs(data_re[:,i])):.2f}nT")
    return v_est, t_pk

# ===================================================================
#   轴 向 诊 断
# ===================================================================

def diagnose_axis(data_re, x_target, z0=-1.0, phi_ref=0.0):
    print("\n[轴向诊断] 观测峰值比 vs 各轴向理论值（分布偶极子）")
    obs_pk=[np.max(np.abs(data_re[:,i])) for i in range(3)]
    print(f"  观测: Bx={obs_pk[0]:.2f}  By={obs_pk[1]:.2f}  Bz={obs_pk[2]:.2f} nT")
    test_axes={
        'x轴(θ=90°,φ=0°)':   np.array([1.,0.,0.]),
        'y轴(θ=90°,φ=90°)':  np.array([0.,1.,0.]),
        'z轴(θ=0°)':          np.array([0.,0.,1.]),
        '45°xz(θ=45°,φ=0°)': np.array([1.,0.,1.])/np.sqrt(2),
        '45°yz(θ=45°,φ=90°)':np.array([0.,1.,1.])/np.sqrt(2),
        '45°xy(θ=90°,φ=45°)':np.array([1.,1.,0.])/np.sqrt(2),
    }
    best_rms=np.inf; best_name=""
    obs_flat=data_re.ravel()
    for name,ax in test_axes.items():
        pred=forward_distributed_vec(x_target,0.,z0,3e6,80,ax,phi_ref)
        pf=pred.ravel(); pp=np.dot(pf,pf)
        if pp<1e-30: continue
        k=np.dot(pf,obs_flat)/pp
        rms=np.sqrt(np.mean((pf*k-obs_flat)**2))
        pk=[np.max(np.abs(pred[:,i])) for i in range(3)]
        flag=""
        if rms<best_rms: best_rms=rms; best_name=name; flag=" ◄ 最佳"
        print(f"  {name}: Bx={pk[0]:.1f} By={pk[1]:.1f} Bz={pk[2]:.1f} nT  RMS={rms:.2f}nT{flag}")
    print(f"  → 推断轴向: {best_name}")
    return best_name

# ===================================================================
#   相 位 估 计
# ===================================================================

def estimate_phi_ref(obs_re, x_target, z0=-1.0, sigma=3e6, mur=80, axis=None):
    if axis is None: axis=np.array([0.,1.,0.])
    obs_flat=obs_re.ravel(); obs_scale=np.std(obs_flat)+1e-30

    def cost(phi):
        pred=forward_distributed_vec(x_target,0.,z0,sigma,mur,axis,phi).ravel()
        pp=np.dot(pred,pred)
        if pp<1e-30: return 1e10
        k=np.dot(pred,obs_flat)/pp
        return np.sum((pred*k-obs_flat)**2)/obs_scale**2

    phis=np.linspace(0,2*np.pi,720)
    costs=np.array([cost(p) for p in phis])
    phi0=phis[np.argmin(costs)]
    res=minimize_scalar(cost, bounds=(phi0-0.15,phi0+0.15), method='bounded')
    phi_opt=res.x%(2*np.pi)
    print(f"  最优参考相位: φ={np.degrees(phi_opt):.1f}°")

    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(np.degrees(phis), costs,'b-',lw=1.5)
    ax.axvline(np.degrees(phi_opt),color='r',ls='--',lw=2,label=f'最优φ={np.degrees(phi_opt):.1f}°')
    ax.set_xlabel('φ(°)',fontsize=14); ax.set_ylabel('残差',fontsize=14)
    ax.set_title('相位扫描',fontsize=15); ax.legend(); ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.show()
    return phi_opt

# ===================================================================
#   网 格 扫 描
# ===================================================================

def grid_scan(x_target, obs_re, depths, sigmas, murs, thetas, phi_axes,
              phi_ref=0.0, top_n=5):
    total=len(depths)*len(sigmas)*len(murs)*len(thetas)*len(phi_axes)
    print(f"\n网格扫描 共{total}组（分布偶极子）...")
    best_rms=np.inf; best_params=None
    obs_flat=obs_re.ravel(); obs_scale=np.std(obs_flat)+1e-30
    results=[]

    for z0 in depths:
        for theta in thetas:
            for phi_ax in phi_axes:
                axis=np.array([np.sin(theta)*np.cos(phi_ax),
                               np.sin(theta)*np.sin(phi_ax),
                               np.cos(theta)])
                for sig in sigmas:
                    for mr in murs:
                        pred=forward_distributed_vec(
                            x_target,0.,z0,sig,mr,axis,phi_ref)
                        pf=pred.ravel(); pp=np.dot(pf,pf)
                        if pp<1e-30: continue
                        k=np.dot(pf,obs_flat)/pp
                        rms=np.sqrt(np.mean((pf*k-obs_flat)**2))/obs_scale
                        results.append((rms,z0,theta,phi_ax,sig,mr,k))
                        if rms<best_rms: best_rms=rms; best_params=(z0,theta,phi_ax,sig,mr,k)

    results.sort(key=lambda x: x[0])
    print(f"\nTop{top_n}:")
    print(f"  {'RMS':>7} {'z0':>6} {'θ°':>7} {'φ°':>7} {'σ':>10} {'μr':>5} {'k':>10}")
    for r in results[:top_n]:
        print(f"  {r[0]:7.4f} {r[1]:6.2f} {np.degrees(r[2]):7.1f} "
              f"{np.degrees(r[3]):7.1f} {r[4]:10.2e} {r[5]:5.0f} {r[6]:10.4f}")
    return best_params, results

# ===================================================================
#   移 动 目 标 反 演 类 V9
#
#   主要改进（针对图中拟合差的问题）：
#   1. 参数增加 3 个 DC 偏置（每轴独立），直接在反演中拟合并去除基线
#   2. 残差权重改为信号幅度自适应（峰值附近权重高，远端低）
#   3. 相位参数纳入反演（不再预固定）
#   4. 改进 k 初始化：用峰值比而非全局比
#   5. 支持 y0 非零（目标横向偏移）
# ===================================================================

class MovingTargetInversionV9:
    """
    参数（10维）:
      [y0, z0, theta, phi_axis, log10σ, mur, log10_k, phi_ref, dc_x, dc_y, dc_z]

    dc_x/y/z: 各轴残余直流偏置（nT），在正演后加上再与观测比较。
    phi_ref:  参考相位纳入反演，不再预固定。
    """
    N_SEG = 12

    def __init__(self, x_target, obs_re, phi_ref_init=0.0,
                 side=COIL_SIDE, Nturns=N_TURNS, I=I_CURRENT, freq=FREQ,
                 length=TARGET_LENGTH, radius=TARGET_RADIUS,
                 sensor_pos=None, noise_floor=0.3):
        self.x_target   = np.asarray(x_target, float)
        self.obs_re     = np.asarray(obs_re,    float)
        self.side       = side
        self.NI         = Nturns*I
        self.freq       = freq
        self.length     = length
        self.radius     = radius
        self.sensor_pos = np.asarray(sensor_pos or SENSOR_POS, float)
        self.noise_floor= noise_floor
        self.M          = len(x_target)

        # 参数名、个数
        self.pnames = ['y0','z0','theta','phi_axis',
                       'log10σ','mur','log10_k','phi_ref',
                       'dc_x','dc_y','dc_z']
        self.nparam = 11
        self.mask   = [True]*11
        self.fixed  = np.array([0.,-1.,np.pi/2,np.pi/2,
                                 6.,80.,0.,phi_ref_init,
                                 0.,0.,0.])
        self.d_obs  = self.obs_re.ravel()
        self.history= {'iter':[],'rms':[],'params':[]}

        # 自适应权重：峰值附近高权重，远端低权重
        amp = np.sqrt(np.sum(self.obs_re**2, axis=1))   # (M,)
        amp_max = np.max(amp)+1e-30
        # 权重 = max(归一化幅度, noise_floor/amp_max)，按轴复制
        w_1d = np.maximum(amp/amp_max, noise_floor/amp_max)
        self._weight = np.repeat(w_1d, 3)   # (3M,)

    def set_mask(self,  m): self.mask  = list(m)
    def set_fixed(self, v): self.fixed = np.asarray(v, float)

    def _to_full(self, p_inv):
        pf=self.fixed.copy(); j=0
        for i in range(self.nparam):
            if self.mask[i]: pf[i]=p_inv[j]; j+=1
        return pf

    def _to_inv(self, pf):
        return np.array([pf[i] for i in range(self.nparam) if self.mask[i]])

    def get_bounds(self):
        all_b=[
            (-3.,  3.),          # y0
            (-5., -0.1),         # z0
            (0.01, np.pi-0.01),  # theta
            (0.,   2*np.pi),     # phi_axis
            (2.,   8.),          # log10σ
            (1.,   500.),        # mur
            (-4.,  4.),          # log10_k
            (0.,   2*np.pi),     # phi_ref
            (-20., 20.),         # dc_x
            (-20., 20.),         # dc_y
            (-20., 20.),         # dc_z
        ]
        lb=[all_b[i][0] for i in range(self.nparam) if self.mask[i]]
        ub=[all_b[i][1] for i in range(self.nparam) if self.mask[i]]
        return lb, ub

    def forward(self, pf):
        """返回 (M,3) nT，含 k 和 DC 偏置"""
        y0,z0,theta,phi_ax,lgsig,mur,lgk,phi_ref,dc_x,dc_y,dc_z = pf
        sigma=10.**lgsig; k=10.**lgk
        axis=np.array([np.sin(theta)*np.cos(phi_ax),
                        np.sin(theta)*np.sin(phi_ax),
                        np.cos(theta)])
        Bs = forward_distributed_vec(
            self.x_target, y0, z0, sigma, mur, axis, phi_ref,
            freq=self.freq, length=self.length, radius=self.radius,
            side=self.side, NI=self.NI, sensor=self.sensor_pos,
            n_seg=self.N_SEG)
        Bs *= k
        # 加 DC 偏置（拟合残余基线）
        Bs[:,0] += dc_x
        Bs[:,1] += dc_y
        Bs[:,2] += dc_z
        return Bs

    def residual(self, p_inv):
        pf=self._to_full(p_inv)
        try:
            d_pred=self.forward(pf).ravel()
        except Exception:
            return np.ones_like(self.d_obs)*1e10
        # 自适应幅度加权残差
        res=(d_pred-self.d_obs)*self._weight
        rms=np.sqrt(np.mean(res**2))
        self.history['iter'].append(len(self.history['iter']))
        self.history['rms'].append(rms)
        self.history['params'].append(pf.copy())
        return res

    def objective(self, p_inv):
        return np.sum(self.residual(p_inv)**2)

    def invert_lm(self, p0_full, max_iter=800, ftol=1e-14, xtol=1e-14):
        print("="*60+"\n  LM 精细反演（V9）\n"+"="*60)
        self.set_fixed(p0_full)
        p0=self._to_inv(p0_full)
        lb,ub=self.get_bounds()
        self.history={'iter':[],'rms':[],'params':[]}
        t0=time.time()
        res=least_squares(self.residual, p0, bounds=(lb,ub), method='trf',
                          max_nfev=max_iter*sum(self.mask),
                          ftol=ftol, xtol=xtol, gtol=1e-14, verbose=2)
        dt=time.time()-t0
        popt=self._to_full(res.x)
        print(f"耗时:{dt:.1f}s | cost={res.cost:.4e}")
        return popt, res

    def invert_de(self, p0_full=None, maxiter=300, popsize=20, seed=42, ds=2):
        print("="*60+"\n  差分进化 全局搜索（V9）\n"+"="*60)
        if p0_full is not None: self.set_fixed(p0_full)
        lb,ub=self.get_bounds()
        idx=np.arange(0,self.M,ds)
        xd=self.x_target[idx]; od=self.obs_re[idx].ravel()
        wd=self._weight.reshape(self.M,3)[idx].ravel()
        print(f"  DE降采样 {self.M}→{len(xd)}点")

        def obj(p_inv):
            pf=self._to_full(p_inv)
            y0,z0,theta,phi_ax,lgsig,mur,lgk,phi_ref,dc_x,dc_y,dc_z=pf
            sigma=10.**lgsig; k=10.**lgk
            axis=np.array([np.sin(theta)*np.cos(phi_ax),
                           np.sin(theta)*np.sin(phi_ax),np.cos(theta)])
            pred=forward_distributed_vec(
                xd,y0,z0,sigma,mur,axis,phi_ref,
                freq=self.freq,length=self.length,radius=self.radius,
                side=self.side,NI=self.NI,sensor=self.sensor_pos,
                n_seg=self.N_SEG).ravel()*k
            pred[0::3]+=dc_x; pred[1::3]+=dc_y; pred[2::3]+=dc_z
            r=(pred-od)*wd
            rms=np.sqrt(np.mean(r**2))
            self.history['iter'].append(len(self.history['iter']))
            self.history['rms'].append(rms)
            self.history['params'].append(pf.copy())
            return np.sum(r**2)

        self.history={'iter':[],'rms':[],'params':[]}
        t0=time.time()
        res=differential_evolution(obj, list(zip(lb,ub)),
                                   maxiter=maxiter,popsize=popsize,
                                   tol=1e-10,seed=seed,disp=True,
                                   polish=True,workers=1)
        dt=time.time()-t0
        popt=self._to_full(res.x)
        print(f"耗时:{dt:.1f}s | fun={res.fun:.4e}")
        return popt, res

    def invert_two_stage(self, p0_full, de_iter=150, de_pop=20,
                          lm_iter=800, de_ds=2):
        print("★"*60+"\n  两阶段反演 DE→LM（V9）\n"+"★"*60)
        p_de,_=self.invert_de(p0_full,maxiter=de_iter,popsize=de_pop,ds=de_ds)
        y0,z0,th,ph,ls,mr,lk,pr,dx,dy,dz=p_de
        print(f"\nDE: y0={y0:.3f} z0={z0:.3f} "
              f"θ={np.degrees(th):.1f}° φ={np.degrees(ph):.1f}° "
              f"σ=10^{ls:.2f} μr={mr:.1f} k=10^{lk:.3f} "
              f"φref={np.degrees(pr):.1f}° DC=[{dx:.2f},{dy:.2f},{dz:.2f}]nT")
        popt,res=self.invert_lm(p_de, max_iter=lm_iter)
        return popt, res

    def print_results(self, popt):
        y0,z0,theta,phi_a,lgsig,mur,lgk,phi_ref,dc_x,dc_y,dc_z=popt
        print("\n"+"="*60+"\n        反 演 结 果（V9 分布偶极子）\n"+"="*60)
        labels=['y0(m)','z0(m)','theta(°)','phi_axis(°)',
                'log10σ','μr','log10_k','phi_ref(°)','dc_x(nT)','dc_y(nT)','dc_z(nT)']
        vals=[y0,z0,np.degrees(theta),np.degrees(phi_a),
              lgsig,mur,lgk,np.degrees(phi_ref),dc_x,dc_y,dc_z]
        for i,(nm,v) in enumerate(zip(labels,vals)):
            tag="" if self.mask[i] else " [固定]"
            print(f"  {nm:<16}: {v:>12.4f}{tag}")
        print("-"*60)
        print(f"  深度       : {abs(z0):.4f} m")
        print(f"  电导率     : {10**lgsig:.3e} S/m")
        print(f"  相对磁导率 : {mur:.2f}")
        print(f"  比例因子k  : {10**lgk:.5f}")
        print(f"  参考相位   : {np.degrees(phi_ref):.2f}°")
        print(f"  DC偏置     : Bx={dc_x:.3f} By={dc_y:.3f} Bz={dc_z:.3f} nT")
        axis=np.array([np.sin(theta)*np.cos(phi_a),
                        np.sin(theta)*np.sin(phi_a),np.cos(theta)])
        print(f"  目标轴向   : [{axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f}]")
        print(f"  子元素数   : {self.N_SEG}")
        print("="*60)

    def plot_convergence(self):
        if not self.history['rms']: return
        fig,ax=plt.subplots(figsize=(10,5))
        ax.semilogy(self.history['iter'],self.history['rms'],'b.-',lw=1.5,ms=2)
        ax.set_xlabel('迭代次数',fontsize=16); ax.set_ylabel('加权RMS残差',fontsize=16)
        ax.set_title('反演收敛曲线（V9）',fontsize=18); ax.grid(True,alpha=0.3)
        plt.tight_layout(); plt.show()

    def plot_comparison(self, popt, p0_full=None):
        x    = self.x_target - SENSOR_X
        pred = self.forward(popt)
        comp = ['Bx','By','Bz']
        cols = [('red','darkred'),('green','darkgreen'),('blue','darkblue')]
        ncols = 3 if p0_full is not None else 2
        fig,axes=plt.subplots(3,ncols,figsize=(6*ncols,14))

        for i in range(3):
            obs=self.obs_re[:,i]; prd=pred[:,i]
            rms_i=np.sqrt(np.mean((prd-obs)**2))
            axes[i,0].plot(x, obs, color=cols[i][0], lw=2.5, label=f'{comp[i]} 观测')
            axes[i,0].plot(x, prd, color=cols[i][1], lw=2, ls='--', label=f'{comp[i]} 反演')
            axes[i,0].set_ylabel(f'{comp[i]}(nT)',fontsize=15)
            axes[i,0].legend(fontsize=12); axes[i,0].grid(True,alpha=0.3)
            if i==0: axes[i,0].set_title('拟合对比（V9）',fontsize=16)

            axes[i,1].plot(x, prd-obs,'k-',lw=1.5)
            axes[i,1].axhline(0,color='gray',ls='--',alpha=0.6)
            axes[i,1].set_ylabel(f'{comp[i]}残差(nT)',fontsize=15)
            axes[i,1].set_title(f'残差 RMS={rms_i:.2f}nT',fontsize=14)
            axes[i,1].grid(True,alpha=0.3)

            if p0_full is not None:
                pred0=self.forward(p0_full)
                axes[i,2].plot(x,obs,color=cols[i][0],lw=2.5,alpha=0.8,label='观测')
                axes[i,2].plot(x,pred0[:,i],'gray',lw=2,ls=':',label='初始模型')
                axes[i,2].plot(x,prd,color=cols[i][1],lw=2,ls='--',label='反演结果')
                axes[i,2].set_ylabel(f'{comp[i]}(nT)',fontsize=15)
                axes[i,2].legend(fontsize=11); axes[i,2].grid(True,alpha=0.3)
                if i==0: axes[i,2].set_title('综合对比',fontsize=16)

        for i in range(3):
            for j in range(ncols):
                axes[i,j].set_xlabel('目标相对传感器x偏移(m)',fontsize=12)
        plt.suptitle('反演拟合结果（V9 分布偶极子+DC拟合）',fontsize=18)
        plt.tight_layout(); plt.show()

    def plot_param_evolution(self):
        if not self.history['params']: return
        arr=np.array(self.history['params'])
        active=[i for i in range(self.nparam) if self.mask[i]]
        labels=['y0','z0','θ','φ','log₁₀σ','μr','log₁₀k','φref','dc_x','dc_y','dc_z']
        ncols=min(len(active),4)
        nrows=int(np.ceil(len(active)/ncols))
        fig,axes=plt.subplots(nrows,ncols,figsize=(5*ncols,4*nrows))
        axes=np.atleast_2d(axes)
        for k,idx in enumerate(active):
            r,c=divmod(k,ncols)
            axes[r,c].plot(arr[:,idx],'b-',lw=1.2)
            axes[r,c].set_title(labels[idx],fontsize=13)
            axes[r,c].set_xlabel('迭代',fontsize=11); axes[r,c].grid(True,alpha=0.3)
        for k in range(len(active),nrows*ncols):
            r,c=divmod(k,ncols); axes[r,c].set_visible(False)
        plt.suptitle('参数收敛过程（V9）',fontsize=16)
        plt.tight_layout(); plt.show()


# ===================================================================
#   辅 助：估计初始 DC 偏置
# ===================================================================

def estimate_dc_offset(obs_re, x_target, far_frac=0.2):
    """
    用 x 坐标两端 far_frac 比例的点估计各轴 DC 偏置。
    理论上目标远离传感器时信号应趋近0，两端均值即残余偏置。
    """
    M=len(x_target)
    n=max(5, int(M*far_frac))
    dc=np.zeros(3)
    for i in range(3):
        dc[i]=np.mean(np.concatenate([obs_re[:n,i], obs_re[-n:,i]]))
    print(f"  估计DC偏置: Bx={dc[0]:.3f}  By={dc[1]:.3f}  Bz={dc[2]:.3f} nT")
    return dc


# ===================================================================
#                           主 程 序
# ===================================================================

if __name__ == "__main__":
    np.random.seed(42)

    # ──────────────── 用户配置 ────────────────
    DATA_FILE        = '8.txt'
    SEN              = 10
    TARGET_VELOCITY  = None
    DEPTH_GUESS      = 1.0
    INVERSION_MODE   = 3           # 1=LM  2=DE  3=两阶段
    SIGNAL_RANGE_SEC = None        # (t0,t1) 截取区间，None=全段
    N_DS             = 150         # 反演采样点数
    N_SEG            = 12          # 分布偶极子子元素数
    # ─────────────────────────────────────────

    MovingTargetInversionV9.N_SEG = N_SEG

    # Step 1：读取数据（含线性基线去除）
    print("="*60+"\n  Step 1: 读取数据\n"+"="*60)
    try:
        data_re, data_im, t_axis = load_and_process(DATA_FILE, sen=SEN)
    except FileNotFoundError:
        print(f"[未找到{DATA_FILE}，使用分布偶极子模拟数据]")
        t_axis=np.linspace(0,20,1000)
        v_sim=0.25; z_sim=-1.0
        x_sim=v_sim*(t_axis-10.)+SENSOR_X
        ax_sim=np.array([0.,1.,0.])
        data_re=forward_distributed_vec(x_sim,0.,z_sim,3e6,80.,ax_sim,np.pi/4,n_seg=N_SEG)
        data_im=data_re*0.1
        data_re+=np.random.randn(*data_re.shape)*np.max(np.abs(data_re))*0.02
        # 模拟残余DC偏置（测试基线拟合）
        data_re[:,0]+=3.0; data_re[:,1]+=5.0; data_re[:,2]-=2.0
        # 用基线去除
        for ch in range(3):
            data_re[:,ch], _ = remove_baseline_robust(data_re[:,ch], t_axis)
        print(f"模拟(基线已去): Bx={np.max(np.abs(data_re[:,0])):.1f} "
              f"By={np.max(np.abs(data_re[:,1])):.1f} "
              f"Bz={np.max(np.abs(data_re[:,2])):.1f} nT")

    # Step 2：截取
    if SIGNAL_RANGE_SEC is not None:
        t0s,t1s=SIGNAL_RANGE_SEC
        mk=(t_axis>=t0s)&(t_axis<=t1s)
        t_axis=t_axis[mk]; data_re=data_re[mk]; data_im=data_im[mk]

    # Step 3：速度估计
    print("\n"+"="*60+"\n  Step 3: 速度估计\n"+"="*60)
    v_est,t_peak=estimate_velocity_and_peak(data_re, t_axis, DEPTH_GUESS)
    if TARGET_VELOCITY is None:
        TARGET_VELOCITY=v_est if v_est is not None else 0.3
    print(f"  → 使用速度: {TARGET_VELOCITY:.4f} m/s")

    # Step 4：时间→x坐标
    x_target=TARGET_VELOCITY*(t_axis-t_peak)+SENSOR_X
    print(f"x范围: [{x_target.min():.2f}, {x_target.max():.2f}]m")

    # Step 5：下采样
    step=max(1, len(x_target)//N_DS)
    x_ds=x_target[::step]; re_ds=data_re[::step]
    print(f"\n反演用点数: {len(x_ds)}")

    fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True)
    for i,nm in enumerate(['Bx','By','Bz']):
        axs[i].plot(x_ds-SENSOR_X, re_ds[:,i], ['r','g','b'][i], lw=2.5)
        axs[i].set_ylabel(f'{nm}(nT)',fontsize=15); axs[i].grid(True,alpha=0.3)
    axs[0].set_title('用于反演的三轴同相分量',fontsize=17)
    axs[2].set_xlabel('目标相对传感器x偏移(m)',fontsize=14)
    plt.tight_layout(); plt.show()

    # Step 6：估计残余 DC 偏置（基线去除后可能仍剩少量）
    print("\n"+"="*60+"\n  Step 6: 残余DC偏置估计\n"+"="*60)
    dc_init = estimate_dc_offset(re_ds, x_ds, far_frac=0.2)

    # Step 7：轴向诊断（先粗减DC）
    print("\n"+"="*60+"\n  Step 7: 轴向诊断\n"+"="*60)
    re_ds_nodcdc = re_ds - dc_init[None,:]
    diagnose_axis(re_ds_nodcdc, x_ds, z0=-DEPTH_GUESS, phi_ref=0.0)

    # Step 8：网格扫描
    print("\n"+"="*60+"\n  Step 8: 网格扫描\n"+"="*60)
    depths_g =[-.5,-.8,-1.,-1.2,-1.5,-2.,-2.5,-3.]
    sigmas_g =[1e4,1e5,5e5,1e6,3e6,1e7]
    murs_g   =[1,10,50,80,150,300]
    thetas_g =[np.pi/6,np.pi/4,np.pi/3,np.pi/2,2*np.pi/3,3*np.pi/4]
    phi_ax_g =[0.,np.pi/6,np.pi/4,np.pi/3,np.pi/2,
               2*np.pi/3,3*np.pi/4,np.pi]

    (z0b,thb,phb,sigb,mrb,kb),_=grid_scan(
        x_ds, re_ds_nodcdc, depths_g, sigmas_g, murs_g,
        thetas_g, phi_ax_g, phi_ref=0.0)

    # Step 9：精细相位估计
    print("\n"+"="*60+"\n  Step 9: 相位估计\n"+"="*60)
    ax_best=np.array([np.sin(thb)*np.cos(phb),
                       np.sin(thb)*np.sin(phb), np.cos(thb)])
    phi_ref=estimate_phi_ref(re_ds_nodcdc, x_ds, z0=z0b,
                              sigma=sigb, mur=mrb, axis=ax_best)

    print("\n用新phi_ref重新扫描...")
    (z0b,thb,phb,sigb,mrb,kb),_=grid_scan(
        x_ds, re_ds_nodcdc, depths_g, sigmas_g, murs_g,
        thetas_g, phi_ax_g, phi_ref=phi_ref)

    # Step 10：初始模型
    print("\n"+"="*60+"\n  Step 10: 构建初始模型\n"+"="*60)
    if kb<0:
        phi_ref=(phi_ref+np.pi)%(2*np.pi)
        kb=-kb
        print(f"  k<0，相位修正π → φ={np.degrees(phi_ref):.1f}°")

    p0=np.array([
        0.0, z0b, thb, phb,
        np.log10(max(sigb,1.)), float(mrb),
        np.log10(max(abs(kb),1e-8)),
        phi_ref,
        dc_init[0], dc_init[1], dc_init[2]
    ])
    print(f"初始: z0={p0[1]:.2f}m θ={np.degrees(p0[2]):.1f}° "
          f"φ={np.degrees(p0[3]):.1f}° σ={sigb:.2e} μr={mrb} "
          f"k={kb:.4f} φref={np.degrees(phi_ref):.1f}° "
          f"DC=[{dc_init[0]:.2f},{dc_init[1]:.2f},{dc_init[2]:.2f}]nT")

    inv=MovingTargetInversionV9(x_target=x_ds, obs_re=re_ds,
                                 phi_ref_init=phi_ref)
    inv.N_SEG=N_SEG
    inv.set_mask([True]*11)
    inv.set_fixed(p0)

    # 预检并自动修正 k
    pred0  = inv.forward(p0)
    # 用中心区域（去DC后）估计幅度比
    cx     = len(x_ds)//2
    hw     = max(5, len(x_ds)//10)
    obs_pk = np.max(np.abs(re_ds[cx-hw:cx+hw] - dc_init[None,:]))
    pr_pk  = np.max(np.abs((pred0-dc_init[None,:])[cx-hw:cx+hw]))
    ratio  = obs_pk/(pr_pk+1e-30)
    print(f"\n预检（中心区）: 观测峰={obs_pk:.3f}nT 正演峰={pr_pk:.3f}nT 比值={ratio:.3f}")
    if ratio>2 or ratio<0.5:
        adj=np.log10(ratio)
        print(f"  [自动修正] log10_k += {adj:.3f} → k={10**(p0[6]+adj):.4f}")
        p0[6]+=adj
        inv.set_fixed(p0)

    # Step 11：反演
    print(f"\n"+"="*60+f"\n  Step 11: 反演（模式{INVERSION_MODE}）\n"+"="*60)
    if   INVERSION_MODE==1: popt,res=inv.invert_lm(p0)
    elif INVERSION_MODE==2: popt,res=inv.invert_de(p0,maxiter=300,popsize=20)
    elif INVERSION_MODE==3: popt,res=inv.invert_two_stage(
                                p0,de_iter=150,de_pop=20,lm_iter=800)

    # Step 12：结果
    inv.print_results(popt)
    inv.plot_convergence()
    inv.plot_comparison(popt, p0_full=p0)
    inv.plot_param_evolution()
    print("\n"+"="*60+"\n  完成\n"+"="*60)









#ecc
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution
from scipy.signal import butter, filtfilt
import pandas as pd
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7

# ===================================================================
#                       实 验 几 何 常 量
# ===================================================================
COIL_SIDE     = 0.50
N_TURNS       = 80
I_CURRENT     = 5.0
FREQ          = 2068.0
SENSOR_X      = 1.55
SENSOR_POS    = np.array([SENSOR_X, 0., 0.])
TARGET_LENGTH = 0.37
TARGET_RADIUS = 0.07
NI_TOTAL      = N_TURNS * I_CURRENT

# ===================================================================
#   线圈磁场
# ===================================================================
def square_loop_B_vec(P, side=COIL_SIDE, NI=NI_TOTAL, nint=50):
    h = side / 2
    corners = [np.array([-h,-h,0.]), np.array([h,-h,0.]),
               np.array([h, h,0.]), np.array([-h, h,0.])]
    B = np.zeros(3)
    k_arr = np.arange(nint) + 0.5
    for i in range(4):
        r1, r2 = corners[i], corners[(i+1)%4]
        dl = (r2 - r1) / nint
        rp = r1[None,:] + k_arr[:,None] * dl[None,:]
        R  = P[None,:] - rp
        r  = np.linalg.norm(R, axis=1, keepdims=True)
        B += (mu0/(4*np.pi) * NI * np.cross(dl[None,:], R) / r**3).sum(axis=0)
    return B

def _validate_coil_field():
    def _ref(P, nint=2000):
        h = COIL_SIDE / 2
        corners = [np.array([-h,-h,0.]), np.array([h,-h,0.]),
                   np.array([h, h,0.]), np.array([-h, h,0.])]
        B = np.zeros(3)
        for i in range(4):
            r1, r2 = corners[i], corners[(i+1)%4]
            dl = (r2 - r1) / nint
            k_arr = np.arange(nint) + 0.5
            rp = r1[None,:] + k_arr[:,None] * dl[None,:]
            R  = P[None,:] - rp
            r  = np.linalg.norm(R, axis=1, keepdims=True)
            B += (mu0/(4*np.pi) * NI_TOTAL * np.cross(dl[None,:], R) / r**3).sum(axis=0)
        return B
    ok = True
    for P in [np.array([1.55,0.,-1.0]), np.array([1.0,0.2,-0.8]), np.array([2.0,0.,-1.5])]:
        Ba = square_loop_B_vec(P); Bn = _ref(P)
        err = np.linalg.norm(Ba-Bn) / (np.linalg.norm(Bn)+1e-30) * 100
        if err > 0.1: print(f"  [警告] 线圈场误差{err:.3f}%"); ok = False
    if ok: print("  [✓] 线圈场验证通过")

print("验证线圈场...")
_validate_coil_field()

# ===================================================================
#   正演核心
# ===================================================================
def unit_vec(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v

def demag(length, radius):
    a, b = length/2, radius
    if a <= b: return 1/3, 1/3
    e  = np.sqrt(1 - (b/a)**2)
    Np = (1-e**2)/(2*e**3) * (np.log((1+e)/(1-e)) - 2*e)
    return Np, (1-Np)/2

def polarizability_scalar(freq, sigma, mur, seg_length, radius):
    omega = 2 * np.pi * freq
    vol   = np.pi * radius**2 * seg_length
    Np, Nt = demag(seg_length, radius)
    chi = mur - 1
    cp  = chi / (1 + Np*chi);  ct  = chi / (1 + Nt*chi)
    tp  = mu0*sigma*radius**2/8; tt = mu0*sigma*radius**2/16
    return vol*(cp + 1j*omega*tp), vol*(ct + 1j*omega*tt)

def forward_complex(x_targets, y0, z0, sigma, mur, axis,
                    freq=FREQ, length=TARGET_LENGTH, radius=TARGET_RADIUS,
                    side=COIL_SIDE, NI=NI_TOTAL, sensor=SENSOR_POS, n_seg=12):
    """返回复数二次场 (M,3) [nT]"""
    axis    = unit_vec(np.asarray(axis, float))
    M       = len(x_targets)
    seg_len = length / n_seg
    ap, at  = polarizability_scalar(freq, sigma, mur, seg_len, radius)
    uu = np.outer(axis, axis)
    A  = at*np.eye(3) + (ap-at)*uu

    offsets = np.linspace(-length/2, length/2, n_seg, endpoint=False) + seg_len/2
    d_seg   = np.outer(offsets, axis)
    B_all   = np.zeros((M,3), dtype=complex)

    for j in range(n_seg):
        dx, dy, dz = d_seg[j]
        x_seg = x_targets + dx
        y_seg = y0 + dy
        z_seg = z0 + dz
        Hp_j = np.zeros((M,3))
        for i in range(M):
            Hp_j[i] = square_loop_B_vec(
                np.array([x_seg[i], y_seg, z_seg]),
                side=side, NI=NI) / mu0
        m_j = Hp_j.astype(complex) @ A.T
        tc  = np.column_stack([x_seg, np.full(M, y_seg), np.full(M, z_seg)])
        R   = sensor - tc
        r   = np.linalg.norm(R, axis=1)
        mR  = np.sum(m_j * R, axis=1)
        B_all += mu0/(4*np.pi) * (3*R*mR[:,None]/r[:,None]**5
                                  - m_j/r[:,None]**3)
    return B_all * 1e9   # (M,3) complex nT

# ===================================================================
#   数据读取 & 预处理
# ===================================================================
def butter_lp(fc, fs, order=4):
    b, a = butter(order, fc/(fs/2), btype='low')
    return b, a

def detect_freq(sig, fs, f0):
    N   = len(sig)
    fax = (np.arange(N) - N//2) * (fs/N)
    sp  = np.abs(np.fft.fftshift(np.fft.fft(sig)) * 2/N)
    i0  = np.argmin(np.abs(fax - f0))
    rng = np.arange(max(0,i0-int(5*fs)), min(N,i0+int(5*fs)+1))
    return fax[rng[np.argmax(sp[rng])]]

def load_and_process(filename, fs=25000, f0=2068, sen=10, start_cut=1.0):
    calib = sen / 1e5
    raw   = pd.read_csv(filename, header=None, sep=r'\s+').values
    dc    = raw[:,1:4] / calib
    N_raw = len(dc); t_raw = np.arange(N_raw) / fs
    print(f"原始数据: {N_raw}点, {N_raw/fs:.1f}s")

    fig, axs = plt.subplots(3,1,figsize=(13,8))
    for i,nm in enumerate(['X','Y','Z']):
        axs[i].plot(t_raw, dc[:,i], lw=0.6)
        axs[i].set_title(f'{nm}轴原始信号', fontsize=13)
        axs[i].set_ylabel('B(nT)', fontsize=11); axs[i].grid(True)
    axs[2].set_xlabel('Time(s)', fontsize=12)
    plt.tight_layout(); plt.show()

    b, a   = butter_lp(3, fs)
    skip   = int(start_cut * fs)
    z_list = []

    for ch in range(3):
        fref = detect_freq(dc[:,ch], fs, f0)
        print(f"  第{ch+1}轴检测频率: {fref:.2f}Hz")
        sig  = dc[skip:, ch]
        sig  = sig - np.mean(sig[:int(2*fs)])
        t_s  = np.arange(len(sig)) / fs
        Ir   = filtfilt(b, a, sig * np.cos(2*np.pi*fref*t_s))
        Qi   = filtfilt(b, a, sig * np.sin(2*np.pi*fref*t_s))
        z_list.append(2*(Ir + 1j*Qi))

    M      = min(len(z) for z in z_list)
    t_full = t_raw[skip:skip+M]

    data_re  = np.column_stack([z[:M].real for z in z_list])
    data_im  = np.column_stack([z[:M].imag for z in z_list])
    amp_full = np.column_stack([np.abs(z[:M]) for z in z_list])

    # 绘制全段同相分量（含符号）与幅度
    fig, axs = plt.subplots(3,1,figsize=(14,9),sharex=True)
    cols = ['royalblue','tomato','limegreen']
    for i,nm in enumerate(['X','Y','Z']):
        axs[i].plot(t_full, data_re[:,i], cols[i], lw=1.2, alpha=0.7, label=f'Re(B{nm})')
        axs[i].plot(t_full, amp_full[:,i], cols[i], lw=1.8, ls='--', label=f'|B{nm}|')
        axs[i].axhline(0, color='gray', ls=':', lw=1)
        axs[i].set_ylabel(f'B{nm}(nT)', fontsize=13)
        axs[i].legend(fontsize=10); axs[i].grid(True)
    axs[0].set_title('全段锁相同相分量 Re(z) 与幅度 |z|  ← 据此设置 MOTION_RANGE_SEC', fontsize=14)
    axs[2].set_xlabel('Time(s)', fontsize=12)
    plt.tight_layout(); plt.show()

    return data_re, data_im, amp_full, t_full


# ===================================================================
#   运动段提取：基于同相分量去趋势（保留符号）
# ===================================================================
def extract_motion_segment(data_re, data_im, amp_full, t_full,
                            motion_range, static_range=None,
                            detrend_poly=1):
    """
    提取运动段同相分量，去趋势，保留符号。
    V13核心：观测量是 Re(B)，不是 |B|。
    """
    t0_m, t1_m = motion_range

    if static_range is not None:
        t0_s, t1_s = static_range
        mk_s = (t_full >= t0_s) & (t_full <= t1_s)
    else:
        mk_s = t_full < t0_m

    if mk_s.sum() < 10:
        print("  [警告] 静止段不足，基线设为0")
        baseline_re = np.zeros(3)
    else:
        baseline_re = np.mean(data_re[mk_s], axis=0)
        print(f"  静止段点数: {mk_s.sum()}")
        for i,nm in enumerate(['X','Y','Z']):
            print(f"    {nm}轴Re基线: {baseline_re[i]:.3f} nT")

    mk_m = (t_full >= t0_m) & (t_full <= t1_m)
    if mk_m.sum() < 20:
        raise ValueError(f"运动段数据点不足({mk_m.sum()})")

    re_motion_raw = data_re[mk_m] - baseline_re[None,:]
    t_motion      = t_full[mk_m]
    M             = len(t_motion)
    x_norm        = np.linspace(-1, 1, M)

    # 多项式去趋势（两端拟合）
    re_motion = re_motion_raw.copy()
    n_edge = max(8, int(M * 0.12))
    if detrend_poly > 0:
        for ch in range(3):
            idx_e  = np.concatenate([np.arange(n_edge), np.arange(M-n_edge, M)])
            coeffs = np.polyfit(x_norm[idx_e], re_motion_raw[idx_e, ch], detrend_poly)
            re_motion[:, ch] = re_motion_raw[:, ch] - np.polyval(coeffs, x_norm)
        print(f"  同相分量多项式去趋势（阶数={detrend_poly}）完成")

    # 幅度（仅用于速度估计）
    amp_motion = amp_full[mk_m]
    if mk_s.sum() > 0:
        amp_motion = amp_motion - np.mean(amp_full[mk_s], axis=0)[None,:]
    amp_motion = np.maximum(amp_motion, 0.)

    print(f"\n  运动段: [{t0_m}, {t1_m}]s  点数={M}")
    for i,nm in enumerate(['X','Y','Z']):
        pk = np.max(np.abs(re_motion[:,i]))
        print(f"    Re(B{nm}) 范围:[{re_motion[:,i].min():.2f}, {re_motion[:,i].max():.2f}] nT  峰值:{pk:.2f} nT")

    # 可视化
    fig, axs = plt.subplots(3,1,figsize=(15,10),sharex=True)
    cols = ['royalblue','tomato','limegreen']
    for i,nm in enumerate(['X','Y','Z']):
        axs[i].plot(t_motion, re_motion_raw[:,i], cols[i], lw=1.2, alpha=0.5, label='去静止基线')
        axs[i].plot(t_motion, re_motion[:,i], cols[i], lw=2.5, label='去趋势(反演用)')
        axs[i].axhline(0, color='gray', ls='--', lw=1)
        axs[i].set_ylabel(f'Re(B{nm})(nT)', fontsize=13)
        axs[i].legend(fontsize=11); axs[i].grid(True, alpha=0.3)
    axs[0].set_title(f'运动段同相分量（含符号，V13反演用）[{t0_m}s ~ {t1_m}s]', fontsize=14)
    axs[2].set_xlabel('Time(s)', fontsize=13)
    plt.tight_layout(); plt.show()

    return re_motion, amp_motion, t_motion, baseline_re


# ===================================================================
#   速度 & 峰值估计
# ===================================================================
def estimate_velocity_and_peak(amp_motion, t_motion, depth_guess=1.0,
                                use_channels=None):
    if use_channels is None:
        peaks = [np.max(amp_motion[:,i]) for i in range(3)]
        use_channels = sorted(range(3), key=lambda i: -peaks[i])[:2]
        print(f"  自动选轴: {[['X','Y','Z'][i] for i in use_channels]}")

    amp_total = np.sqrt(np.sum(amp_motion[:, use_channels]**2, axis=1))
    pi   = np.argmax(amp_total)
    pv   = amp_total[pi]
    t_pk = t_motion[pi]
    half = pv / 2

    left  = np.where(amp_total[:pi] < half)[0]
    right = np.where(amp_total[pi:] < half)[0]
    if len(left)==0 or len(right)==0:
        print("  无法估计FWHM"); return None, t_pk

    t_left  = t_motion[left[-1]]
    t_right = t_motion[pi + right[0]]
    fwhm    = t_right - t_left

    # FWHM中点修正t_peak
    t_pk_fwhm = (t_left + t_right) / 2
    asym = abs((t_pk - t_left) - (t_right - t_pk)) / (fwhm + 1e-10)
    if asym > 0.2:
        print(f"  [不对称修正] t_peak: {t_pk:.3f}s → {t_pk_fwhm:.3f}s (不对称度={asym:.2f})")
        t_pk = t_pk_fwhm

    v_est = 1.155 * depth_guess / fwhm
    print(f"  峰值={pv:.2f}nT  FWHM={fwhm:.3f}s  深度先验={depth_guess}m → v={v_est:.4f}m/s")
    print(f"  峰值时刻 t_peak={t_pk:.3f}s")
    return v_est, t_pk


# ===================================================================
#   网格扫描：同相分量拟合，含x0偏移，解析求phi_ref和k
# ===================================================================
def grid_scan_re(x_target, re_obs, depths, y0s, sigmas, murs, thetas, phi_axes,
                 x0_offsets=(0.,), top_n=5, n_seg=12):
    """
    网格扫描：拟合同相分量（含符号）。
    phi_ref 和 k 通过对复数正演场做线性最小二乘解析求解：
      d_pred = Re[B_c · exp(-j·phi)] · k = (a·Rc + b·Ic)
    其中 a = k·cos(phi), b = k·sin(phi)，直接最小二乘求 a,b。
    """
    total = (len(depths)*len(y0s)*len(sigmas)*len(murs)*
             len(thetas)*len(phi_axes)*len(x0_offsets))
    print(f"\n同相分量网格扫描 {total} 组...")

    ch_peak = np.array([np.max(np.abs(re_obs[:,i]))+1e-30 for i in range(3)])
    W_flat  = (np.ones_like(re_obs) / ch_peak[None,:]).ravel()
    obs_flat = re_obs.ravel()

    best_rms = np.inf; best_params = None; results = []

    for z0 in depths:
        for y0 in y0s:
            for x0 in x0_offsets:
                x_shifted = x_target + x0
                for theta in thetas:
                    for phi_ax in phi_axes:
                        axis = np.array([np.sin(theta)*np.cos(phi_ax),
                                         np.sin(theta)*np.sin(phi_ax),
                                         np.cos(theta)])
                        for sig in sigmas:
                            for mr in murs:
                                Bc = forward_complex(x_shifted, y0, z0, sig, mr,
                                                     axis, n_seg=n_seg)
                                Bc_flat = Bc.ravel()
                                Rc = np.real(Bc_flat); Ic = np.imag(Bc_flat)
                                # 解析最优 a,b: min ||a*Rc+b*Ic - obs||_W^2
                                RW = Rc * W_flat; IW = Ic * W_flat
                                RR = np.dot(RW, Rc); RI = np.dot(RW, Ic)
                                IR = np.dot(IW, Rc); II = np.dot(IW, Ic)
                                RO = np.dot(RW, obs_flat); IO = np.dot(IW, obs_flat)
                                mat = np.array([[RR, RI],[IR, II]])
                                det = RR*II - RI*IR
                                if abs(det) < 1e-40: continue
                                a = ( II*RO - RI*IO) / det
                                b = (-IR*RO + RR*IO) / det
                                k_opt   = np.sqrt(a**2 + b**2)
                                phi_opt = np.arctan2(b, a)
                                pred_flat = a * Rc + b * Ic
                                rms = np.sqrt(np.mean(((pred_flat - obs_flat)*W_flat)**2))
                                results.append((rms, z0, y0, x0, theta, phi_ax,
                                                sig, mr, k_opt, phi_opt))
                                if rms < best_rms:
                                    best_rms = rms
                                    best_params = (z0, y0, x0, theta, phi_ax,
                                                   sig, mr, k_opt, phi_opt)

    results.sort(key=lambda x: x[0])
    print(f"\nTop{top_n}:")
    print(f"  {'RMS':>7} {'z0':>5} {'y0':>5} {'x0':>5} {'θ°':>6} {'φ°':>6} "
          f"{'σ':>9} {'μr':>5} {'k':>8} {'φref°':>7}")
    for r in results[:top_n]:
        print(f"  {r[0]:7.4f} {r[1]:5.2f} {r[2]:5.2f} {r[3]:5.2f} "
              f"{np.degrees(r[4]):6.1f} {np.degrees(r[5]):6.1f} "
              f"{r[6]:9.2e} {r[7]:5.0f} {r[8]:8.4f} {np.degrees(r[9]):7.1f}")
    return best_params, results


# ===================================================================
#   反演类 V13
#   观测量：锁相同相分量 Re(B)（M,3），保留符号
#   参数（9维）：[y0, z0, x0, theta, phi_axis, log10σ, mur, log10_k, phi_ref]
# ===================================================================
class MovingTargetInversionV13:
    N_SEG = 12

    def __init__(self, x_target, re_obs,
                 side=COIL_SIDE, Nturns=N_TURNS, I=I_CURRENT, freq=FREQ,
                 length=TARGET_LENGTH, radius=TARGET_RADIUS,
                 sensor_pos=None):
        self.x_target  = np.asarray(x_target, float)
        self.re_obs    = np.asarray(re_obs, float)   # (M,3) 同相分量，含符号
        self.side      = side
        self.NI        = Nturns * I
        self.freq      = freq
        self.length    = length
        self.radius    = radius
        self.sensor    = np.asarray(sensor_pos or SENSOR_POS, float)
        self.M         = len(x_target)

        self.pnames = ['y0','z0','x0','theta','phi_axis','log10σ','mur','log10_k','phi_ref']
        self.nparam = 9
        self.mask   = [True]*9
        self.fixed  = np.array([0., -1., 0., np.pi/2, np.pi/2, 6., 80., 0., 0.])
        self.d_obs  = self.re_obs.ravel()
        self.history = {'iter':[], 'rms':[], 'params':[]}

        # 按各轴峰值归一化权重
        ch_peak = np.array([np.max(np.abs(self.re_obs[:,i]))+1e-30 for i in range(3)])
        self._weight = (np.ones_like(self.re_obs) / ch_peak[None,:]).ravel()

    def set_mask(self, m):  self.mask  = list(m)
    def set_fixed(self, v): self.fixed = np.asarray(v, float)

    def _to_full(self, p_inv):
        pf = self.fixed.copy(); j = 0
        for i in range(self.nparam):
            if self.mask[i]: pf[i] = p_inv[j]; j += 1
        return pf

    def _to_inv(self, pf):
        return np.array([pf[i] for i in range(self.nparam) if self.mask[i]])

    def get_bounds(self):
        all_b = [
            (-3.,   3.),           # y0
            (-3.,  -0.05),         # z0
            (-3.,   3.),           # x0
            (0.01,  np.pi-0.01),   # theta
            (0.,    2*np.pi),      # phi_axis
            (2.,    7.5),          # log10σ
            (1.,   1000.),         # mur
            (-5.,   5.),           # log10_k
            (-np.pi, np.pi),       # phi_ref
        ]
        lb = [all_b[i][0] for i in range(self.nparam) if self.mask[i]]
        ub = [all_b[i][1] for i in range(self.nparam) if self.mask[i]]
        return lb, ub

    def forward(self, pf):
        """返回 Re[B·exp(-j·phi_ref)]·k  (M,3) 实数"""
        y0, z0, x0, theta, phi_ax, lgsig, mur, lgk, phi_ref = pf
        sigma = 10.**lgsig; k = 10.**lgk
        axis  = np.array([np.sin(theta)*np.cos(phi_ax),
                          np.sin(theta)*np.sin(phi_ax),
                          np.cos(theta)])
        Bc = forward_complex(self.x_target + x0, y0, z0, sigma, mur, axis,
                             freq=self.freq, length=self.length,
                             radius=self.radius, side=self.side,
                             NI=self.NI, sensor=self.sensor,
                             n_seg=self.N_SEG)
        return np.real(Bc * np.exp(-1j * phi_ref)) * k

    def residual(self, p_inv):
        pf = self._to_full(p_inv)
        try:
            d_pred = self.forward(pf).ravel()
        except:
            return np.ones_like(self.d_obs) * 1e10
        res = (d_pred - self.d_obs) * self._weight
        self.history['iter'].append(len(self.history['iter']))
        self.history['rms'].append(float(np.sqrt(np.mean(res**2))))
        self.history['params'].append(pf.copy())
        return res

    def objective(self, p_inv):
        return np.sum(self.residual(p_inv)**2)

    def invert_de(self, p0_full, maxiter=300, popsize=25, seed=42, ds=2):
        print("\n  [阶段A] DE全局搜索（V13，同相分量）")
        self.set_fixed(p0_full); self.set_mask([True]*9)
        lb, ub = self.get_bounds()

        idx = np.arange(0, self.M, ds)
        xd  = self.x_target[idx]
        od  = self.re_obs[idx].ravel()
        wd  = self._weight.reshape(self.M, 3)[idx].ravel()

        def obj(p_inv):
            pf2 = self._to_full(p_inv)
            y0, z0, x0, theta, phi_ax, lgsig, mur, lgk, phi_ref = pf2
            sigma = 10.**lgsig; k = 10.**lgk
            axis  = np.array([np.sin(theta)*np.cos(phi_ax),
                               np.sin(theta)*np.sin(phi_ax),
                               np.cos(theta)])
            Bc   = forward_complex(xd+x0, y0, z0, sigma, mur, axis,
                                   freq=self.freq, length=self.length,
                                   radius=self.radius, side=self.side,
                                   NI=self.NI, sensor=self.sensor, n_seg=self.N_SEG)
            pred = np.real(Bc * np.exp(-1j*phi_ref)) * k
            r    = (pred.ravel() - od) * wd
            rms  = float(np.sqrt(np.mean(r**2)))
            self.history['iter'].append(len(self.history['iter']))
            self.history['rms'].append(rms)
            self.history['params'].append(pf2.copy())
            return np.sum(r**2)

        self.history = {'iter':[], 'rms':[], 'params':[]}
        t0  = time.time()
        res = differential_evolution(obj, list(zip(lb, ub)),
                                     maxiter=maxiter, popsize=popsize,
                                     tol=1e-10, seed=seed, disp=True,
                                     polish=True, workers=1)
        dt   = time.time() - t0
        popt = self._to_full(res.x)
        print(f"  阶段A 耗时:{dt:.1f}s | fun={res.fun:.4e}")
        y0,z0,x0,th,ph,ls,mr,lk,pr = popt
        print(f"  y0={y0:.3f} z0={z0:.3f} x0={x0:.3f} θ={np.degrees(th):.1f}° "
              f"φ={np.degrees(ph):.1f}° σ=10^{ls:.2f} μr={mr:.1f} "
              f"k=10^{lk:.3f} φref={np.degrees(pr):.1f}°")
        return popt

    def invert_lm(self, p0_full, max_iter=1000):
        print("\n  [阶段B] LM精细反演（V13）")
        self.set_fixed(p0_full); self.set_mask([True]*9)
        p0 = self._to_inv(p0_full)
        lb, ub = self.get_bounds()
        self.history = {'iter':[], 'rms':[], 'params':[]}
        t0  = time.time()
        res = least_squares(self.residual, p0, bounds=(lb, ub), method='trf',
                            max_nfev=max_iter*sum(self.mask),
                            ftol=1e-14, xtol=1e-14, gtol=1e-14, verbose=2)
        dt   = time.time() - t0
        popt = self._to_full(res.x)
        print(f"  阶段B 耗时:{dt:.1f}s | cost={res.cost:.4e}")
        return popt, res

    def invert_full(self, p0_full, de_iter=300, de_pop=25, lm_iter=1000, de_ds=2):
        print("★"*60+"\n  V13 两阶段反演（同相分量 + x0 + phi_ref）\n"+"★"*60)
        p_a  = self.invert_de(p0_full, maxiter=de_iter, popsize=de_pop, ds=de_ds)
        popt, res = self.invert_lm(p_a, max_iter=lm_iter)
        return popt, res

    def invert_lm_only(self, p0_full, max_iter=1000):
        return self.invert_lm(p0_full, max_iter)

    def print_results(self, popt):
        y0,z0,x0,theta,phi_a,lgsig,mur,lgk,phi_ref = popt
        print("\n"+"="*60+"\n  反 演 结 果（V13）\n"+"="*60)
        for nm,v in zip(
            ['y0(m)','z0(m)','x0(m)','θ(°)','φ(°)','log10σ','μr','log10_k','φref(°)'],
            [y0,z0,x0,np.degrees(theta),np.degrees(phi_a),lgsig,mur,lgk,np.degrees(phi_ref)]):
            print(f"  {nm:<14}: {v:>12.4f}")
        print("-"*60)
        print(f"  深度      : {abs(z0):.4f} m")
        print(f"  电导率    : {10**lgsig:.3e} S/m")
        print(f"  μr        : {mur:.2f}")
        print(f"  k         : {10**lgk:.5f}")
        axis = np.array([np.sin(theta)*np.cos(phi_a),
                         np.sin(theta)*np.sin(phi_a), np.cos(theta)])
        print(f"  轴向      : [{axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f}]")
        pred = self.forward(popt)
        for i,nm in enumerate(['Re(Bx)','Re(By)','Re(Bz)']):
            obs = self.re_obs[:,i]; prd = pred[:,i]
            corr = np.corrcoef(obs, prd)[0,1] if np.std(obs)>1e-10 and np.std(prd)>1e-10 else 0.
            rms  = np.sqrt(np.mean((prd-obs)**2))
            print(f"  {nm}: r={corr:.4f}  RMS={rms:.3f}nT  "
                  f"obs_peak={np.max(np.abs(obs)):.2f}  pred_peak={np.max(np.abs(prd)):.2f}nT")
        print("="*60)

    def plot_convergence(self):
        if not self.history['rms']: return
        fig, ax = plt.subplots(figsize=(10,5))
        ax.semilogy(self.history['iter'], self.history['rms'], 'b.-', lw=1.5, ms=2)
        ax.set_xlabel('迭代次数', fontsize=16); ax.set_ylabel('加权RMS', fontsize=16)
        ax.set_title('收敛曲线（V13）', fontsize=18); ax.grid(True, alpha=0.3)
        plt.tight_layout(); plt.show()

    def plot_comparison(self, popt, p0_full=None):
        x    = self.x_target - SENSOR_X
        pred = self.forward(popt)
        comp = ['Re(Bx)','Re(By)','Re(Bz)']
        cols = [('royalblue','navy'), ('tomato','darkred'), ('limegreen','darkgreen')]
        ncols = 3 if p0_full is not None else 2

        fig, axes = plt.subplots(3, ncols, figsize=(6*ncols, 13))
        for i in range(3):
            obs = self.re_obs[:,i]; prd = pred[:,i]
            rms  = np.sqrt(np.mean((prd-obs)**2))
            corr = np.corrcoef(obs, prd)[0,1] if np.std(obs)>0 and np.std(prd)>0 else 0.

            axes[i,0].plot(x, obs, color=cols[i][0], lw=2.5, label=f'{comp[i]} 观测')
            axes[i,0].plot(x, prd, color=cols[i][1], lw=2, ls='--',
                           label=f'{comp[i]} 反演 r={corr:.3f}')
            axes[i,0].axhline(0, color='gray', ls=':', alpha=0.5)
            axes[i,0].set_ylabel(f'{comp[i]}(nT)', fontsize=14)
            axes[i,0].legend(fontsize=12); axes[i,0].grid(True, alpha=0.3)
            if i==0: axes[i,0].set_title('同相分量拟合对比（V13）', fontsize=15)

            axes[i,1].plot(x, prd-obs, 'k-', lw=1.5)
            axes[i,1].axhline(0, color='gray', ls='--', alpha=0.6)
            axes[i,1].set_ylabel('残差(nT)', fontsize=14)
            axes[i,1].set_title(f'{comp[i]} RMS={rms:.2f}nT', fontsize=13)
            axes[i,1].grid(True, alpha=0.3)

            if p0_full is not None:
                pred0 = self.forward(p0_full)
                axes[i,2].plot(x, obs,        color=cols[i][0], lw=2.5, alpha=0.8, label='观测')
                axes[i,2].plot(x, pred0[:,i], 'gray', lw=2, ls=':', label='初始')
                axes[i,2].plot(x, prd,        color=cols[i][1], lw=2, ls='--', label='反演')
                axes[i,2].axhline(0, color='gray', ls=':', alpha=0.5)
                axes[i,2].set_ylabel(f'{comp[i]}(nT)', fontsize=14)
                axes[i,2].legend(fontsize=11); axes[i,2].grid(True, alpha=0.3)
                if i==0: axes[i,2].set_title('综合对比', fontsize=15)

        for i in range(3):
            for j in range(ncols):
                axes[i,j].set_xlabel('目标相对传感器x偏移(m)', fontsize=12)
        plt.suptitle('V13 同相分量反演结果', fontsize=17)
        plt.tight_layout(); plt.show()

    def plot_channel_detail(self, popt):
        x    = self.x_target - SENSOR_X
        pred = self.forward(popt)
        comp = ['Re(Bx)','Re(By)','Re(Bz)']
        cols = ['royalblue','tomato','limegreen']

        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        for i in range(3):
            obs  = self.re_obs[:,i]; prd = pred[:,i]
            res  = prd - obs
            rms  = np.sqrt(np.mean(res**2))
            corr = np.corrcoef(obs, prd)[0,1] if np.std(obs)>0 and np.std(prd)>0 else 0.

            axes[i,0].plot(x, obs, cols[i], lw=2.5, label='观测')
            axes[i,0].plot(x, prd, 'k--', lw=2, label=f'反演 r={corr:.3f}')
            axes[i,0].axhline(0, color='gray', ls='--', alpha=0.5)
            axes[i,0].set_ylabel(f'{comp[i]}(nT)', fontsize=13)
            axes[i,0].set_title(f'{comp[i]} 波形对比', fontsize=13)
            axes[i,0].legend(fontsize=11); axes[i,0].grid(True, alpha=0.3)

            axes[i,1].plot(x, res, 'k-', lw=1.5)
            axes[i,1].axhline(0, color='gray', ls='--')
            axes[i,1].set_ylabel('残差(nT)', fontsize=13)
            axes[i,1].set_title(f'残差  RMS={rms:.2f}nT', fontsize=13)
            axes[i,1].grid(True, alpha=0.3)

            mn = min(obs.min(), prd.min()); mx = max(obs.max(), prd.max())
            axes[i,2].scatter(obs, prd, c=cols[i], s=8, alpha=0.6)
            axes[i,2].plot([mn,mx],[mn,mx],'k--',lw=1.5)
            axes[i,2].set_xlabel('观测(nT)', fontsize=12)
            axes[i,2].set_ylabel('拟合(nT)', fontsize=12)
            axes[i,2].set_title(f'r={corr:.4f}', fontsize=13)
            axes[i,2].grid(True, alpha=0.3)

            for j in range(2):
                axes[i,j].set_xlabel('目标x偏移(m)', fontsize=11)

        plt.suptitle('各轴同相分量拟合诊断（V13）', fontsize=16)
        plt.tight_layout(); plt.show()

    def plot_param_evolution(self):
        if not self.history['params']: return
        arr    = np.array(self.history['params'])
        labels = ['y0','z0','x0','θ','φ','log₁₀σ','μr','log₁₀k','φref']
        fig, axes = plt.subplots(3, 3, figsize=(20, 12))
        axes = axes.ravel()
        for k in range(self.nparam):
            axes[k].plot(arr[:,k], 'b-', lw=1.2)
            axes[k].set_title(labels[k], fontsize=13)
            axes[k].set_xlabel('迭代', fontsize=11)
            axes[k].grid(True, alpha=0.3)
        plt.suptitle('参数收敛（V13）', fontsize=16)
        plt.tight_layout(); plt.show()


# ===================================================================
#                           主 程 序
# ===================================================================
if __name__ == "__main__":
    np.random.seed(42)

    # =====================================================================
    #  用 户 配 置
    # =====================================================================
    DATA_FILE        = '8.txt'
    SEN              = 10
    MOTION_RANGE_SEC = (15., 30.)   # ← 根据实际数据修改！
    STATIC_RANGE_SEC = None
    TARGET_VELOCITY  = None         # None = 自动估计
    DEPTH_GUESS      = 1.0
    VEL_CHANNELS     = None
    DETREND_POLY     = 1            # 1=线性去趋势（推荐）
    INVERSION_MODE   = 3            # 1=仅LM  2=DE+LM  3=完整两阶段
    N_DS             = 150
    N_SEG            = 12
    # =====================================================================

    MovingTargetInversionV13.N_SEG = N_SEG

    # Step 1：读取全段数据
    print("="*60+"\n  Step 1: 读取全段数据\n"+"="*60)
    try:
        data_re, data_im, amp_full, t_full = load_and_process(DATA_FILE, sen=SEN)
    except FileNotFoundError:
        print(f"[未找到 {DATA_FILE}，生成模拟数据]")
        fs_sim = 100; T_sim = 25.
        t_full = np.arange(0, T_sim, 1./fs_sim)
        v_sim  = 0.3; z_sim = -1.0; y_sim = 0.5; t_peak_sim = 12.5
        x_sim  = v_sim*(t_full - t_peak_sim) + SENSOR_X
        ax_sim = np.array([0., np.sin(np.pi/4), np.cos(np.pi/4)])
        phi_ref_sim = np.pi/6

        Bc_sim   = forward_complex(x_sim, y_sim, z_sim, 3e6, 80., ax_sim, n_seg=N_SEG)
        re_true  = np.real(Bc_sim * np.exp(-1j*phi_ref_sim)) * 2.0
        bg   = np.array([1.5, -2.0, 1.2])
        trend = np.linspace(0, 3, len(t_full))[:,None] * np.array([0.2, -0.15, 0.1])
        data_re  = re_true + bg[None,:] + trend + np.random.randn(*re_true.shape) * 0.3
        data_im  = np.zeros_like(data_re)
        amp_full = np.abs(Bc_sim) * 2.0 + 0.5

        MOTION_RANGE_SEC = (15., 30.)
        STATIC_RANGE_SEC = (0., 9.)
        print(f"  模拟: y0={y_sim}m z0={z_sim}m v={v_sim}m/s phi_ref={np.degrees(phi_ref_sim):.0f}°")

    # Step 2：提取运动段同相分量
    print("\n"+"="*60+"\n  Step 2: 提取运动段同相分量\n"+"="*60)
    re_motion, amp_motion, t_motion, baseline_re = extract_motion_segment(
        data_re, data_im, amp_full, t_full,
        motion_range=MOTION_RANGE_SEC,
        static_range=STATIC_RANGE_SEC,
        detrend_poly=DETREND_POLY)

    # Step 3：速度估计
    print("\n"+"="*60+"\n  Step 3: 速度估计\n"+"="*60)
    v_est, t_peak_abs = estimate_velocity_and_peak(
        amp_motion, t_motion, DEPTH_GUESS, use_channels=VEL_CHANNELS)
    if TARGET_VELOCITY is None:
        TARGET_VELOCITY = v_est if v_est is not None else 0.3
    print(f"  → 使用速度: {TARGET_VELOCITY:.4f} m/s")

    # Step 4：时空映射
    print("\n"+"="*60+"\n  Step 4: 时空映射\n"+"="*60)
    x_target = TARGET_VELOCITY * (t_motion - t_peak_abs) + SENSOR_X
    print(f"  x ∈ [{x_target.min():.3f}, {x_target.max():.3f}] m")
    step   = max(1, len(x_target)//N_DS)
    x_ds   = x_target[::step]
    re_ds  = re_motion[::step]
    amp_ds = amp_motion[::step]
    print(f"  反演点数(下采样后): {len(x_ds)}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    cols = ['royalblue','tomato','limegreen']
    for i,nm in enumerate(['Bx','By','Bz']):
        axes[0,i].plot(t_motion, re_motion[:,i], cols[i], lw=2)
        axes[0,i].axvline(t_peak_abs, color='k', ls='--', lw=1.5)
        axes[0,i].axhline(0, color='gray', ls=':', alpha=0.5)
        axes[0,i].set_title(f'Re({nm}) 时间域', fontsize=13)
        axes[0,i].set_ylabel('(nT)', fontsize=12); axes[0,i].grid(True, alpha=0.3)
        axes[0,i].set_xlabel('t(s)', fontsize=11)
        axes[1,i].plot(x_ds - SENSOR_X, re_ds[:,i], cols[i], lw=2.5)
        axes[1,i].axvline(0, color='k', ls='--', lw=1.5)
        axes[1,i].axhline(0, color='gray', ls=':', alpha=0.5)
        axes[1,i].set_title(f'Re({nm}) 空间域（反演输入）', fontsize=13)
        axes[1,i].set_ylabel('(nT)', fontsize=12); axes[1,i].grid(True, alpha=0.3)
        axes[1,i].set_xlabel('相对x偏移(m)', fontsize=11)
    plt.suptitle(f'时空映射  v={TARGET_VELOCITY:.4f}m/s  t_peak={t_peak_abs:.3f}s', fontsize=14)
    plt.tight_layout(); plt.show()

    # Step 5：网格扫描
    print("\n"+"="*60+"\n  Step 5: 同相分量网格扫描\n"+"="*60)
    depths_g  = [-.3, -.5, -.8, -1., -1.5, -2., -3.]
    y0s_g     = [-2., -1., -0.5, 0., 0.5, 1., 2.]
    x0s_g     = [-1.0, -0.5, 0., 0.5, 1.0]
    sigmas_g  = [1e4, 1e5, 5e5, 1e6, 3e6, 1e7]
    murs_g    = [1, 10, 50, 80, 200, 500]
    thetas_g  = [np.pi/6, np.pi/4, np.pi/3, np.pi/2, 2*np.pi/3, 3*np.pi/4]
    phi_ax_g  = [0., np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4]

    best_g, _ = grid_scan_re(
        x_ds, re_ds, depths_g, y0s_g, sigmas_g, murs_g, thetas_g, phi_ax_g,
        x0_offsets=x0s_g, n_seg=N_SEG)
    z0b, y0b, x0b, thb, phb, sigb, mrb, kb, phi_rb = best_g

    # Step 6：初始模型
    print("\n"+"="*60+"\n  Step 6: 初始模型\n"+"="*60)
    p0 = np.array([y0b, z0b, x0b, thb, phb,
                   np.log10(max(sigb, 1.)), float(mrb),
                   np.log10(max(abs(kb), 1e-8)), float(phi_rb)])

    inv = MovingTargetInversionV13(x_target=x_ds, re_obs=re_ds)
    inv.N_SEG = N_SEG; inv.set_fixed(p0)

    pred0  = inv.forward(p0)
    obs_pk = np.max(np.abs(re_ds))
    prd_pk = np.max(np.abs(pred0))
    ratio  = obs_pk / (prd_pk + 1e-30)
    print(f"  预检: 观测峰={obs_pk:.2f}nT  正演峰={prd_pk:.2f}nT  比值={ratio:.3f}")
    if ratio > 2.0 or ratio < 0.5:
        adj = np.log10(max(ratio, 1e-8))
        print(f"  [修正k] log10_k += {adj:.3f}")
        p0[7] += adj; inv.set_fixed(p0)

    print(f"\n  初始参数: y0={p0[0]:.2f} z0={p0[1]:.2f} x0={p0[2]:.2f} "
          f"θ={np.degrees(p0[3]):.1f}° φ={np.degrees(p0[4]):.1f}° "
          f"σ=10^{p0[5]:.2f} μr={p0[6]:.0f} k=10^{p0[7]:.3f} "
          f"φref={np.degrees(p0[8]):.1f}°")

    # Step 7：反演
    print(f"\n"+"="*60+f"\n  Step 7: 反演（模式{INVERSION_MODE}）\n"+"="*60)
    if   INVERSION_MODE == 1:
        popt, res = inv.invert_lm_only(p0)
    elif INVERSION_MODE == 2:
        p_a  = inv.invert_de(p0, maxiter=300, popsize=25)
        popt, res = inv.invert_lm(p_a)
    elif INVERSION_MODE == 3:
        popt, res = inv.invert_full(p0, de_iter=300, de_pop=25, lm_iter=1000)

    # Step 8：输出结果
    inv.print_results(popt)
    inv.plot_convergence()
    inv.plot_comparison(popt, p0_full=p0)
    inv.plot_channel_detail(popt)
    inv.plot_param_evolution()
    print("\n"+"="*60+"\n  完成\n"+"="*60)













import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares, differential_evolution, minimize_scalar
from scipy.signal import butter, filtfilt
import pandas as pd
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
mu0 = 4 * np.pi * 1e-7

# ===================================================================
#                       实 验 几 何 常 量
# ===================================================================
COIL_SIDE     = 0.50
N_TURNS       = 80
I_CURRENT     = 5.0
FREQ          = 2068.0
SENSOR_X      = 1.5
SENSOR_POS    = np.array([SENSOR_X, 0., 0.])
TARGET_LENGTH = 0.37
TARGET_RADIUS = 0.07
NI_TOTAL      = N_TURNS * I_CURRENT

# ===================================================================
#   线圈磁场
# ===================================================================

def square_loop_B_vec(P, side=COIL_SIDE, NI=NI_TOTAL, nint=50):
    h = side/2
    corners=[np.array([-h,-h,0.]),np.array([h,-h,0.]),
              np.array([h,h,0.]),np.array([-h,h,0.])]
    B=np.zeros(3); k_arr=np.arange(nint)+0.5
    for i in range(4):
        r1,r2=corners[i],corners[(i+1)%4]; dl=(r2-r1)/nint
        rp=r1[None,:]+k_arr[:,None]*dl[None,:]
        R=P[None,:]-rp; r=np.linalg.norm(R,axis=1,keepdims=True)
        B+=(mu0/(4*np.pi)*NI*np.cross(dl[None,:],R)/r**3).sum(axis=0)
    return B

def _validate_coil_field():
    def _ref(P,nint=2000):
        h=COIL_SIDE/2
        corners=[np.array([-h,-h,0.]),np.array([h,-h,0.]),
                 np.array([h,h,0.]),np.array([-h,h,0.])]
        B=np.zeros(3)
        for i in range(4):
            r1,r2=corners[i],corners[(i+1)%4]; dl=(r2-r1)/nint
            k_arr=np.arange(nint)+0.5
            rp=r1[None,:]+k_arr[:,None]*dl[None,:]
            R=P[None,:]-rp; r=np.linalg.norm(R,axis=1,keepdims=True)
            B+=(mu0/(4*np.pi)*NI_TOTAL*np.cross(dl[None,:],R)/r**3).sum(axis=0)
        return B
    ok=True
    for P in [np.array([1.5,0.,-1.0]),np.array([1.0,0.2,-0.8]),np.array([2.0,0.,-1.5])]:
        Ba=square_loop_B_vec(P); Bn=_ref(P)
        err=np.linalg.norm(Ba-Bn)/(np.linalg.norm(Bn)+1e-30)*100
        if err>0.1: print(f"  [警告] 线圈场误差{err:.3f}%"); ok=False
    if ok: print("  [✓] 线圈场验证通过")

print("验证线圈场...")
_validate_coil_field()

# ===================================================================
#   正 演 核 心：分布偶极子
# ===================================================================

def unit_vec(v):
    n=np.linalg.norm(v); return v/n if n>1e-12 else v

def demag(length, radius):
    a,b=length/2,radius
    if a<=b: return 1/3,1/3
    e=np.sqrt(1-(b/a)**2)
    Np=(1-e**2)/(2*e**3)*(np.log((1+e)/(1-e))-2*e)
    return Np,(1-Np)/2

def polarizability_scalar(freq, sigma, mur, seg_length, radius):
    omega=2*np.pi*freq
    vol=np.pi*radius**2*seg_length
    Np,Nt=demag(seg_length,radius)
    chi=mur-1
    cp=chi/(1+Np*chi); ct=chi/(1+Nt*chi)
    tp=mu0*sigma*radius**2/8; tt=mu0*sigma*radius**2/16
    return vol*(cp+1j*omega*tp), vol*(ct+1j*omega*tt)

def forward_distributed_vec(x_targets, y0, z0, sigma, mur, axis, phi_ref,
                              freq=FREQ, length=TARGET_LENGTH, radius=TARGET_RADIUS,
                              side=COIL_SIDE, NI=NI_TOTAL, sensor=SENSOR_POS,
                              n_seg=12):
    """分布偶极子正演，返回 (M,3) nT"""
    axis=unit_vec(np.asarray(axis,float))
    M=len(x_targets); seg_len=length/n_seg
    ap,at=polarizability_scalar(freq,sigma,mur,seg_len,radius)
    uu=np.outer(axis,axis)
    A=at*np.eye(3)+(ap-at)*uu

    offsets=np.linspace(-length/2,length/2,n_seg,endpoint=False)+seg_len/2
    d_seg=np.outer(offsets,axis)
    B_all=np.zeros((M,3),dtype=complex)

    for j in range(n_seg):
        dx,dy,dz=d_seg[j]
        x_seg=x_targets+dx; y_seg=y0+dy; z_seg=z0+dz
        Hp_j=np.zeros((M,3))
        for i in range(M):
            Hp_j[i]=square_loop_B_vec(np.array([x_seg[i],y_seg,z_seg]),
                                       side=side,NI=NI)/mu0
        m_j=Hp_j.astype(complex)@A.T
        tc=np.column_stack([x_seg,np.full(M,y_seg),np.full(M,z_seg)])
        R=sensor-tc; r=np.linalg.norm(R,axis=1); mR=np.sum(m_j*R,axis=1)
        B_all+=mu0/(4*np.pi)*(3*R*mR[:,None]/r[:,None]**5-m_j/r[:,None]**3)

    return (B_all*np.exp(1j*phi_ref)).real*1e9

# ===================================================================
#   数 据 读 取 & 预 处 理
# ===================================================================

def butter_lp(fc,fs,order=4):
    b,a=butter(order,fc/(fs/2),btype='low'); return b,a

def lock_in(sig,fs,fref,b,a,skip_s=10,tail_s=6):
    N1=int(skip_s*fs); N2=int(tail_s*fs)
    sig=sig-np.mean(sig[:N1]); t=np.arange(len(sig))/fs
    Ir=filtfilt(b,a,sig*np.cos(2*np.pi*fref*t))
    Qi=filtfilt(b,a,sig*np.sin(2*np.pi*fref*t))
    z=2*(Ir+1j*Qi)
    return z[N1:-N2] if len(z)>N1+N2 else z[N1:]

def detect_freq(sig,fs,f0):
    N=len(sig); fax=(np.arange(N)-N//2)*(fs/N)
    sp=np.abs(np.fft.fftshift(np.fft.fft(sig))*2/N)
    i0=np.argmin(np.abs(fax-f0))
    rng=np.arange(max(0,i0-int(5*fs)),min(N,i0+int(5*fs)+1))
    return fax[rng[np.argmax(sp[rng])]]

def remove_baseline_robust(sig, x_coord, far_frac=0.25):
    """两端线性拟合去基线"""
    N=len(sig); n=max(10,int(N*far_frac))
    idx=np.concatenate([np.arange(n),np.arange(N-n,N)])
    coeffs=np.polyfit(x_coord[idx],sig[idx],1)
    bl=np.polyval(coeffs,x_coord)
    return sig-bl, bl

def load_and_process(filename,fs=25000,f0=2068,sen=10,
                     start_cut=1.0,skip_s=10,tail_s=6):
    calib=sen/1e5
    raw=pd.read_csv(filename,header=None,sep=r'\s+').values
    dc=raw[:,1:4]/calib; N=len(dc); t=np.arange(N)/fs
    print(f"数据: {N}点, {N/fs:.1f}s")

    fig,axs=plt.subplots(3,1,figsize=(13,8))
    for i,nm in enumerate(['X','Y','Z']):
        axs[i].plot(t,dc[:,i],lw=0.8); axs[i].set_title(f'{nm}轴原始信号',fontsize=14)
        axs[i].set_ylabel('B(nT)',fontsize=12); axs[i].grid(True)
    axs[2].set_xlabel('Time(s)',fontsize=12); plt.tight_layout(); plt.show()

    b,a=butter_lp(3,fs); skip=int(start_cut*fs)
    re_list,im_list,t_out=[],[],None
    for ch in range(3):
        fref=detect_freq(dc[:,ch],fs,f0)
        print(f"  第{ch+1}轴频率: {fref:.2f}Hz")
        z=lock_in(dc[skip:,ch],fs,fref,b,a,skip_s,tail_s)
        re_list.append(z.real.copy()); im_list.append(z.imag.copy())
        if ch==0:
            n0=skip+int(skip_s*fs)
            t_out=t[n0:n0+len(z.real)]-t[int(skip_s*fs)]
    M=min(len(r) for r in re_list)
    data_re=np.column_stack([r[:M] for r in re_list])
    data_im=np.column_stack([r[:M] for r in im_list])
    t_out=t_out[:M]

    print("  [基线去除] 各轴线性基线...")
    for ch in range(3):
        data_re[:,ch],bl=remove_baseline_robust(data_re[:,ch],t_out)
        print(f"    {['X','Y','Z'][ch]}轴: 端值差={bl[-1]-bl[0]:.3f}nT")

    fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True)
    for i,nm in enumerate(['X','Y','Z']):
        c=['r','g','b'][i]
        axs[i].plot(t_out,data_re[:,i],c,lw=2,label='同相(已去基线)')
        axs[i].plot(t_out,data_im[:,i],c,lw=1.2,ls='--',alpha=0.6,label='正交')
        axs[i].set_ylabel(f'{nm}(nT)',fontsize=13); axs[i].legend(fontsize=11); axs[i].grid(True)
    axs[0].set_title('锁相输出（基线已去）',fontsize=15)
    axs[2].set_xlabel('Time(s)',fontsize=12); plt.tight_layout(); plt.show()
    return data_re,data_im,t_out

# ===================================================================
#   速 度 & 峰 值 估 计
# ===================================================================

def estimate_velocity_and_peak(data_re,t_axis,depth_guess=1.0):
    amp=np.sqrt(np.sum(data_re**2,axis=1))
    pi=np.argmax(amp); pv=amp[pi]; half=pv/2; t_pk=t_axis[pi]
    left=np.where(amp[:pi]<half)[0]; right=np.where(amp[pi:]<half)[0]
    if len(left)==0 or len(right)==0:
        print("  无法估计速度，使用默认值"); return None,t_pk
    fwhm=t_axis[pi+right[0]]-t_axis[left[-1]]
    v_est=1.155*depth_guess/fwhm
    print(f"  峰值={pv:.2f}nT  FWHM={fwhm:.3f}s  深度先验={depth_guess}m → v={v_est:.4f}m/s")
    print(f"  峰值时刻 t_peak={t_pk:.3f}s")
    for i,nm in enumerate(['Bx','By','Bz']):
        print(f"    {nm}峰={np.max(np.abs(data_re[:,i])):.2f}nT")
    return v_est,t_pk

# ===================================================================
#   相 位 扫 描（粗+精）
# ===================================================================

def estimate_phi_ref(obs_re, x_target, z0=-1.0, sigma=3e6, mur=80, axis=None):
    """固定其他参数，扫描 phi_ref 最小化加权残差"""
    if axis is None: axis=np.array([0.,1.,0.])
    obs_flat=obs_re.ravel()
    amp=np.sqrt(np.sum(obs_re**2,axis=1))
    w=np.repeat(np.maximum(amp/amp.max(),0.05),3)

    def cost(phi):
        pred=forward_distributed_vec(x_target,0.,z0,sigma,mur,axis,phi).ravel()
        pp=np.dot(pred*w,pred); oo=np.dot(obs_flat*w,obs_flat)
        if pp<1e-30: return 1e10
        k=np.dot(pred*w,obs_flat)/pp
        r=(pred*k-obs_flat)*w
        return np.dot(r,r)/(np.dot(obs_flat*w,obs_flat)+1e-30)

    phis=np.linspace(0,2*np.pi,720)
    costs=np.array([cost(p) for p in phis])
    phi0=phis[np.argmin(costs)]
    res=minimize_scalar(cost,bounds=(phi0-0.15,phi0+0.15),method='bounded')
    phi_opt=res.x%(2*np.pi)
    print(f"  最优相位: φ={np.degrees(phi_opt):.1f}°")

    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(np.degrees(phis),costs,'b-',lw=1.5)
    ax.axvline(np.degrees(phi_opt),color='r',ls='--',lw=2,label=f'φ={np.degrees(phi_opt):.1f}°')
    ax.set_xlabel('φ(°)',fontsize=14); ax.set_ylabel('加权残差',fontsize=14)
    ax.set_title('相位扫描',fontsize=15); ax.legend(); ax.grid(True,alpha=0.3)
    plt.tight_layout(); plt.show()
    return phi_opt

# ===================================================================
#   网 格 扫 描
# ===================================================================

def grid_scan(x_target, obs_re, depths, sigmas, murs, thetas, phi_axes,
              phi_ref=0.0, top_n=5):
    total=len(depths)*len(sigmas)*len(murs)*len(thetas)*len(phi_axes)
    print(f"\n网格扫描 {total}组...")
    best_rms=np.inf; best_params=None
    obs_flat=obs_re.ravel()
    amp=np.sqrt(np.sum(obs_re**2,axis=1))
    w=np.repeat(np.maximum(amp/amp.max(),0.05),3)
    results=[]
    for z0 in depths:
        for theta in thetas:
            for phi_ax in phi_axes:
                axis=np.array([np.sin(theta)*np.cos(phi_ax),
                               np.sin(theta)*np.sin(phi_ax),np.cos(theta)])
                for sig in sigmas:
                    for mr in murs:
                        pred=forward_distributed_vec(x_target,0.,z0,sig,mr,axis,phi_ref)
                        pf=pred.ravel(); pp=np.dot(pf*w,pf)
                        if pp<1e-30: continue
                        k=np.dot(pf*w,obs_flat)/pp
                        rms=np.sqrt(np.mean(((pf*k-obs_flat)*w)**2))
                        results.append((rms,z0,theta,phi_ax,sig,mr,k))
                        if rms<best_rms: best_rms=rms; best_params=(z0,theta,phi_ax,sig,mr,k)
    results.sort(key=lambda x:x[0])
    print(f"\nTop{top_n}:")
    print(f"  {'RMS':>8} {'z0':>6} {'θ°':>7} {'φ°':>7} {'σ':>10} {'μr':>5} {'k':>10}")
    for r in results[:top_n]:
        print(f"  {r[0]:8.4f} {r[1]:6.2f} {np.degrees(r[2]):7.1f} "
              f"{np.degrees(r[3]):7.1f} {r[4]:10.2e} {r[5]:5.0f} {r[6]:10.4f}")
    return best_params,results

# ===================================================================
#   反 演 类 V10
#
#   核心修改（解决By/Bz拟合奇怪问题）：
#
#   【问题根源】V9中 phi_ref + log10_k + dc_x/y/z 五个参数存在严重耦合：
#     - phi_ref 旋转了各轴信号的"形状"
#     - k 缩放幅度
#     - dc_x/y/z 平移各轴
#   优化器会找到退化解：把By/Bz的真实波形"旋转+平移"成完全不同的形状，
#   然后用DC偏置补偿剩余误差，导致By看起来像常数、Bz整体下移。
#
#   【解决策略】
#   1. 去掉 phi_ref 作为反演参数，改为预先固定（在反演前用扫描确定）
#   2. 去掉每轴独立DC参数，改为一个标量 dc_scale（信号整体偏置）
#      且只允许小范围：±max(obs)*0.15，防止吸收真实信号
#   3. 分三阶段反演：
#      阶段A：固定phi_ref，只优化 [y0,z0,theta,phi_axis,log10σ,mur,log10_k]
#      阶段B：在阶段A结果附近，松开 y0 和 phi_ref 微调
#      阶段C：LM精细收敛
#   4. 残差用"归一化各轴"权重：每轴除以该轴RMS，避免Bz大幅值压制Bx小幅值
# ===================================================================

class MovingTargetInversionV10:
    """
    参数（8维）:
      [y0, z0, theta, phi_axis, log10σ, mur, log10_k, dc_global]
    phi_ref 在类外预先确定并固定，不参与反演。
    dc_global: 三轴共用的信号整体偏置比例（受严格限制）。
    """
    N_SEG = 12

    def __init__(self, x_target, obs_re, phi_ref,
                 side=COIL_SIDE, Nturns=N_TURNS, I=I_CURRENT, freq=FREQ,
                 length=TARGET_LENGTH, radius=TARGET_RADIUS,
                 sensor_pos=None, noise_floor=0.3):
        self.x_target   = np.asarray(x_target,float)
        self.obs_re     = np.asarray(obs_re,float)
        self.phi_ref    = float(phi_ref)      # 固定，不参与反演
        self.side       = side
        self.NI         = Nturns*I
        self.freq       = freq
        self.length     = length
        self.radius     = radius
        self.sensor_pos = np.asarray(sensor_pos or SENSOR_POS,float)
        self.M          = len(x_target)

        self.pnames=['y0','z0','theta','phi_axis',
                     'log10σ','mur','log10_k',
                     'dc_x','dc_y','dc_z']
        self.nparam=10
        self.mask=[True]*10
        self.fixed=np.array([0.,-1.,np.pi/2,np.pi/2,6.,80.,0.,0.,0.,0.])
        self.d_obs=self.obs_re.ravel()
        self.history={'iter':[],'rms':[],'params':[]}

        # 各轴归一化权重（每轴RMS归一化，峰值区增强）
        amp=np.sqrt(np.sum(self.obs_re**2,axis=1))         # (M,)合矢量
        amp_w=np.maximum(amp/(amp.max()+1e-30),noise_floor)
        # 各轴RMS
        ch_rms=np.array([np.sqrt(np.mean(self.obs_re[:,i]**2))+1e-30
                          for i in range(3)])
        # 权重矩阵 (M,3)
        W=amp_w[:,None]/ch_rms[None,:]
        self._weight=W.ravel()   # (3M,)

        # DC 允许范围：±信号最大幅值的15%
        self._dc_max=np.max(np.abs(self.obs_re),axis=0)*0.15+0.5  # (3,)

    def set_mask(self,m): self.mask=list(m)
    def set_fixed(self,v): self.fixed=np.asarray(v,float)

    def _to_full(self,p_inv):
        pf=self.fixed.copy(); j=0
        for i in range(self.nparam):
            if self.mask[i]: pf[i]=p_inv[j]; j+=1
        return pf

    def _to_inv(self,pf):
        return np.array([pf[i] for i in range(self.nparam) if self.mask[i]])

    def get_bounds(self):
        dc=self._dc_max
        all_b=[
            (-3.,  3.),          # y0
            (-5., -0.1),         # z0
            (0.01, np.pi-0.01),  # theta
            (0.,   2*np.pi),     # phi_axis
            (2.,   8.),          # log10σ
            (1.,   500.),        # mur
            (-4.,  4.),          # log10_k
            (-dc[0],dc[0]),      # dc_x  ← 严格限制
            (-dc[1],dc[1]),      # dc_y
            (-dc[2],dc[2]),      # dc_z
        ]
        lb=[all_b[i][0] for i in range(self.nparam) if self.mask[i]]
        ub=[all_b[i][1] for i in range(self.nparam) if self.mask[i]]
        return lb,ub

    def forward(self,pf):
        y0,z0,theta,phi_ax,lgsig,mur,lgk,dc_x,dc_y,dc_z=pf
        sigma=10.**lgsig; k=10.**lgk
        axis=np.array([np.sin(theta)*np.cos(phi_ax),
                        np.sin(theta)*np.sin(phi_ax),np.cos(theta)])
        Bs=forward_distributed_vec(
            self.x_target,y0,z0,sigma,mur,axis,self.phi_ref,
            freq=self.freq,length=self.length,radius=self.radius,
            side=self.side,NI=self.NI,sensor=self.sensor_pos,
            n_seg=self.N_SEG)*k
        Bs[:,0]+=dc_x; Bs[:,1]+=dc_y; Bs[:,2]+=dc_z
        return Bs

    def residual(self,p_inv):
        pf=self._to_full(p_inv)
        try: d_pred=self.forward(pf).ravel()
        except: return np.ones_like(self.d_obs)*1e10
        res=(d_pred-self.d_obs)*self._weight
        self.history['iter'].append(len(self.history['iter']))
        self.history['rms'].append(float(np.sqrt(np.mean(res**2))))
        self.history['params'].append(pf.copy())
        return res

    def objective(self,p_inv):
        return np.sum(self.residual(p_inv)**2)

    # ── 阶段A：DE全局搜索（dc固定为0，稳定搜索主参数）
    def invert_de_stage_a(self,p0_full,maxiter=200,popsize=20,seed=42,ds=2):
        print("\n  [阶段A] DE全局搜索（dc=0固定）")
        # 固定dc为0
        pf=p0_full.copy(); pf[7:10]=0.
        self.set_fixed(pf)
        # 只优化前7个参数
        mask_a=[True,True,True,True,True,True,True,False,False,False]
        self.set_mask(mask_a)
        lb,ub=self.get_bounds()

        idx=np.arange(0,self.M,ds); xd=self.x_target[idx]
        od=self.obs_re[idx].ravel()
        wd=self._weight.reshape(self.M,3)[idx].ravel()

        def obj(p_inv):
            pf2=self._to_full(p_inv)
            y0,z0,theta,phi_ax,lgsig,mur,lgk=pf2[:7]
            sigma=10.**lgsig; k=10.**lgk
            axis=np.array([np.sin(theta)*np.cos(phi_ax),
                           np.sin(theta)*np.sin(phi_ax),np.cos(theta)])
            pred=forward_distributed_vec(
                xd,y0,z0,sigma,mur,axis,self.phi_ref,
                freq=self.freq,length=self.length,radius=self.radius,
                side=self.side,NI=self.NI,sensor=self.sensor_pos,
                n_seg=self.N_SEG).ravel()*k
            r=(pred-od)*wd
            rms=float(np.sqrt(np.mean(r**2)))
            self.history['iter'].append(len(self.history['iter']))
            self.history['rms'].append(rms); self.history['params'].append(pf2.copy())
            return np.sum(r**2)

        self.history={'iter':[],'rms':[],'params':[]}
        t0=time.time()
        res=differential_evolution(obj,list(zip(lb,ub)),
                                   maxiter=maxiter,popsize=popsize,
                                   tol=1e-10,seed=seed,disp=True,
                                   polish=True,workers=1)
        dt=time.time()-t0
        popt=self._to_full(res.x)
        print(f"  阶段A 耗时:{dt:.1f}s | fun={res.fun:.4e}")
        y0,z0,th,ph,ls,mr,lk=popt[:7]
        print(f"  y0={y0:.3f} z0={z0:.3f} θ={np.degrees(th):.1f}° "
              f"φ={np.degrees(ph):.1f}° σ=10^{ls:.2f} μr={mr:.1f} k=10^{lk:.3f}")
        return popt

    # ── 阶段B：LM精细（松开dc，小范围搜索）
    def invert_lm_stage_b(self,p0_full,max_iter=800):
        print("\n  [阶段B] LM精细反演（含dc）")
        self.set_fixed(p0_full)
        self.set_mask([True]*10)
        p0=self._to_inv(p0_full)
        lb,ub=self.get_bounds()
        self.history={'iter':[],'rms':[],'params':[]}
        t0=time.time()
        res=least_squares(self.residual,p0,bounds=(lb,ub),method='trf',
                          max_nfev=max_iter*sum(self.mask),
                          ftol=1e-14,xtol=1e-14,gtol=1e-14,verbose=2)
        dt=time.time()-t0
        popt=self._to_full(res.x)
        print(f"  阶段B 耗时:{dt:.1f}s | cost={res.cost:.4e}")
        return popt,res

    def invert_full(self,p0_full,de_iter=200,de_pop=20,lm_iter=800,de_ds=2):
        """完整两阶段反演：A(DE无DC) → B(LM含DC)"""
        print("★"*60+"\n  V10 两阶段反演\n"+"★"*60)
        p_a=self.invert_de_stage_a(p0_full,maxiter=de_iter,
                                    popsize=de_pop,ds=de_ds)
        popt,res=self.invert_lm_stage_b(p_a,max_iter=lm_iter)
        return popt,res

    def invert_lm_only(self,p0_full,max_iter=800):
        """仅LM（用于调试）"""
        return self.invert_lm_stage_b(p0_full,max_iter)

    def print_results(self,popt):
        y0,z0,theta,phi_a,lgsig,mur,lgk,dc_x,dc_y,dc_z=popt
        print("\n"+"="*60+"\n  反 演 结 果（V10）\n"+"="*60)
        for nm,v in zip(['y0(m)','z0(m)','θ(°)','φ(°)',
                          'log10σ','μr','log10_k',
                          'dc_x(nT)','dc_y(nT)','dc_z(nT)'],
                         [y0,z0,np.degrees(theta),np.degrees(phi_a),
                          lgsig,mur,lgk,dc_x,dc_y,dc_z]):
            print(f"  {nm:<14}: {v:>12.4f}")
        print("-"*60)
        print(f"  深度      : {abs(z0):.4f} m")
        print(f"  电导率    : {10**lgsig:.3e} S/m")
        print(f"  μr        : {mur:.2f}")
        print(f"  k         : {10**lgk:.5f}")
        print(f"  phi_ref   : {np.degrees(self.phi_ref):.2f}° [固定]")
        print(f"  DC偏置    : [{dc_x:.3f}, {dc_y:.3f}, {dc_z:.3f}] nT")
        axis=np.array([np.sin(theta)*np.cos(phi_a),
                        np.sin(theta)*np.sin(phi_a),np.cos(theta)])
        print(f"  轴向      : [{axis[0]:.3f},{axis[1]:.3f},{axis[2]:.3f}]")
        print("="*60)

    def plot_convergence(self):
        if not self.history['rms']: return
        fig,ax=plt.subplots(figsize=(10,5))
        ax.semilogy(self.history['iter'],self.history['rms'],'b.-',lw=1.5,ms=2)
        ax.set_xlabel('迭代次数',fontsize=16); ax.set_ylabel('加权RMS',fontsize=16)
        ax.set_title('收敛曲线（V10）',fontsize=18); ax.grid(True,alpha=0.3)
        plt.tight_layout(); plt.show()

    def plot_comparison(self,popt,p0_full=None):
        x=self.x_target-SENSOR_X
        pred=self.forward(popt)
        comp=['Bx','By','Bz']
        cols=[('red','darkred'),('green','darkgreen'),('blue','darkblue')]
        ncols=3 if p0_full is not None else 2
        fig,axes=plt.subplots(3,ncols,figsize=(6*ncols,14))
        for i in range(3):
            obs=self.obs_re[:,i]; prd=pred[:,i]
            rms_i=np.sqrt(np.mean((prd-obs)**2))
            corr=np.corrcoef(obs,prd)[0,1]
            axes[i,0].plot(x,obs,color=cols[i][0],lw=2.5,label=f'{comp[i]} 观测')
            axes[i,0].plot(x,prd,color=cols[i][1],lw=2,ls='--',
                           label=f'{comp[i]} 反演 r={corr:.3f}')
            axes[i,0].set_ylabel(f'{comp[i]}(nT)',fontsize=15)
            axes[i,0].legend(fontsize=12); axes[i,0].grid(True,alpha=0.3)
            if i==0: axes[i,0].set_title('拟合对比（V10）',fontsize=16)
            axes[i,1].plot(x,prd-obs,'k-',lw=1.5)
            axes[i,1].axhline(0,color='gray',ls='--',alpha=0.6)
            axes[i,1].set_ylabel(f'残差(nT)',fontsize=15)
            axes[i,1].set_title(f'{comp[i]} RMS={rms_i:.2f}nT',fontsize=14)
            axes[i,1].grid(True,alpha=0.3)
            if p0_full is not None:
                pred0=self.forward(p0_full)
                axes[i,2].plot(x,obs,color=cols[i][0],lw=2.5,alpha=0.8,label='观测')
                axes[i,2].plot(x,pred0[:,i],'gray',lw=2,ls=':',label='初始')
                axes[i,2].plot(x,prd,color=cols[i][1],lw=2,ls='--',label='反演')
                axes[i,2].set_ylabel(f'{comp[i]}(nT)',fontsize=15)
                axes[i,2].legend(fontsize=11); axes[i,2].grid(True,alpha=0.3)
                if i==0: axes[i,2].set_title('综合对比',fontsize=16)
        for i in range(3):
            for j in range(ncols):
                axes[i,j].set_xlabel('目标相对传感器x偏移(m)',fontsize=12)
        plt.suptitle(f'V10 反演结果  phi_ref={np.degrees(self.phi_ref):.1f}°',fontsize=18)
        plt.tight_layout(); plt.show()

    def plot_param_evolution(self):
        if not self.history['params']: return
        arr=np.array(self.history['params'])
        labels=['y0','z0','θ','φ','log₁₀σ','μr','log₁₀k','dc_x','dc_y','dc_z']
        active=[i for i in range(self.nparam) if self.mask[i]]
        ncols=min(len(active),4); nrows=int(np.ceil(len(active)/ncols))
        fig,axes=plt.subplots(nrows,ncols,figsize=(5*ncols,4*nrows))
        axes=np.atleast_2d(axes)
        for k,idx in enumerate(active):
            r,c=divmod(k,ncols)
            axes[r,c].plot(arr[:,idx],'b-',lw=1.2)
            axes[r,c].set_title(labels[idx],fontsize=13)
            axes[r,c].set_xlabel('迭代',fontsize=11); axes[r,c].grid(True,alpha=0.3)
        for k in range(len(active),nrows*ncols):
            r,c=divmod(k,ncols); axes[r,c].set_visible(False)
        plt.suptitle('参数收敛（V10）',fontsize=16); plt.tight_layout(); plt.show()

    # ── 诊断：单独查看各轴拟合质量
    def plot_channel_detail(self,popt):
        x=self.x_target-SENSOR_X; pred=self.forward(popt)
        comp=['Bx','By','Bz']; cols=['r','g','b']
        fig,axes=plt.subplots(3,3,figsize=(18,12))
        for i in range(3):
            obs=self.obs_re[:,i]; prd=pred[:,i]; res=prd-obs
            rms=np.sqrt(np.mean(res**2)); corr=np.corrcoef(obs,prd)[0,1]
            # 左：波形对比
            axes[i,0].plot(x,obs,cols[i],lw=2.5,label='观测')
            axes[i,0].plot(x,prd,'k--',lw=2,label=f'反演 r={corr:.3f}')
            axes[i,0].set_ylabel(f'{comp[i]}(nT)',fontsize=14)
            axes[i,0].set_title(f'{comp[i]} 波形对比',fontsize=14)
            axes[i,0].legend(fontsize=12); axes[i,0].grid(True,alpha=0.3)
            # 中：残差
            axes[i,1].plot(x,res,'k-',lw=1.5)
            axes[i,1].axhline(0,color='gray',ls='--'); axes[i,1].grid(True,alpha=0.3)
            axes[i,1].set_ylabel('残差(nT)',fontsize=14)
            axes[i,1].set_title(f'残差  RMS={rms:.2f}nT',fontsize=14)
            # 右：散点图（观测 vs 拟合）
            axes[i,2].scatter(obs,prd,c=cols[i],s=5,alpha=0.5)
            mn=min(obs.min(),prd.min()); mx=max(obs.max(),prd.max())
            axes[i,2].plot([mn,mx],[mn,mx],'k--',lw=1.5)
            axes[i,2].set_xlabel('观测(nT)',fontsize=12); axes[i,2].set_ylabel('拟合(nT)',fontsize=12)
            axes[i,2].set_title(f'相关系数 r={corr:.4f}',fontsize=14); axes[i,2].grid(True,alpha=0.3)
            for j in range(3): axes[i,j].set_xlabel('目标x偏移(m)' if j<2 else '观测(nT)',fontsize=11)
        plt.suptitle('各轴拟合详细诊断（V10）',fontsize=18); plt.tight_layout(); plt.show()


# ===================================================================
#                           主 程 序
# ===================================================================

if __name__ == "__main__":
    np.random.seed(42)

    # ──────────────── 用户配置 ────────────────
    DATA_FILE        = '17.txt'
    SEN              = 10
    TARGET_VELOCITY  = None
    DEPTH_GUESS      = 1.0
    INVERSION_MODE   = 3        # 1=仅LM  2=仅DE+LM(两阶段)  3=完整流程
    SIGNAL_RANGE_SEC = None
    N_DS             = 150
    N_SEG            = 12
    # ─────────────────────────────────────────

    MovingTargetInversionV10.N_SEG = N_SEG

    # Step 1：读取 & 预处理（含基线去除）
    print("="*60+"\n  Step 1: 读取数据\n"+"="*60)
    try:
        data_re,data_im,t_axis=load_and_process(DATA_FILE,sen=SEN)
    except FileNotFoundError:
        print(f"[未找到{DATA_FILE}，使用分布偶极子模拟数据]")
        t_axis=np.linspace(0,20,1000)
        v_sim=0.25; z_sim=-1.0
        x_sim=v_sim*(t_axis-10.)+SENSOR_X
        ax_sim=np.array([0.,1.,0.])
        data_re=forward_distributed_vec(x_sim,0.,z_sim,3e6,80.,ax_sim,
                                         np.pi/4,n_seg=N_SEG)
        data_im=data_re*0.1
        # 人为加偏置测试
        data_re[:,0]+=4.; data_re[:,1]+=6.; data_re[:,2]-=3.
        data_re+=np.random.randn(*data_re.shape)*0.5
        for ch in range(3):
            data_re[:,ch],_=remove_baseline_robust(data_re[:,ch],t_axis)
        print(f"模拟: Bx={np.max(np.abs(data_re[:,0])):.1f} "
              f"By={np.max(np.abs(data_re[:,1])):.1f} "
              f"Bz={np.max(np.abs(data_re[:,2])):.1f} nT")

    # Step 2：截取
    if SIGNAL_RANGE_SEC is not None:
        t0s,t1s=SIGNAL_RANGE_SEC
        mk=(t_axis>=t0s)&(t_axis<=t1s)
        t_axis=t_axis[mk]; data_re=data_re[mk]; data_im=data_im[mk]

    # Step 3：速度估计
    print("\n"+"="*60+"\n  Step 3: 速度估计\n"+"="*60)
    v_est,t_peak=estimate_velocity_and_peak(data_re,t_axis,DEPTH_GUESS)
    TARGET_VELOCITY=v_est if (TARGET_VELOCITY is None and v_est is not None) else \
                    (TARGET_VELOCITY or 0.3)
    print(f"  → 速度: {TARGET_VELOCITY:.4f} m/s")

    # Step 4：时间→x坐标 & 下采样
    x_target=TARGET_VELOCITY*(t_axis-t_peak)+SENSOR_X
    print(f"  x范围: [{x_target.min():.2f}, {x_target.max():.2f}]m")
    step=max(1,len(x_target)//N_DS)
    x_ds=x_target[::step]; re_ds=data_re[::step]
    print(f"  反演点数: {len(x_ds)}")

    # 绘制反演输入数据
    fig,axs=plt.subplots(3,1,figsize=(14,9),sharex=True)
    for i,nm in enumerate(['Bx','By','Bz']):
        axs[i].plot(x_ds-SENSOR_X,re_ds[:,i],['r','g','b'][i],lw=2.5)
        axs[i].set_ylabel(f'{nm}(nT)',fontsize=15); axs[i].grid(True,alpha=0.3)
        axs[i].axhline(0,color='gray',ls='--',alpha=0.4)
    axs[0].set_title('反演输入数据（基线已去）',fontsize=17)
    axs[2].set_xlabel('目标相对传感器x偏移(m)',fontsize=14)
    plt.tight_layout(); plt.show()

    # Step 5：网格扫描（使用幅度加权，phi_ref=0先扫）
    print("\n"+"="*60+"\n  Step 5: 网格扫描\n"+"="*60)
    depths_g =[-.5,-.8,-1.,-1.2,-1.5,-2.,-2.5,-3.]
    sigmas_g =[1e4,1e5,5e5,1e6,3e6,1e7]
    murs_g   =[1,10,50,80,150,300]
    thetas_g =[np.pi/6,np.pi/4,np.pi/3,np.pi/2,2*np.pi/3,3*np.pi/4]
    phi_ax_g =[0.,np.pi/6,np.pi/4,np.pi/3,np.pi/2,
               2*np.pi/3,3*np.pi/4,np.pi]

    (z0b,thb,phb,sigb,mrb,kb),_=grid_scan(
        x_ds,re_ds,depths_g,sigmas_g,murs_g,thetas_g,phi_ax_g,phi_ref=0.)

    # Step 6：精细相位估计
    print("\n"+"="*60+"\n  Step 6: 相位估计\n"+"="*60)
    ax_best=np.array([np.sin(thb)*np.cos(phb),
                       np.sin(thb)*np.sin(phb),np.cos(thb)])
    phi_ref=estimate_phi_ref(re_ds,x_ds,z0=z0b,sigma=sigb,mur=mrb,axis=ax_best)

    # 用新相位重扫
    print("\n用 phi_ref 重新扫描...")
    (z0b,thb,phb,sigb,mrb,kb),_=grid_scan(
        x_ds,re_ds,depths_g,sigmas_g,murs_g,thetas_g,phi_ax_g,phi_ref=phi_ref)

    # Step 7：构建初始参数
    print("\n"+"="*60+"\n  Step 7: 初始模型\n"+"="*60)
    if kb<0:
        phi_ref=(phi_ref+np.pi)%(2*np.pi); kb=-kb
        print(f"  k<0，相位+π → {np.degrees(phi_ref):.1f}°")

    # 估计初始DC（两端平均，作为初值参考，实际由反演决定）
    M=len(x_ds); n_far=max(5,int(M*0.15))
    dc_init=np.mean(np.vstack([re_ds[:n_far],re_ds[-n_far:]]),axis=0)
    print(f"  端点DC估计: Bx={dc_init[0]:.2f} By={dc_init[1]:.2f} Bz={dc_init[2]:.2f} nT")
    # 限制初始DC不超过最大允许值
    obs_max=np.max(np.abs(re_ds),axis=0)*0.15+0.5
    dc_init=np.clip(dc_init,-obs_max,obs_max)

    p0=np.array([0.,z0b,thb,phb,
                  np.log10(max(sigb,1.)),float(mrb),
                  np.log10(max(abs(kb),1e-8)),
                  dc_init[0],dc_init[1],dc_init[2]])

    # 预检 k（中心区域，去DC后比较）
    inv=MovingTargetInversionV10(x_target=x_ds,obs_re=re_ds,phi_ref=phi_ref)
    inv.N_SEG=N_SEG; inv.set_mask([True]*10); inv.set_fixed(p0)
    pred0=inv.forward(p0)
    cx=len(x_ds)//2; hw=max(5,len(x_ds)//8)
    obs_c=re_ds[cx-hw:cx+hw]-dc_init[None,:]
    prd_c=(pred0-dc_init[None,:])[cx-hw:cx+hw]
    obs_pk=np.max(np.abs(obs_c)); pr_pk=np.max(np.abs(prd_c))
    ratio=obs_pk/(pr_pk+1e-30)
    print(f"  预检: 观测峰={obs_pk:.2f} 正演峰={pr_pk:.2f} 比值={ratio:.3f}")
    if ratio>1.5 or ratio<0.667:
        adj=np.log10(ratio)
        print(f"  [修正k] log10_k += {adj:.3f}")
        p0[6]+=adj; inv.set_fixed(p0)
    print(f"\n初始参数: z0={p0[1]:.2f}m θ={np.degrees(p0[2]):.1f}° "
          f"φ={np.degrees(p0[3]):.1f}° σ=10^{p0[4]:.2f} μr={p0[5]:.0f} "
          f"k=10^{p0[6]:.3f}")

    # Step 8：反演
    print(f"\n"+"="*60+f"\n  Step 8: 反演（模式{INVERSION_MODE}）\n"+"="*60)
    if   INVERSION_MODE==1:
        inv.set_mask([True]*10)
        popt,res=inv.invert_lm_only(p0)
    elif INVERSION_MODE==2:
        p_a=inv.invert_de_stage_a(p0,maxiter=300,popsize=20)
        popt,res=inv.invert_lm_stage_b(p_a)
    elif INVERSION_MODE==3:
        popt,res=inv.invert_full(p0,de_iter=200,de_pop=20,lm_iter=800)

    # Step 9：输出结果
    inv.print_results(popt)
    inv.plot_convergence()
    inv.plot_comparison(popt,p0_full=p0)
    inv.plot_channel_detail(popt)
    inv.plot_param_evolution()
    print("\n"+"="*60+"\n  完成\n"+"="*60)
'''
