"""
生成离散LQR值函数曲面数据的Python脚本
对应MATLAB代码：离散LQR值函数曲面与山谷线可视化（扩展版）
"""

import numpy as np
import json

# 系统参数（一维系统示例）
A = 0.8        # 系统矩阵 
B = 1          # 控制矩阵 
Q = 1          # 状态权重 
R = 1          # 控制权重 
x0 = 5         # 初始状态 
N = 10         # 总时间步长 

print("开始计算离散LQR数据...")

# === 1. 逆向递推求解P_k（动态规划核心） ===
P = np.zeros(N+1)  # 初始化P_k序列
P[N] = Q           # 终端条件P_N=Q_N (MATLAB中索引从1开始，这里从0开始)

K_opt = np.zeros(N)  # 存储最优控制增益

# Riccati逆向递推
for k in range(N-1, -1, -1):
    # 注意：MATLAB中P(k+1)对应这里的P[k+1]
    K_opt[k] = (R + B * P[k+1] * B) ** (-1) * (B * P[k+1] * A)  # 时变增益
    P[k] = Q + A * P[k+1] * A - A * P[k+1] * B * K_opt[k]       # Riccati方程

# === 2. 前向仿真计算最优轨迹 ===
x_opt = np.zeros(N+1)
u_opt = np.zeros(N)
x_opt[0] = x0

for k in range(N):
    u_opt[k] = -K_opt[k] * x_opt[k]
    if k < N-1:
        x_opt[k+1] = A * x_opt[k] + B * u_opt[k]

# === 3. 创建状态-时间网格 ===
x_range = np.linspace(-10, 10, 50)   # 状态范围
k_range = np.arange(1, N+1)          # 时间步范围 (1到N)
X, K = np.meshgrid(x_range, k_range)

# === 4. 计算状态值函数曲面 V_k(x) ===
V_x = np.zeros_like(X)
for i, k in enumerate(k_range):
    # 注意：MATLAB中P(k)对应这里的P[k-1]（因为MATLAB索引从1开始）
    V_x[i, :] = P[k-1] * (x_range ** 2)  # V_k(x) = x^T P_k x

# === 5. 创建控制-时间网格并计算控制值函数 ===
u_range = np.linspace(-8, 8, 50)          # 控制输入范围
# 注意：最后一时刻无控制，所以只到N-1
K_u_vals = np.arange(1, N)                # 时间步范围 (1到N-1)
U, K_u = np.meshgrid(u_range, K_u_vals)

# 控制值函数：Q_k(x_k, u) = x_k^T Q x_k + u^T R u + V_{k+1}(x_{k+1})
V_u = np.zeros_like(U)

for i in range(U.shape[0]):  # 遍历时间步
    k = K_u[i, 0]  # 当前时间步 (1到N-1)
    k_idx = int(k) - 1  # 转换为0索引
    x_k = x_opt[k_idx]  # 当前状态
    for j in range(U.shape[1]):  # 遍历控制输入
        u = U[i, j]
        x_next = A * x_k + B * u  # 下一状态
        # 注意：V_{k+1}(x_{k+1}) = P[k] * x_next^2 (因为P[k]对应k+1时刻)
        V_u[i, j] = x_k * Q * x_k + u * R * u + P[k] * (x_next ** 2)

# === 6. 计算最优控制对应的Q函数值 ===
Q_vals = np.zeros(N-1)
for k in range(1, N):  # k从1到N-1
    k_idx = k - 1
    x_k = x_opt[k_idx]
    u_k = u_opt[k_idx]
    Q_vals[k_idx] = x_k * Q * x_k + u_k * R * u_k + P[k] * (A * x_k + B * u_k) ** 2

# === 7. 准备输出数据 ===
# 转换numpy数组为Python列表以便JSON序列化
data = {
    "parameters": {
        "A": A,
        "B": B,
        "Q": Q,
        "R": R,
        "x0": x0,
        "N": N
    },
    "state_space": {
        "x_range": x_range.tolist(),
        "k_range": k_range.tolist(),
        "X": X.tolist(),
        "K": K.tolist(),
        "V_x": V_x.tolist()
    },
    "control_space": {
        "u_range": u_range.tolist(),
        "K_u_vals": K_u_vals.tolist(),
        "U": U.tolist(),
        "K_u": K_u.tolist(),
        "V_u": V_u.tolist()
    },
    "optimal_trajectory": {
        "x_opt": x_opt.tolist(),
        "u_opt": u_opt.tolist(),
        "K_opt": K_opt.tolist(),
        "P": P.tolist(),
        "Q_vals": Q_vals.tolist()
    },
    "valley_line": {
        "k_valley": k_range.tolist(),
        "x_valley": [0] * len(k_range),  # 山谷线在x=0
        "V_valley": [0] * len(k_range)   # 值函数值为0
    }
}

# === 8. 保存为JSON文件 ===
with open('lqr_data.json', 'w') as f:
    json.dump(data, f, indent=2)

print("数据已保存到 lqr_data.json")
print(f"状态值函数曲面尺寸: {V_x.shape}")
print(f"控制值函数曲面尺寸: {V_u.shape}")
print(f"最优状态轨迹长度: {len(x_opt)}")
print(f"最优控制序列长度: {len(u_opt)}")

# 打印一些摘要信息
print("\n=== 离散LQR仿真结果 ===")
print(f"系统参数: A={A}, B={B}, Q={Q}, R={R}")
print(f"初始状态: x0={x0}, 时间步数: N={N}")
print(f"稳态Riccati解: P[0]={P[0]:.6f}")
print(f"稳态控制增益: K_opt[0]={K_opt[0]:.6f}")