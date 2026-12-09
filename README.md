# `dex-hand-eye-calib` — 通用灵巧手多相机外参 ($\mathrm{SE}(3)^M$) 与 $N$ 轴关节零偏 ($\Delta \mathbf{q}_0$) 无标主动闭环标定框架

> **Markerless Multi-Camera Hand-Eye Extrinsics & $N$-DoF Joint Zero-Offset Active Closed-Loop Calibration Toolkit**  
> 原生内置 **BrainCo Revo3 Ultra21** 左右手（`21-DoF`，含拇指根部 $45^\circ$ 差动腱绳与 0 mm SDF 防自撞包络）完整自包含 MuJoCo 资产，开箱即用；同时支持**零核心代码修改**接入任意 MJCF / URDF 多指灵巧手与任意单目 / RGB-D 相机阵列。

---

## 核心实机验证指标 (BrainCo Revo3 Ultra21 Right)

无需在手掌或手指粘贴任何 AprilTag / ArUco 靶标，直接利用**高精度 CAD 轮廓、暗色硅胶垫-亮色金属壳有向材质接缝与 RGB-D 内部曲面度量深度**联合平差：

| 标定配置与模式 | 姿态数 (Train + Val) | 手掌边缘中位误差 | 手指边缘中位误差 (Train / Val) | 可观性与不确定度 | 关键特性验证 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Hikrobot MVS (`1440×1080`) `27-DoF joint_full`** | `20T + 4V` | **`0.65 px`** | **`0.94 / 1.12 px`** | `cond(H_ext)=215`, `cond(H_q)=985`, `ext_std=[0.01,0.01,0.08] mm` | 精准检出 `-1.04°` `index_MPR` 机械零偏（`2.35 → 0.64 px`），径向畸变偏置 `-0.023 px` |
| **Dual RealSense D405 (`1280×720` RGB-D) `33-DoF` 闭环多视角联标** | `32T + 8V` (主动 NBV) | **`0.73 px`** | **`0.97 / 0.96 px`** (`2.01 mm` 深度中位误差) | `cond(H_ext)=37.5`, `cond(H_q_schur)=1274`, 拇指 `PIP/DIP std ≤ 0.23°` | 双机位同步三角化 + `FastFisherBank` A-最优在线选姿，自动输出双相机基线与光轴夹角注册表 |
| **Single RealSense D405 `6-DoF extrinsics_only`** | `20T + 4V` | **`0.81 px`** | **`1.16 / 1.13 px`** | `cond(H_ext)=37.3`, `ext_std=[0.02,0.03,0.07] mm` | 零先验 `--global-init` 全局粗定位与暖启动收敛解偏差仅 **`0.014 mm / 0.005°`** |
| **校准版零偏烘焙 MJCF (`bake-mjcf`)** | 任意状态 | — | — | 全身 `xpos` / `qfrc_passive` / `actuator_force` 形式化校验 | 含拇指 $45^\circ$ 差动腱绳 `springlength` 精确平移，FK 与动力学等价误差 **`< 10⁻⁵`** |

> 完整数学推导与算法改进对比见：**[`docs/ALGORITHM_WHITEPAPER_ZH.md`](docs/ALGORITHM_WHITEPAPER_ZH.md)**

---

## 系统架构与算法流水线

```mermaid
flowchart LR
    subgraph SPEC["1. 模型与安全底座 (models/)"]
        HAND["HandModelSpec (MJCF / URDF)\n内置 Revo3 左右手 + 6-DoF 示例手"]
        SAFE["HandSafetyChecker\n关节限位 + 拇指SDF包络 + 连续轨迹防碰撞"]
    end

    subgraph INIT["2. 抗杂波全局粗初值 (core/coarse_init.py)"]
        RGBD_FG["RGB-D 深度前景掩码 (<0.48m)\n剥离背景移动干扰"]
        MOT["跨姿态运动轮廓距离变换\n+ 单帧静态掌垫 Chamfer/IoU 回退"]
        RGBD_FG --> MOT
    end

    subgraph NBV["3. 边采集边估计：闭环主动选姿 (core/active_nbv.py)"]
        FB["1/4 分辨率 FastFisherBank\n(50x 加速法向边缘+深度 Fisher 预测)"]
        AOPT["Cholesky 三角加权 A-最优子模贪心\ntr(W H⁻¹) = ‖L⁻¹√W‖²_F + 欠激励关节追焦"]
        TSP["最短无碰行程排序 + open_pose 安全绕行"]
        FB --> AOPT --> TSP
    end

    subgraph SOLVE["4. 多尺度鲁棒联合平差 (core/solver.py & multiview.py)"]
        RECT["IdealPinholeRectifier\n+ 0.5px 无偏法向边缘 & 有向材质接缝"]
        JAC["枢轴解耦 SE(3) × ℝᴺ 解析雅可比\n(1D 法向边缘 + 腐蚀内部度量深度)"]
        SCHUR["零额外渲染单调回溯信任域 IRLS-LM\n+ 块箭形舒尔补 (6M+N)-DoF 多相机平差"]
        RECT --> JAC --> SCHUR
    end

    subgraph OUT["5. 质量门控与原子导出 (pipeline/ & io/)"]
        GATE["舒尔补条件数 / 后验标准差 /\n径向畸变偏置 / 留出验证集门控"]
        EXP["YAML/JSON 报告 + 对比拼图 +\n收敛曲线 + 零偏烘焙校准版 MJCF"]
        GATE --> EXP
    end

    SPEC --> NBV
    SPEC --> SOLVE
    INIT --> SOLVE
    NBV <-->|"最新 Δq₀ 闭环驱动下一轮采数"| SOLVE
    SOLVE --> OUT
```

---

## 目录结构

```text
dex-hand-eye-calib/
├── assets/
│   ├── revo3_right/                # 自包含 BrainCo Revo3 Ultra21 右手 MJCF + 148 视觉/CoACD 网格
│   ├── revo3_left/                 # 自包含 BrainCo Revo3 Ultra21 左手 MJCF + 完整视觉/碰撞网格
│   └── toy_hand/toy_3finger.xml    # 3KB 纯几何原语 3 指 6-DoF 参考灵巧手（自定义新机械手最小范例）
├── configs/
│   ├── hands/                      # HandModelSpec 配置 (revo3_right, revo3_left, toy_3finger_6dof, generic_urdf_template)
│   ├── cameras/                    # 相机内参与采集配置 (d405_default, hikrobot_cs016)
│   ├── mounts/                     # V12 双 D405 台架 CAD 名义外参先验
│   ├── poses/                      # 离线安全预检通过的多姿态库 (revo3_right_zeros_24, revo3_right_d405_8, 42-pose)
│   └── pipelines/                  # 声明式多阶段标定流水线 (sim_end_to_end_demo, revo3_dual_camera_replay, ...)
├── docs/
│   └── ALGORITHM_WHITEPAPER_ZH.md  # 完整数学推导与六大核心算法优化白皮书
├── src/dex_hand_eye_calib/
│   ├── core/
│   │   ├── types.py                # SE3Transform, CameraIntrinsics, SolverConfig.for_intrinsics, 结果结构体
│   │   ├── pinhole.py              # 理想中心针孔重映射查找表 & 掌心枢轴解耦扰动
│   │   ├── renderer.py             # MuJoCo EGL 离屏渲染、+0.5px 法向无偏轮廓、有向材质接缝与腐蚀内部深度采样
│   │   ├── matching.py             # 多尺度 Sobel 金字塔与带极性约束的 1D 抛物线亚像素峰值匹配
│   │   ├── jacobians.py            # 解析 SE(3) × ℝᴺ 法向边缘雅可比、RGB-D 深度雅可比与中心差分校验器
│   │   ├── solver.py               # 单相机单调回溯信任域 IRLS-LM、量纲对齐零中心 MAP 先验、2x 面积降采样
│   │   ├── multiview.py            # (6M + N)-DoF 块箭形舒尔补异构多相机联合平差与相机对基线/夹角求解
│   │   ├── active_nbv.py           # FastFisherBank、Cholesky A-最优主动选姿、无碰最短行程排序、闭环标定引擎
│   │   ├── coarse_init.py          # RGB-D 深度去杂波跨姿态运动全局初值 & 单帧静态掌垫全局初值
│   │   ├── observability.py        # 单/多视角舒尔补条件数、外参-关节耦合比 ρ_j 与后验标准差分析
│   │   └── intrinsics.py           # 亚像素棋盘格相机内参标定与高 RMS 离群帧自动剔除
│   ├── models/                     # HandModelSpec (MJCF/URDF)、HandSafetyChecker、姿态库加载器
│   ├── drivers/                    # 可插拔相机与灵巧手驱动 (RealSense D405/D435i, Hikrobot MVS, Revo3 SDK, Sim, Offline)
│   ├── pipeline/                   # @stage: 跨阶段产物链式传递、物理质量门控 (QualityGates) 与插件注册表
│   ├── io/                         # dataset.json 读写、Before/After 视觉对比网格、零偏烘焙校准版 MJCF 导出器
│   ├── host/                       # FastAPI + 实时 MuJoCo 叠加流 Web 标定上位机工作站
│   ├── gui/                        # Tkinter 桌面交互精修 Studio（默认 PASSIVE 零力矩只读安全模式）
│   └── cli.py                      # `hand-eye-calib` 统一命令行入口
└── tests/                          # 13 项全自动无硬件测试（解析雅可比、单/多视角收敛、主动 NBV、MJCF 烘焙、上位机 API）
```

---

## 1. 快速安装与 10 秒零硬件全功能自检

> **环境要求**：Linux（推荐 Ubuntu 22.04 / 24.04，支持 EGL 离屏渲染 `libegl1`），Python `>= 3.10`。无需连接任何真实相机或机械手即可运行完整仿真闭环验证与测试套件。

```bash
git clone https://github.com/tannjieee/dex-hand-eye-calib.git
cd dex-hand-eye-calib

# 安装核心包与开发/上位机依赖（若需真机采集，可追加 realsense,revo3）
pip install -e ".[dev,host]"

# 1. 运行全套 13 项自动化单元测试（解析雅可比、双相机舒尔补平差、主动 NBV、MJCF 零偏烘焙、Web 上位机）
MUJOCO_GL=egl pytest -v

# 2. 离线验证姿态序列关节限位、拇指-掌心 SDF 包络与连续轨迹自碰撞间隙
hand-eye-calib check-safety --hand revo3_right --poses revo3_right_zeros_24

# 3. 运行零硬件双相机闭环 A-最优主动选姿（边采集边估计）仿真基准并输出 2x2 收敛仪表盘
MUJOCO_GL=egl hand-eye-calib closed-loop --sim --num-sim-cams 2 --hand revo3_right --out /tmp/cl_sim_demo

# 4. 运行零硬件三阶段声明式多相机标定流水线（含 @stage:dq_0 自动传递与质量门控审计）
MUJOCO_GL=egl hand-eye-calib pipeline run sim_end_to_end_demo --out /tmp/pipe_sim_demo
```

---

## 2. 全局唯一符号约定 (Unified Sign Convention)

所有模块、配置文件、硬件驱动与校准版 MJCF 导出严格遵循：

- **正向运动学修正**：`q_true_cad = q_meas_raw + dq_0`
- **逆向电机指令下发**：`q_cmd_raw = q_des_cad - dq_0`
- **CAD 零位原始编码器读数**：`q_meas_at_cad_zero = -dq_0`
- **相机至基座外参**：`T_base_camera`（$4\times 4$ 刚体矩阵，将相机光学系 `+X右/+Y下/+Z前` 中的三维点变换至手基座系 `base_frame`；其逆为 `T_camera_base`）。

---

## 3. 真机标定标准作业流程 (Real-Hardware SOP)

### 方式 A：Web 可视化标定上位机（推荐首次装机、实时叠图巡检与微调）

默认以 **`PASSIVE` 只读零力矩模式**启动（绝不自动驱动电机），支持浏览器实时查看 `30 FPS` MuJoCo CAD 轮廓 + 绿色掌心硅胶垫 + 天蓝色材质接缝叠加画面、单帧被动一键精修、6-DoF 亚毫米滑块微调及多姿态池求解：

```bash
./launch_host.sh
# 或指定端口与初始外参/零位：
MUJOCO_GL=egl hand-eye-calib host --host 0.0.0.0 --port 8788 --hand revo3_right
```

### 方式 B：闭环 A-最优主动选姿联标（“边采集边估计”，最高精度）

自动执行 `Round 0`（留出验证集 + 正交种子集）$\rightarrow$ 在线 $2\times$ 降采样快速求解 $\rightarrow$ `FastFisherBank` Cholesky A-最优选出下一批最能削减当前高误差手指与欠激励远端关节不确定度的无碰姿态 $\rightarrow$ 以**最新在线 $\Delta \mathbf{q}_0$** 平滑驱动采数 $\rightarrow$ 收敛早停后执行全分辨率三阶段精修并生成 `before_after_grid.png`、`holdout_val_grid.png` 与 `convergence_curve.png`：

```bash
# 单相机 (如 RealSense D405 RGB-D 或 Hikrobot MVS) 主动闭环联标
MUJOCO_GL=egl hand-eye-calib closed-loop \
  --hand revo3_right \
  --camera d405 \
  --mode joint_full \
  --global-init \
  --yes-move-hand \
  --out ./runs/live_d405_closed_loop

# 异构多相机 (Hikrobot 全局高分单目 + D405 近距 RGB-D) 同步 (6M + 21)-DoF 联合平差
MUJOCO_GL=egl hand-eye-calib closed-loop \
  --hand revo3_right \
  --camera hikrobot,d405 \
  --camera-config configs/cameras/hikrobot_cs016.yaml \
  --mode joint_full \
  --yes-move-hand \
  --out ./runs/live_multiview_closed_loop
```

### 方式 C：一键烘焙零偏矫正版 MuJoCo MJCF 资产 (`bake-mjcf`)

标定得到 `calibration_result.yaml`（或 `revo3_joint_zeros.yaml`）后，可将 $\Delta \mathbf{q}_0$ 一键烘焙进 MuJoCo MJCF（自动平移关节 `ref/range/springref`、差动腱绳 `springlength` 与驱动器 `ctrlrange`，并运行多状态 `mj_forward` 运动学与力矩等价性校验）：

```bash
hand-eye-calib bake-mjcf \
  --hand revo3_right \
  --zeros ./runs/live_d405_closed_loop/d405_0/calibration_result.yaml \
  --out ./exports/revo3_right_calibrated.xml \
  --standalone
```

### 方式 D：工业相机棋盘格内参标定 (`intrinsics`)

更换镜头或调整对焦环后，可对棋盘格图像目录运行亚像素角点检测与自动离群帧剔除标定，直接生成兼容本框架的相机 YAML：

```bash
hand-eye-calib intrinsics \
  --images-dir ./calib_chessboard_imgs \
  --cols 11 --rows 8 --square-mm 15.0 \
  --out configs/cameras/my_camera.yaml
```

---

## 4. 三步接入任意新灵巧手或新相机（零核心代码改动）

仓库内置了极简 3 指 6 自由度灵巧手（[`assets/toy_hand/toy_3finger.xml`](assets/toy_hand/toy_3finger.xml) + [`configs/hands/toy_3finger_6dof.yaml`](configs/hands/toy_3finger_6dof.yaml)）作为最小参考范例：

1. **定义手部模型 YAML**：复制 [`configs/hands/generic_urdf_template.yaml`](configs/hands/generic_urdf_template.yaml)，填写你的 `.xml`（MJCF）或 `.urdf` 路径、`base_frame`、`canonical_joint_names` 与 `finger_groups`（单色外壳机械手将 `matte` 正则留空即可自动退化为纯外轮廓 + 遮挡边缘 + RGB-D 深度模式）。
2. **离线安全与仿真闭环自检**：
   ```bash
   MUJOCO_GL=egl hand-eye-calib closed-loop --sim --hand path/to/your_hand.yaml
   ```
3. **注册自定义硬件驱动或导出器**：继承 `HandRobotDriver` 或 `CameraSource`，使用 `@register_hand_driver("my_hand")` / `@register_camera("my_cam")` 装饰器，或在流水线 YAML 中通过 `"my_pkg.adapters:make_driver"` 直接按模块路径引用。

---

## 许可证 (License)

本项目采用 [Apache License 2.0](LICENSE) 许可协议。
