# 灵巧手多相机外参 ($\mathrm{SE}(3)^M$) 与 $N$ 轴关节零偏 ($\Delta \mathbf{q}_0$) 无标主动闭环标定算法白皮书

**工程仓库**：[`https://github.com/tannjieee/dex-hand-eye-calib`](https://github.com/tannjieee/dex-hand-eye-calib)  
**适用对象**：任意 $N$ 自由度（MJCF / URDF）多指灵巧手（原生内置 **BrainCo Revo3 Ultra21** 左右手 `21-DoF` 完整模型与 $45^\circ$ 拇指差动腱绳安全包络）及 $M \ge 1$ 台单目 / 工业相机 / RGB-D 深度相机（Intel RealSense D405 / D435i、海康威视 Hikrobot MVS 等）。

---

## 1. 问题定义与全局唯一符号约定

在高自由度灵巧手操作（如手内三维重定向 In-Hand Reorientation、50 Hz 无参考纯闭环转笔 Pen Spinning、实时 GPU 21-DoF 正向运动学点云去手遮挡）中，系统几何精度同时受制于两类耦合误差：

1. **相机-手掌基座 6-DoF 外参误差** $\mathbf{T}_{bc} \in \mathrm{SE}(3)$：腕部或台架相机在拆装、碰撞或更换相机个体后存在数毫米至数厘米位姿偏移；
2. **$N$ 轴关节编码器机械零偏误差** $\Delta \mathbf{q}_0 \in \mathbb{R}^N$：磁编码器/腱绳装配零点与 CAD 模型理论零位之间通常存在 $0.5^\circ \sim 6^\circ$ 的固定偏置（指尖处对应 $1.5 \sim 8\text{ mm}$ 空间误差）。

若在手指贴标（AprilTag / ArUco），不仅曲率小、贴标位置相对 CAD 难以精确测量，且极易在多指屈曲时遮挡脱落。本框架完全摒弃外部贴标，直接以**机械手自身高精度 CAD 几何轮廓、异种材质物理接缝（暗色触觉硅胶垫 vs 亮色铝合金/PC 外壳）与 RGB-D 内部曲面深度**作为天然标定靶标。

### 1.1 严格统一的符号约定 (Unified Sign Convention)

全仓库所有求解器、硬件驱动、YAML/JSON 报告与校准版 MJCF 导出器严格遵守同一组代数定义，从根源杜绝“双倍加减零偏”与符号翻转事故：

$$\begin{aligned}
\mathbf{q}_{\text{true,CAD}} &= \mathbf{q}_{\text{meas,raw}} + \Delta \mathbf{q}_0, \\
\mathbf{q}_{\text{cmd,raw}} &= \mathbf{q}_{\text{des,CAD}} - \Delta \mathbf{q}_0, \\
\mathbf{p}_b &= \mathbf{R}_{bc}\,\mathbf{p}_c + \mathbf{t}_{bc} \quad \Longleftrightarrow \quad \mathbf{T}_{bc} = \mathbf{T}_{\text{base,camera}} = \mathbf{T}_{cb}^{-1}.
\end{aligned}$$

- 当物理机械手处于 **CAD 几何零位**（$\mathbf{q}_{\text{true,CAD}} = \mathbf{0}$）时，硬件原始编码器读数为 $\mathbf{q}_{\text{meas,raw}} = -\Delta \mathbf{q}_0$；
- $\mathbf{T}_{bc}$ 将相机光学坐标系（OpenCV 右下前：$+X$ 向右、$+Y$ 向下、$+Z$ 沿光轴向前）中的三维点 $\mathbf{p}_c$ 刚体变换至手掌基座坐标系 `base_frame`（如 `right_hand_base_link`）。

---

## 2. 算法演进与六大核心优化总结

相较早期分散在各个部署工程中的单脚本标定方案（单帧静态掌垫配准、固定开环 24 姿态序列、无回溯单相机 IRLS），`dex-hand-eye-calib v0.2` 完成了以下**六项数学与系统级优化**：

| 序号 | 早期方案痛点 | 优化后核心算法 (`dex-hand-eye-calib v0.2`) | 精度 / 速度 / 鲁棒性收益 |
| :---: | :--- | :--- | :--- |
| **1** | 形态学腐蚀提取边缘存在 `-0.5 px` 内缩系统偏差；内外轮廓混为一谈 | **理想中心针孔重映射 + `+0.5 px` 法向无偏亚像素边缘 + 有向材质接缝极性约束** | 消除径向收缩伪尺度偏差（径向偏差 `< 0.05 px`），手掌中位误差压至 **`0.65–0.81 px`** |
| **2** | IRLS-LM 固定阻尼无条件接受步长，弱可观远端关节（如 `DIP`）易过冲发散；在线多轮以 `dq_init` 为先验中心导致首轮离群值锁死 | **零额外渲染单调回溯信任域 LM + 相关像素 Fisher 量纲对齐的零中心 MAP 先验 + $\|\Delta q_{0,j}\| \le \Delta q_{\max}$ 物理盒约束** | 每一阶段目标函数严格单调不增（**0 额外 MuJoCo 渲染开销**）；遮挡远端关节永不漂移发散，高可观关节先验偏置 `< 0.002°` |
| **3** | 单相机求解器与双 D405 / 海康+D405 多视角脚本割裂，稠密求逆复杂度 $O((6M+N)^3)$ | **块箭形舒尔补（Block-Arrow Schur Complement）$(6M+N)$ 维异构多相机联合平差 (`MultiViewCalibrationSolver`)** | 复杂度降至 $O(M \cdot 6^3 + N^3)$；多视角三角化消除单目深度-弯曲共模耦合，自动输出相机间基线与光轴夹角矩阵 |
| **4** | 开环固定姿态集信息冗余、5 轴差动拇指 `PIP/DIP` 共线难解耦；贪心选姿逐候选调用 `np.linalg.inv` 且硬编码 21 关节 | **四分之一分辨率 `FastFisherBank` (50× 加速) + Cholesky 三角求解通用 $N$ 轴自适应 A-最优主动选姿（边采集边估计）** | 130+ 安全候选池选姿耗时 **`< 0.15 s`**；按实时留出验证残差与单关节欠激励度动态追焦，完美适配任意 $N$-DoF 灵巧手 |
| **5** | 相机大位移或新装机无初值时依赖人工调滑块；背景行人走动干扰帧差运动掩码 | **RGB-D 度量深度前景剥离全局运动初值 + 单帧静态掌部轮廓 Chamfer/IoU 全局初值回退** | 零先验全自动全局收敛（与暖启动解偏差 **`0.014 mm / 0.005°`**），彻底免疫 `> 0.48 m` 背景动态干扰 |
| **6** | 仿真与真机之间需手动加减 `dq_0`，拇指 $45^\circ$ 差动腱绳易漏改 `springlength` | **一键零偏烘焙校准版 MuJoCo MJCF 导出器 (`bake_joint_zeros_into_mjcf`) + 自动运动学/动力学等价性形式化校验** | 同时平移 `joint/@ref`、`range`、`springref`、差动 `tendon/@springlength` 与 `actuator/@ctrlrange`，FK 与力矩误差 **`< 10⁻⁵`** |

---

## 3. 核心数学模型推导

### 3.1 理想中心针孔整流与亚像素有向物理边缘提取

设原始相机内参矩阵为 $\mathbf{K}$、畸变参数为 $\mathbf{d}$（支持 Brown-Conrady `plumb_bob` 与 RealSense `inverse_brown_conrady`）。由于 MuJoCo 离屏渲染器使用主点居中、等焦距的理想针孔投影，预处理器 `IdealPinholeRectifier` 构造等效焦距 $f = \frac{1}{2}(f_x + f_y)$、中心主点 $(c_x^*, c_y^*) = (\frac{W-1}{2}, \frac{H-1}{2})$ 的单次 `cv2.remap` 查找表，将原始灰度图、RGB 图与度量深度图统一重采样至零畸变理想针孔网格。

在给定当前外参估计 $\mathbf{T}_{cb} = (\mathbf{R}_{cb}, \mathbf{t}_{cb})$ 与有效关节角 $\mathbf{q}_{\text{eff}}^{(k)} = \mathbf{q}_{\text{meas,raw}}^{(k)} + \Delta \mathbf{q}_0$ 下，`MuJoCoContourEngine` 离屏渲染几何体分割图 $S(u,v)$ 与理想深度图 $Z_{\text{CAD}}(u,v)$，按声明式正则规则 `SemanticGeomRules` 将各连杆归类为：
- 排除区（底座法兰夹具 `0`）、手掌暗色硅胶垫（`1`）、手掌亮色外壳（`2`）、各指节暗色橡胶/硅胶垫与亮色金属壳（`10+`）。

对每个语义区域掩码 $M_l$，形态学内边界 $M_l - \operatorname{erode}(M_l, \mathcal{K}_{3\times 3})$ 的整数像素中心相对真实连续几何边界向内偏移了 $0.5\text{ px}$。我们在高斯平滑掩码的单位外法向 $\mathbf{n}_i = (n_{x,i}, n_{y,i})^\top$ 上施加 **`+0.5 px` 无偏几何补偿**：

$$\mathbf{u}_i = \begin{bmatrix} x_i + 0.5\,n_{x,i} \\ y_i + 0.5\,n_{y,i} \end{bmatrix},$$

并仅保留三类物理真实可见边缘：
1. **外轮廓边缘**（法向外侧为背景 $S = -1$，无符号极性 $p_i = 0$）；
2. **前景遮挡边缘**（法向外侧为更远手部连杆 $Z_{\text{in}} < Z_{\text{out}} - \delta_z$，$\delta_z = 4\text{ mm}$，$p_i = 0$）；
3. **齐平异种材质接缝**（$|Z_{\text{in}} - Z_{\text{out}}| \le \delta_z$ 且从暗色硅胶垫过渡至亮色外壳，强制有向梯度极性 $p_i = +1$，彻底杜绝手指边缘误吸到平行阴影或相邻指缝）。

随后在多尺度高斯梯度金字塔 $\nabla I_\sigma$ 上沿法向 $\mathbf{u}_i + \tau \mathbf{n}_i$（$\tau \in [-R_s, +R_s]$）做带方向对齐余弦门控与高斯邻近先验的一维峰值搜索，并通过**三点抛物线插值**获得亚像素法向残差 $r_i \in \mathbb{R}$：

$$r_i = \tau^* + \operatorname{clip}\!\left(\frac{s(\tau^* - 1) - s(\tau^* + 1)}{2\big(s(\tau^* - 1) - 2s(\tau^*) + s(\tau^* + 1)\big)},\ -0.5,\ +0.5\right).$$

---

### 3.2 绕掌心枢轴解耦的 $\mathrm{SE}(3) \times \mathbb{R}^N$ 解析雅可比

若直接在相机原点或腕部法兰原点参数化 $\mathfrak{se}(3)$ 旋转，微小旋转 $\delta \boldsymbol{\omega}$ 会引起手掌在图像平面大幅平移，导致旋转与平移列严重病态耦合。我们引入手掌工作空间中心枢轴 $\mathbf{p}_{\text{piv}} \in \mathbb{R}^3$（在手基座系下，如 `[0.015, 0.0, 0.060] m`），定义**枢轴解耦局部扰动** $\delta \boldsymbol{\xi} = (\delta \mathbf{t}_c^\top, \delta \boldsymbol{\omega}_b^\top)^\top \in \mathbb{R}^6$：

$$\mathbf{R}_{cb}^+ = \mathbf{R}_{cb}\exp([\delta \boldsymbol{\omega}_b]_\times), \qquad \mathbf{t}_{cb}^+ = \mathbf{t}_{cb} + \mathbf{R}_{cb}\big(\mathbf{p}_{\text{piv}} - \exp([\delta \boldsymbol{\omega}_b]_\times)\mathbf{p}_{\text{piv}}\big) + \delta \mathbf{t}_c.$$

设轮廓采样点反投影至相机系与基座系的三维坐标分别为 $\mathbf{P}_c = (X_c, Y_c, Z_c)^\top$ 与 $\mathbf{P}_b = \mathbf{R}_{cb}^\top(\mathbf{P}_c - \mathbf{t}_{cb})$。一维法向投影关于 $\mathbf{P}_c$ 的梯度为：

$$\mathbf{g}_c = \frac{\partial (\mathbf{n}^\top \pi(\mathbf{P}_c))}{\partial \mathbf{P}_c} = \begin{bmatrix} \dfrac{n_x f_x}{Z_c}, & \dfrac{n_y f_y}{Z_c}, & -\dfrac{n_x f_x X_c + n_y f_y Y_c}{Z_c^2} \end{bmatrix}^\top, \qquad \mathbf{g}_b = \mathbf{R}_{cb}^\top \mathbf{g}_c.$$

由此得到外参 $6$ 维与 $N$ 维关节零偏（调用 MuJoCo `mj_jac` 获取刚体线速度雅可比 $\mathbf{J}_{p,b}$ 与角速度雅可比 $\mathbf{J}_{r,b}$）的**精确闭式法向边缘雅可比**：

$$\mathbf{J}_{\text{edge},i} = \Big[\underbrace{\mathbf{g}_c^\top}_{\partial / \partial \delta \mathbf{t}_c \ (1\times 3)} \;\Big|\; \underbrace{\big((\mathbf{P}_b - \mathbf{p}_{\text{piv}}) \times \mathbf{g}_b\big)^\top}_{\partial / \partial \delta \boldsymbol{\omega}_b \ (1\times 3)} \;\Big|\; \underbrace{\mathbf{g}_b^\top \mathbf{J}_{p,b} + \big((\mathbf{P}_b - \mathbf{p}_{\text{body}}) \times \mathbf{g}_b\big)^\top \mathbf{J}_{r,b}}_{\partial / \partial \Delta \mathbf{q}_0 \ (1\times N)}\Big].$$

当使用 RGB-D 相机时，对腐蚀 `5 px` 剥离边缘飞点后的连杆内部有效深度采样点，其光轴深度残差 $r_{d,i} = Z_{\text{obs},i} - Z_{\text{CAD},i}$ 的解析雅可比（设 $\mathbf{r}_3 = \mathbf{R}_{cb}^\top \mathbf{e}_3$ 为相机光轴在基座系下的单位向量）同样具有极简闭式形式：

$$\mathbf{J}_{\text{depth},i} = \Big[\, 0,\; 0,\; 1 \;\Big|\; \big((\mathbf{P}_b - \mathbf{p}_{\text{piv}}) \times \mathbf{r}_3\big)^\top \;\Big|\; \mathbf{r}_3^\top \mathbf{J}_{p,b} + \big((\mathbf{P}_b - \mathbf{p}_{\text{body}}) \times \mathbf{r}_3\big)^\top \mathbf{J}_{r,b} \,\Big].$$

该项直接锁死单目视觉最薄弱的**光轴 $Z_c$ 尺度自由度与手掌俯仰/偏航倾角**（单元测试验证解析雅可比与中心有限差分数值雅可比相对误差 `< 10⁻⁴`）。

---

### 3.3 零额外渲染单调回溯信任域 IRLS-LM 与量纲一致先验

定义与 IRLS 权重 $w_\rho(r) = \rho'(r)/r$ 严格对应的连续鲁棒势函数（以默认 `TRUNCATED_HUBER` 核为例，阈值 $k$、截断倍数 $m$、截断点 $c = m k$）：

$$\rho_{\text{TH}}(r) = \begin{cases} \frac{1}{2} r^2, & |r| \le k, \\ k(|r| - \frac{1}{2}k), & k < |r| \le c, \\ k(c - \frac{1}{2}k), & |r| > c, \end{cases}$$

并将未匹配轮廓点按截断顶值 $k(c - \frac{1}{2}k)$ 计入归一化总能量 $\mathcal{E}(\boldsymbol{\theta})$（防止优化器通过将模型移出视场减少匹配点数来“骗取”更低残差均值），加上量纲对齐的零中心高斯装配先验项：

$$\Lambda_{q,jj} = \frac{\gamma_{\text{corr}}^2}{\sigma_{q,\text{prior}}^2}, \qquad \gamma_{\text{corr}} = \sqrt{\max\!\left(1,\ \frac{2 L_{\text{corr}}}{s_{\text{stride}}}\right)},$$

其中 $L_{\text{corr}} \approx 12\text{ px}$ 为相邻轮廓像素空间相关长度。在每轮迭代渲染一次获得 $(\mathcal{E}_t, \mathbf{H}_t, \mathbf{b}_t)$ 时：
- 若 $\mathcal{E}_t \le 1.005\,\mathcal{E}_{\text{best}}$：接受当前步，更新阶段最优锚点并缩小阻尼因子 $\lambda \leftarrow \max(0.20, 0.65\lambda)$ 以加速二阶超线性收敛；
- 若 $\mathcal{E}_t > 1.005\,\mathcal{E}_{\text{best}}$：判定上一步过冲，**无需重新渲染或重算雅可比**，直接回滚至锚点 $(\mathbf{H}_{\text{best}}, \mathbf{b}_{\text{best}})$ 并增大阻尼 $\lambda \leftarrow 4\lambda$ 重解信任域子步，辅以物理盒投影 $\Delta q_{0,j} \in [-\Delta q_{\max}, +\Delta q_{\max}]$。

---

### 3.4 块箭形舒尔补 $(6M + N)$ 维多相机联合平差 (`MultiViewCalibrationSolver`)

当同步标定 $M$ 台异构相机（如 $1$ 台高分辨率全局单目相机 + $2$ 台近距高视差 D405 RGB-D 相机）与共享的 $N$ 维关节零偏时，阻尼正规方程呈**块箭形（Block-Arrow）稀疏结构**（不同相机外参块之间正交无直连项）：

$$\begin{bmatrix} \mathbf{D}_1 & & & \mathbf{B}_1 \\ & \ddots & & \vdots \\ & & \mathbf{D}_M & \mathbf{B}_M \\ \mathbf{B}_1^\top & \cdots & \mathbf{B}_M^\top & \mathbf{C} \end{bmatrix} \begin{bmatrix} \Delta \boldsymbol{\xi}_1 \\ \vdots \\ \Delta \boldsymbol{\xi}_M \\ \Delta \mathbf{q} \end{bmatrix} = \begin{bmatrix} \mathbf{r}_{e,1} \\ \vdots \\ \mathbf{r}_{e,M} \\ \mathbf{r}_q \end{bmatrix}, \quad \mathbf{D}_c \in \mathbb{R}^{6\times 6},\ \mathbf{B}_c \in \mathbb{R}^{6\times N},\ \mathbf{C} \in \mathbb{R}^{N\times N}.$$

通过精确消去 $M$ 个 $6\times 6$ 外参块构造**关节舒尔补（Schur Complement）**：

$$\mathbf{S}_q = \mathbf{C} - \sum_{c=1}^M \mathbf{B}_c^\top \mathbf{D}_c^{-1} \mathbf{B}_c, \qquad \tilde{\mathbf{r}}_q = \mathbf{r}_q - \sum_{c=1}^M \mathbf{B}_c^\top \mathbf{D}_c^{-1} \mathbf{r}_{e,c},$$

先求解 $N \times N$ 系统 $\mathbf{S}_q \Delta \mathbf{q} = \tilde{\mathbf{r}}_q$，再回代 $\Delta \boldsymbol{\xi}_c = \mathbf{D}_c^{-1}(\mathbf{r}_{e,c} - \mathbf{B}_c \Delta \mathbf{q})$。不仅计算复杂度从 $O((6M+N)^3)$ 降至关于相机数线性的 $O(M \cdot 6^3 + N^3)$，且无阻尼数据舒尔补 $\mathbf{H}_{q,\text{Schur}}$ 直接刻画了剔除所有相机位姿不确定度之后的**多视角三角化关节真实可辨识度**与外参-关节耦合比 $\rho_j = 1 - (\mathbf{H}_{q,\text{Schur}})_{jj} / (\mathbf{H}_{qq})_{jj} \in [0, 1]$。

---

### 3.5 “边采集边估计”：闭环 A-最优主动选姿 (Active Next-Best-Pose)

固定开环姿态序列无法预知当前相机实际安装视角下的手指自遮挡分布。本框架在 `core/active_nbv.py` 中实现了模型无关的在线最优实验设计（Optimal Experimental Design）：

1. **四分之一分辨率多视角 Fisher 预测库 (`FastFisherBank`)**：在 $\sim 320\text{ px}$ 降采样网格上预渲染并通过雅可比面积比例因子 $s_c^2$ 还原全分辨率预测信息矩阵 $\mathbf{H}(\mathbf{q}) \in \mathbb{R}^{(6M+N)\times(6M+N)}$，单候选评估耗时仅 `~1 ms`（提速约 **50 倍**），且当相机外参更新未超过 `4 mm / 1°` 时直接命中缓存。
2. **Cholesky 加速加权 A-最优子模贪心选姿**：
   目标是挑选下一批 $B$ 个无碰撞候选姿态 $\{\mathbf{q}_1^*, \dots, \mathbf{q}_B^*\}$（满足姿态间最小无穷范数间距 $\|\mathbf{q}_a - \mathbf{q}_b\|_\infty \ge \delta_{\min}$），最大化加权后验协方差迹的削减量：

   $$\operatorname{Gain}(\mathbf{q}) = \operatorname{tr}\!\big(\mathbf{W}\mathbf{H}_{\text{cur}}^{-1}\big) - \operatorname{tr}\!\big(\mathbf{W}(\mathbf{H}_{\text{cur}} + \mathbf{H}(\mathbf{q}))^{-1}\big).$$

   利用 Cholesky 分解 $\mathbf{H} = \mathbf{L}\mathbf{L}^\top$，将矩阵求逆转化为单次下三角线性求解：

   $$\operatorname{tr}\!\big(\mathbf{W}\mathbf{H}^{-1}\big) = \left\|\mathbf{L}^{-1}\operatorname{diag}\!\big(\sqrt{\mathbf{W}}\big)\right\|_F^2,$$

   其中对角权重 $\mathbf{W}$ 根据**当前轮次各手指组的留出验证集 + 训练集边缘残差** $(e_g / \bar{e})^2$、**拇指多自由度优先级**（如 Revo3 5 轴拇指 `thumb_priority = 2.4`）以及**单关节当前 Fisher 欠激励度** $\sqrt{\operatorname{median}(\operatorname{diag}(\mathbf{H}_{qq})) / (\mathbf{H}_{qq})_{jj}}$ 实时自适应重赋权——哪根手指、哪个远端关节还没标准，下一轮自动挑选能最大化暴露该关节视差的无遮挡姿态！
3. **连续轨迹自碰撞预检与最短行程排序 (`order_poses_min_travel`)**：所有候选姿态预先通过关节硬限位裕度、耦合安全曲面（如 Revo3 拇指-掌心 0 mm 统一 SDF 查表包络）与 MuJoCo 静态/过渡间隙检查（$\ge 5.5\text{ mm}$）；批内执行带碰撞惩罚的最近邻行程排序，必要时自动插入 `open_pose` 安全中转点，并以**当前最新在线估计的 $\Delta \mathbf{q}_0^{(r)}$** 闭环驱动硬件采数。

---

### 3.6 零偏烘焙校准版 MuJoCo MJCF 等价变换 (`bake_joint_zeros_into_mjcf`)

为使下游 RL 策略或在线状态估计器能将真机原始编码器读数 $\mathbf{q}_{\text{meas,raw}}$ 与原始电机指令 $\mathbf{q}_{\text{cmd,raw}}$ **零转换直喂 MuJoCo 模型**，导出器对原 CAD MJCF 执行如下精确代数变换：

1. 对每个标定关节 $j$（偏移 $\Delta q_{0,j}$）：
   $$\text{ref}_j' = \text{ref}_j - \Delta q_{0,j}, \quad \text{springref}_j' = \text{springref}_j - \Delta q_{0,j}, \quad [q_{\min,j}',\, q_{\max,j}'] = [q_{\min,j} - \Delta q_{0,j},\, q_{\max,j} - \Delta q_{0,j}];$$
2. 对任意包含标定关节的固定差动腱绳 $t$（长度 $L_t(\mathbf{q}) = \sum_i c_{t,i} q_i$，如 Revo3 拇指根部 $45^\circ$ 正交差动腱绳 `thumb_diff_0/1`）：
   $$\Delta L_t = -\sum_i c_{t,i}\,\Delta q_{0,i}, \qquad \text{springlength}_t' = \text{springlength}_t + \Delta L_t;$$
3. 对关联关节 $j$ 或差动腱绳 $t$ 的位置驱动器 `actuator`，同步将 `ctrlrange` 平移 $-\Delta q_{0,j}$ 或 $\Delta L_t$。

导出后自动在多组随机内部状态 $(\mathbf{q}_{\text{CAD}}, \dot{\mathbf{q}}, \mathbf{u})$ 下运行双模型 `mj_forward` 对比校验，确保全身刚体三维位姿 `xpos`、被动弹簧恢复力 `qfrc_passive` 与驱动器输出力 `actuator_force` 完全等价（实测误差 $< 10^{-6}\text{ m}$）。
