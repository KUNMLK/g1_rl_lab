# g1_rl_lab

面向 Unitree G1 29 DoF 的独立仿真训练工程。Python 包、Gymnasium 注册、环境配置、训练与回放均在本工程中。无需旧项目、第二套 Isaac Lab、外部启动桥或修改 site-packages。仅保留 G1 行走研究需要的模块，不含其他机器人、动作模仿项目和实机部署。

| 角色 | Gymnasium ID | Actor 输入 | 训练方法 |
|---|---|---|---|
| Blind | G1-Blind-Velocity-v0 | 5 帧本体与命令，共 480 维 | RSL-RL PPO |
| Teacher | G1-Teacher-Velocity-v0 | 当前本体、真实基座线速度和 17×11 高度扫描，共 286 维 | RSL-RL PPO |
| Depth Student | G1-Depth-Student-Velocity-v0 | 480 维历史与 3×38×64 深度图 | 冻结 Teacher 在线蒸馏 |

## 1. 安装

在已配置 Isaac Sim 5.0、Isaac Lab v2.2.1、Python 3.11、RSL-RL 2.3.3 的 Linux 环境中使用。需要能在当前 Python 中导入 isaaclab.app。工程没有内置仿真器、URDF、网格、训练好的权重。保留模型的完整目录及相对引用文件。

```bash
cd /root/gpufree-data
unzip g1_rl_lab.zip
cd g1_rl_lab
conda activate isaaclab
python -c 'from isaaclab.app import AppLauncher; from importlib.metadata import version; print(version("rsl-rl-lib"))'
bash g1_rl_lab.sh install
bash g1_rl_lab.sh list
```

安装命令使用 --no-deps，避免替换现有 CUDA PyTorch。若缺失 RSL-RL 或版本不符，在对应环境中安装 `python -m pip install "rsl-rl-lib==2.3.3" tensorboard`。

## URDF 模型配置

三个任务统一读取 unitree_ros 的 robots/g1_description/g1_29dof_rev_1_0.urdf。无需预先下载 USD。Isaac Lab 通过 UrdfFileCfg 在启动时自动转换内部仿真格式，保留浮动基座、接触传感器和 G1 执行器。初次转换需要可写的临时目录。不要只拷贝 URDF 文件，需保留同目录下的 meshes。

```bash
cd /root/gpufree-data
# 已经有 unitree_ros 时跳过下载
if [ ! -d unitree_ros ]; then
    git clone https://github.com/unitreerobotics/unitree_ros.git
fi
export UNITREE_ROS_DIR=/root/gpufree-data/unitree_ros
cd g1_rl_lab
bash g1_rl_lab.sh asset
bash g1_rl_lab.sh check
```

UNITREE_ROS_DIR 指向包含 robots 的仓库根目录。若外层又有一层 unitree_ros，程序也会尝试该子目录。默认路径如上，可在 source/g1_rl_lab/g1_rl_lab/assets/robots/unitree.py 中修改，环境变量优先。asset 只检查 URDF 结构和网格文件，不启动仿真。训练和回放还会比对 29 个关节的名称。切换资产后应核对关节顺序。

check 依次启动三次仿真，各 8 个环境、10 步，检查动作维数、观测、奖励与深度变化，预期各输出一行 PASS。list 只检查注册。若显存不足可单独运行 `python scripts/rsl_rl/check.py --task G1-Depth-Student-Velocity-v0 --num_envs 2 --headless`。射线相机不依赖 RTX 渲染，无需 --enable_cameras。

## 2. 训练

### 分阶段训练 Blind 或 Teacher

```bash
python scripts/rsl_rl/train_staged.py --task G1-Blind-Velocity-v0 --num_envs 4096 --seed 42
```

默认无窗口运行。可用 --iterations 2 2 2 2 和 --num_envs 8 检查四次启动和权重传递。正式实验建议新开训练，保留旧权重作独立对照。

| 阶段 | 地形 | 默认追加轮数 | 末尾模型 |
|---|---|---:|---|
| flat | 平地 | 1500 | model_1499.pt |
| rough | 平地、方块和正反坡 | 1000 | model_2499.pt |
| stair_mix | 加入上楼和下楼 | 1000 | model_3499.pt |
| mixed | 加入沟壑、踏脚石和随机台阶 | 1500 | model_4999.pt |

按轮数切换，每阶段独立日志目录，继承本次上阶段 PPO 权重和优化器，重新生成场景并重置地形等级。不会根据通过率自动延长阶段。想先验收平地可单独运行 train.py --terrain flat，之后用 --resume 和 --terrain rough 继续。默认每轮 24 步，前 12000 控制步以 0.3～0.8 m/s 前进为主，后 24000 步线性扩展至 −0.5～1.0 m/s，侧向范围由 ±0.15 扩至 ±0.3 m/s，偏航 ±0.3 rad/s。课程指标表示指令范围，实际行走能力需用回放检验。

Blind 和 Teacher 共享 PPO 奖励。单脚支撑时有平移指令且摆动脚在移动才有净空得分。高度目标对应踝关节连杆坐标系原点。另使用 Isaac Lab 双足腾空时间奖励。Student 仍使用模仿损失。

### 固定速度验收与录像

把 MODEL 设置为本次输出的完整权重路径。录像需要 imageio 和 imageio-ffmpeg。

```bash
python scripts/rsl_rl/play.py --task G1-Blind-Velocity-v0 --checkpoint "$MODEL" --terrain flat --level 0 --vx 0.5 --num_envs 1 --steps 1000 --headless --video
```

视频保存在权重目录。去掉 --video 可只看终端数据。--vx 固定前向指令，关闭横移、偏航和策略观测噪声，从中心朝 +X 出发。每秒打印环境 0 的 Cmd、Actual、X 和 Done。X 是相对地形中心的世界坐标，Done 后仿真自动重置，最后一行可能已回到起点。检查重置前的轨迹。stairs 从中心向外上楼，downstairs 从中心向外下楼。

### 单次训练及蒸馏

Blind 是独立对照。仅需视觉策略时可直接从 Teacher 开始。建议先用 8 个环境和 2 轮验证文件写入，正式训练再增加并行数。以下迭代数是起点，不保证收敛。

```bash
python scripts/rsl_rl/train.py --task G1-Blind-Velocity-v0 --headless --num_envs 2048 --max_iterations 5000 --seed 42
python scripts/rsl_rl/train.py --task G1-Teacher-Velocity-v0 --headless --num_envs 2048 --max_iterations 5000 --seed 42
tensorboard --logdir logs/rsl_rl --port 6006
```

选取在台阶和坡地表现稳定的 Teacher。下例自动取最近写入的 Teacher 权重，可手动替换为验证选中的绝对路径。只加载可信来源的权重。请确保权重的观测顺序和关节顺序与当前模型一致。

```bash
TEACHER=$(ls -t logs/rsl_rl/g1_teacher/*/model_*.pt | head -1)
python scripts/rsl_rl/train.py --task G1-Depth-Student-Velocity-v0 --headless --num_envs 128 --max_iterations 3000 --teacher_checkpoint "$TEACHER" --seed 42
```

两类 PPO 默认每次采样 24 步、5 轮更新、4 个小批次，保存 model_*.pt，编号从 0 开始。两者 Critic 都可见特权观测。Blind 执行动作只使用本体和指令，环境仍需地形扫描来计算奖励和训练 Critic。

Student 每轮采集 24 步，在当前状态查询 Teacher 的确定性均值动作。每个环境以概率 max(0, 1−i/500) 执行教师动作，否则执行学生动作。监督目标始终来自 Teacher。Adam 学习率 0.001，每批最多 512 个原样本，默认附加镜像，训练 2 遍。可用 --mix_steps 0 从第一步执行学生动作，--no_mirror 关闭镜像。观察 Loss/imitation_mse 与 Train/step_reward，混合阶段的奖励包含 Teacher 控制贡献，需单独回放学生评估。保存 student_*.pt，包含归一化统计量、关节顺序和优化器。三种训练均支持追加 --resume 具体权重路径，--max_iterations 表示追加轮数。Student 续训仍需传同一个 Teacher，保持相同 mix_steps。恢复时重建环境，不恢复仿真现场。

## 3. 独立回放

```bash
BLIND=$(ls -t logs/rsl_rl/g1_blind/*/model_*.pt | head -1)
TEACHER=$(ls -t logs/rsl_rl/g1_teacher/*/model_*.pt | head -1)
STUDENT=$(ls -t logs/rsl_rl/g1_student/*/student_*.pt | head -1)
python scripts/rsl_rl/play.py --task G1-Blind-Velocity-v0 --checkpoint "$BLIND" --num_envs 8
python scripts/rsl_rl/play.py --task G1-Teacher-Velocity-v0 --checkpoint "$TEACHER" --num_envs 8
python scripts/rsl_rl/play.py --task G1-Depth-Student-Velocity-v0 --checkpoint "$STUDENT" --num_envs 8
```

带桌面时默认显示窗口，服务器无显示时加 --headless，默认执行 1000 步，可传 --steps。Student 回放移除 teacher 观测组，不加载 Teacher。回放关闭随机推力，保留观测噪声和随机速度指令。

## 4. 工程结构与运行条件

- source/g1_rl_lab/g1_rl_lab/__init__.py 注册任务。env.py 管理场景、观测、奖励、终止、课程。robot.py 管理 29 关节与执行器。
- mdp/observations.py 负责地形与深度预处理。5 帧历史按观测项分别展开，每帧包含角速度、投影重力、速度指令、关节相对位置、关节相对速度、上一动作。Student 从 policy 和 depth 两个组读取输入，使用本工程脚本训练。
- ppo.py 管理 PPO。models.py 定义 CNN、MLP 和镜像。distill.py 管理在线蒸馏。scripts/rsl_rl/common.py 管理启动和加载。
- 物理步长 0.005 秒，控制频率 50 Hz。动作是相对默认姿态的 29 维关节目标偏移，缩放 0.25。地形覆盖平地、上下台阶、方块、正反坡、沟壑、不连续踏脚石和随机高度台阶。足部净空用躯干下方的地面高度近似，跨台阶时不等于各脚正下方的高度。
- 参考新版官方 G1 的三层卷积（通道 16/32/32，卷积核 5/3/3，步幅 2，ReLU）和 ELU MLP（512/256/128）。适配版用居中胸部射线相机、向下 48°、3 米截断和水平翻转镜像，仅对静态地形网格投射，不包含自身遮挡和动态物体。训练使用本地确定性学生与在线混合采样。与新版双相机、分布头和 MirrorDistillation 的具体实现存在差异。
- CPU 测试命令为 `python -m unittest discover -s tests -v`。已用 RSL-RL v2.3.3、合成观测测试注册、PPO、权重往返、镜像、在线蒸馏与续训。未运行 Isaac Sim 或 GPU 地形仿真，未验证步态质量。请以 check 和实际训练日志确认运行情况。

## 5. 复杂地形课程

三个任务统一使用 9 行 × 20 列，每块 8 米见方。初始等级为 0 或 1，沿用 Isaac Lab terrain_levels_vel 的位移升降级规则。每列固定地形种类。按列分配为平地 3、上楼梯 3、下楼梯 3、方块 2、正坡 1、反坡 1、沟壑 2、踏脚石 3、随机台阶 2。少量环境可能无法覆盖所有类型。默认训练命令自动混合，不需要额外开关。

| --terrain 参数 | 随难度变化的几何 | 设计 |
|---|---|---|
| gaps | 沟宽 8 到 32 cm | 3 道方环沟，深 85 cm |
| stepping_stones | 石面边长 54.5 到 40 cm，标称间距 5.5 到 20 cm | 每块石头中心有小幅随机偏移，高度扰动最多 ±4.5 cm |
| random_stairs | 单级高度从 2–4.5 cm 逐步增至 7–17 cm | 每级随机，4 级上升后 4 级下降，踏面宽 35 cm |

难度在每行对应的区间内随机抽取，表格给出参数边界。这三种地形均有中心出生平台和齐平外边缘。坑底有实体网格，训练未设置踩空即终止。高度奖励、足部净空与跌倒判定遇到中央扫描点比附近高点低 65 cm 以上时，使用附近高点估算支撑面。Teacher 的地形观测和 Student 的深度图仍保留沟壑。Student 使用 TensorBoard 的 Curriculum/terrain_levels。

### 单项检查和回放

```bash
for T in gaps stepping_stones random_stairs; do
  python scripts/rsl_rl/check.py --task G1-Depth-Student-Velocity-v0 --terrain "$T" --level 5 --num_envs 4 --headless || break
done
STUDENT=$(ls -t logs/rsl_rl/g1_student/*/student_*.pt | head -1)
python scripts/rsl_rl/play.py --task G1-Depth-Student-Velocity-v0 --checkpoint "$STUDENT" --terrain gaps --level 6 --num_envs 4 --steps 1500
```

--terrain 支持 mixed、flat、stairs、downstairs、boxes、slope、downslope 和上表三个键。训练可只选一种地形并保留九级课程。--level 仅用于 check 和 play，限定 0 到 8 的一个难度区间，重新生成该区间的地形。check 仅验证短时运行，无法评估跨越成功率。
