# 人体 80 肌肉一米高台跳下 · MuJoCo

![起跳到落地的五个实测时刻](drop.jpg)

从 1 米高台双脚蹬离，前脚掌着地，屈膝缓冲后起身站稳。80 块下肢肌肉由策略闭环控制，MuJoCo 每 1 ms 计算一次物理状态，控制器每 10 ms 更新一次肌肉激励。图片和视频均取自策略实测。

| 标准起点 | 结果 |
|---|---:|
| 离台 / 触地 | 1.33 s / 1.79 s |
| 腾空时间 | 0.46 s |
| 缓冲阶段最大双膝平均屈曲角 | 117.36° |
| 重心水平前移 | 92.47 cm |
| 1.90 s 后重心最前位置到结束时的后移量 | 1.16 cm |
| 动作结束时双膝平均屈曲角 | 8.75° |
| 全程 3.40 s，末段站稳 | 通过 |

**固定验证 7/7，随机验证 32/32**。随机测试使用相同的站姿、平台和地面，仅改变两个初始水平速度分量，各自在 ±0.03 m/s 内均匀采样，种子为 612310930。未测试其他高度、地面或外力扰动。此策略仅用于仿真。

[标准起点实测视频](06_训练数据与回放样例/drop_replay.mp4) · [逐次测试记录](05_最终结果与接口资料/drop_replay.json) · [选模记录](05_最终结果与接口资料/best.json)

## 使用条件

[完整推理策略](01_最终训练模型/09_人体肌肉高台跳下策略/best_policy.pt) 可独立用 torch.jit.load 加载。复现物理仿真还需自行提供匹配的 80 肌肉人体模型。公开版不含原始 human.xml、compiled_corrections.npz 或 assets。请将 MYO_HUMAN_DIR 设为包含这三项的目录。不同模型或参数可能改变结果。

~~~powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
$env:MYO_HUMAN_DIR = (Resolve-Path ./model).Path
~~~

## CPU 复测

从根目录运行。省略 --test32 只跑标准起点，改用 --view 可在有图形桌面的机器上回放本次模拟轨迹。

~~~powershell
python "02_MuJoCo仿真/运行程序/simulate.py" --test32
~~~

实测环境为 Windows、Python 3.12、PyTorch 2.8.0 CPU、MuJoCo 3.8.1、NumPy 2.4.6。[接口文档](01_最终训练模型/模型用途与版本说明_中文.md) 说明 165 维输入和参考数据。测试判定见 simulate.py 中的 evaluate 函数，检查离台与触地时机、双脚接触、屈膝缓冲、前移距离和末段站稳。末段按最后 40 个采样点的重心高度、根部速度、身体朝向、膝关节角和足部接触判定。

## 训练与导出

训练分为两阶段。第一阶段学习整段轨迹。第二阶段从第 1759 轮接续，加入重心相对足部的位置和速度、脚跟支撑、伸髋伸膝及起身高度奖励，并从实际触地前后的状态练习。最终选中第 2341 轮，累计 460,259,328 个控制步。

- src/drop.py 和 src/prepare.py 生成参考轨迹与肌肉激励初值。仓库已包含 drop_reference.npz 和 drive.npz。
- [并行测试](benchmark) 中 6144 个环境的中位速度为每秒 44,543 个控制步。GPU 训练使用 Windows、PyTorch 2.13.0+cu132、MuJoCo 3.11.0、mujoco-warp 3.11.0、warp-lang 1.20.1、NumPy、SciPy、Pillow 和 psutil。请为 GPU 训练单独建环境。视频导出还需要 imageio 及 imageio-ffmpeg。
- 在已设置 MYO_HUMAN_DIR 的独立副本中进入 src。运行 python export_drop.py 可从 selected/best.pt 导出 exported_policy.pt。selected/best.pt 只含残差网络和选模信息，推理请优先用上方的完整策略。
- 下面的命令从已提供的第一阶段检查点开始第二阶段训练。请在没有 run 和 run_v2 的新副本中执行。若要从头训练，可用 python learn.py 6144 生成自己的第一阶段检查点，替代前两行。init_v2.py 要求第一阶段策略能运行到至少 1.97 秒。

~~~powershell
New-Item -ItemType Directory run
Copy-Item selected/stage1.pt run/latest.pt
python init_v2.py
python learn_v2.py 6144
~~~

训练持续运行。可在另一个 PowerShell 窗口进入 src，运行 python verify_v2.py 比较当前检查点并保存最优策略。运行 New-Item -ItemType File run_v2/stop.flag 让训练在完成当前迭代后保存退出，再运行 python verify_v2.py 和 python verify_v2.py final 验证与导出。重训存在随机性。仓库里的实测回放对应已发布的第 2341 轮。
