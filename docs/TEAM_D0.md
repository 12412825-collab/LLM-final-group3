# D0 首轮训练 · 组员复跑

这条流程复跑已在第 3 组校园 RTX 5090 验证的 SC-L32-a。训练输入来自课程 100K，使用固定的 3,072 条 train 和 48 条内部 dev。模型从课方 Qwen3-0.6B-Base 初始化。运行之间只共享代码和校验值，组员各用自己的私有输出目录。

首次配置 SSH 和个人 checkout 见 [快速上手](../QUICKSTART.md)。组内预约、持久作业和日志见 [GPU 作业手册](GPU_JOBS.md)。

## 1. 在 VS Code 打开代码

通过 VS Code Remote-SSH 连接课方分配的主机。在获准个人目录获取协作分支，然后打开仓库目录，在远端终端选择课程 Python 环境。

~~~bash
git clone --branch codex/sichang/sft-baselines-20261201 \
  https://github.com/12412825-collab/LLM-final-group3.git sta324-d0
cd sta324-d0
cp config/d0.local.example.sh .sta324-d0.local.sh
~~~

编辑 .sta324-d0.local.sh。填入已授权的个人输出目录、课程 ZIP、Base 目录和 Chat Template 的实际路径，以及已分配的 GPU 索引与组员标识。若系统的 python3 不是课程环境，设置 STA324_PYTHON 为课程环境解释器绝对路径。此文件在 Git 忽略列表中。首次使用此分支时填写新的个人输出根目录，旧实验准备目录绑定原核验记录并留在原处。

成功运行的环境为 Python 3.12.3、PyTorch 2.13.0+cu130、Transformers 5.15.0、PEFT 0.21.3、safetensors 0.8.0、Accelerate 1.16.0，使用一张 RTX 5090。已有环境优先。开始 GPU 任务前在训练 Issue 确认时段，并在服务器执行 nvidia-smi 核对占用。如果服务器镜像缺少 Git，请使用组内核验过的个人 Git 工具或在个人目录按课程许可准备 Git，再打开自己的 checkout。训练清单会记录实际运行的 Git 提交。也可在本机拉取后通过课方允许的通道传代码。

## 2. 生成冻结 train/dev

在远端终端执行，或运行 VS Code 任务 **STA324 · D0 准备数据**。这一步只使用 CPU。

~~~bash
bash scripts/run_d0.sh prepare
~~~

成功会打印 Frozen D0 split verified。脚本确认证实的 ZIP 哈希，扫描 100,000 条原文，用精确有理数计算核验能独立求值的算式，执行去重和来源分组，并校验最终 train/dev 的行数和哈希。已正确准备的目录可重复验收。核验记录和逐条来源索引位于私有 prepared 目录。

- train 为 3,072 条，SHA-256 为 647884c7aec8c903375162052c5dafd4920a173565ca949485c3a438ed2c032b。
- dev 为 48 条，SHA-256 为 56bd25107b7882ee78889f5f19ccfd3898ce9a5c662a253247911a13c9360ece。
- 课程 1,000 条验证集仅用于后续评测。此训练入口无需其路径。

## 3. 运行短程与完整首轮

通过确认的 GPU 排期后，按顺序启动。也可在 VS Code 命令面板选择 **STA324 · D0 20 步验收** 或 **STA324 · D0 完整首轮**。需要断开 VS Code 时，在课方允许且可用的持久终端内运行相同命令。

~~~bash
bash scripts/run_d0.sh profile
~~~

短程验收通过后再单独启动完整首轮。

~~~bash
bash scripts/run_d0.sh train
~~~

20 步验收包含同卡 Base 对照。完整首轮从课方 Base 重新初始化，实际配方见 d0.one-pass.json。参数为 BF16、all-linear r32、α64、dropout 0.05、学习率 1e-4、最大序列 2048、micro-batch 1、梯度累积 16、种子 42，预算为 24,597 个监督 token。确认 20 步运行的清单状态为 PASS 完成独立重载，再跑完整首轮。

终端会打印 RUN_ID、完整模型目录、日志和状态目录。状态目录包含训练进程 PID 和完成后的退出码。退出码为 0 后核对清单的 PASS 和重载字段。组员的每个作业使用新的输出目录。runs 下的 run_manifest.json 记录实际训练步数、设备、损失、显存、吞吐、评测和重载结果。以打印出的私有日志路径执行 tail -f 跟进进度，运行器在阶段完成时写入聚合指标。训练结束后可以再用独立进程重载。

~~~bash
source .sta324-d0.local.sh
export PYTHONPATH=src
read -r -p '完成的 RUN_ID: ' run_id
"${STA324_PYTHON:-python3}" scripts/sc_train.py reload --output "$STA324_D0_ROOT/runs/$run_id"
~~~

完整模型保存在 Qwen3-0.6B-Base 子目录，adapter 另存。GitHub 只同步代码、公开校验值和聚合结果。原始课程文件、逐题输出、训练日志及模型制品留在课程授权存储。

## 已跑结果与组内验收

| 同卡固定 48 题 | 正确 | 提取失败 | 达生成上限 |
| --- | ---: | ---: | ---: |
| Base | 21 | 20 | 2 |
| 20 步验收 | 26 | 11 | 48 |
| 完整首轮 192 步 | 36 | 0 | 48 |

完整首轮训练损失 1.27254，显存峰值 3,584 MiB，吞吐 34.24 监督 token/s，独立 CPU 重载通过。两个 LoRA 阶段均触及内部 512-token 生成上限。当前聚合标为 LOCAL_METRIC。R1 停止诊断与 R2 小批已完成，课程全量与提交仍待完成。 [团队交接](../HANDOFF.md)

- 数据负责核对课程 ZIP 与 train/dev 哈希。评测组员复核同卡 dev 口径、提取与触顶计数。
- 训练负责在确认的时段复跑 20 步并核对 checkpoint 重载。集成负责记录 commit、run ID、聚合指标和组员审查。
- 使用现有 [DATA-01](https://github.com/12412825-collab/LLM-final-group3/issues/4) 和 [TRAIN-01](https://github.com/12412825-collab/LLM-final-group3/issues/5) 协同，协议差异或新 GPU 时段在对应 Issue 记录。
