# 本地与 Group 3 校内运行手册

当前 SSH 和 Agent 安装以 [快速上手](../QUICKSTART.md) 为准。校内 GPU 使用团队分配的 RTX 5090，操作与日志通过命令、SSH 和个人 VS Code Remote‑SSH 工作区。

## 1. 本地 CPU

在 VS Code 打开项目根目录，安装工作区推荐的 Microsoft Python 扩展。在命令面板运行 **Python: Select Interpreter**，选择 Python 3.11 或 3.12。再用 **Tasks: Run Task** 选择 **STA324 · 运行单元测试** 或 **STA324 · 运行 TOY 演示**。两项任务使用当前选定的 Python 解释器，适用于 Windows 和 Linux。

也可以在项目根目录的终端运行以下命令。此路径使用标准库和临时模拟文件，演示输出标记为 `TOY / NOT OFFICIAL`。

```powershell
python --version
python -m unittest discover -s tests -v
python scripts/audit_assets.py --help
python scripts/toy_demo.py
```

## 2. Windows 与 VS Code Remote-SSH

使用课程提供的主机、端口、用户名和主机密钥指纹。先连接校园网络或学校批准的 VPN。经授权连接后，先用 OpenSSH 验证，再打开 VS Code Remote-SSH。

在本机 `~/.ssh/config` 保存如下模板，填入课程分配值。配置保留在本机。

```sshconfig
Host sta324-group3
    HostName CAMPUS_HOST
    Port CAMPUS_PORT
    User CAMPUS_USER
    ServerAliveInterval 30
    ServerAliveCountMax 3
```

```powershell
ssh -V
code --list-extensions | Select-String '^ms-vscode-remote\.remote-ssh$'
ssh -G sta324-group3 | Select-String '^(hostname|user|port|bindaddress) '
```

`ssh -G` 仅展开配置。已获校内网连接授权时，用下一组命令检查 TCP 和 SSH。首次出现主机密钥提示时，与课方指纹核对后再接受。若已知指纹变化，请课方确认。

```powershell
$CampusHost = Read-Host 'Course SSH host'
$CampusPort = [int](Read-Host 'Course SSH port')
Test-NetConnection -ComputerName $CampusHost -Port $CampusPort
ssh -o ConnectTimeout=10 sta324-group3 'true'
$LASTEXITCODE
```

TCP 成功仅说明端口可达。SSH 握手超时时，检查校园网、VPN 和本机路由或代理；验证失败时核对账号、端口及课方授权。需要时本机运行 `ssh -vv -o ConnectTimeout=10 sta324-group3 'true'`，分享前移除主机、账号和密钥信息。

若本机代理或虚拟网卡抢占校园网路由，可用 `ipconfig` 找到当前校园网接口 IPv4。经授权用 `ssh -b CAMPUS_IPV4 -o ConnectTimeout=10 sta324-group3 'true'` 验证该接口。若绑定后可用，在本机该 Host 段加 `BindAddress CAMPUS_IPV4`，再用 `ssh -G sta324-group3` 确认，供 VS Code 使用。校园网重新分配地址后需要更新此值。

VS Code 中运行 **Remote-SSH: Connect to Host…**，选 `sta324-group3`。第一次连接可能安装 VS Code Server，需获得共享环境授权。成功后从远程窗口打开本组获准的项目目录，在远程终端核对 `pwd` 和 `python --version`。定位 VS Code 启动或认证问题时查看 **Remote-SSH: Show Log**。从本机断开远程窗口即可保留远端文件。[Microsoft Remote-SSH 文档](https://code.visualstudio.com/docs/remote/ssh)

## 3. 学校主机预检与 E000

仅在获准的终端执行。按课程提供的资产位置，在远程 shell 或本地忽略的配置中设定 `STA324_MODEL_DIR`、`STA324_CHAT_TEMPLATE`、`STA324_VALIDATION_JSONL`。独立核对源文件的课程发放记录。

```bash
: "${STA324_MODEL_DIR:?Set course model directory}"
: "${STA324_CHAT_TEMPLATE:?Set course template path}"
: "${STA324_VALIDATION_JSONL:?Set course validation JSONL}"
export STA324_MODEL_DIR STA324_CHAT_TEMPLATE STA324_VALIDATION_JSONL
export PYTHONPATH=src
python --version
git rev-parse HEAD
python -m unittest discover -s tests -v
nvidia-smi
python -m sta324.benchmark validate --config config/benchmark.example.json \
  --validation "$STA324_VALIDATION_JSONL"
```

需要审计训练 ZIP 时，设定 `STA324_TRAIN_ZIP` 后执行独立的只读检查。

```bash
python scripts/audit_assets.py --train-zip "${STA324_TRAIN_ZIP:?Set candidate training ZIP}" \
  --validation "$STA324_VALIDATION_JSONL" --model "$STA324_MODEL_DIR"
```

资产审计按约定检查模型目录内的模板。若 E000 模板另有课方提供路径，应单独核对其哈希及来源。可选的 `--full-crc` 会完整遍历归档成员。ZIP CRC 通过说明归档可读取，训练来源由课方原件或校验值确定。

完成预检、确认共享 GPU 时段和运行依赖并获得授权后，按 [E000 协议](E000_BASE_BENCHMARK.md) 生成和计分。输出目录用组内获准的受控位置，以下使用已忽略的 `outputs/`。先做 8 条获准验证的生成检查，确认模板、输出行序和 GPU 占用。该文件是短程检查的制品。

```bash
export PYTHONPATH=src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
umask 077
mkdir -p outputs
python -m sta324.generate --config config/benchmark.example.json \
  --limit 8 --output outputs/e000-smoke-predictions.jsonl \
  > outputs/e000-smoke-generation.json
```

短程检查通过后，完整生成并计算本地基准。默认 batch size 为 4，支持 BF16 的硬件使用 BF16，其余 GPU 使用 FP16。记录实际 dtype 和运行日志。

```bash
python -m sta324.generate --config config/benchmark.example.json \
  --output outputs/e000-predictions.jsonl > outputs/e000-generation.json
python -m sta324.benchmark score --config config/benchmark.example.json \
  --validation "$STA324_VALIDATION_JSONL" --predictions outputs/e000-predictions.jsonl \
  > outputs/e000-summary.json
```

## 4. 历史档案 · Phase 1 备选流程

本节保留 Phase 1 记录。当前团队只使用 Group 3 校内 RTX 5090，SSH 故障按快速上手排查。

### CPU 验证

组内批准转移代码时，可从本地生成只含已审查 commit 的代码包，避免在 Notebook 中配置 GitHub 凭据。先查看 commit 和已跟踪文件，确认只有可分享项目代码及 TOY fixtures，再打包。

```powershell
$ReviewedCommit = git rev-parse HEAD
git ls-tree -r --name-only $ReviewedCommit
git archive --format=zip --output "$env:TEMP\sta324-reviewed-code.zip" $ReviewedCommit
```

在新的 Colab Notebook 选择 **Runtime → Change runtime type** 并使用 CPU。通过 Files 面板上传已审查的代码包到 `/content`，在单元格运行以下预检。

```python
!mkdir -p /content/sta324-math-posttraining
!unzip -q /content/sta324-reviewed-code.zip -d /content/sta324-math-posttraining
%cd /content/sta324-math-posttraining
!python --version
!python -m unittest discover -s tests -v
!python scripts/toy_demo.py
```

### 经授权的 GPU 运行

课程明确允许使用托管 Colab 并批准对应资产转移后，才从允许的存储载入同一 Base 权重、原始模板和验证集。只做 E000 时无需转移训练集。切换到 GPU runtime 后，若运行时已更换，重新导入同一个经审查的代码包。用 `nvidia-smi` 查实际硬件，并确认 PyTorch、Transformers、可用显存和执行窗口。转移前后对照哈希，在授权运行时设置同名 `STA324_*` 变量，使用上节相同的 `validate`、`generate` 和 `score` 命令。在 Notebook 中用 `%%bash` 将环境变量和对应命令放在同一格。

笔记本和完整预测保持私有。Colab 分享功能可能共享已保存的输出，托管运行时也可能超时。把获准保留的完整产物写入组内允许的持久存储，GitHub 只记录经审核的统计和实验配置信息。[Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
