# STA324 Group 3 快速上手

需要课程账号、校内网络或批准的 VPN、Git、Python 3.11/3.12、VS Code 和 OpenSSH。主机、端口、账号、主机公钥指纹及课程资源路径从组内获准的私有渠道取得。连接在各自电脑配置，实验只用课程分配的 Group 3 RTX 5090。

## 1. 建个人工作区

团队接入正在 PR #7 审阅。审阅期间从其协作分支获取下面的文件。合入后按团队公布的分支取代码。

```bash
git clone --branch codex/sichang/sft-baselines-20261201 https://github.com/12412825-collab/LLM-final-group3.git
cd LLM-final-group3
git worktree add -b codex/YOUR_ID/FIRST_TASK ../sta324-my-work HEAD
cd ../sta324-my-work
git config --local user.name "Your Name"
git config --local user.email "your-verified-address-or-GitHub-noreply"
python -m unittest discover -s tests -q
```

把 `YOUR_ID/FIRST_TASK` 换为个人标识和任务名。若本机已有团队 clone，使用自己的 worktree。`--local` 将 Git 身份限制在这个 clone（该 clone 的 worktree 共用配置）。

## 2. 配置 SSH

**Windows** 在自己的 PowerShell 终端运行。脚本保留现有配置和私钥，为缺少的项目补齐本机设置。把 `COURSE_*` 换成实际值。已有配置可先用 `-CheckOnly` 查看状态。

```powershell
pwsh -File scripts/Setup-STA324-SSH.ps1 -Alias sta324-group3 `
  -ServerHost 'COURSE_HOST' -RemoteUser 'COURSE_USER' -Port COURSE_PORT
```

脚本会检查 VS Code Remote‑SSH 和 Python 扩展。若 Windows SSH Agent 尚未启用，本人在管理员 PowerShell 一次性执行 `Set-Service -Name ssh-agent -StartupType Manual` 和 `Start-Service -Name ssh-agent`，然后回普通 PowerShell 重跑。密钥生成和解锁时本人输入口令。

**Linux/macOS** 检查 `code --list-extensions`，缺少 `ms-vscode-remote.remote-ssh` 或 `ms-python.python` 时以 `code --install-extension EXTENSION_ID` 安装对应项。检查 `~/.ssh/config`，只为尚未存在的别名附加 [脱敏模板](config/ssh.config.example) 中的 Host 段。填入课方值。目录权限用 `chmod 700 ~/.ssh`。先检查现有密钥及 `.pub`，两者均不存在才执行 `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_sta324_group3`。复用已运行的 SSH Agent，未运行时在自己的 shell 执行 `eval "$(ssh-agent -s)"`，再用 `ssh-add ~/.ssh/id_ed25519_sta324_group3` 解锁。

**两种系统均由本人完成**。按课方允许方式登记 `.pub` 公钥。指纹与课方记录核对后，由本人完成首次主机确认或必要的课程认证。私钥和口令留在个人电脑。然后验证以下命令，退出码 0 才表示无交互验收通过。

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 sta324-group3 'hostname; pwd; nvidia-smi'
```

批处理失败时，先运行 `ssh-add -l` 并检查组内主机指纹和公钥登记。连接超时则检查校内网络或批准的 VPN。

## 3. 打开个人远程目录并检查环境

在你自己的 VS Code 中选择 **Remote-SSH: Connect to Host…**，选 `sta324-group3`，打开获准的个人远程 checkout。命令和日志也可从本机直接经 SSH 使用。个人目录和传输方式见 [远端作业手册](docs/GPU_JOBS.md)。

在本机 checkout 根目录运行一条只读检查。替换所有大写占位参数。当前课程环境已经运行过真实 D0 和 vLLM，优先使用组内核验过的 Python。

```text
python scripts/check_environment.py --host sta324-group3 --remote-repo REMOTE_PERSONAL_CHECKOUT --remote-python COURSE_PYTHON --model-dir COURSE_MODEL_DIRECTORY --train-zip CERTIFIED_TRAIN_ZIP --course-approval REMOTE_COURSE_APPROVAL_JSON --template COURSE_CHAT_TEMPLATE --validation VALIDATION_JSONL
```

输出含本机 Git/SSH/Agent、无交互认证、远端 GPU 与依赖、路径和入口状态。若远端 Git 不在 `PATH`，加 `--remote-git` 并指定组内核验的个人 Git 可执行文件绝对路径。保留完整报告在私有目录，在 GitHub 只贴脱敏检查结论。

## 4. 复用训练和评测

在远程个人 checkout 复制 `config/d0.local.example.sh` 为 `.sta324-d0.local.sh`，填入私有路径。依次运行 `bash scripts/run_d0.sh prepare` 和 `bash scripts/run_d0.sh profile`。`prepare` 仅使用 CPU。取得团队时段、GPU 空闲后才运行 `profile`。通过 20 步验收且确需复跑首轮时用 `bash scripts/run_d0.sh train`。 [D0 复跑与重载](docs/TEAM_D0.md)

候选 R1/R2、课程全量评测、持久作业和日志查看均使用现有入口。开始 GPU 任务前在组内登记时段。 [运行命令和登记](docs/GPU_JOBS.md) · [最新交接](HANDOFF.md)
