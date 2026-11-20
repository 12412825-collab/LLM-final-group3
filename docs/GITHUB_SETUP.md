# GitHub 四人协作设置

## 使用课程组仓库

使用团队指定的仓库 URL。仓库所有人核对可见性为 **Private**、四位组员权限正确、已开启 Issues 后，再发布代码和项目记录。若当前仓库为公开或仍是空仓库，由所有者确认目标仓库、可见性与首个分支。本地保留未发布的草稿和 diff。

```powershell
git --version
git remote get-url origin
git ls-remote --symref origin HEAD
git status --short --branch
git diff --check
git diff
```

在新机器从已确认的私有仓库克隆时，用本机 Git Credential Manager 或正常 GitHub 登录流程。仓库 URL 只包含普通地址。空仓库先由集成负责人审查代码树，初始分支发布后，其他组员再从它创建工作分支。[GitHub 克隆与获取变更](https://docs.github.com/en/get-started/using-git/getting-changes-from-a-remote-repository)

## Issue → 分支 → PR

1. 仓库所有者邀请四位组员，启用 Issues 和项目板。用 `Backlog → Ready → In progress → Review → Done`，阻塞项加 `blocked` 标签。
2. 根据 [第一轮草稿](FIRST_ISSUES.md) 创建 Issue。用角色认领一位负责人和一位非作者审查者。
3. 用 `git switch -c codex/eval-01` 等命名为每个任务开分支。在本机运行 PR 中要报告的测试。
4. 仅暂存这一任务的文件，执行 `git diff --cached --name-status`、`git diff --cached` 复查再提交。用 `git status --short` 同时看未跟踪文件。熟悉实际任务内容的非作者通过审查后合并。
5. 配置支持的分支规则时，保留一位非作者审批的团队约定。每项可见实验结果写出实际命令、运行环境和结果标签。

## 模板检查

任务和实验模板在 `.github/ISSUE_TEMPLATE/`，PR 模板在 `.github/pull_request_template.md`。首次发布时把模板合入默认分支，再从 GitHub 检查 Issue 选择器和 PR 描述。当前草稿保存在仓库文档中。[Issue 模板](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository) · [PR 模板](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository)

模板只记录允许共享的哈希、汇总、用途和资源审批。课程训练集、验证与测试内容、完整预测、权重、账号及凭据始终保留在授权存储。提交前复查 diff，避免客户端忽略规则之外的泄露。
