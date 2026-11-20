# GitHub 四人协作设置

## 使用课程组仓库

仓库所有人核对可见性为 **Private**，在 GitHub 的 **Settings → Collaborators** 按组员提供的账号授权访问。团队使用默认分支 `main`，以仓库 Issues 和里程碑跟踪协作。[仓库入口](https://github.com/12412825-collab/LLM-final-group3) · [任务看板](https://github.com/12412825-collab/LLM-final-group3/issues)

```powershell
git --version
git remote get-url origin
git ls-remote --symref origin HEAD
git status --short --branch
git diff --check
git diff
```

在新机器克隆私有仓库时，使用本机 Git Credential Manager 或正常 GitHub 登录流程。仓库 URL 只包含普通地址。[GitHub 克隆与获取变更](https://docs.github.com/en/get-started/using-git/getting-changes-from-a-remote-repository)

## Issue → 分支 → PR

1. 用 `status:backlog`、`status:ready`、`status:in-progress`、`status:review`、`status:done` 或 `blocked` 标记 Issue，每项保留一个状态标签。达到验收后标为 `status:done` 并关闭。
2. 从 [第一轮任务说明](FIRST_ISSUES.md) 或相应 Issue 了解验收标准。由组员认领负责人和非作者审查者。
3. 先执行 `git switch main` 和 `git pull --ff-only`，再用 `git switch -c codex/eval-02` 等命名开分支。在本机运行 PR 中要报告的测试。
4. 仅暂存这一任务的文件，执行 `git diff --cached --name-status`、`git diff --cached` 复查再提交。用 `git status --short` 同时看未跟踪文件。熟悉实际任务内容的非作者通过审查后合并。
5. 配置支持的分支规则时，保留一位非作者审批的团队约定。每项可见实验结果写出实际命令、运行环境和结果标签。

## 模板检查

任务和实验模板在 `.github/ISSUE_TEMPLATE/`，PR 模板在 `.github/pull_request_template.md`。从 GitHub 的 **New issue** 选择模板，PR 描述会带入验收清单。[Issue 模板](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository) · [PR 模板](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/creating-a-pull-request-template-for-your-repository)

模板只记录允许共享的哈希、汇总、用途和资源审批。课程训练集、验证与测试内容、完整预测、权重、账号及凭据始终保留在授权存储。提交前复查 diff，避免客户端忽略规则之外的泄露。
