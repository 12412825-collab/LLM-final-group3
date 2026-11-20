# STA324 数学大模型后训练

课程项目以 `Qwen3-0.6B-Base` 为唯一基础模型。训练材料只能来自课程发放的指定 100K 子集。本仓库包含资产审计、输入校验、答案抽取、离线评分与 Base 生成入口。本轮在本机运行合成样本和单元测试，正式 E000 需用课程资源另行执行。

## 本地运行

使用 Python 3.11 或 3.12。测试和合成示范只使用 Python 标准库。

```text
python -m unittest discover -s tests -v
python scripts/audit_assets.py --help
python scripts/toy_demo.py
```

审计输出包含结构统计和错误类型。完整 CRC 检查读取压缩成员。ZIP 的课程来源、模板和模型身份需要比对课程发放记录或校验值。

## 四人协作

- 阅读 [项目计划](docs/PROJECT_PLAN.md) 和 [课程规则](docs/COMPLIANCE.md)。角色包括数据、评测、训练和集成。
- [首批五项任务](docs/FIRST_ISSUES.md) 列出负责人、审阅人、依赖和验收标准。
- [E000 评测协议](docs/E000_BASE_BENCHMARK.md) 固定模板、解码设置、评分口径和复现记录。
- [运行手册](docs/RUNNERS.md) 给出 VS Code Remote-SSH、学校 GPU 和 Colab 的命令。
- [GitHub 协作设置](docs/GITHUB_SETUP.md) 记录私有仓库、代码审阅和推送前核验步骤。

课程数据、模型、逐题预测、主机配置和凭据保留在授权环境。提交前检查 `git status --short` 和 `git diff --cached`，确认索引只包含可共享的内容。
