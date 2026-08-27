# Local Codex Context

## 本地规则

- 使用 `D:\anaconda3\envs\mintransformer\python.exe`，不要假设系统已安装 Python。
- 安装依赖优先使用 `conda install`；未经用户明确同意不要使用 `pip install`。
- 项目文件统一按 UTF-8 读写；生成图片使用 imagegen CLI/API。
- Word 等 Office 文件可使用本机 Office 或 LaTeX 处理。

## 工作方式

- Mutagen 已自动同步本地与服务器：只在本地同步目录中读取和修改文件，运行、调试时才执行远程命令。
- 远程复合命令必须整体用单引号包住，避免 `&&`、管道和变量被本地 PowerShell 解析。

## 海问智联

- 本地：`D:\myTransformer\mutagen_area\实验室项目服务器\seaLinkQA`
- 远程：`/home/guoxiufu/seaLinkQA`
- 修改前阅读项目内 `AGENTS.md`。
- 使用 `xiangmu` 执行远程命令；它会加载远程登录终端配置。例如：
  `xiangmu 'source /home/guoxiufu/seaLinkQA/backend/seaLinkQA_backend_Env/bin/activate && python /home/guoxiufu/seaLinkQA/test/hello_dameng.py --schema OCEAN'`
- `xiangmu`（无参数）可进入交互式远程终端。

## 微调与模型服务

- 使用 `a100 '完整命令'` 在 4 个 A100 服务器上执行命令；`a100`（无参数）进入交互式终端。
- LlamaFactory：本地 `D:\myTransformer\mutagen_area\4a100\LlamaFactory`；远程 `/home/goalatan/LlamaFactory`
- 环境：`/home/goalatan/yufenghua/llamafactoryenv`
- 模型：`/home/goalatan/models/Qwen3.5-9B`
- HTTP 服务：本地 `D:\myTransformer\mutagen_area\4a100\qwen35-9b`；远程 `/home/goalatan/qwen35-9b`
- 修改 HTTP 服务前阅读其中的 `AGENTS.md` 和 `README_SERVER.md`。
- 实验目录：本地 `D:\myTransformer\mutagen_area\4a100\experiments`；远程 `/home/goalatan/experiments`

## 远程命令注意事项

- 避免 PowerShell、SSH、Python 多层嵌套引号；复杂或多行 Python 通过标准输入传给 `python -`。
- SSH 中的测试断言优先使用 ASCII 标记；需要中文时使用远程 UTF-8 脚本文件。
