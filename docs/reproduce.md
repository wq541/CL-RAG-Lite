# 部署与复现实验

请在仓库根目录执行命令。只看论文结果时，使用前两节即可。归档数据、归档权重和新运行输出分开存放。示例命令采用 Python 3.12。

## 1. 离线查看与校验

双击 `replay.html` 即可回放。以下检查均不联网、不调用模型。

```bash
python cloud_check.py history
python bplus.py check
python verify_results.py
python -m unittest tests.test_local tests.test_entry tests.test_release tests.test_preflight tests.test_repository
```

预期显示 `v1.2.0 | 60 questions | A 0 | B 24 | B+ 33 | C 31 | OK`，B+ 队列共 34 题。最后一条命令还会在临时目录重建训练输入，并对比静态回放与当前源码。若移动了文件或修改了换行符，摘要校验可能失败。请保留 `.gitattributes` 及完整目录，先恢复原版数据再核对。

从源码重新导出到独立文件可运行 `python app.py --export my-replay.html`。导出文件包含问题、回答与段落，分享时请保留[数据来源说明](../NOTICE.md)。

## 2. 本地 Web 版

```bash
python -m venv .venv
```

Windows PowerShell 激活命令为 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 为 `source .venv/bin/activate`。若 PowerShell 禁止运行激活脚本，可用 `.\.venv\Scripts\python.exe` 代替下列命令中的 `python`。

```bash
python -m pip install -r requirements.txt
python -m unittest tests.test_web
python app.py
```

在浏览器打开 [本机页面](http://127.0.0.1:7860/view)。默认可回放和预览实时表单，实时接口关闭。用 `Ctrl+C` 停止。端口被占用时可运行 `python app.py --port 7861` 并改用相应端口。Web 测试使用进程内请求和模拟后端，不能替代 GPU 推理验证。

<a id="live"></a>
## 3. 实时推理（可选）

实测环境为 Linux、RTX 4090 24 GB、Python 3.12.11、PyTorch 2.9.1+cu128、CUDA 12.8、Transformers 4.57.6 和 Gradio 5.49.1。预检按此配置检查 PyTorch、CUDA 与模型关键文件。`requirements-cloud.txt` 沿用已有 CUDA 版 PyTorch，不负责安装它。

在已有上述 PyTorch 的 Linux 环境中单独创建虚拟环境。已经准备好相同环境时可略过创建步骤。

```bash
python -m venv --system-site-packages .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-cloud.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

按[来源说明](../NOTICE.md)准备两个本地模型目录。编码器目录应包含 `config.json`、分词器和权重，生成器目录应包含配置、分词器、五个权重分片及索引。示例路径需要替换为实际目录。

```bash
export CLRAG_ENCODER=/path/to/multilingual-e5-base
export CLRAG_GENERATOR=/path/to/Qwen3-8B
python cloud_check.py prepare
python inference.py --index application_v1
python app.py --live
```

`prepare` 做环境预检并查找相邻旧版目录中的候选索引。未找到旧索引时，下一条命令会构建索引。模型快照的文件大小须与 [design/models.json](../design/models.json) 中预检使用的条目一致。文件不符时先核对模型版本与下载完整性。应用用 SHA-256 校验 `weights/heads.pt`，基础模型的文件大小检查不能代替来源验证。

若服务在远程实例，保持服务运行，从本机终端建立 SSH 转发。请把示例主机、端口和用户名替换为自己的值。

```bash
ssh -N -T -L 127.0.0.1:17860:127.0.0.1:7860 -p 22 user@example.org
```

打开 [转发后的页面](http://127.0.0.1:17860/view)，切换至实时问答。先选择斯语示例，再试自定义问题。首次请求包含模型准备耗时。中文辅助可能改变原意，提交前请检查斯语译文。可用 `python cloud_check.py report` 在服务端查看本次日志。`runs/` 包含用户输入及处理记录，请留在本机。

<a id="experiment"></a>
## 4. 用固定输入复现训练与评测（可选）

使用上一节 GPU 环境与两个有效的模型路径。若 GPU 服务仍在运行，先停止服务，避免重复占用显存。实验脚本与应用的环境变量名称不同。`design/lite.json` 保留早期 E5-small 默认值，以下命令显式使用正式实验的 E5-base。`design/cl_rag.json` 中还保留其他设计选项，轻量流程无需单独下载其中的翻译、重排或校验模型。

```bash
python -m pip install -r requirements-lite.txt
export LITE_ENCODER="$CLRAG_ENCODER"
export LITE_GENERATOR="$CLRAG_GENERATOR"
unset LITE_SERVER
export LITE_RUN="$PWD/work/repro-v5"
python restore_inputs.py
python -m clrag.lite inventory
python -m clrag.lite fit
python -m clrag.lite dev
python -m clrag.lite test
```

- `restore_inputs.py` 只用标准库，从 `data/sw/` 按种子 42 重新选题和选库，核对 `selection.json`，恢复三个分区的译文与训练监督文件，再逐一核对归档摘要。目标目录须不存在，以免覆盖其他运行。已还原时从 `inventory` 继续。
- 训练、开发、测试分别为 300/50/60 题和 456/165/357 个来源。基础模型冻结，共享投影、重排器、校验器分别训练五轮。原实验依次采用第 1、4、5 轮。先在开发集选阈值，再运行测试。模型、路径、语料或配置变更时需要重新核对训练输入并在开发集校准。
- 新权重写入 `$LITE_RUN/heads.pt`，不会替换应用使用的 `weights/heads.pt`。新生成、重训及耗时受设备与运行环境影响，不能保证与归档逐字节一致。
- 新一轮测试只生成 A、B、C。先从 `test/blind.jsonl` 复制一份为同目录下的 `adjudicated.jsonl`。在副本中仅填写 `fact` 和 `support`。事实标签可用 `correct`、`wrong`、`uncertain`，证据标签可用 `supported`、`contradiction`、`insufficient`，闭卷组不评证据。复核后执行 `python -m clrag.lite evaluate --split test`，检查 `test/metrics.json` 的 `pending_reviews`。禁止用已有判定代替对新输出的复核。
- 如需独立重译，请另选一个新的 `LITE_RUN`，依次运行 `python -m clrag.lite sample`、`python -m clrag.lite prepare`、`python -m clrag.lite reviews`，再核对训练标签。`review/evidence.jsonl` 的 `support` 为布尔值或空值，`review/facts.jsonl` 的 `label` 取 `support`、`contradiction`、`insufficient` 或空值。未经复核的样本不要直接作为真值。此路径与归档输入还原互为替代。

## 5. B+ 补充实验与本地测试

`python bplus.py check` 仅校验归档 B 中的 34 条拒答。若要基于**这批原始 B 记录**重新生成，沿用第 3 节环境并运行 `python bplus.py generate`，在 `runs/bplus-v1/` 下对照 `review.jsonl` 填写 `labels.csv`，再运行 `python bplus.py evaluate`。它不会自动选用第 4 节新跑的 B，也不会改写正式历史回放。仅复算论文无需执行这一步。

装齐 Web、实验和 PyTorch 依赖后，可执行 `python -m unittest discover -s tests -v`。测试使用模拟输入、临时目录、微型网络和本地小模块权重，无需下载基础模型。前端语法可用 `node --check ui/main.js` 核验。

## 6. 从上游原始文件重建分区（可选）

从 [TyDi QA secondary_task](https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/main/secondary_task) 获取 `train-00000-of-00001.parquet` 与 `validation-00000-of-00001.parquet`，分别保存为 `data/raw/goldp-train.parquet` 和 `data/raw/goldp-validation.parquet`。安装 `pyarrow` 后运行 `python prepare_data.py`。脚本校验原文件摘要，按原规则去重和分区，在 `work/rebuilt/` 中重建六个文件并与归档逐字节对照。上游文件版本不匹配时会停止。仓库已提供六个分区文件，常规运行无需下载原始文件。
