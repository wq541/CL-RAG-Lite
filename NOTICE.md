# 数据、模型与使用说明

本仓库整理了斯瓦希里语事实问答课程项目的实现和可复核记录。各项第三方资源保留各自的条款。本说明未为项目原创代码或自训练小模块另行授予开源许可。

## 问答数据与段落

- 问题、标注答案及段落取自 [Google Research 的 TyDi QA](https://github.com/google-research-datasets/tydiqa) Gold Passage（secondary task）斯瓦希里语子集。[数据卡](https://huggingface.co/datasets/google-research-datasets/tydiqa) 标注 Apache-2.0，附[许可文本](docs/licenses/Apache-2.0.txt)。原始数据及任务请引用 Clark 等人的 [TyDi QA, TACL 2020](https://aclanthology.org/2020.tacl-1.30/)。
- 段落来自斯瓦希里语维基百科贡献者。按分区内的 `doc_id` 或证据编号的第一个部分，在[来源表](docs/sources.csv)中查找原文标题和条目链接，作者可从条目历史追溯。链接根据语料标题构造，条目可能改名，在线内容也可能与数据集快照不同。
- 本项目对语料进行了筛选、去重、分区、截段，并生成英语译文。维基百科文本与相应改编按其适用条款保留署名和相同方式共享要求，参见 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 和 [Wikimedia 使用条款第 7 节](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)。个别来源若另附署名或限制，须结合对应条目核对。分发片段或离线回放时请一并保留来源与许可说明。
- `data/sw/` 为原始斯语子集的派生分区。`experiments/v5/` 保存入选题目和来源编号、机器译文与训练监督。`data/` 根目录的回放包含已生成回答、人工复核结果和统计数据。机器译文及模型回答可能出错，仅供研究与教学分析。

## 模型

| 资源 | 上游页面所列许可 | 仓库中的内容 |
|---|---|---|
| [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | MIT | 配置与调用代码，不含基础模型文件 |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Apache-2.0 | 调用代码和实验输出，不含基础模型文件 |
| `weights/heads.pt` | 项目训练产物 | 共享投影、重排、校验三个模块，共 155,938 个可训练参数 |

小模块的预期 SHA-256 见 [data/index.json](data/index.json)。基础模型须从可信渠道另行取得。第三方 Python 依赖由使用者安装，按对应软件包许可使用。
