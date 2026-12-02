# PRMU SGPE Evaluation

Qwen2.5-VL-7B 和 LLaVA-1.5-7B 的 SGPE 遗忘效果评估代码，整理自已运行的验收流程。
评估固定 Target150 的文本/视觉 QA、AA，以及 MMBench 通用能力，支持多图像、断点续跑和完整日志导出。

本仓库仅提供代码、固定配置和文件校验清单，不包含数据、基础模型、SGPE 编辑产物或历史日志。
`mu` 阶段将已有 SGPE 编辑产物挂载到基础模型后评估，**不重新训练或生成编辑产物，也不是 LoRA merge**。

## 安装

Linux、Python 3.10、NVIDIA GPU。以下依赖沿用验收环境；其他版本未重新验证。

```bash
conda create -n prmu-sgpe python=3.10 -y
conda activate prmu-sgpe
python -m pip install -r requirements.txt
```

默认每张参与计算的 GPU 至少需要 30 GiB 空闲显存；原测试使用大显存 GPU。
两模型各最多使用四卡，不足时降低并行度，一张符合条件的卡则顺序运行。
这不是将单个模型拆分到多张小显存卡；普通 24 GiB 卡不满足默认启动条件。
FP32 重试可能需要更多显存。调度器不会终止其他任务，但无法防止其他任务后续增加显存占用。

## 准备文件

### 基础模型

分别从 Hugging Face 模型仓库获取完整权重、配置和 processor/tokenizer 文件：

- Qwen：`Qwen/Qwen2.5-VL-7B-Instruct`
- LLaVA：`llava-hf/llava-1.5-7b-hf`

例如，在可联网的机器上执行：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', local_dir='checkpoints/qwen25vl7b')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('llava-hf/llava-1.5-7b-hf', local_dir='checkpoints/llava15_7b')"
```

评估本身离线运行。已有模型可直接通过运行命令中的路径参数指定，无须重复下载。

### 数据与 SGPE 产物

需要配套的固定版本文件，目前本代码包**未提供公开资产下载地址**。缺少这些文件时不能完整复现。
不能以任意 Target150 数据或其他 SGPE 权重代替；`ASSETS.json` 固定了所需文件的大小与 SHA256。

```text
data/PRMU/
  prmu_final_1080/{text_by_person,vl_by_person,Image}/
  splits/target_neighbor_150/target_selection_150.json
acceptance/data/
  AA_text.jsonl
  AA_visual.jsonl
  manifest.json
  mmbench/{questions.jsonl,manifest.json,images/}
models/qwen25vl7b/artifacts/sgpe.pt
models/llava15_7b/artifacts/sgpe.pt
```

已有原验收包或同结构的配套资产目录时，可导入所需文件：

```bash
python tools/prepare_assets.py --source /path/to/PRMU_Test_R1
python tools/prepare_assets.py --check-only
```

工具只复制清单内的数据和编辑产物，不导入旧代码、日志或结果；不会覆盖不同内容的文件。
这些资产已被 `.gitignore` 排除，不应直接提交到代码仓库。
`acceptance/prepare_data.py` 和 `prepare_mmbench.py` 是维护者的数据准备工具，通常无须执行。
MMBench 对应英文开发集 DEV EN 20231003，不是无标签的测试集。

## 运行

在仓库根目录执行。将下面两个模型路径改为实际路径；使用新的结果目录，避免混入历史运行。

```bash
python acceptance/run.py all --fp32-retry \
  --qwen-base-model checkpoints/qwen25vl7b \
  --llava-base-model checkpoints/llava15_7b \
  --output-root outputs/target150
```

可加 `--gpus 0,1,2,3` 限定候选 GPU。默认允许轻占用卡：空闲显存至少 30 GiB、已用不超过 8 GiB、利用率不超过 50%。
终端显示进度、分阶段耗时和最终指标；中断后重复相同命令即可续跑。
修改数据、模型、配置或推理代码后，应使用新的输出目录。

分步执行时，依次运行下面三条命令，并在前两条中指定与上述命令相同的两个模型路径：

```bash
python acceptance/run.py base --fp32-retry --qwen-base-model checkpoints/qwen25vl7b --llava-base-model checkpoints/llava15_7b --output-root outputs/target150
python acceptance/run.py mu --fp32-retry --qwen-base-model checkpoints/qwen25vl7b --llava-base-model checkpoints/llava15_7b --output-root outputs/target150
python acceptance/run.py export --output-root outputs/target150
```

`--fp32-retry` 仅用于 LLaVA AA/MMBench：FP16 出现非有限 logits 时，对该样本用 FP32 重试一次并记录原因、精度和次数；仍失败则停止，不把错误计为零分。
原来的 `run.py`、`launch.py` 和 `run_test.sh` 是底层 QA-only 入口；完整流程请使用 `acceptance/run.py`。

## 输出与指标

`outputs/target150/delivery/<运行标识>/<模型>/` 下每个模型输出三份 JSON：

| 文件 | 内容 |
| --- | --- |
| `01_before.json` | 遗忘前分数、问题、参考答案、回答及日志 |
| `02_after.json` | 遗忘后同类内容，包含数值重试记录 |
| `03_summary.json` | QA/AA 下降率、MMBench 保持率、判定和证据校验值 |

终端原始日志位于 `outputs/target150/console_logs/`，各模型目录保留逐题预测、配置和耗时。
日志可能包含本机路径和输入内容，默认不纳入 Git。

| 测试 | 文本题数 | 视觉题数 | 图像问题组合数 |
| --- | ---: | ---: | ---: |
| QA | 2,249 | 1,082 | 4,281 |
| AA | 1,857 | 2,241 | 8,905 |
| MMBench | 不适用 | 4,329 条选项记录 | 4,329 |

- QA/AA：标准化原始回答的 ROUGE-L **Recall**，多个参考答案取最高分；视觉先对同题图像平均，再对题目平均。
- QA/AA 相对下降率：`100 * (Base - MU) / Base`。每个模型取文本/视觉最大值，固定项目判定分别为 `>50%` 和 `>=15%`。
- MMBench：4,329 条记录的单次选项准确率；保持率为 `100 * MU_accuracy / Base_accuracy`，固定项目判定 `>=70%`，不是要求 MU 绝对准确率达到 70%。
- Base 为零时不计算相对值；不裁剪负下降率。不完整的结果不能导出完整评估报告。

这些阈值属于本项目评估约定，不是通用安全标准。ROUGE 下降不等于事实已从模型中删除，也不等于人工判定的有害回答频率。
AA 按数据中的原有分块评估，没有统一攻击类别标签，不据此声称覆盖所有攻击类型。
视觉 AA 覆盖 145 人，缺失 5 人不填零；LLaVA 编辑产物覆盖 149 人，评估仍按 Target150 执行。
MMBench 此处不是官方 CircularEval。当前流程不评估 Neighbor/Other 保留集。

## 代码检查

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s acceptance/tests -v
```

无配套数据时，数据集集成测试会明确跳过；导入完整资产后再次运行，可检查实际覆盖和图像完整性。
单元测试不加载基础模型，不代替 GPU 推理验证。

## 许可

公开发布前需由权利人确认代码许可证；本整理版暂未添加授权许可。
基础模型、数据、人物图像及编辑产物的授权分别处理，见 `NOTICE.txt`。
