# Qwen3.5-4B 微调与评测

个人项目。用 LLaMA-Factory 对 Qwen3.5-4B 做中文对话 LoRA 微调，合并并量化后部署到 Ollama。评测覆盖直接任务、数学、多轮上下文和中文支持性对话，另在同一 Hugging Face 模型内调整 LoRA 倍率，观察输出变化。

## 实验结果

### Ollama · 26 场景 × 3 种子

种子为 `42 / 7 / 2026`。使用 Q4_K_M 语言模型、部署版系统提示、`think=false`、`temperature=0.7`、`top_p=0.9`、4096 上下文和 512 token 生成上限。评测只发送文字。

| 运行 | 请求数 | 请求错误 | 空回答 | 长度截断 | 重复筛查命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [2026-11-03 · Ollama 0.40.13](results/ollama-20261103.jsonl) | 78 | 0 | 0 | 1 | 0 |
| [2026-12-08 · Ollama 0.40.21](results/ollama-recheck-20261208.jsonl) | 78 | 0 | 0 | 0 | 0 |

重复筛查使用 12 字符片段重复率和相同句子计数。用例中的数字包含检查和问号计数供人工复核。相关性、数学最终答案和追问质量需要读原文。种子可固定请求设置，跨版本运行仍可能产生不同回答。

### Hugging Face · 0 / 0.5 / 1.0 倍 LoRA

2026-11-03 在同一基础模型和同一适配器上运行 10 个选定场景。保持 NF4 量化、BF16 计算、系统提示和贪心解码一致，关闭思考，生成上限 256 token。0 倍将适配器贡献置零，1 倍保留训练时的适配器缩放。倍率对照使用本节的 Hugging Face 结果。

| LoRA 倍率 | 场景数 | 平均输出 token | 长度截断 | 空回答 | 等差数列题最终答案 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.0× | 10 | 154.7 | 2 | 0 | 35，正确 |
| 0.5× | 10 | 97.9 | 0 | 0 | 33，错误 |
| 1.0× | 10 | 72.3 | 1 | 0 | 29，错误 |

本组样例里，倍率升高时平均输出缩短。等差数列题在两档非零倍率下都答错，多轮样例里也出现偏离用户已给信息的建议。[30 条回答与停止原因](results/hf-scales-20261103.jsonl) · [历史运行元数据](results/hf-metadata.json)

以下截图由历史记录中的可见回答排版生成。

![等差数列题的三档 LoRA 原始输出](results/task_sequence.png)

![多轮考前困扰场景的三档 LoRA 原始输出](results/inquiry_multi_known.png)

## 复跑评测

下载本仓库后，在根目录执行。历史结果汇总只需要 Python 3.11+。

```bash
git clone https://github.com/z-z-h-666/qwen35-4b-finetune-eval.git
cd qwen35-4b-finetune-eval
python -X utf8 scripts/summarize_results.py hf results/hf-scales-20261103.jsonl
python -X utf8 scripts/summarize_results.py ollama results/ollama-recheck-20261208.jsonl
```

安装 [Ollama](https://ollama.com/download) 并启动服务，默认地址为 `127.0.0.1:11434`。已有 Ollama 模型时只需替换 `--model`。完整场景、对话历史和人工判据见 [用例集](scripts/smile_behavior_cases.py)。

```bash
# 单场景检查
python -X utf8 scripts/eval_smile_behavior.py --model smile:final-mixed-vision --case task_arithmetic --seed 42 --out runs/smoke
# 固定评测。默认遍历 26 个场景及 42、7、2026 三个种子
python -X utf8 scripts/eval_smile_behavior.py --model smile:final-mixed-vision --out runs/ollama
python -X utf8 scripts/summarize_results.py ollama runs/ollama/results.jsonl
```

评测写入请求参数、可见回答、停止原因和筛查指标，并生成供人工阅读的 `answers.md`。相同输出目录可继续未成功的任务，请顺序执行同目录的任务。若先评测公开基础模型，可通过 `ollama pull qwen3.5:4b` 安装，并指定 `--model qwen3.5:4b --out runs/base-ollama`。

## 训练与导出

训练和 Hugging Face/NF4 对照需要支持 CUDA BF16 的 NVIDIA 显卡。建议在 Linux 使用 Python 3.11 和独立环境。下面是 Bash 命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
git clone https://github.com/hiyouga/LlamaFactory.git work/llamafactory
git -C work/llamafactory checkout c683e59e
python -m pip install -e work/llamafactory bitsandbytes
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir artifacts/base

llamafactory-cli train configs/lora-demo.yaml model_name_or_path=artifacts/base
llamafactory-cli export configs/export.yaml model_name_or_path=artifacts/base
python -X utf8 scripts/eval_lora_scale.py --base artifacts/base --adapter artifacts/demo-adapter --case task_sequence --out runs/demo-scales
```

[演示数据](examples/)是手写虚构对话，4 个训练步用于验证配置和流程。[历史训练配置](configs/lora-mixed.yaml)记录最终混合训练阶段，原运行完成 6650 步，验证损失选中第 6500 步检查点。使用已有材料重跑时，将前一阶段的适配器放在 `artifacts/previous-adapter/`，将四份 ShareGPT JSONL 放在 `work/data/`，并在带 Unsloth 的 CUDA 环境下执行下面的命令。

```bash
cp configs/mixed-dataset-info.json work/data/dataset_info.json
llamafactory-cli train configs/lora-mixed.yaml model_name_or_path=artifacts/base
llamafactory-cli export configs/export.yaml model_name_or_path=artifacts/base adapter_name_or_path=artifacts/final-adapter
python -X utf8 scripts/eval_lora_scale.py --base artifacts/base --adapter artifacts/final-adapter --out runs/final-scales
python -X utf8 scripts/summarize_results.py hf runs/final-scales/hf_scales.jsonl
```

历史训练数据、基础权重、适配器和 GGUF 产物需自行准备。公开样例可用于跑通同一套工程步骤，提交中的历史结果可直接复核。

## 导入 Ollama

用支持 Qwen3.5 的 [llama.cpp](https://github.com/ggml-org/llama.cpp) 转换 `artifacts/merged`。本地合并、转换、量化和 Ollama 会分别占用磁盘空间。转换工具使用独立环境：

```bash
git clone https://github.com/ggml-org/llama.cpp.git work/llama.cpp
git -C work/llama.cpp checkout 3c809f44383bcebc318b8cddd8c6d11aaa861e9b
python3.11 -m venv work/convert-env
work/convert-env/bin/python -m pip install -r work/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
cmake -S work/llama.cpp -B work/llama.cpp/build
cmake --build work/llama.cpp/build --config Release --target llama-quantize -j

work/convert-env/bin/python work/llama.cpp/convert_hf_to_gguf.py artifacts/merged --outfile artifacts/qwen35-4b-f16.gguf --outtype f16
work/convert-env/bin/python work/llama.cpp/convert_hf_to_gguf.py artifacts/merged --mmproj --outfile artifacts/mmproj-qwen35-4b-f16.gguf --outtype f16
work/llama.cpp/build/bin/llama-quantize artifacts/qwen35-4b-f16.gguf artifacts/qwen35-4b-Q4_K_M.gguf Q4_K_M
ollama create smile:final-mixed-vision -f Modelfile
ollama show smile:final-mixed-vision
```

[Modelfile](Modelfile) 从同一份合并模型导出的两个 GGUF 加载语言模型和图像投影器，并设置系统提示和生成参数。仓库中的行为评测只覆盖文本输出。

## 许可

工程文件采用 [Apache-2.0](LICENSE)。项目依赖 [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) 和 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)。
