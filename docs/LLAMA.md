# 稠密 Llama 文本模型

当 `config.json` 声明 `model_type = "llama"` 时，引擎从配置读取层数、隐藏维度、查询头和 KV 头数量、词表、位置上限、RoPE 基数及归一化参数。实测检查点为 Hugging Face 发布的 [SmolLM2 135M Instruct Q8 MLX](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-Q8-mlx/tree/df5993fa3ed1b55bee7cede9f04e5139e7677e7f)。

## 适用范围

Metal 和 CUDA 的 `Llama` 路径均使用 `--decode plain`，KV 格式按后端选择。Metal 可用 `bf16` 或 `int8`，[CUDA 标准模型](CUDA.md#backend-profile)可用 `bf16` 或 `fp8`。下列权重要求、命令和验证记录针对 Metal 上的 SmolLM2。

- 标准 RMSNorm、半维配对的 RoPE、无偏置的分组查询注意力和 SwiGLU。每个头支持 64 或 128 个元素。当前执行计划不包含 RoPE 缩放。
- MLX 仿射布局使用 U32 打包的 4 位或 8 位权重。分组大小为 64 或 128。比例和偏置的 FP16 或 BF16 格式取自张量元数据。嵌入表和输出层是否共享由 `tie_word_embeddings` 决定。
- 支持单个 `model.safetensors` 或由 `model.safetensors.index.json` 指向的分片。需要 `tokenizer.json` 与包含文本 `chat_template` 的 `tokenizer_config.json`。Rust Tokenizers 执行分词，MiniJinja 渲染本地模板。
- 文本生成使用普通解码、分页 BF16 或 INT8 KV 和会话分叉。此适配器支持纯文本对话。函数工具、独立思考通道、Pro 协作、投机解码和专用逐层诊断由其他适配器提供。

## 运行与验证

在 Mac 上运行 `nflux bench` 时，为 Llama 显式指定 `--suite prefix`、`corpus` 或 `full`。默认的 `hardware` 套件使用 Qwen4 权重。

```sh
export MODEL="$HOME/weights/SmolLM2-135M-Instruct-Q8-mlx"
nflux inspect --model "$MODEL"
nflux run --model "$MODEL" --prompt 'What is the capital of France?' --max-tokens 24
nflux bench --model "$MODEL" --suite prefix --lengths 256,513 --output-tokens 32 --kv int8
python -B validation/llama_reference.py --model "$MODEL"
```

实测的 30 层模型有 9 个查询头和 3 个 KV 头，隐藏维数为 576。上下文上限为 8,192 个位置。原生引擎与独立 CPU 参考的中文问候输入 ID 一致，英文回答和 Python 代码续写分别对照了 7 和 24 个输出 token 的文本。BF16 和 INT8 各自的两组前缀复用输出均与该精度重算的输出逐 token 一致。
