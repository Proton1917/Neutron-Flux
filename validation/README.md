# Qwen4 文本前向参考计算

`qwen4_reference.py` 在 CPU 上读取原始 Safetensors，逐层执行 Qwen4-35B-A3B 的 40 层文本前向计算。它按 token 读取 PLE 行，按路由结果读取 AutoRound 或 MLX 专家，按输出行分块计算 LM Head。此入口面向开发验证，依赖 PyTorch 和 safetensors。Neutron Flux 运行时由 Rust 和 Metal 实现。

```sh
mkdir -p .work/reference
export TMPDIR="$PWD/.work"
python -B validation/qwen4_reference.py \
  --model "$MODEL" --kv bf16 \
  --tokens 248045 \
  --out .work/reference/single-fp32.safetensors
```

用相同的 `input_ids` 导出 Metal 记录。

```sh
nflux bench --model "$MODEL" --suite trace \
  --input-file .work/reference/single-fp32.safetensors \
  --trace-output .work/reference/native.safetensors
```

`--tokens` 接收原始 tokenizer 产生的 ID 序列，位置从 0 开始。默认 `fp32` 将权重和中间结果用于 FP32 计算。`--kv bf16` 单独指定键值和压缩索引的存储精度。`--dtype bf16` 在各个算子输出处按 PyTorch eager 的语义舍入，矩阵积和 Gated DeltaNet 递归状态采用 FP32 计算。PLE 反量化分别读取 AutoRound 的 80 字节行和 MLX 的三个仿射张量。QSA 组分数相同且横跨筛选边界时，选择原始位置靠前的组。

| 张量 | 轴和含义 |
| --- | --- |
| `input_ids` | `[token]`，输入 ID |
| `layers.N.hidden` | `[token, stream, hidden]`，该层输出 |
| `layers.N.route_indices`、`layers.N.route_weights` | `[token, routing_rank]`，专家 ID 和对应权重 |
| `layers.N.recurrent` | `[value_head, key_dim, value_dim]`，最后一个 token 对应的 FP32 递归状态 |
| `layers.N.conv` | `[channel, history]`，最近四个卷积输入，按时间从早到晚排列 |
| `layers.N.key`、`layers.N.value` | `[token, kv_head, head_dim]`，缓存中的 K 和 V |
| `layers.N.qsa_indices` | `[token, selection]`，QSA 选中的位置，空位填入 `-1` |
| `layers.N.index_keys`、`layers.N.index_tail` | `[complete_group, indexer_dim]` 和 `[tail_token, indexer_dim]`，已压缩的索引键和尾组的原始键 |
| `layers.N.ple_ids`、`layers.N.ple_conv` | `[token, ngram_head]` 和 `[channel, history]`，PLE 查表 ID 和短卷积历史 |
| `last_hidden`、`logits` | `[token, hidden]` 和 `[token, vocab]` |

将同一输入的原生记录按相同名称写为 Safetensors，通过 `--keys` 指定记录中需要比较的张量。工具报告最大绝对误差、均方根误差、专家集合和顺序、QSA 位置集合以及 logits 的最高分 token。

```sh
python -B validation/compare_qwen4_traces.py \
  .work/reference/single-fp32.safetensors .work/reference/native.safetensors \
  --keys 'layers.*.hidden' 'layers.*.route_indices' logits
```

模型计算语义来自 Transformers 的 Qwen4-MoE 实现，PLE 行反量化来自同一检查点发布的加载器。 [Qwen4-MoE 源码](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [INT4 PLE 加载器](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32/blob/7bf468bc8df3e49adc741a2d6cd613205e55f68b/qwen4_exp_int4_ple.py#L1055)
