# Qwen4-35B-A3B

## 后端选择

`nflux backends` 将这一架构列为 `Qwen4Moe`。权重量化与 KV 缓存精度分别选择。例如，同一份 MLX 4bit 权重可以在两端使用 BF16 KV。

| 后端 | 权重 | KV 缓存 | PLE 读取 | 解码方式 |
| --- | --- | --- | --- | --- |
| [Metal](METAL.md) | MLX 仿射、AutoRound | BF16、INT8 | `direct`、`mmap` | 普通解码、MTP、DFlash2 |
| [CUDA](CUDA.md) | MLX 仿射 | BF16 | `mmap` | 普通解码、MTP |

原生 MTP 需要检查点包含匹配的预测头。Metal 上的 DFlash2 需要单独的草稿权重。自动选择和显式指定的区别见[投机解码](SPECULATIVE.md)。

## 图像输入

带有匹配视觉权重和 `preprocessor_config.json` 的检查点支持图文对话。视觉编码器将单帧图像按时间维重复一次，切成 16 × 16 像素的图块。27 层视觉 Transformer 处理图块后，合并器将相邻的 2 × 2 个图块投影为一个 2,048 维 BF16 向量。图像占位符 ID 继续参与 PLE 查表，语言模型按位置读取对应的视觉向量。

全注意力层与 MTP 使用相同的三维位置编码。时间、高度和宽度分别占用 11、11、10 对交错的旋转通道。图片之后的文字从图片网格的最长边之后继续编号。KV 页始终按实际 token 序号寻址。

## 权重格式

### MLX 4bit

实测模型为 [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai)，[MLX 4bit v1.4 文件](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/tree/f9b932ee7645d037399fa11764d252feceec9bef)。七个主分片与独立的 `model-mtp.safetensors` 共 3,339 个张量。使用原始 `vocab.json`、`tokenizer_config.json` 和 `generation_config.json`。主投影和堆叠专家采用沿输入维打包的 U32 数据，每 64 个元素共享 BF16 比例和偏置，路由器与部分预测头使用 8 位权重。第 i 个元素从对应字的低位起依次提取，经仿射变换 `q × scale + bias` 恢复。

每行 PLE 的 64 字节量化数据、4 字节比例和 4 字节偏置可以分布在三个文件位置。存储线程将三者组合为设备行，尾部补齐至 80 字节。输入词嵌入按 token 从文件映射中取出，主模型和草稿共用词表。

### AutoRound

以下格式和外部草稿配置适用于 Metal。

首个检查点是 [AutoRound W4A16 G128 + INT4 PLE G32](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32)。使用发布目录中的 `config.json`、`model.safetensors.index.json`、索引列出的 11 个分片、`tiktoken.model`、`tokenizer_config.json` 和 `generation_config.json`。按索引读取文件，保留原始分片编号。文本入口跳过视觉编码器。相邻的 `Dflash2/` 可以放置[配套草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)的 `config.json` 和 `model.safetensors`。

配置取自模型目录的 `config.json`。隐藏维数 2048，词表输出维数 248320，四条 Hyper-Connections 分支，低秩维数 256。40 层中每第 4 层执行全注意力，其余 30 层执行 Gated DeltaNet。全注意力使用 16 个查询头和 2 个 KV 头，每头 256 维，旋转前 64 维，基数为 10000000。

每层有 256 个路由专家，取分数最高的 8 个，另有共享专家。路由专家使用 AutoRound GPTQ，每组 128 个输入通道。GDN、共享专家、路由器、分支投影和输出层保留原模型精度。

PLE 的每行表示 128 个元素。字节 0–63 的低半字节对应前 64 个元素，高半字节对应后 64 个。字节 64–71 和 72–79 分别存放四组 FP16 比例系数与最小值。第 i 个元素的值为其四位无符号数乘以第 ⌊i/32⌋ 组的比例系数，再加该组最小值。
