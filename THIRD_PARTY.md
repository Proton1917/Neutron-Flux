# 第三方许可与来源

Neutron Flux 采用 Apache License 2.0。各依赖和模型适用其发布者提供的许可。 [Neutron Flux 许可](LICENSE)

## 模型与分词器

- 稠密 Llama 适配器使用 Hugging Face 的 [SmolLM2-135M-Instruct-Q8-mlx，Apache-2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct-Q8-mlx/tree/df5993fa3ed1b55bee7cede9f04e5139e7677e7f) 验证。分词和对话模板分别使用 [Tokenizers，Apache-2.0](https://github.com/huggingface/tokenizers) 和 [MiniJinja，Apache-2.0](https://github.com/mitsuhiko/minijinja)。

- [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) 的 MLX 4bit v1.4 由 nokeep labs 发布。使用和再分发时请查阅该模型的 [LICENSE](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/blob/v1.4/LICENSE) 和 [NOTICE](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit/blob/v1.4/NOTICE)，包括托管服务的署名条款。

- Qwen 发布的 Qwen4-35B-A3B 和 chwar102145 发布的 AutoRound W4A16 G128、INT4 PLE G32 检查点均采用 Apache-2.0。运行时从本地模型目录读取权重和分词器文件。 [Qwen 原始模型](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE) · [AutoRound 检查点](https://huggingface.co/chwar102145/Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32/blob/7bf468bc8df3e49adc741a2d6cd613205e55f68b/LICENSE)
- RadixArk 发布的 Qwen4-35B-A3B-Dflash2 草稿权重采用 Apache-2.0。草稿模型复用目标模型的 Embedding、LM Head 和分词器。 [DFlash2 检查点](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/LICENSE)

## 依赖与实现参考

- 协作推理使用独立的 Pro-API Rust 库。Pro-API 由 Proton1917 发布，采用 MIT 许可，构建版本以 `Cargo.lock` 为准。 [Pro-API 许可](https://github.com/Proton1917/Pro-API/blob/main/LICENSE)
- 投影分块和专家调度参考 Apple 的 [MLX 量化内核，MIT](https://github.com/ml-explore/mlx/blob/30cf178bb981dfe50d6a24ac9def412f16c1bce2/mlx/backend/metal/kernels/quantized.h)。草稿词表选择与算子融合参考 [Flint，Apache-2.0](https://github.com/latentmode/flint)。Neutron Flux 在本地以 Rust 和 MSL 实现这些运算。
- 自适应验证深度、目标特征提取和 Code (Mixed) 基准参照 Jun Kim 维护的 [oMLX，Apache-2.0](https://github.com/jundot/omlx/tree/v0.8.6rc1)。另参考其[逐行投影](https://github.com/jundot/omlx/blob/v0.8.6rc1/omlx/patches/row_exact_qmv.py)和 [Gated DeltaNet 内核](https://github.com/jundot/omlx/blob/v0.8.6rc1/omlx/patches/qwen35_gdn_prework.py)的分组方式。外部基准语料由测试者单独获取。
- Rust 依赖的版本记录在 `Cargo.lock`，许可见各 crate 的包清单和随附文件。开发验证使用 PyTorch 和 Safetensors。 [依赖锁文件](Cargo.lock) · [PyTorch 许可](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [Safetensors 许可](https://github.com/huggingface/safetensors/blob/main/LICENSE)
- Qwen4 前向计算参考 Hugging Face Transformers 的 Qwen4-MoE 实现。DFlash2 草稿计算参考 SGLang 与 SpecForge，Qwen4 特征提取位置参考 dMLX。 [Transformers，Apache-2.0](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/LICENSE) · [SGLang，Apache-2.0](https://github.com/sgl-project/sglang/blob/c19e9c7d19a873498c4fee1d789596c1a2b6e6f0/LICENSE) · [SpecForge，MIT](https://github.com/sgl-project/SpecForge/blob/9d585d67/LICENSE) · [dMLX，Apache-2.0](https://github.com/zouyee/dmlx/blob/4fea1a9a2adac6f3757cf4bbc042fcb03325ae1c/LICENSE)

分发含第三方软件或模型的产物时，按对应许可保留版权声明、许可文本和适用的 `NOTICE`。 [Apache-2.0 第 4 条](https://www.apache.org/licenses/LICENSE-2.0#redistribution) · [Pro-API 的 MIT 许可](https://github.com/Proton1917/Pro-API/blob/main/LICENSE)
