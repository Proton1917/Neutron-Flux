# Neutron Flux 工程约定

在工作区根目录运行 `cargo build --release --locked`、`cargo test --workspace --locked` 和 `cargo fmt --all --check`。Metal 编译使用当前 Xcode 的 macOS SDK。Pro 模式通过 Git 固定引用 `pro-api`，更新其公共接口时一并验证独立网关。

原始模型目录只读。文本推理保留 BF16、AutoRound G128 和 PLE G32 的原始表示与精度，布局重排须核对数值。开发参考计算与运行时分开，实际模型验收须记录配置、输入长度、采样、缓存状态和计时范围。

内核改动先用真实权重检查输出、状态和专家路由，再运行受影响的性能测试。按实际输出 token 计算生成速度。实测结果记录在 `docs/BENCHMARKS.md`，阶段验收记录在 `docs/ROADMAP.md`。中间文件放在 `.work/`。
