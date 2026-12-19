# Neutron Flux 工程约定

## 构建与验证

在工作区根目录运行 `cargo build --release --locked`、`cargo test --workspace --locked` 和 `cargo fmt --all --check`。Metal 编译使用当前 Xcode 的 macOS SDK。Pro 模式通过 Git 固定引用 `pro-api`，更新其公共接口时一并验证独立网关。

开发和性能分析用 `release`。发布用 `dist`，继承 `release` 的优化选项并剥离符号。修改构建配置时，按[构建产物验证](validation/README.md#构建产物)对照两套产物。

修改共享运行时或接入新后端时，单独运行 `cargo test -p flux-runtime --no-default-features --locked`。这条命令用测试后端验证共享逻辑。新后端另测自己的配置校验、会话分叉和解码结果，并在目标设备上验证所声明的能力。步骤见 [验证指南](validation/README.md)。

## 后端边界

- 新硬件在独立 crate 中实现。设备初始化、权重布局、融合算子和内存策略归后端。平台选择集中在构建配置、后端导出和原生适配层。
- 共享调度、前缀缓存、批处理和解码通过 [执行接口](crates/flux-runtime/src/executor.rs) 使用后端。按具体类型静态分派，保留原生融合路径。请求、活跃任务和快照的上限取自 `Backend::LIMITS`。通过 `MemoryPolicy` 提供会话固定开销和内存余量，供运行时估算并发、处理内存压力。
- 用 `BackendProfile` 和 `ModelSupport` 声明已实现的模型、KV 格式和解码路径。加载器在设备初始化前调用 `BACKEND.prepare(root, options)?`。CLI 和基准从同一份配置读取选项。
- 调整支持范围时，核对 `nflux backends`、有效与无效的参数组合，同步中英文 README、[架构说明](docs/ARCHITECTURE.md)及相关平台示例。区分编译能力、预留接口与真机验收结果。

## 数值与性能

原始模型目录只读。文本推理保留模型原有的浮点和量化权重精度，布局重排须核对数值。模型特有的维度和控制符由对应实现管理。开发参考计算与运行时分开，实际模型验收须记录配置、输入长度、采样、缓存状态和计时范围。

重构性能敏感路径时，用相同工具链、目标架构和 release 配置对照相关内核与主机调用路径。在同一设备、权重、输入和采样条件下比较首 token 延迟、预填充与生成吞吐。分别记录编译产物对照和真机测量结果。

内核改动先用真实权重检查输出、状态和专家路由，再运行受影响的性能测试。按实际输出 token 计算生成速度。实测结果记录在 `docs/BENCHMARKS.md`，阶段验收记录在 `docs/ROADMAP.md`。中间文件放在 `.work/`。
