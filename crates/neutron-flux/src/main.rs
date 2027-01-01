use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use anyhow::Result;
use clap::builder::{PossibleValuesParser, TypedValueParser};
use clap::{Args, Parser, Subcommand, ValueEnum};
use flux_core::{Delta, Engine, Event, GenerateRequest, Sampling};
use flux_models::{ModelInfo, backend::DeviceReport, ple::PleMode, text::Tokenizer};
use flux_models::{
    backend::BackendProfile,
    execution::{DecodeMode, KvFormat, Options},
};
use flux_runtime::{COMPILED_BACKENDS, Registration, Runtime};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

#[cfg(target_os = "macos")]
mod launchd;

#[derive(Parser)]
#[command(
    name = "nflux",
    version,
    about = "Neutron Flux · An LLM inference engine written in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// 列出当前构建的后端与模型选项，无需加载权重或初始化设备
    Backends,
    /// 枚举当前进程可见的设备，报告默认设备和硬件能力
    Devices,
    /// 检查模型、分词器和推理选项，报告与当前设备的兼容性
    Inspect {
        #[command(flatten)]
        config: Config<true>,
    },
    /// 单条提示或多轮会话
    Run {
        #[command(flatten)]
        config: Config,
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 1024)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        thinking: bool,
        #[arg(long)]
        stats: bool,
    },
    /// 在本机启动 Chat Completions 和 Responses 服务
    Serve {
        #[command(flatten)]
        config: Config,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long)]
        served_model_name: Option<String>,
        /// 首次推理时加载模型，最后一个任务结束后释放权重和 KV 缓存
        #[arg(long)]
        on_demand: bool,
        /// 接管 macOS launchd 的同名回环监听端口
        #[cfg(target_os = "macos")]
        #[arg(long)]
        launchd_socket: Option<String>,
        /// 正常退出时报告服务期间的内存和交换空间峰值
        #[arg(long)]
        stats: bool,
    },
    /// 运行设备和模型基准
    Bench {
        #[command(flatten)]
        config: Config,
        #[cfg_attr(target_os="macos",arg(long, value_enum, default_value_t = Suite::Hardware))]
        #[cfg_attr(target_os="linux",arg(long, value_enum, default_value_t = Suite::Corpus))]
        suite: Suite,
        #[arg(long, value_delimiter = ',')]
        lengths: Vec<usize>,
        #[arg(long)]
        output_tokens: Option<usize>,
        #[arg(long)]
        input_file: Option<PathBuf>,
        #[arg(long)]
        benchmark_id: Option<uuid::Uuid>,
        #[cfg_attr(target_os = "macos", arg(long))]
        #[cfg_attr(target_os = "linux", arg(skip))]
        trace_output: Option<PathBuf>,
    },
}

fn kv_name(kv: KvFormat) -> &'static str {
    match kv {
        KvFormat::Bf16 => "bf16",
        KvFormat::Int8 => "int8",
        KvFormat::Fp8 => "fp8",
    }
}

fn ple_name(mode: PleMode) -> &'static str {
    match mode {
        PleMode::Direct => "direct",
        PleMode::Mmap => "mmap",
    }
}

fn decode_name(mode: DecodeMode) -> &'static str {
    match mode {
        DecodeMode::Plain => "plain",
        DecodeMode::Mtp => "mtp",
        DecodeMode::Dflash2 => "dflash2",
        DecodeMode::Auto => "auto",
    }
}

fn choices<T: Copy + Send + Sync + 'static>(
    values: impl IntoIterator<Item = T>,
    name: fn(T) -> &'static str,
) -> impl TypedValueParser<Value = T> {
    let values: Vec<_> = values.into_iter().collect();
    PossibleValuesParser::new(values.iter().copied().map(name)).map(move |arg| {
        *values
            .iter()
            .find(|&&value| name(value) == arg)
            .expect("validated choice")
    })
}

fn kv_parser(inspect: bool) -> impl TypedValueParser<Value = KvFormat> {
    choices(
        [KvFormat::Bf16, KvFormat::Int8, KvFormat::Fp8]
            .into_iter()
            .filter(move |&kv| {
                inspect || COMPILED_BACKENDS.iter().any(|b| b.profile.supports_kv(kv))
            }),
        kv_name,
    )
}

fn decode_parser(inspect: bool) -> impl TypedValueParser<Value = DecodeMode> {
    choices(
        [
            DecodeMode::Plain,
            DecodeMode::Dflash2,
            DecodeMode::Mtp,
            DecodeMode::Auto,
        ]
        .into_iter()
        .filter(move |&mode| {
            inspect
                || mode == DecodeMode::Auto
                || COMPILED_BACKENDS
                    .iter()
                    .any(|b| b.profile.supports_decoder(mode))
        }),
        decode_name,
    )
}

fn ple_parser(inspect: bool) -> impl TypedValueParser<Value = PleMode> {
    choices(
        [PleMode::Direct, PleMode::Mmap]
            .into_iter()
            .filter(move |mode| {
                inspect
                    || COMPILED_BACKENDS
                        .iter()
                        .any(|b| b.profile.ple_modes.contains(mode))
            }),
        ple_name,
    )
}

fn backends() -> Value {
    Value::Array(COMPILED_BACKENDS.iter().map(|entry| {
        let profile = entry.profile;
        let models: Vec<_> = profile.models.iter().map(|model| json!({
            "architectures": model.architectures.iter().map(|arch| format!("{arch:?}")).collect::<Vec<_>>(),
            "kv": model.kv_formats.iter().copied().map(kv_name).collect::<Vec<_>>(),
            "decoders": model.decoders.iter().copied().map(decode_name).collect::<Vec<_>>(),
        })).collect();
        json!({
            "name": profile.name,
            "ple": profile.ple_modes.iter().copied().map(ple_name).collect::<Vec<_>>(),
            "models": models,
        })
    }).collect())
}

fn backend_parser() -> PossibleValuesParser {
    PossibleValuesParser::new(
        std::iter::once("auto").chain(COMPILED_BACKENDS.iter().map(|b| b.profile.name)),
    )
}

// Inspection accepts known options across profiles so a rejected combination
// can be explained alongside the model. Execution only accepts compiled options.
#[derive(Args)]
struct Config<const INSPECT: bool = false> {
    #[arg(long)]
    model: PathBuf,
    /// 自动选择适配模型和设备的已编译后端，显式指定时不回退
    #[arg(long, default_value = "auto", value_parser = backend_parser())]
    backend: String,
    #[arg(long, value_parser=clap::value_parser!(u32).range(2..))]
    context_length: Option<u32>,
    #[arg(long, default_value_t = Options::default().chunk_size)]
    chunk_size: usize,
    #[arg(long, default_value = "bf16", value_parser = kv_parser(INSPECT))]
    kv: KvFormat,
    #[arg(long, value_parser = ple_parser(INSPECT))]
    ple: Option<PleMode>,
    /// 默认自动选择。完整基准未指定此项时依次测量所有可用方式
    #[arg(long, value_parser = decode_parser(INSPECT))]
    decode: Option<DecodeMode>,
    #[cfg_attr(target_os = "macos", arg(long))]
    #[cfg_attr(target_os = "linux", arg(skip))]
    draft: Option<PathBuf>,
}

impl<const INSPECT: bool> Config<INSPECT> {
    fn selected(&self) -> Result<&'static Registration> {
        Registration::select(COMPILED_BACKENDS, &self.backend, |backend| {
            backend.eligible(&self.model, self.options(backend.profile))
        })
    }

    fn load(&self) -> Result<Runtime> {
        let backend = self.selected()?;
        backend.load(&self.model, self.options(backend.profile))
    }

    fn options(&self, profile: &BackendProfile) -> Options {
        Options {
            context_length: self.context_length.unwrap_or(0) as usize,
            chunk_size: self.chunk_size,
            kv: self.kv,
            ple_mode: self.ple.unwrap_or(profile.ple_modes[0]),
            decode: self.decode.unwrap_or(DecodeMode::Auto),
            draft: self.draft.clone(),
            ..Options::default()
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Suite {
    #[cfg(target_os = "macos")]
    Hardware,
    #[cfg(target_os = "macos")]
    Ple,
    Prefix,
    Corpus,
    #[cfg(target_os = "macos")]
    Trace,
    #[cfg(target_os = "macos")]
    Profile,
    Full,
}

struct Devices {
    items: Vec<DeviceReport>,
    reason: Option<String>,
}

impl Devices {
    fn probe(result: Result<Vec<DeviceReport>>) -> Self {
        let items = match result {
            Ok(items) => items,
            Err(error) => {
                return Self {
                    items: Vec::new(),
                    reason: Some(format!("{error:#}")),
                };
            }
        };
        let reason = DeviceReport::default_available(&items)
            .err()
            .map(|e| e.to_string());
        Self { items, reason }
    }

    fn selected(&self) -> Option<&DeviceReport> {
        self.items.iter().find(|d| d.is_default)
    }

    fn report(&self, profile: &BackendProfile) -> Value {
        json!({
            "backend": profile.name,
            "available": self.reason.is_none(),
            "default_device": self.selected().map(|d| d.index),
            "reason": self.reason,
            "devices": self.items,
        })
    }
}

fn describe(options: &Options) -> Value {
    json!({
        "kv": kv_name(options.kv),
        "ple": ple_name(options.ple_mode),
        "decode": decode_name(options.decode),
        "chunk_size": options.chunk_size,
        "context_length": options.context_length,
        "draft": options.draft,
    })
}

fn compatibility(devices: &Devices, requested: &Options, resolved: Result<Options>) -> Value {
    let mut reasons = Vec::new();
    if let Err(e) = &resolved {
        reasons.push(format!("{e:#}"));
    }
    if let Some(reason) = &devices.reason {
        reasons.push(reason.clone());
    }
    json!({
        "compatible": reasons.is_empty(),
        "model_compatible": resolved.is_ok(),
        "device_available": devices.reason.is_none(),
        "reasons": reasons,
        "requested": describe(requested),
        "resolved": resolved.as_ref().ok().map(describe),
    })
}

fn inspect(config: &Config<true>) -> Result<()> {
    let start = Instant::now();
    let root = &config.model;
    let (metadata, mut inventory) = ModelInfo::inspect(root)?;
    let backend = config.selected()?;
    let profile = backend.profile;
    let requested = config.options(profile);
    let resolved = (backend.inspect)(root, &metadata, &mut inventory, requested.clone());
    let memory_estimate = resolved.as_ref().ok().map(|options| {
        let kv = (backend.kv_layout)(&inventory, options);
        json!({
            "ple_cache_bytes": options.ple_cache_bytes,
            "page_tokens": kv.map(|v| v.page_tokens),
            "page_bytes": kv.map(|v| v.page_bytes),
            "context_kv_bytes": kv.and_then(|v| v.bytes_for(options.context_length)),
        })
    });
    let tokenizer = Tokenizer::open(root)?;
    let prompt = tokenizer.chat(&[json!({"role":"user","content":"你好"})], &[], false)?;
    let detected = Devices::probe((backend.devices)());
    let device = detected.selected();
    let draft = requested.draft_path(root)?;
    let stats = &inventory.stats;
    let mut report = json!({
        "model": metadata.id, "directory": root, "architecture": metadata.text.model_type,
        "safetensors_files": inventory.shards, "tensor_count": stats.tensors,
        "safetensors_bytes": stats.files,
        "payload_bytes": {"text":stats.text,"ple":stats.ple,"mtp":stats.mtp,"vision":stats.visual},
        "layers": metadata.text.num_hidden_layers, "max_context":metadata.text.max_position_embeddings,
        "tokenizer": {"vocabulary":tokenizer.vocab_size(), "hello_chat_ids":prompt},
        "dflash2": (profile.can_decode(&metadata, DecodeMode::Dflash2) && draft.join("model.safetensors").is_file()).then_some(draft),
        "has_mtp":inventory.has_mtp,
        "requested_backend": config.backend,
        "backend":profile.name,
        "memory_estimate":memory_estimate,
        "device":device.map(|d| &d.name),
        "device_index":device.map(|d| d.index),
        "recommended_bytes":device.and_then(|d| d.recommended_bytes),
        "max_buffer_bytes":device.and_then(|d| d.max_buffer_bytes),
        "compatibility":compatibility(&detected, &requested, resolved),
        "inspect_ms": start.elapsed().as_secs_f64() * 1e3
    });
    if let Some(d) = device {
        report[profile.name] = d.details.clone();
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

async fn turn(
    runtime: &Runtime,
    messages: &mut Vec<Value>,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    stats: bool,
) -> Result<()> {
    messages.push(json!({"role":"user","content":prompt}));
    let request = GenerateRequest {
        messages: messages.clone(),
        max_tokens,
        thinking,
        sampling: Sampling {
            temperature,
            ..Sampling::default()
        },
        ..GenerateRequest::default()
    };
    let (mut events, report) = runtime.profile(request, None, true, CancellationToken::new())?;
    let mut text = String::new();
    let mut reason = String::new();
    let mut stdout = io::stdout().lock();
    let mut usage = None;
    while let Some(event) = events.recv().await {
        match event? {
            Event::Delta(Delta::Text(s)) => {
                write!(stdout, "{s}")?;
                text.push_str(&s);
            }
            Event::Delta(Delta::Reasoning(s)) => {
                eprint!("{s}");
                reason.push_str(&s);
            }
            Event::Finished { usage: count, .. } => usage = Some(count),
            Event::Usage(_) => continue,
            Event::Delta(Delta::ToolCall { .. }) => anyhow::bail!("命令行会话收到意外的工具调用"),
        }
        stdout.flush()?;
    }
    writeln!(stdout)?;
    let metrics = report.await?;
    if stats && let Some(u) = usage {
        let mut report = flux_bench::summary(&metrics, &u);
        report["memory_budget"] = flux_bench::memory_budget(runtime);
        eprintln!("{report}");
    }
    messages.push(json!({"role":"assistant","content":text,"reasoning_content":reason}));
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Backends => {
            println!("{}", serde_json::to_string_pretty(&backends())?);
            Ok(())
        }
        Command::Devices => {
            let mut reports = COMPILED_BACKENDS
                .iter()
                .map(|b| Devices::probe((b.devices)()).report(b.profile))
                .collect::<Vec<_>>();
            let report = if reports.len() == 1 {
                reports.remove(0)
            } else {
                json!({"backends": reports})
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Inspect { config } => inspect(&config),
        Command::Run {
            config,
            prompt,
            max_tokens,
            temperature,
            thinking,
            stats,
        } => {
            let monitor = stats.then(flux_bench::memory::Monitor::start).transpose()?;
            let runtime = config.load()?;
            if stats {
                eprintln!(
                    "load {:.3} s · {:?} · {:?} KV",
                    runtime.load_seconds(),
                    runtime.options().decode,
                    runtime.options().kv
                );
            }
            let mut messages = Vec::new();
            if let Some(prompt) = prompt {
                let result = turn(
                    &runtime,
                    &mut messages,
                    prompt,
                    max_tokens,
                    temperature,
                    thinking,
                    stats,
                )
                .await;
                if let Some(monitor) = monitor {
                    eprintln!("{}", monitor.finish()?);
                }
                return result;
            }
            let mut input = io::stdin().lock().lines();
            loop {
                if io::stdin().is_terminal() {
                    eprint!("nflux › ");
                }
                let Some(line) = input.next().transpose()? else {
                    break;
                };
                match line.trim() {
                    "/exit" => break,
                    "/clear" => messages.clear(),
                    "" => continue,
                    _ => {
                        turn(
                            &runtime,
                            &mut messages,
                            line,
                            max_tokens,
                            temperature,
                            thinking,
                            stats,
                        )
                        .await?
                    }
                }
            }
            if let Some(monitor) = monitor {
                eprintln!("{}", monitor.finish()?);
            }
            Ok(())
        }
        Command::Serve {
            config,
            port,
            served_model_name,
            on_demand,
            #[cfg(target_os = "macos")]
            launchd_socket,
            stats,
        } => {
            let monitor = stats.then(flux_bench::memory::Monitor::start).transpose()?;
            let info = ModelInfo::open(&config.model)?;
            let id = served_model_name.unwrap_or_else(|| info.id.clone());
            #[cfg(target_os = "macos")]
            let listener = match launchd_socket {
                Some(name) => launchd::listener(&name, port)?,
                None => tokio::net::TcpListener::bind(("127.0.0.1", port)).await?,
            };
            #[cfg(not(target_os = "macos"))]
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
            let addr = listener.local_addr()?;
            let engine: Arc<dyn Engine> = if on_demand {
                let backend = config.selected()?;
                let engine =
                    backend.on_demand(&config.model, config.options(backend.profile), &info)?;
                eprintln!("{id} · http://{addr} · 按需加载");
                Arc::new(engine)
            } else {
                let runtime = config.load()?;
                eprintln!(
                    "{id} · http://{addr} · {:.3} s · {:?} · {:?} KV · active_limit={}",
                    runtime.load_seconds(),
                    runtime.options().decode,
                    runtime.options().kv,
                    runtime.active_limit()
                );
                if stats {
                    eprintln!(
                        "{}",
                        json!({"memory_budget":flux_bench::memory_budget(&runtime)})
                    );
                }
                Arc::new(runtime)
            };
            flux_server::serve(listener, engine, flux_server::ServerConfig::new(id)).await?;
            if let Some(monitor) = monitor {
                eprintln!("{}", monitor.finish()?);
            }
            Ok(())
        }
        Command::Bench {
            config,
            suite,
            lengths,
            output_tokens,
            input_file,
            benchmark_id,
            trace_output,
        } => {
            #[cfg(target_os = "linux")]
            let _ = trace_output;
            let backend = config.selected()?;
            let profile = backend.profile;
            let model = &config.model;
            let monitor = flux_bench::memory::Monitor::start()?;
            let lengths = if lengths.is_empty() && !matches!(suite, Suite::Full) {
                vec![512, 2048, 8192]
            } else {
                lengths
            };
            let output_tokens = output_tokens.unwrap_or(if matches!(suite, Suite::Full) {
                1024
            } else {
                128
            });
            let mut result = match suite {
                #[cfg(target_os = "macos")]
                Suite::Hardware | Suite::Ple => {
                    flux_bench::components(model, matches!(suite, Suite::Ple))?
                }
                Suite::Full => {
                    let metadata = ModelInfo::open(model)?;
                    let mut options = config.options(profile);
                    let mut modes = vec![if config.decode.is_none() {
                        DecodeMode::Plain
                    } else {
                        options.decode
                    }];
                    if config.decode.is_none() {
                        if profile.can_decode(&metadata, DecodeMode::Mtp) {
                            modes.push(DecodeMode::Mtp);
                        }
                        if profile.can_decode(&metadata, DecodeMode::Dflash2)
                            && options.draft_path(model)?.join("config.json").is_file()
                        {
                            modes.push(DecodeMode::Dflash2);
                        }
                    }
                    let id = benchmark_id.unwrap_or_else(uuid::Uuid::new_v4);
                    let mut reports = Vec::new();
                    for mode in modes {
                        options.decode = mode;
                        let mode_monitor = flux_bench::memory::Monitor::start()?;
                        let runtime = backend.load(model, options.clone())?;
                        let mut report = flux_bench::full(
                            &runtime,
                            &lengths,
                            output_tokens,
                            input_file.as_deref(),
                            id,
                        )
                        .await?;
                        report["decode"] =
                            json!(format!("{:?}", runtime.options().decode).to_lowercase());
                        report["memory_budget"] = flux_bench::memory_budget(&runtime);
                        report["memory"] = mode_monitor.finish()?;
                        reports.push(report);
                    }
                    json!({"model":metadata.id, "kv":kv_name(config.kv), "chunk_size":options.chunk_size, "modes":reports})
                }
                Suite::Prefix => {
                    let runtime = backend.load(model, config.options(profile))?;
                    flux_bench::prefix(&runtime, &lengths, output_tokens, input_file.as_deref())
                        .await?
                }
                Suite::Corpus => {
                    let runtime = backend.load(model, config.options(profile))?;
                    flux_bench::continuation(
                        &runtime,
                        &lengths,
                        output_tokens,
                        input_file.as_deref(),
                        benchmark_id,
                    )
                    .await?
                }
                #[cfg(target_os = "macos")]
                Suite::Trace => {
                    let (Some(input), Some(out)) = (input_file, trace_output) else {
                        anyhow::bail!("trace 需要 --input-file 和 --trace-output");
                    };
                    flux_runtime::backend::Model::load(model, config.options(profile))?
                        .trace(&input, &out)?
                }
                #[cfg(target_os = "macos")]
                Suite::Profile => {
                    let text = match input_file {
                        Some(path) => std::fs::read_to_string(path)?,
                        None => include_str!("../../flux-runtime/src/cache.rs").to_owned(),
                    };
                    let tokens = Tokenizer::open(model)?.encode_ordinary(&text)?;
                    flux_runtime::backend::Model::load(model, config.options(profile))?
                        .profile(&tokens)?
                }
            };
            result["backend"] = json!(profile.name);
            result["memory"] = monitor.finish()?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flux_runtime::backend::BACKEND;

    fn device(index: usize, active: bool) -> DeviceReport {
        DeviceReport {
            index,
            name: format!("device-{index}"),
            is_default: active,
            available: true,
            reason: None,
            total_bytes: None,
            free_bytes: None,
            recommended_bytes: None,
            max_buffer_bytes: None,
            details: json!({}),
        }
    }

    #[test]
    fn device_selection_follows_the_backend() {
        assert!(matches!(
            Cli::try_parse_from(["nflux", "devices"]).unwrap().command,
            Command::Devices
        ));
        let list = Devices::probe(Ok(vec![device(0, false), device(2, true)]));
        assert_eq!(list.report(&BACKEND)["default_device"], 2);
        assert_eq!(list.report(&BACKEND)["available"], true);
        let mut rejected = device(2, true);
        rejected.available = false;
        rejected.reason = Some("unsupported capability".into());
        let list = Devices::probe(Ok(vec![device(0, false), rejected]));
        assert_eq!(list.report(&BACKEND)["available"], false);
        assert_eq!(list.report(&BACKEND)["reason"], "unsupported capability");
        assert!(Devices::probe(Ok(vec![device(1, false)])).reason.is_some());
    }

    #[test]
    fn inspect_explains_both_configuration_and_device_errors() {
        let list = Devices::probe(Err(anyhow::anyhow!("no driver")));
        let options = Options::default();
        let report = compatibility(&list, &options, Ok(options.clone()));
        assert_eq!(report["compatible"], false);
        assert_eq!(report["model_compatible"], true);
        assert_eq!(report["reasons"], json!(["no driver"]));
        let report = compatibility(&list, &options, Err(anyhow::anyhow!("invalid layout")));
        assert_eq!(report["reasons"], json!(["invalid layout", "no driver"]));
        assert!(report["resolved"].is_null());
    }

    #[test]
    fn inspect_accepts_known_options_for_diagnostics() {
        for kv in ["bf16", "int8", "fp8"] {
            let args = [
                "nflux", "inspect", "--model", ".", "--kv", kv, "--decode", "dflash2",
            ];
            let Command::Inspect { config } = Cli::try_parse_from(args).unwrap().command else {
                unreachable!();
            };
            assert_eq!(kv_name(config.kv), kv);
            assert_eq!(config.decode, Some(DecodeMode::Dflash2));
        }
        assert!(
            Cli::try_parse_from(["nflux", "inspect", "--model", ".", "--kv", "unknown"]).is_err()
        );
    }

    #[test]
    fn cli_accepts_only_the_compiled_backend() {
        assert!(matches!(
            Cli::try_parse_from(["nflux", "backends"]).unwrap().command,
            Command::Backends
        ));
        let report = backends();
        assert_eq!(report[0]["name"], BACKEND.name);
        for command in ["run", "serve", "bench"] {
            let parse =
                |name| Cli::try_parse_from(["nflux", command, "--model", ".", "--backend", name]);
            assert!(parse("auto").is_ok());
            assert!(parse(BACKEND.name).is_ok());
            assert!(parse("unavailable").is_err());
        }
    }

    #[test]
    fn cli_preserves_defaults_and_filters_values() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(
                ["nflux", "run", "--model", "."]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        let Command::Run { config, .. } = parse(&[]).unwrap().command else {
            unreachable!()
        };
        let defaults = config.options(&BACKEND);
        assert_eq!(defaults.ple_mode, BACKEND.ple_modes[0]);
        assert_eq!(defaults.kv, KvFormat::Bf16);
        assert_eq!(defaults.decode, DecodeMode::Auto);
        for kv in [KvFormat::Int8, KvFormat::Fp8] {
            assert_eq!(
                parse(&["--kv", kv_name(kv)]).is_ok(),
                COMPILED_BACKENDS.iter().any(|b| b.profile.supports_kv(kv))
            );
        }
        assert_eq!(
            parse(&["--decode", "dflash2"]).is_ok(),
            BACKEND.supports_decoder(DecodeMode::Dflash2)
        );
    }
}
