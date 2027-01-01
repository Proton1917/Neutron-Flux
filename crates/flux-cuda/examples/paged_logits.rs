//! Cold single-session, teacher-forced Standard CUDA logits for paged_acceptance.py.
#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("paged_logits requires the Linux CUDA backend");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() -> anyhow::Result<()> {
    use std::io::{self, BufWriter, Write};
    use std::{env, fs::File, path::Path};

    use anyhow::{bail, ensure};
    use flux_cuda::{DecodeMode, KvFormat, Model, Options, Output};

    let args: Vec<_> = env::args_os().collect();
    ensure!(args.len() == 5, "paged_logits MODEL bf16|fp8 CHUNK OUT_F32");
    let kv = match args[2].to_str() {
        Some("bf16") => KvFormat::Bf16,
        Some("fp8") => KvFormat::Fp8,
        _ => bail!("unsupported KV format"),
    };
    let chunk: usize = args[3].to_string_lossy().parse()?;
    let ids: Vec<u32> = serde_json::from_reader(io::stdin().lock())?;
    ensure!((1..=4096).contains(&ids.len()) && chunk > 0);
    // Match standard_model_batch_and_reference: vary the forward slices, not
    // the allocated workspace or the context cap between runs.
    let mut model = Model::load(
        Path::new(&args[1]),
        Options {
            context_length: 4096,
            decode: DecodeMode::Auto,
            chunk_size: ids.len().max(1024),
            kv,
            ..Options::default()
        },
    )?;
    ensure!(matches!(&model, Model::Standard(_)));
    ensure!(model.options().kv == kv);
    let mut session = model.new_session()?;
    let mut file = BufWriter::new(File::create_new(&args[4])?);
    let mut ends = Vec::new();
    let mut width = 0;
    let mut pos = 0;
    for block in ids.chunks(chunk) {
        let result = model.forward(&mut session, block, Output::All)?;
        pos += block.len();
        ensure!(session.len() == pos && result.logits.len() == block.len());
        for row in &result.logits {
            if width == 0 {
                width = row.len();
            }
            ensure!(width > 0 && row.len() == width);
            file.write_all(bytemuck::cast_slice(row))?;
        }
        ends.push(pos);
    }
    file.flush()?;
    println!(
        "PAGED_LOGITS {}",
        serde_json::json!({
            "kv": args[2].to_str().unwrap(),
            "ends": ends,
            "vocab": width,
            "device": model.info().name,
            "page_tokens": model.page_tokens(),
            "kv_page_bytes": model.kv_page_bytes(),
            "session_base_bytes": model.session_base_bytes(),
            "workspace_rows": model.options().chunk_size,
            "decode": format!("{:?}", model.options().decode),
        })
    );
    Ok(())
}
