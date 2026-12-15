use std::{env, fs, path::PathBuf, process::Command};

fn major(version: &str) -> u32 {
    version
        .trim()
        .split('.')
        .next()
        .and_then(|v| v.parse().ok())
        .expect("无法识别 macOS 版本")
}

fn version(tool: &str, args: &[&str]) -> String {
    let result = Command::new(tool)
        .args(args)
        .output()
        .expect("读取 macOS 开发环境失败");
    assert!(result.status.success(), "读取 {tool} 版本失败");
    String::from_utf8(result.stdout).unwrap()
}

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    println!("cargo:rustc-check-cfg=cfg(metal4)");
    let target = env::var("MACOSX_DEPLOYMENT_TARGET")
        .unwrap_or_else(|_| version("sw_vers", &["-productVersion"]));
    let sdk = version("xcrun", &["--sdk", "macosx", "--show-sdk-version"]);
    let metal4 = major(&target) >= 26 && major(&sdk) >= 26;
    if metal4 {
        println!("cargo:rustc-cfg=metal4");
    }
    let mut objects = Vec::new();
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "metal") {
            let mpp = path
                .file_stem()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("_mpp"));
            if mpp && !metal4 {
                continue;
            }
            let standard = if mpp {
                "-std=metal4.0"
            } else {
                "-std=metal3.2"
            };
            let air = output.join(path.file_name().unwrap()).with_extension("air");
            let status = Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", standard, "-O3", "-c"])
                .arg(&path)
                .arg("-o")
                .arg(&air)
                .status()
                .expect("请安装 Xcode 和 Metal Toolchain");
            assert!(status.success(), "{} 编译失败", path.display());
            objects.push(air);
        }
    }
    objects.sort();
    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .args(objects)
        .arg("-o")
        .arg(output.join("flux.metallib"))
        .status()
        .expect("请检查 xcrun metallib");
    assert!(status.success(), "Metal 库链接失败");
}
