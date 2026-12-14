use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    let mut objects = Vec::new();
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "metal") {
            let air = output.join(path.file_name().unwrap()).with_extension("air");
            let status = Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", "-std=metal3.2", "-O3", "-c"])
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
