include!("../build.rs");

#[test]
fn native_uses_the_compiler_target_and_probes_the_accelerated_variant() {
    let plan = "#$ ptxas -arch=sm_120 -m64\n#$ /opt/cuda/bin/ptxas -arch=sm_120";
    for (supported, expected) in [(true, "sm_120a"), (false, "native")] {
        let arch = select_arch("native", |arch| match arch {
            "native" => Some(plan.into()),
            "sm_120a" => supported.then(String::new),
            _ => panic!("unexpected probe {arch}"),
        });
        assert_eq!(arch, expected);
    }
}

#[test]
fn native_preserves_multiple_targets_and_uncertain_detection() {
    for plan in [
        None,
        Some("#$ fatbinary --image=profile=sm_120"),
        Some("#$ ptxas -arch=sm_120\n#$ ptxas -arch=sm_89"),
        Some("#$ ptxas -arch=sm_120\n#$ ptxas --gpu-name sm_89"),
        Some("nvcc warning : unable to detect native GPU\n#$ ptxas -arch=sm_80"),
    ] {
        assert_eq!(
            select_arch("native", |arch| {
                assert_eq!(arch, "native");
                plan.map(String::from)
            }),
            "native"
        );
    }
}

#[test]
fn explicit_targets_do_not_consult_visible_devices() {
    for (base, supported, expected) in [
        ("sm_90", true, "sm_90a"),
        ("sm_89", false, "sm_89"),
        ("sm_1234", true, "sm_1234a"),
    ] {
        assert_eq!(
            select_arch(base, |arch| {
                assert_eq!(arch, format!("{base}a"));
                supported.then(String::new)
            }),
            expected
        );
    }
    for arch in ["sm_100a", "sm_100f", "compute_90", "all-major", "all"] {
        assert_eq!(select_arch(arch, |_| panic!("unexpected probe")), arch);
    }
}
