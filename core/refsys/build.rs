// Build script: compiles the verbatim old kernel harness with cc at -O2
// (no fast-math, baseline codegen) so benches can measure the old
// implementation through the same C ABI as the Rust core (SUPERVISION §5.4).
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .parent()
        .map(|p| p.parent().unwrap().to_path_buf())
        .unwrap();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        // SUPERVISION cross-product ruling: reference contract is no FMA
        // contraction (same pin as ref/Makefile).
        .flag_if_supported("-ffp-contract=off")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-variable")
        .flag("-Wno-unused-but-set-variable")
        .flag("-Wno-unused-function")
        .flag("-Wno-unused-parameter")
        .define("BORDER_REF_NO_MAIN", None)
        .include(root.join("ref/ae_stub"))
        .include(&root)
        .include(root.join("ref"))
        .file(root.join("ref/harness.cpp"))
        .file(root.join("ref/ffi.cpp"));
    build.compile("border_ref");
    println!(
        "cargo:rerun-if-changed={}",
        root.join("ref/harness.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join("ref/ffi.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join("ref/Border_legacy.cpp").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join("ref/ac_abi.h").display()
    );
}
