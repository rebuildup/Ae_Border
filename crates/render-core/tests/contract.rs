//! Contract tests: the hand-extracted contract (fixtures/contract.json) must
//! match the contract regenerated from the *unmodified* legacy kernel
//! (verify/golden/contract-ref.json, `make -C ref contract`), and the Rust
//! core's public values must implement it.

use std::path::PathBuf;

use serde_json::Value;

use render_core::Direction;

fn read(path: &str) -> Value {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    serde_json::from_str(&std::fs::read_to_string(base).expect(path)).expect("parse error")
}

#[test]
fn runtime_contract_matches_legacy_kernel_dump() {
    let fixtures = read("tests/fixtures/contract.json");
    let ref_dump = read("../../verify/golden/contract-ref.json");

    // Registration (PluginDataEntryFunction2 strings).
    assert_eq!(
        fixtures["register"]["register_name"], ref_dump["register_name"],
        "register name drift"
    );
    assert_eq!(
        fixtures["register"]["match_name"], ref_dump["match_name"],
        "match name drift"
    );
    assert_eq!(
        fixtures["register"]["category"], ref_dump["category"],
        "category drift"
    );
    assert_eq!(
        fixtures["register"]["entry_point"], ref_dump["entry_point"],
        "entry point drift"
    );

    // GlobalSetup version + out flags (also cross-checked against the PiPL
    // literals in the fixtures).
    assert_eq!(
        fixtures["global_setup"]["my_version"], ref_dump["effect_version"],
        "effect version drift"
    );
    assert_eq!(
        fixtures["global_setup"]["out_flags"], ref_dump["out_flags"],
        "out_flags drift"
    );
    assert_eq!(
        fixtures["global_setup"]["out_flags2"], ref_dump["out_flags2"],
        "out_flags2 drift"
    );
    assert_eq!(
        fixtures["pipl"]["effect_version"], ref_dump["effect_version"],
        "PiPL effect version must equal GlobalSetup version"
    );
    assert_eq!(
        fixtures["pipl"]["global_out_flags"], ref_dump["out_flags"],
        "PiPL out flags literal must equal GlobalSetup out_flags"
    );
    assert_eq!(
        fixtures["pipl"]["global_out_flags_2"], ref_dump["out_flags2"],
        "PiPL out_flags_2 literal must equal GlobalSetup out_flags2"
    );

    // Parameter block: order, names, raw positional args, disk ids.
    assert_eq!(
        fixtures["num_params"], ref_dump["num_params"],
        "num_params drift"
    );
    let fx = fixtures["params"].as_array().expect("fixtures params");
    let rf = ref_dump["params"].as_array().expect("ref params");
    assert_eq!(fx.len(), rf.len(), "param count drift");
    for (f, r) in fx.iter().zip(rf.iter()) {
        assert_eq!(f["macro"], r["macro"], "param macro drift");
        assert_eq!(f["type"], r["type"], "param type drift");
        assert_eq!(f["name"], r["name"], "param name drift");
        assert_eq!(f["args"], r["args"], "param raw args drift ({})", f["name"]);
        let f_str = f["str_arg"].as_str().unwrap_or("");
        let r_str = r["str_arg"].as_str().unwrap_or("");
        assert_eq!(f_str, r_str, "param string arg drift ({})", f["name"]);
        let f_tok = f["token_arg"].as_str().unwrap_or("");
        let r_tok = r["token_arg"].as_str().unwrap_or("");
        assert_eq!(f_tok, r_tok, "param token arg drift ({})", f["name"]);
    }

    // Dispatch table: SMART_* must be rejected by the legacy EffectMain.
    let fx_d = &fixtures["dispatch"];
    let rf_d = &ref_dump["dispatch"];
    for key in [
        "about",
        "global_setup",
        "params_setup",
        "frame_setup",
        "render",
        "smart_pre_render",
        "smart_render",
    ] {
        assert_eq!(fx_d[key], rf_d[key], "dispatch drift for {key}");
    }
    assert_ne!(
        rf_d["smart_render"].as_i64(),
        Some(0),
        "SMART_RENDER must not be accepted by the old kernel"
    );
}

#[test]
fn rust_core_values_implement_contract() {
    let fixtures = read("tests/fixtures/contract.json");
    let k = &fixtures["kernel"];

    assert_eq!(
        Direction::Both as i32 as i64,
        k["direction_both"].as_i64().unwrap()
    );
    assert_eq!(
        Direction::Inside as i32 as i64,
        k["direction_inside"].as_i64().unwrap()
    );
    assert_eq!(
        Direction::Outside as i32 as i64,
        k["direction_outside"].as_i64().unwrap()
    );

    // Threshold auto substitution (0 -> 128) and disk ids are also fixed by
    // the golden manifest; here we pin the enum surface.
    assert_eq!(Direction::from_i32(1), Some(Direction::Both));
    assert_eq!(Direction::from_i32(2), Some(Direction::Inside));
    assert_eq!(Direction::from_i32(3), Some(Direction::Outside));
    assert_eq!(Direction::from_i32(0), None);
    assert_eq!(Direction::from_i32(4), None);

    // PF_BYTE_TO_CHAR: b * 32768 / 255 integer arithmetic.
    assert_eq!(render_core::kernel::math::byte_to_char16(255), 32768);
    assert_eq!(render_core::kernel::math::byte_to_char16(128), 16448); // 128*32768/255 = 16447.75 -> 16448
    assert_eq!(render_core::kernel::math::byte_to_char16(0), 0);
}

#[test]
fn golden_baseline_is_pinned() {
    let ref_dump = read("../../verify/golden/contract-ref.json");
    assert_eq!(
        ref_dump["baseline_sha"], "bc13272c7bc5f01901e21f70a5b6621cb35cfbaa",
        "legacy kernel baseline SHA drift"
    );
}
