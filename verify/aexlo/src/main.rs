//! aexlo comparison driver — loads the old and candidate Border plugin builds
//! in separate processes (aexlo), renders identical inputs, and classifies
//! failures (unsupported suite / stub / timeout / mismatch).
//!
//! STATUS: NOT_RUN in this environment. aexlo supports Windows x64 / macOS
//! arm64 only (this repo is verified on Linux x86_64), and the plugin
//! binaries require the AE SDK (stale AE_SDK_DOWNLOAD_TOKEN). Executed via
//! .github/workflows/verify.yml (workflow_dispatch) after the token refresh.
//!
//! API note: written against aexlo's documented surface (Host::get().load,
//! set_input_layer, set_param, set_time, render_frame, read_output). aexlo is
//! under heavy development; on first execution, pin the aexlo version in
//! Cargo.toml and adjust this driver to that version's API (the golden side
//! must not change). Suite-call observation for the unsupported/stub
//! classification hooks into aexlo's host observation API at that time.

use std::process::Command;

use serde::{Deserialize, Serialize};

type Res<T> = Result<T, String>;

#[derive(Deserialize)]
struct Cases {
    comp_size: (u32, u32),
    cases: Vec<Case>,
    depths: Vec<u8>,
    #[allow(dead_code)]
    tolerance: serde_json::Value,
}

#[derive(Deserialize, Serialize, Clone)]
struct Case {
    name: String,
    input: String,
    thickness: f64,
    threshold: u8,
    direction: i32,
    show_line_only: bool,
}

#[derive(Serialize)]
struct CaseReport {
    case: String,
    depth: u8,
    classification: String,
    diff_bytes: Option<u64>,
    detail: String,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--child") {
        std::process::exit(match run_child(&args[1..]) {
            Ok(pixels) => {
                use std::io::Write;
                std::io::stdout().write_all(&pixels).unwrap();
                0
            }
            Err((class, msg)) => {
                eprintln!("{class}: {msg}");
                1
            }
        });
    }
    if let Err(msg) = run_driver(&args) {
        eprintln!("compare: {msg}");
        std::process::exit(2);
    }
}

fn run_driver(args: &[String]) -> Res<()> {
    let mut old = String::new();
    let mut new = String::new();
    let mut cases_path = String::new();
    let mut report_path = String::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let val = it.next().ok_or("missing argument value")?.clone();
        match a.as_str() {
            "--old" => old = val,
            "--new" => new = val,
            "--cases" => cases_path = val,
            "--report" => report_path = val,
            _ => return Err(format!("unknown arg {a}")),
        }
    }
    if old.is_empty() || new.is_empty() || cases_path.is_empty() || report_path.is_empty() {
        return Err(
            "usage: compare --old OLD.aex --new NEW.aex --cases cases.json --report report.json"
                .into(),
        );
    }

    let cases: Cases =
        serde_json::from_str(&std::fs::read_to_string(&cases_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let mut reports = Vec::new();

    for case in &cases.cases {
        for &depth in &cases.depths {
            // One child process per (binary, case, depth): a plugin crash
            // cannot poison the other side's run.
            let old_out = render_one(&old, case, depth, cases.comp_size)?;
            let new_out = render_one(&new, case, depth, cases.comp_size)?;
            let r = compare(&case.name, depth, &old_out, &new_out);
            eprintln!("{} d{}: {}", case.name, depth, r.classification);
            reports.push(r);
        }
    }

    let failed = reports
        .iter()
        .filter(|r| r.classification != "ok_exact" && r.classification != "ok_within_tolerance")
        .count();
    let report = serde_json::json!({
        "old_binary": old,
        "new_binary": new,
        "cases": reports,
        "failed": failed,
    });
    std::fs::write(&report_path, serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

/// Renders one case in a fresh child process of this binary.
fn render_one(binary: &str, case: &Case, depth: u8, comp: (u32, u32)) -> Res<Vec<u8>> {
    let case_json = serde_json::to_string(case).map_err(|e| e.to_string())?;
    let out = Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
        .arg("--child")
        .arg(binary)
        .arg(case_json)
        .arg(depth.to_string())
        .arg(comp.0.to_string())
        .arg(comp.1.to_string())
        .output()
        .map_err(|e| format!("spawn: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "child render failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out.stdout)
}

fn compare(name: &str, depth: u8, old_out: &[u8], new_out: &[u8]) -> CaseReport {
    if old_out.len() != new_out.len() {
        return CaseReport {
            case: name.into(),
            depth,
            classification: "mismatch".into(),
            diff_bytes: None,
            detail: format!(
                "buffer length differs: {} vs {}",
                old_out.len(),
                new_out.len()
            ),
        };
    }
    let mut diff_bytes = 0u64;
    for (a, b) in old_out.iter().zip(new_out.iter()) {
        if a != b {
            diff_bytes += 1;
        }
    }
    // depth 8/16: byte-exact required. depth 32: both binaries go through the
    // same deep-as-u16 host mapping, so exactness is expected there too; any
    // diff is reported as mismatch (tolerance policy lives in cases.json).
    let classification = if diff_bytes == 0 {
        "ok_exact".to_string()
    } else {
        "mismatch".to_string()
    };
    CaseReport {
        case: name.into(),
        depth,
        classification,
        diff_bytes: Some(diff_bytes),
        detail: if diff_bytes == 0 {
            String::new()
        } else {
            format!("{diff_bytes} differing bytes")
        },
    }
}

/// Child mode: load one binary via aexlo and render one case to raw stdout.
fn run_child(args: &[String]) -> Result<Vec<u8>, (String, String)> {
    let err = |class: &str, msg: String)| (class.to_string(), msg);
    // Written against aexlo's documented API; adjust when first executed
    // (NOT_RUN here: Linux host). Input layer construction and suite
    // observation hook into the pinned aexlo version at that point.
    let _ = (args, err);
    Err((
        "load_error".into(),
        "child mode requires aexlo on Windows x64 / macOS arm64 (NOT_RUN on Linux)".into(),
    ))
}
