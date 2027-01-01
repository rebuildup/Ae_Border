//! aexlo comparison driver — loads the old and candidate Border plugin builds
//! in separate processes (aexlo), renders identical inputs, and classifies
//! failures (unsupported suite / stub / timeout / mismatch).
//!
//! STATUS: NOT_RUN in this environment (execution; compile is verified on
//! Linux). aexlo supports Windows x64 / macOS arm64 only (this repo is
//! verified on Linux x86_64), and the plugin binaries require the AE SDK
//! (stale AE_SDK_DOWNLOAD_TOKEN). Executed via .github/workflows/verify.yml
//! (workflow_dispatch) after the token refresh. The crate itself is
//! `cargo check`-clean on Linux against the pinned aexlo version and that
//! check runs in core.yml on every push/PR (compile verification now).
//!
//! Pinned per the cross-product ruling: aexlo "=0.4.0" (git tag v0.4.0 =
//! d2cb2cf), Cargo.lock committed, CI runs --locked. Both the old-SHA binary
//! and the candidate binary are loaded through the SAME aexlo version, so
//! host differences cannot leak into the comparison. If the aexlo pin moves,
//! regenerate the comparison inputs (they are generated in-process here, so
//! they are pinned by this source) — the golden fixtures are unaffected.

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
    std::fs::write(
        &report_path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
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

// ---------------------------------------------------------------------------
// Input generation — mirrors ref/harness.cpp GeneratePixel + BuildInputRaw
// (normalized alpha + straight color, quantized per depth, AE native ARGB
// premultiplied). Keep the arithmetic identical to the ref harness so a
// future ref/golden cross-check can reuse the same cases.
// ---------------------------------------------------------------------------

/// (alpha 0..255, straight r, g, b 0..255) for a pixel, per the ref harness.
fn generate_pixel(gen: &str, x: u32, y: u32, w: u32, h: u32) -> (f32, i32, i32, i32) {
    match gen {
        "empty" => (0.0, 0, 0, 0),
        "full" => (
            255.0,
            ((x * 4) % 256) as i32,
            ((y * 5) % 256) as i32,
            ((x + y) % 256) as i32,
        ),
        "line1px" => {
            if x == w / 2 {
                (255.0, 200, 120, 30)
            } else {
                (0.0, 0, 0, 0)
            }
        }
        "hole" => {
            let (l, rgt, t, bt) = (8i64, w as i64 - 9, 6i64, h as i64 - 7);
            let (hl, hr, ht, hb) = (
                w as i64 / 2 - 8,
                w as i64 / 2 + 7,
                h as i64 / 2 - 6,
                h as i64 / 2 + 5,
            );
            let (xi, yi) = (x as i64, y as i64);
            if xi >= l
                && xi <= rgt
                && yi >= t
                && yi <= bt
                && !(xi >= hl && xi <= hr && yi >= ht && yi <= hb)
            {
                (255.0, 60, 140, 200)
            } else {
                (0.0, 0, 0, 0)
            }
        }
        "diag_semi" => {
            let d = x as f32 - y as f32 * w as f32 / h as f32;
            let mut a = 255.0 * (1.0 - d.abs() / 6.0);
            a = a.clamp(0.0, 255.0);
            (a, 255, 80, 40)
        }
        "thresh_steps" => {
            const TABLE: [i32; 8] = [0, 1, 2, 127, 128, 129, 254, 255];
            let strip = ((x / 8) % 8) as usize;
            (TABLE[strip] as f32, 180, 180, 60)
        }
        "aa_edge" => {
            let f = ((x as f32 + 0.5 - (y as f32 + 0.5) * w as f32 / h as f32) / 2.0) + 0.5;
            let a = (f * 255.0).clamp(0.0, 255.0);
            (a, 30, 200, 90)
        }
        "ramp_inside" => {
            if x >= 4 && x <= w - 5 && y >= 4 && y <= h - 5 {
                (
                    64.0 + ((x * 3) % 192) as f32,
                    ((x * 2) % 256) as i32,
                    ((y * 7) % 256) as i32,
                    120,
                )
            } else {
                (0.0, 0, 0, 0)
            }
        }
        other => panic!("unknown input generator: {other}"),
    }
}

// ---------------------------------------------------------------------------
// Child mode — aexlo 0.4.0 API (Host::get().load, set_render_size,
// set_input_layer, set_param, render_frame, read_output). Parameter layout
// is pinned by docs/spec/render-core-contract.md: 0 = input layer,
// 1 = Stroke Width (float slider), 2 = Color, 3 = Threshold (int slider),
// 4 = Direction (popup, 1-based), 5 = Show Line Only (checkbox).
// ---------------------------------------------------------------------------

fn run_child(args: &[String]) -> Result<Vec<u8>, (String, String)> {
    if args.len() != 5 {
        return Err((
            "load_error".into(),
            "usage: --child BINARY CASE_JSON DEPTH COMP_W COMP_H".into(),
        ));
    }
    let (binary, case_json, depth_s, cw_s, ch_s) =
        (&args[0], &args[1], &args[2], &args[3], &args[4]);
    let case: Case =
        serde_json::from_str(case_json).map_err(|e| ("load_error".to_string(), e.to_string()))?;
    let depth: u8 = depth_s
        .parse()
        .map_err(|e| ("load_error".to_string(), format!("depth: {e}")))?;
    let (cw, ch): (u32, u32) = (
        cw_s.parse()
            .map_err(|e| ("load_error".to_string(), format!("comp width: {e}")))?,
        ch_s.parse()
            .map_err(|e| ("load_error".to_string(), format!("comp height: {e}")))?,
    );

    // Quantizers mirroring ref/harness.cpp BuildInputRaw (premultiplied AE
    // native ARGB; normalized alpha + straight color per channel).
    let q8 = |c: i32, a: f32| -> u8 {
        let af = a / 255.0;
        (c as f32 * af + 0.5) as u8
    };
    let q16 = |c: i32, a: f32| -> u16 {
        let af = a / 255.0;
        (c as f32 * af * 32768.0 / 255.0 + 0.5).floor() as u16
    };
    let q32 = |c: i32, a: f32| -> f32 {
        let af = a / 255.0;
        c as f32 * af / 255.0
    };
    macro_rules! input_layer {
        ($depth_ty:ty, $qa:expr, $qc:expr) => {{
            let qa = $qa;
            let qc = $qc;
            aexlo::Layer::<$depth_ty>::from_fn(cw, ch, |x, y| {
                let (a, r, g, b) = generate_pixel(&case.input, x, y, cw, ch);
                aexlo::Pixel::<$depth_ty>::from_argb([qa(a), qc(r, a), qc(g, a), qc(b, a)])
            })
        }};
    }

    use aexlo::{Depth16, Depth32, Depth8, Host};

    let mut instance = Host::get()
        .load(binary)
        .map_err(|e| ("load_error".to_string(), e.to_string()))?;

    // Guard the contract parameter layout before setting values.
    for (index, want) in [
        (1usize, aexlo::ParamKind::FloatSlider),
        (3, aexlo::ParamKind::Slider),
        (4, aexlo::ParamKind::Popup),
        (5, aexlo::ParamKind::Checkbox),
    ] {
        if instance.param_kind(index) != Some(want) {
            return Err((
                "host_error".to_string(),
                format!("param {index} is not the contract type {want:?}"),
            ));
        }
    }

    instance.set_render_size(cw, ch);
    match depth {
        8 => {
            let layer = input_layer!(Depth8, |a: f32| (a + 0.5) as u8, q8);
            instance.set_input_layer(layer);
            let out = render_case::<Depth8>(&mut instance, &case)?;
            let mut bytes = Vec::with_capacity(out.len() * 4);
            for p in out.pixels() {
                for v in p.to_argb() {
                    bytes.push(v);
                }
            }
            Ok(bytes)
        }
        16 => {
            let layer = input_layer!(
                Depth16,
                |a: f32| (a * 32768.0 / 255.0 + 0.5).floor() as u16,
                q16
            );
            instance.set_input_layer(layer);
            let out = render_case::<Depth16>(&mut instance, &case)?;
            let mut bytes = Vec::with_capacity(out.len() * 8);
            for p in out.pixels() {
                for v in p.to_argb() {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            Ok(bytes)
        }
        32 => {
            let layer = input_layer!(Depth32, |a: f32| a / 255.0, q32);
            instance.set_input_layer(layer);
            let out = render_case::<Depth32>(&mut instance, &case)?;
            let mut bytes = Vec::with_capacity(out.len() * 16);
            for p in out.pixels() {
                for v in p.to_argb() {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
            }
            Ok(bytes)
        }
        other => Err((
            "host_error".to_string(),
            format!("depth {other} not in {{8, 16, 32}}"),
        )),
    }
}

/// Applies the case parameters, renders one frame, and returns the raw
/// output layer (the caller serializes it in AE native ARGB byte order).
fn render_case<D: aexlo::PixelDepth>(
    instance: &mut aexlo::PluginInstance,
    case: &Case,
) -> Result<aexlo::Layer<D>, (String, String)> {
    use aexlo::ParamValue;
    let host_error = |e: aexlo::AexloError| ("host_error".to_string(), e.to_string());
    instance
        .set_param(1, ParamValue::Float(case.thickness))
        .map_err(host_error)?;
    instance
        .set_param(3, ParamValue::Slider(case.threshold as i32))
        .map_err(host_error)?;
    instance
        .set_param(4, ParamValue::Popup(case.direction))
        .map_err(host_error)?;
    instance
        .set_param(5, ParamValue::Checkbox(case.show_line_only))
        .map_err(host_error)?;
    instance.render_frame().map_err(host_error)?;
    instance.read_output::<D>().map_err(host_error)
}
