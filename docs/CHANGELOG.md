# Changelog

## [1.1.0] - 2027-01-01

### Changed

- Migrated the project foundation to aude-skills v0.21.0 (skills, verification
  entry points, core CI) (PR #2)
- Reimplemented the rendering core as a Rust library (`crates/render-core` +
  `crates/render-ffi`, C ABI with buffer validation, `catch_unwind` panic
  boundary, no global state); the AE host layer stays thin C++ (PR #5, ADR-0004)
- Verified legacy rendering compatibility with 64 golden cases (8bpp/16bpp
  byte-exact; 32bpp not comparable — the legacy kernel has no 32bpp path).
  Parameter order, disk IDs, match name, PiPL registration name, defaults,
  ranges and depth handling are unchanged (PR #5, `docs/render-core-contract.md`)
- Optimized hot paths with values unchanged (PR #9, ADR-0005):
  bounds-scan SWAR, monomorphized SDF alpha sources, stroke corner skip;
  quiet-CI paired bench (run 53132939872) shows 10.8–18.4% median reductions
  across light/heavy loads and −25.8% peak memory vs the legacy kernel
- Bumped the effect version to 1.1.0 (`0x00088001` =
  `PF_VERSION(1, 1, 0, PF_Stage_DEVELOP, 1)`)

### Known issues

- Real-plugin build, aexlo old/new comparison and real-AE verification are
  NOT_RUN pending an updated `AE_SDK_DOWNLOAD_TOKEN` and an AE host
  (Issue #8, `docs/adr/ADR-0003-verification-plan.md`)
- 32bpc depth mapping needs specification (Issue #7)
- Bench-foundation follow-up: paired-order randomization and the criterion
  light-load artifact (Issue #10)

## [1.0.0.2] - 2025-01-XX
- Initial public release
- SDF-based border generation with anti-aliasing
- Multi-Frame Rendering (MFR) support
- 8/16-bit color depth support
