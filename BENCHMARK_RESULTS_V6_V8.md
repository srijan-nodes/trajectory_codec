# TrajCDDec Rust Benchmark Results (V6 Baseline → V8 Columnar)

Compiled from `traj_cddec_rs` corpus benchmarks on `test_vid/` (`batch --folder test_vid`).

## 1. Version Progression Summary (Total Corpus: 10 Videos, 3,178,115 B)

| Version | Total Compressed Size | Corpus Reduction | Avg MSE | Avg PSNR | Key Changes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **V6 Baseline** | 1,532,731 B | 51.8% | 0.6914 | 49.73 dB | Initial Rust V6 Hybrid Macroblock core |
| **V6 Speed-Optimized** | 1,532,533 B | 51.8% | 0.6914 | 49.73 dB | LTO, `target-cpu=native`, `u8` buffers, zero inner allocs, decoder double-buffering (2.77× faster `countdown` encode) |
| **V8 Columnar** | **1,043,718 B** | **67.2%** | **0.6364** | **50.09 dB** | 19 parallel Zstd19 (`window_log=24`, LDM) columnar streams, Paeth I-frame, varint skip, `(0,0,0)`→SKIP, `sh==0`→Motion, `MODE_BG_SPATIAL`/`MODE_MOTION_SPATIAL`, non-UI spatial deadzone (`<20`) |

---

## 2. Per-Video Comparison (V6 Baseline vs. V8 Columnar)

| Video | Orig Size | V6 Size (Red.) | V8 Size (Red.) | V6 Enc / Dec FPS | V8 Enc / Dec FPS | V6 MSE (PSNR) | V8 MSE (PSNR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_ideal_motion.mp4` | 83,222 B | 2,240 B (97.3%) | **2,295 B (97.2%)** | 313.2 / 901.4 | **397.9 / 2,882.1** | 0.0377 (62.37 dB) | **0.0374 (62.40 dB)** |
| `02_ideal_cache.mp4` | 75,424 B | 2,554 B (96.6%) | **2,547 B (96.6%)** | 360.6 / 2,346.4 | **422.7 / 2,954.4** | 0.0583 (60.48 dB) | **0.0569 (60.58 dB)** |
| `03_ideal_palette.mp4` | 74,288 B | 603 B (99.2%) | **723 B (99.0%)** | 254.1 / 2,129.3 | **467.6 / 2,982.8** | 0.0392 (62.20 dB) | **0.0390 (62.22 dB)** |
| `04_ideal_baseline.mp4` | 274,445 B | 440 B (99.8%) | **346 B (99.9%)** | 276.7 / 1,674.3 | **560.6 / 2,684.3** | 0.0556 (60.68 dB) | **0.0556 (60.68 dB)** |
| `06_break_jitter.mp4` | 99,745 B | 3,547 B (96.4%) | **2,009 B (98.0%)** | 228.6 / 2,345.3 | **366.8 / 2,674.2** | 0.0511 (61.05 dB) | **0.0202 (65.08 dB)** |
| `07_break_fade.mp4` | 75,003 B | 6,194 B (91.7%) | **4,907 B (93.5%)** | 234.7 / 2,456.4 | **332.0 / 2,988.4** | 0.5523 (50.71 dB) | 0.5897 (50.42 dB) |
| `08_break_moire.mp4` | 730,432 B | 308 B (100.0%) | **377 B (99.9%)** | 294.4 / 1,943.1 | **444.5 / 2,642.3** | 0.9174 (48.51 dB) | **0.7186 (49.57 dB)** |
| `09_scaling_ui.mp4` | 105,331 B | 4,720 B (95.5%) | **3,317 B (96.9%)** | 279.3 / 2,143.3 | **333.4 / 2,871.8** | 0.7238 (49.53 dB) | **0.7059 (49.64 dB)** |
| **`ball.mp4`** | 104,443 B | 78,601 B (24.7%) | **55,942 B (46.4%)** | 47.5 / 440.5 | **101.8 / 555.8** | 0.8971 (48.60 dB) | **0.8547 (48.81 dB)** |
| **`countdown.mp4`** | 1,555,782 B | 1,433,524 B (7.9%) | **971,255 B (37.6%)** | 17.2 / 269.2 | **57.9 / 442.4** | 3.5813 (42.59 dB) | **3.2860 (42.96 dB)** |
| **Total Corpus** | **3,178,115 B** | **1,532,731 B (51.8%)** | **1,043,718 B (67.2%)** | — | — | **0.6914 (49.73 dB)** | **0.6364 (50.09 dB)** |
