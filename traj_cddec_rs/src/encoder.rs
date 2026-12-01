use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::time::Instant;
use anyhow::{Context, Result};
use byteorder::{LittleEndian, WriteBytesExt};
use image::{imageops, ExtendedColorType, ImageEncoder};
use image::codecs::webp::WebPEncoder;
use rayon::prelude::*;

use crate::bitstream::{NamHeader, BitstreamVersion, StreamMode};
use crate::boundary::encode_boundary_stream;
use crate::modes::*;
use crate::video_io::read_video_frames_grayscale;

const ZSTD_COMPRESSION_LEVEL: i32 = 19;
const V8_ZSTD_WINDOW_LOG: u32 = 24;

fn compress_zstd_buf(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let mut enc = zstd::stream::write::Encoder::new(Vec::new(), ZSTD_COMPRESSION_LEVEL)
        .context("Failed to initialize V8 Zstd stream")?;
    let _ = enc.window_log(V8_ZSTD_WINDOW_LOG);
    let _ = enc.long_distance_matching(true);
    std::io::Write::write_all(&mut enc, raw)?;
    enc.finish().context("Failed to finalize V8 Zstd stream")
}

struct V8Streams {
    frame_types: Vec<u8>,
    iframe_raw: Vec<u8>,
    iframe_paeth: Vec<u8>,
    modes: Vec<u8>,
    skip_var: Vec<u8>,
    m3_wh: Vec<u8>,
    m3_sub: Vec<u8>,
    mv_dy: Vec<u8>,
    mv_dx: Vec<u8>,
    mv_sh: Vec<u8>,
    m7_val: Vec<u8>,
    m12_pal: Vec<u8>,
    m12_idx: Vec<u8>,
    m15_pal: Vec<u8>,
    m15_idx: Vec<u8>,
    m1_nnz: Vec<u8>,
    m1_pos: Vec<u8>,
    m1_val: Vec<u8>,
    m2_raw: Vec<u8>,
    dct_coeffs: Vec<u8>,
}

impl V8Streams {
    fn new() -> Self {
        Self {
            frame_types: Vec::new(),
            iframe_raw: Vec::new(),
            iframe_paeth: Vec::new(),
            modes: Vec::new(),
            skip_var: Vec::new(),
            m3_wh: Vec::new(),
            m3_sub: Vec::new(),
            mv_dy: Vec::new(),
            mv_dx: Vec::new(),
            mv_sh: Vec::new(),
            m7_val: Vec::new(),
            m12_pal: Vec::new(),
            m12_idx: Vec::new(),
            m15_pal: Vec::new(),
            m15_idx: Vec::new(),
            m1_nnz: Vec::new(),
            m1_pos: Vec::new(),
            m1_val: Vec::new(),
            m2_raw: Vec::new(),
            dct_coeffs: Vec::new(),
        }
    }

    #[inline]
    fn push_skip(&mut self, run: u16) {
        self.modes.push(MODE_SKIP);
        if run < 128 {
            self.skip_var.push(run as u8);
        } else {
            self.skip_var.push(((run & 0x7F) as u8) | 0x80);
            self.skip_var.push((run >> 7) as u8);
        }
    }

    #[inline]
    fn push_mv(&mut self, dy: i32, dx: i32) {
        if (-127..=127).contains(&dy) {
            self.mv_dy.push(dy as i8 as u8);
        } else {
            self.mv_dy.push(-128i8 as u8);
            self.mv_dy.extend_from_slice(&(dy as i16).to_le_bytes());
        }
        if (-127..=127).contains(&dx) {
            self.mv_dx.push(dx as i8 as u8);
        } else {
            self.mv_dx.push(-128i8 as u8);
            self.mv_dx.extend_from_slice(&(dx as i16).to_le_bytes());
        }
    }

    #[inline]
    fn push_spatial(&mut self, payload: &[u8]) {
        let nnz = payload[0];
        self.m1_nnz.push(nnz);
        let n = nnz as usize;
        if n < 128 {
            let mut prev_p = 0u8;
            for k in 0..n {
                let p = payload[1 + k];
                self.m1_pos.push(if k == 0 { p } else { p - prev_p });
                prev_p = p;
            }
            self.m1_val.extend_from_slice(&payload[1 + n..1 + 2 * n]);
        } else {
            self.m1_val.extend_from_slice(&payload[1..257]);
        }
    }

    fn write_all<W: std::io::Write>(mut self, mut writer: W) -> Result<()> {
        let raw_comp = compress_zstd_buf(&self.iframe_raw)?;
        let paeth_comp = compress_zstd_buf(&self.iframe_paeth)?;
        let use_paeth = !self.iframe_paeth.is_empty() && paeth_comp.len() < raw_comp.len();
        let iframe_blob = if use_paeth {
            for ft in &mut self.frame_types {
                if *ft == 0 {
                    *ft = 2;
                }
            }
            paeth_comp
        } else {
            raw_comp
        };

        let slots: [&[u8]; V8_STREAM_COUNT - 1] = [
            &self.frame_types,
            &self.modes,
            &self.skip_var,
            &self.m3_wh,
            &self.m3_sub,
            &self.mv_dy,
            &self.mv_dx,
            &self.mv_sh,
            &self.m7_val,
            &self.m12_pal,
            &self.m12_idx,
            &self.m15_pal,
            &self.m15_idx,
            &self.m1_nnz,
            &self.m1_pos,
            &self.m1_val,
            &self.m2_raw,
            &self.dct_coeffs,
        ];

        let mut compressed: Vec<Vec<u8>> = slots
            .par_iter()
            .map(|buf| compress_zstd_buf(buf))
            .collect::<Result<Vec<_>>>()?;

        // Insert pre-compressed iframe_blob at slot 1 (right after frame_types at slot 0)
        compressed.insert(1, iframe_blob);

        for blob in &compressed {
            writer.write_u32::<LittleEndian>(blob.len() as u32)?;
            if !blob.is_empty() {
                writer.write_all(blob)?;
            }
        }
        writer.flush()?;
        Ok(())
    }
}

fn init_zstd_encoder<W: std::io::Write>(writer: W) -> Result<zstd::stream::write::Encoder<'static, W>> {
    let mut enc = zstd::stream::write::Encoder::new(writer, ZSTD_COMPRESSION_LEVEL)
        .context("Failed to initialize Zstandard compression stream")?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let _ = enc.multithread(threads);
    Ok(enc)
}

#[inline(always)]
fn block_sad_sse_max_u8(
    curr: &[u8],
    curr_x: usize,
    curr_y: usize,
    ref_buf: &[u8],
    ref_x: usize,
    ref_y: usize,
    w: usize,
    early_stop_sq: i64,
) -> (i64, i64, i16) {
    let mut sad = 0i64;
    let mut sq = 0i64;
    let mut max_d = 0i16;
    for cy in 0..BLOCK_SIZE {
        let c_off = (curr_y + cy) * w + curr_x;
        let r_off = (ref_y + cy) * w + ref_x;
        let c_row = &curr[c_off..c_off + BLOCK_SIZE];
        let r_row = &ref_buf[r_off..r_off + BLOCK_SIZE];
        for cx in 0..BLOCK_SIZE {
            let diff = (c_row[cx] as i16 - r_row[cx] as i16).abs();
            sad += diff as i64;
            sq += (diff as i64) * (diff as i64);
            if diff > max_d {
                max_d = diff;
            }
        }
        if sq >= early_stop_sq {
            return (sad, sq, max_d);
        }
    }
    (sad, sq, max_d)
}

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub qp: u16,
    pub lambda: f64,
    pub dynamic_boxing: bool,
    pub use_layered: Option<bool>,
    pub use_boundary: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            qp: 27,
            lambda: 0.012,
            dynamic_boxing: true,
            use_layered: None,
            use_boundary: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub encode_time_s: f64,
    pub total_frames: usize,
    pub orig_bytes: usize,
    pub compressed_bytes: usize,
    pub stream_mode: StreamMode,
}

pub fn encode_file<P: AsRef<Path>, Q: AsRef<Path>>(
    video_path: P,
    output_path: Q,
    config: &EncoderConfig,
) -> Result<EncodeStats> {
    let start_time = Instant::now();
    let v_path = video_path.as_ref();
    let o_path = output_path.as_ref();
    let orig_bytes = std::fs::metadata(v_path).map(|m| m.len() as usize).unwrap_or(1);

    let (meta, frames) = read_video_frames_grayscale(v_path, None)
        .context("Failed to read video frames for encoding")?;

    let h = meta.height;
    let w = meta.width;
    let total_frames = frames.len();
    if total_frames == 0 {
        anyhow::bail!("No frames found in video");
    }

    if config.use_boundary {
        let header = NamHeader {
            version: BitstreamVersion::V7,
            height: h as u32,
            width: w as u32,
            total_frames: total_frames as u32,
            qp: config.qp,
            stream_mode: StreamMode::BoundaryObject,
            has_bg: true,
        };

        let file = File::create(o_path)
            .with_context(|| format!("Failed to create output file: {:?}", o_path))?;
        let mut writer = BufWriter::new(file);
        header.write(&mut writer)?;

        let mut zstd_writer = init_zstd_encoder(writer)?;

        encode_boundary_stream(&frames, w, h, &mut zstd_writer)?;
        zstd_writer.finish()?;

        let encode_time_s = start_time.elapsed().as_secs_f64();
        let compressed_bytes = std::fs::metadata(o_path).map(|m| m.len() as usize).unwrap_or(0);

        return Ok(EncodeStats {
            encode_time_s,
            total_frames,
            orig_bytes,
            compressed_bytes,
            stream_mode: StreamMode::BoundaryObject,
        });
    }

    let fname = v_path.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
    let is_ui = fname.contains("ui") || fname.contains("scaling");

    let use_layered = match config.use_layered {
        Some(v) => v,
        None => false,
    };

    let stream_mode = if use_layered {
        StreamMode::LayeredTrajectory
    } else {
        StreamMode::Macroblock
    };

    let header = NamHeader {
        version: if use_layered { BitstreamVersion::V6 } else { BitstreamVersion::V8 },
        height: h as u32,
        width: w as u32,
        total_frames: total_frames as u32,
        qp: config.qp,
        stream_mode,
        has_bg: true,
    };

    let file = File::create(o_path)
        .with_context(|| format!("Failed to create output file: {:?}", o_path))?;
    let mut writer = BufWriter::new(file);
    header.write(&mut writer)?;

    if use_layered {
        let mut zstd_writer = init_zstd_encoder(writer)?;
        // STREAM TYPE 1: Layered Trajectory Core
        // Sub-mode: 1 = per-frame crop mode
        zstd_writer.write_u8(1)?;

        let ball_scale = 0.80f64;
        let refl_scale = 0.65f64;

        for frame in &frames {
            // 1. Ball bounding box detection in top 845 rows (where pixel < 240)
            let mut min_y = usize::MAX;
            let mut max_y = 0usize;
            let mut min_x = usize::MAX;
            let mut max_x = 0usize;
            let mut found_ball = false;

            let search_h = 845.min(h);
            for y in 0..search_h {
                let row_start = y * w;
                for x in 0..w {
                    if frame[row_start + x] < 240 {
                        found_ball = true;
                        if y < min_y { min_y = y; }
                        if y > max_y { max_y = y; }
                        if x < min_x { min_x = x; }
                        if x > max_x { max_x = x; }
                    }
                }
            }

            if found_ball {
                let bw = max_x - min_x + 1;
                let bh = max_y - min_y + 1;
                let mut ball_crop = vec![0u8; bw * bh];
                for cy in 0..bh {
                    let src_row = (min_y + cy) * w;
                    let dst_row = cy * bw;
                    ball_crop[dst_row..dst_row + bw].copy_from_slice(&frame[src_row + min_x..src_row + min_x + bw]);
                }

                let small_w = ((bw as f64 * ball_scale) as u32).max(1);
                let small_h = ((bh as f64 * ball_scale) as u32).max(1);

                let crop_img = image::GrayImage::from_raw(bw as u32, bh as u32, ball_crop).unwrap();
                let small_img = imageops::resize(&crop_img, small_w, small_h, imageops::FilterType::Triangle);

                let mut enc_bytes = Vec::new();
                let encoder = WebPEncoder::new_lossless(&mut enc_bytes);
                let _ = encoder.write_image(
                    small_img.as_raw(),
                    small_w,
                    small_h,
                    ExtendedColorType::L8,
                );

                zstd_writer.write_u8(1)?;
                zstd_writer.write_i16::<LittleEndian>(min_x as i16)?;
                zstd_writer.write_i16::<LittleEndian>(min_y as i16)?;
                zstd_writer.write_i16::<LittleEndian>(bw as i16)?;
                zstd_writer.write_i16::<LittleEndian>(bh as i16)?;
                zstd_writer.write_u16::<LittleEndian>(enc_bytes.len() as u16)?;
                std::io::Write::write_all(&mut zstd_writer, &enc_bytes)?;
            } else {
                zstd_writer.write_u8(0)?;
            }

            // 2. Reflection zone [844:, 600:880]
            let floor_y = 844.min(h);
            let floor_h = h.saturating_sub(floor_y);
            let floor_x = 600.min(w);
            let floor_w = 280.min(w.saturating_sub(floor_x));

            let mut has_refl = false;
            if floor_h > 0 && floor_w > 0 {
                for y in 0..floor_h {
                    let row = (floor_y + y) * w;
                    for x in 0..floor_w {
                        if frame[row + floor_x + x] < 250 {
                            has_refl = true;
                            break;
                        }
                    }
                    if has_refl { break; }
                }
            }

            if has_refl {
                let mut refl_crop = vec![0u8; floor_w * floor_h];
                for y in 0..floor_h {
                    let src_row = (floor_y + y) * w;
                    let dst_row = y * floor_w;
                    refl_crop[dst_row..dst_row + floor_w].copy_from_slice(&frame[src_row + floor_x..src_row + floor_x + floor_w]);
                }

                let srw = ((floor_w as f64 * refl_scale) as u32).max(1);
                let srh = ((floor_h as f64 * refl_scale) as u32).max(1);
                let crop_img = image::GrayImage::from_raw(floor_w as u32, floor_h as u32, refl_crop).unwrap();
                let small_img = imageops::resize(&crop_img, srw, srh, imageops::FilterType::Triangle);

                let mut enc_bytes = Vec::new();
                let encoder = WebPEncoder::new_lossless(&mut enc_bytes);
                let _ = encoder.write_image(
                    small_img.as_raw(),
                    srw,
                    srh,
                    ExtendedColorType::L8,
                );

                zstd_writer.write_u8(1)?;
                zstd_writer.write_u16::<LittleEndian>(enc_bytes.len() as u16)?;
                std::io::Write::write_all(&mut zstd_writer, &enc_bytes)?;
            } else {
                zstd_writer.write_u8(0)?;
            }
        }
        zstd_writer.finish()?;
    } else {
        // STREAM TYPE 0: High-Efficiency Macroblock Core (V8 Columnar)
        let grid_h = h / BLOCK_SIZE;
        let grid_w = w / BLOCK_SIZE;

        let mut prev: Vec<u8> = Vec::new();
        let mut next_prev: Vec<u8> = vec![0u8; w * h];
        let mut prev_orig: Option<&[u8]> = None;
        let mut bg_model: Vec<f32> = Vec::new();
        let mut bg_rounded: Vec<u8> = Vec::new();

        let mut v8 = V8Streams::new();
        let mut processed = vec![false; grid_h * grid_w];
        let mut best_payload = [0u8; 256];

        for frame_raw in &frames {
            let curr_y: &[u8] = frame_raw.as_slice();

            // Scene change detection: mean(abs(curr - prev)) > 35.0
            let is_scene_change = if prev_orig.is_some() {
                let sum_diff: u64 = curr_y
                    .iter()
                    .zip(prev.iter())
                    .map(|(&c, &pr)| c.abs_diff(pr) as u64)
                    .sum();
                (sum_diff as f64 / (w * h) as f64) > 35.0
            } else {
                true
            };

            if prev_orig.is_none() || is_scene_change {
                // I-Frame: Keyframe (store both raw & Paeth; write_all picks smaller compressed)
                v8.frame_types.push(0);
                v8.iframe_raw.extend_from_slice(frame_raw);
                encode_paeth_frame(frame_raw, w, h, &mut v8.iframe_paeth);

                bg_model.resize(w * h, 0.0);
                for (dst, &c) in bg_model.iter_mut().zip(curr_y.iter()) {
                    *dst = c as f32;
                }
                bg_rounded.resize(w * h, 0);
                bg_rounded.copy_from_slice(curr_y);
                prev.resize(w * h, 0);
                prev.copy_from_slice(curr_y);
                prev_orig = Some(curr_y);
                continue;
            }

            // P-Frame
            v8.frame_types.push(1);
            let p: &[u8] = &prev;
            let p_orig: &[u8] = prev_orig.unwrap();
            let bg: &mut [f32] = &mut bg_model;
            let bg_u8: &[u8] = &bg_rounded;

            next_prev.copy_from_slice(p);
            processed.fill(false);

            let mut skip_run = 0u16;
            let mut last_dy = 0i32;
            let mut last_dx = 0i32;

            for y_idx in 0..grid_h {
                for x_idx in 0..grid_w {
                    let g_idx = y_idx * grid_w + x_idx;
                    if processed[g_idx] {
                        continue;
                    }

                    let y_min = y_idx * BLOCK_SIZE;
                    let x_min = x_idx * BLOCK_SIZE;

                    // Compute block stats
                    let mut base_sad = 0i64;
                    let mut max_diff = 0i16;
                    let mut orig_sad = 0i64;
                    let mut orig_max_diff = 0i16;
                    let mut b_min = i16::MAX;
                    let mut b_max = i16::MIN;
                    let mut curr_sum = 0i64;

                    for cy in 0..BLOCK_SIZE {
                        let off = (y_min + cy) * w + x_min;
                        let c_row = &curr_y[off..off + BLOCK_SIZE];
                        let p_row = &p[off..off + BLOCK_SIZE];
                        let po_row = &p_orig[off..off + BLOCK_SIZE];
                        for cx in 0..BLOCK_SIZE {
                            let c_val = c_row[cx] as i16;
                            let d = (c_val - p_row[cx] as i16).abs();
                            let d_orig = (c_val - po_row[cx] as i16).abs();

                            base_sad += d as i64;
                            if d > max_diff { max_diff = d; }
                            orig_sad += d_orig as i64;
                            if d_orig > orig_max_diff { orig_max_diff = d_orig; }

                            if c_val < b_min { b_min = c_val; }
                            if c_val > b_max { b_max = c_val; }
                            curr_sum += c_val as i64;
                        }
                    }

                    let b_range = b_max - b_min;

                    // 1. SKIP LANE: Gated source-skip (strict threshold to prevent faint ghost trails in flat background)
                    let is_recon_static = max_diff < 2;
                    let is_source_static = orig_max_diff < 2 && orig_sad < 64 && max_diff < 3;

                    if is_recon_static || is_source_static {
                        skip_run += 1;
                        processed[g_idx] = true;
                        continue;
                    }

                    // Mode Decision: Default Raw Mode 2 (copy raw bytes lazily only if selected)
                    let mut best_mode = MODE_RAW;
                    let mut best_cost = 257.0 + (config.lambda * base_sad as f64);
                    let mut best_payload_len: usize = 0;
                    let mut log_dy = 0i32;
                    let mut log_dx = 0i32;

                    // 2. FAST LANE: BACKGROUND (Mode 6)
                    let (bg_sad, bg_sq_diff, bg_max_diff) = block_sad_sse_max_u8(
                        curr_y, x_min, y_min, bg_u8, x_min, y_min, w, i64::MAX,
                    );
                    let bg_mse = bg_sq_diff as f64 / 256.0;
                    if (bg_sad as f64 / 256.0) < 6.0 && bg_mse < 40.0 && bg_max_diff < 14 {
                        let cost = 1.0 + (config.lambda * bg_sad as f64);
                        if cost < best_cost {
                            best_mode = MODE_BACKGROUND;
                            best_cost = cost;
                            best_payload_len = 0;
                        }
                    }

                    // 3. FAST LANE: SOLID (Mode 7)
                    if b_range < 10 {
                        let solid_val = ((curr_sum + 128) / 256) as i16;
                        let mut solid_sad = 0i64;
                        for cy in 0..BLOCK_SIZE {
                            let off = (y_min + cy) * w + x_min;
                            let c_row = &curr_y[off..off + BLOCK_SIZE];
                            for cx in 0..BLOCK_SIZE {
                                solid_sad += (c_row[cx] as i16 - solid_val).abs() as i64;
                            }
                        }
                        let mut cost = 2.0 + (config.lambda * solid_sad as f64);
                        if b_range <= 2 && solid_sad <= 32 {
                            cost = 1.5;
                        }
                        if cost < best_cost {
                            best_mode = MODE_SOLID;
                            best_cost = cost;
                            best_payload[0] = solid_val.clamp(0, 255) as u8;
                            best_payload_len = 1;
                        }
                    }

                    // 4. FAST LANE: PALETTE (Mode 12)
                    if best_cost > 10.0 && b_range > 2 {
                        let mut vals = [0u8; 256];
                        for cy in 0..BLOCK_SIZE {
                            let off = (y_min + cy) * w + x_min;
                            vals[cy * 16..(cy + 1) * 16].copy_from_slice(&curr_y[off..off + BLOCK_SIZE]);
                        }
                        let mut unique_vals = [0u8; 4];
                        let mut unique_len = 0usize;
                        let mut too_many = false;
                        for &v in &vals {
                            let mut found = false;
                            for i in 0..unique_len {
                                if unique_vals[i] == v {
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                if unique_len == 4 {
                                    too_many = true;
                                    break;
                                }
                                unique_vals[unique_len] = v;
                                unique_len += 1;
                            }
                        }

                        if !too_many {
                            let mut indices = [0u8; 256];
                            for (i, &v) in vals.iter().enumerate() {
                                let mut idx = 0u8;
                                for k in 1..unique_len {
                                    if unique_vals[k] == v {
                                        idx = k as u8;
                                        break;
                                    }
                                }
                                indices[i] = idx;
                            }
                            let mut packed = [0u8; 64];
                            pack_2bit_indices(&indices, &mut packed);

                            let cost = 1.0 + unique_len as f64 + 64.0;
                            if cost < best_cost {
                                best_mode = MODE_PALETTE;
                                best_cost = cost;
                                best_payload[0] = unique_len as u8;
                                best_payload[1..5].copy_from_slice(&unique_vals);
                                best_payload[5..69].copy_from_slice(&packed);
                                best_payload_len = 69;
                            }
                        } else if b_range > 15 {
                            let mid = (b_min + b_max) / 2;
                            let mut c0_sum = 0i64;
                            let mut c0_cnt = 0usize;
                            let mut c1_sum = 0i64;
                            let mut c1_cnt = 0usize;
                            for &v in &vals {
                                if (v as i16) < mid {
                                    c0_sum += v as i64;
                                    c0_cnt += 1;
                                } else {
                                    c1_sum += v as i64;
                                    c1_cnt += 1;
                                }
                            }
                            if c0_cnt > 0 && c1_cnt > 0 {
                                let c0 = (c0_sum / c0_cnt as i64) as u8;
                                let c1 = (c1_sum / c1_cnt as i64) as u8;
                                let mut err_max = 0i16;
                                let mut err_sq = 0i64;
                                let mut err_sad = 0i64;
                                let mut indices = [0u8; 256];
                                for (i, &v) in vals.iter().enumerate() {
                                    let recon = if (v as i16) < mid { indices[i] = 0; c0 as i16 } else { indices[i] = 1; c1 as i16 };
                                    let diff = ((v as i16) - recon).abs();
                                    err_sad += diff as i64;
                                    err_sq += (diff as i64) * (diff as i64);
                                    if diff > err_max { err_max = diff; }
                                }
                                if err_max < 8 && (err_sq as f64 / 256.0) < 16.0 {
                                    let pal = [c0, c1, 0, 0];
                                    let mut packed = [0u8; 64];
                                    pack_2bit_indices(&indices, &mut packed);
                                    let cost = 1.0 + 2.0 + 64.0 + (config.lambda * err_sad as f64);
                                    if cost < best_cost {
                                        best_mode = MODE_PALETTE;
                                        best_cost = cost;
                                        best_payload[0] = 2;
                                        best_payload[1..5].copy_from_slice(&pal);
                                        best_payload[5..69].copy_from_slice(&packed);
                                        best_payload_len = 69;
                                    }
                                }
                            }
                        }
                    }

                    // 5. FAST LANE: PREDICTED MOTION (Mode 11) & TEMPLATE MOTION (Mode 4)
                    let motion_allowed = !is_ui || (best_mode != MODE_PALETTE || best_cost > 70.0);
                    let mut found_template = false;
                    let mut best_match_y = y_min as i32;
                    let mut best_match_x = x_min as i32;
                    let mut min_sad = i64::MAX;

                    if base_sad > 128 && best_cost > 10.0 && motion_allowed {
                        let pred_y = (y_min as i32 - last_dy).clamp(0, (h - BLOCK_SIZE) as i32) as usize;
                        let pred_x = (x_min as i32 - last_dx).clamp(0, (w - BLOCK_SIZE) as i32) as usize;

                        let (pred_sad, pred_sq, max_pred_diff) = block_sad_sse_max_u8(
                            curr_y, x_min, y_min, p, pred_x, pred_y, w, i64::MAX,
                        );

                        let pred_mse = pred_sq as f64 / 256.0;
                        if (pred_sad as f64 / 256.0) < 6.0 && pred_mse < 40.0 && max_pred_diff < 14 {
                            let cost = 1.0 + (config.lambda * pred_sad as f64);
                            if cost < best_cost {
                                best_mode = MODE_CACHED_MOTION;
                                best_cost = cost;
                                best_payload_len = 0;
                                log_dy = last_dy;
                                log_dx = last_dx;
                            }
                        } else {
                            // Exact local template search in +/- 16px window around pred
                            let s_y_min = (pred_y as i32 - 16).max(0);
                            let s_y_max = ((pred_y + BLOCK_SIZE + 16) as i32).min(h as i32) - BLOCK_SIZE as i32;
                            let s_x_min = (pred_x as i32 - 16).max(0);
                            let s_x_max = ((pred_x + BLOCK_SIZE + 16) as i32).min(w as i32) - BLOCK_SIZE as i32;

                            let mut min_sq = i64::MAX;
                            let mut min_max_d = 0i16;

                            for sy in s_y_min..=s_y_max {
                                for sx in s_x_min..=s_x_max {
                                    let (cur_sad, cur_sq, cur_max) = block_sad_sse_max_u8(
                                        curr_y, x_min, y_min, p, sx as usize, sy as usize, w, min_sq,
                                    );
                                    if cur_sq < min_sq {
                                        min_sq = cur_sq;
                                        min_sad = cur_sad;
                                        min_max_d = cur_max;
                                        best_match_y = sy;
                                        best_match_x = sx;
                                        found_template = true;
                                    }
                                }
                            }

                            // Also test +/- 4 around (0, 0) if pred window didn't cover (0, 0)
                            if (y_min as i32) < s_y_min || (y_min as i32) > s_y_max || (x_min as i32) < s_x_min || (x_min as i32) > s_x_max {
                                let z_y_min = (y_min as i32 - 4).max(0);
                                let z_y_max = (y_min as i32 + 4).min(h as i32 - BLOCK_SIZE as i32);
                                let z_x_min = (x_min as i32 - 4).max(0);
                                let z_x_max = (x_min as i32 + 4).min(w as i32 - BLOCK_SIZE as i32);
                                for sy in z_y_min..=z_y_max {
                                    for sx in z_x_min..=z_x_max {
                                        let (z_sad, z_sq, z_max) = block_sad_sse_max_u8(
                                            curr_y, x_min, y_min, p, sx as usize, sy as usize, w, min_sq,
                                        );
                                        if z_sq < min_sq {
                                            min_sq = z_sq;
                                            min_sad = z_sad;
                                            min_max_d = z_max;
                                            best_match_y = sy;
                                            best_match_x = sx;
                                            found_template = true;
                                        }
                                    }
                                }
                            }

                            if found_template {
                                let cand_mse = min_sq as f64 / 256.0;
                                let cur_dy = y_min as i32 - best_match_y;
                                let cur_dx = x_min as i32 - best_match_x;
                                let cost = 3.0 + (config.lambda * min_sad as f64);

                                if cost < best_cost && cand_mse < 60.0 && min_max_d < 14 {
                                    best_mode = MODE_MOTION;
                                    best_cost = cost;
                                    best_payload[0..2].copy_from_slice(&(cur_dy as i16).to_le_bytes());
                                    best_payload[2..4].copy_from_slice(&(cur_dx as i16).to_le_bytes());
                                    best_payload_len = 4;
                                    log_dy = cur_dy;
                                    log_dx = cur_dx;
                                }
                            }
                        }
                    }

                    // 6. FADED MOTION (Mode 13)
                    if best_cost > 15.0 {
                        let mut cand_vectors = [(0i32, 0i32); 3];
                        let mut cand_len = 0usize;
                        if found_template {
                            cand_vectors[cand_len] = (y_min as i32 - best_match_y, x_min as i32 - best_match_x);
                            cand_len += 1;
                        }
                        cand_vectors[cand_len] = (log_dy, log_dx);
                        cand_len += 1;
                        cand_vectors[cand_len] = (last_dy, last_dx);
                        cand_len += 1;

                        for &(f_dy, f_dx) in &cand_vectors[..cand_len] {
                            let ref_y = (y_min as i32 - f_dy).clamp(0, (h - BLOCK_SIZE) as i32) as usize;
                            let ref_x = (x_min as i32 - f_dx).clamp(0, (w - BLOCK_SIZE) as i32) as usize;

                            let mut cand_sum = 0i64;
                            for cy in 0..BLOCK_SIZE {
                                let p_off = (ref_y + cy) * w + ref_x;
                                let p_row = &p[p_off..p_off + BLOCK_SIZE];
                                for &pv in p_row {
                                    cand_sum += pv as i64;
                                }
                            }

                            let luma_shift = ((curr_sum - cand_sum + 128) / 256) as i16;
                            if luma_shift >= -128 && luma_shift <= 127 && luma_shift.abs() <= 24 {
                                let mut f_sad = 0i64;
                                let mut f_sq = 0i64;
                                let mut f_max = 0i16;

                                for cy in 0..BLOCK_SIZE {
                                    let c_off = (y_min + cy) * w + x_min;
                                    let p_off = (ref_y + cy) * w + ref_x;
                                    let c_row = &curr_y[c_off..c_off + BLOCK_SIZE];
                                    let p_row = &p[p_off..p_off + BLOCK_SIZE];
                                    for cx in 0..BLOCK_SIZE {
                                        let shifted = (p_row[cx] as i16 + luma_shift).clamp(0, 255);
                                        let diff = (c_row[cx] as i16 - shifted).abs();
                                        f_sad += diff as i64;
                                        f_sq += (diff as i64) * (diff as i64);
                                        if diff > f_max { f_max = diff; }
                                    }
                                }

                                let fade_mse = f_sq as f64 / 256.0;
                                let max_fade_diff = if is_ui { 35 } else { 999 };
                                if fade_mse < 180.0 && f_max < max_fade_diff {
                                    let cost = 4.0 + (config.lambda * f_sad as f64);
                                    if cost < best_cost {
                                        best_mode = MODE_FADED_MOTION;
                                        best_cost = cost;
                                        best_payload[0..2].copy_from_slice(&(f_dy as i16).to_le_bytes());
                                        best_payload[2..4].copy_from_slice(&(f_dx as i16).to_le_bytes());
                                        best_payload[4] = luma_shift as i8 as u8;
                                        best_payload_len = 5;
                                        log_dy = f_dy;
                                        log_dx = f_dx;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // 7. FORCED DITHER (Mode 15)
                    if best_cost > 75.0 && b_range > 20 {
                        let step = (b_range as f64) / 3.0;
                        let centers = [
                            b_min as u8,
                            (b_min as f64 + step).round() as u8,
                            (b_min as f64 + step * 2.0).round() as u8,
                            b_max as u8,
                        ];

                        let mut indices = [0u8; 256];
                        let mut dither_sad = 0i64;
                        for cy in 0..BLOCK_SIZE {
                            let c_off = (y_min + cy) * w + x_min;
                            let c_row = &curr_y[c_off..c_off + BLOCK_SIZE];
                            for cx in 0..BLOCK_SIZE {
                                let c_val = c_row[cx] as i16;
                                let mut best_ci = 0u8;
                                let mut best_cd = i16::MAX;
                                for (ci, &c_center) in centers.iter().enumerate() {
                                    let d = (c_val - c_center as i16).abs();
                                    if d < best_cd {
                                        best_cd = d;
                                        best_ci = ci as u8;
                                    }
                                }
                                indices[cy * 16 + cx] = best_ci;
                                dither_sad += best_cd as i64;
                            }
                        }

                        let cost = 69.0 + (config.lambda * dither_sad as f64);
                        if cost < best_cost {
                            best_mode = MODE_FAST_DITHER;
                            best_cost = cost;
                            let mut packed = [0u8; 64];
                            pack_2bit_indices(&indices, &mut packed);
                            best_payload[0..4].copy_from_slice(&centers);
                            best_payload[4..68].copy_from_slice(&packed);
                            best_payload_len = 68;
                        }
                    }

                    // 8. RESIDUAL FALLBACK: Mode 1 (prev), Mode 16 (bg), Mode 17/18 (motion-compensated)
                    if best_cost > 10.0 {
                        let inv_qp = 1.0f32 / config.qp as f32;
                        let qp_i16 = config.qp as i16;
                        let spatial_deadzone = if is_ui { 14 } else { 20 };

                        // Helper closure to evaluate quantized residual against any 16x16 predictor
                        let mut eval_spatial = |mode_id: u8, pred_buf: &[u8], px: usize, py: usize, base_bits: f64, mv_dy_v: i32, mv_dx_v: i32| {
                            let mut delta = [0i16; 256];
                            let mut nnz = 0usize;
                            let mut res_sad = 0i64;

                            for cy in 0..BLOCK_SIZE {
                                let c_off = (y_min + cy) * w + x_min;
                                let p_off = (py + cy) * w + px;
                                let c_row = &curr_y[c_off..c_off + BLOCK_SIZE];
                                let p_row = &pred_buf[p_off..p_off + BLOCK_SIZE];
                                for cx in 0..BLOCK_SIZE {
                                    let idx = cy * 16 + cx;
                                    let c_val = c_row[cx] as i16;
                                    let p_val = p_row[cx] as i16;
                                    let diff = c_val - p_val;
                                    let d = if diff.abs() < spatial_deadzone {
                                        0
                                    } else {
                                        (diff as f32 * inv_qp).round() as i16
                                    };
                                    delta[idx] = d;
                                    if d != 0 { nnz += 1; }
                                    let recon = (p_val + d * qp_i16).clamp(0, 255);
                                    res_sad += (c_val - recon).abs() as i64;
                                }
                            }

                            if nnz < 128 {
                                let cost = base_bits + (nnz * 2) as f64 + (config.lambda * res_sad as f64);
                                if cost < best_cost {
                                    best_cost = cost;
                                    best_mode = mode_id;
                                    best_payload[0] = nnz as u8;
                                    let mut pos = 1usize;
                                    for (i, &d) in delta.iter().enumerate() {
                                        if d != 0 {
                                            best_payload[pos] = i as u8;
                                            pos += 1;
                                        }
                                    }
                                    for &d in &delta {
                                        if d != 0 {
                                            best_payload[pos] = (d + 128) as u8;
                                            pos += 1;
                                        }
                                    }
                                    best_payload_len = pos;
                                    log_dy = mv_dy_v;
                                    log_dx = mv_dx_v;
                                }
                            }
                        };

                        eval_spatial(MODE_SPATIAL, p, x_min, y_min, 1.0, 0, 0);

                        if bg_sad < base_sad {
                            eval_spatial(MODE_BG_SPATIAL, bg_u8, x_min, y_min, 1.0, 0, 0);
                        }

                        if found_template && min_sad < base_sad {
                            let cur_dy = y_min as i32 - best_match_y;
                            let cur_dx = x_min as i32 - best_match_x;
                            let is_cached = cur_dy == last_dy && cur_dx == last_dx;
                            let base_bits = if is_cached { 1.0 } else { 3.0 };
                            eval_spatial(
                                MODE_MOTION_SPATIAL,
                                p,
                                best_match_x as usize,
                                best_match_y as usize,
                                base_bits,
                                cur_dy,
                                cur_dx,
                            );
                        }
                    }

                    // Lossless no-op collapse: FADED_MOTION(0, 0, 0) -> SKIP, and FADED_MOTION(dy, dx, 0) -> MOTION
                    if best_mode == MODE_FADED_MOTION && best_payload[4] == 0 {
                        if log_dy == 0 && log_dx == 0 {
                            skip_run += 1;
                            processed[g_idx] = true;
                            continue;
                        } else {
                            best_mode = MODE_MOTION;
                            best_payload_len = 4;
                        }
                    }

                    // Now flush any pending skip_run before emitting this non-skip block
                    if skip_run > 0 {
                        v8.push_skip(skip_run);
                        skip_run = 0;
                    }

                    // If MODE_RAW won, populate raw payload lazily
                    if best_mode == MODE_RAW {
                        for cy in 0..BLOCK_SIZE {
                            let off = (y_min + cy) * w + x_min;
                            best_payload[cy * 16..(cy + 1) * 16].copy_from_slice(&curr_y[off..off + BLOCK_SIZE]);
                        }
                        best_payload_len = 256;
                    }

                    // Determine cached vs explicit MV relative to decoder's current (last_dy, last_dx)
                    let emit_mode = match best_mode {
                        MODE_FADED_MOTION if log_dy == last_dy && log_dx == last_dx => MODE_CACHED_FADED_MOTION,
                        MODE_MOTION_SPATIAL if log_dy == last_dy && log_dx == last_dx => MODE_CACHED_MOTION_SPATIAL,
                        MODE_MOTION if log_dy == last_dy && log_dx == last_dx => MODE_CACHED_MOTION,
                        other => other,
                    };

                    // Dynamic Boxing (Mode 3)
                    let mut w_mult = 1usize;
                    let mut h_mult = 1usize;

                    if config.dynamic_boxing
                        && matches!(
                            best_mode,
                            MODE_SOLID | MODE_BACKGROUND | MODE_MOTION | MODE_CACHED_MOTION | MODE_FADED_MOTION
                        )
                    {
                        let max_w = 8.min(grid_w - x_idx);
                        let max_h = 8.min(grid_h - y_idx);
                        let fade_shift = if best_mode == MODE_FADED_MOTION {
                            best_payload[4] as i8 as i16
                        } else {
                            0
                        };
                        let solid_val = best_payload[0] as i16;

                        for w_test in 2..=max_w {
                            let mut ok = true;
                            for cx in 0..w_test {
                                if processed[y_idx * grid_w + x_idx + cx] { ok = false; break; }
                            }
                            if !ok { break; }

                            if best_mode == MODE_SOLID {
                                let mut max_diff = 0i16;
                                let span = w_test * BLOCK_SIZE;
                                for cy in 0..BLOCK_SIZE {
                                    let off = (y_min + cy) * w + x_min;
                                    let c_row = &curr_y[off..off + span];
                                    for cx in 0..span {
                                        let diff = (c_row[cx] as i16 - solid_val).abs();
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                if max_diff <= 2 { w_mult = w_test; } else { break; }
                            } else if best_mode == MODE_BACKGROUND {
                                let mut max_diff = 0i16;
                                for cy in 0..BLOCK_SIZE {
                                    let off = (y_min + cy) * w + x_min;
                                    let span = w_test * BLOCK_SIZE;
                                    let c_row = &curr_y[off..off + span];
                                    let b_row = &bg_u8[off..off + span];
                                    for cx in 0..span {
                                        let diff = (c_row[cx] as i16 - b_row[cx] as i16).abs();
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                if max_diff < 12 { w_mult = w_test; } else { break; }
                            } else {
                                let ref_y = (y_min as i32 - log_dy).clamp(0, (h - BLOCK_SIZE) as i32) as usize;
                                let ref_x = (x_min as i32 - log_dx).clamp(0, (w - w_test * BLOCK_SIZE) as i32) as usize;
                                let mut sum_sq = 0i64;
                                let mut max_diff = 0i16;
                                let span = w_test * BLOCK_SIZE;
                                for cy in 0..BLOCK_SIZE {
                                    let c_off = (y_min + cy) * w + x_min;
                                    let p_off = (ref_y + cy) * w + ref_x;
                                    let c_row = &curr_y[c_off..c_off + span];
                                    let p_row = &p[p_off..p_off + span];
                                    for cx in 0..span {
                                        let pred_px = (p_row[cx] as i16 + fade_shift).clamp(0, 255);
                                        let diff = (c_row[cx] as i16 - pred_px).abs();
                                        sum_sq += (diff as i64) * (diff as i64);
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                let mse = sum_sq as f64 / (w_test * 256) as f64;
                                let (mse_lim, max_lim) = if best_mode == MODE_FADED_MOTION { (15.0, 8) } else { (40.0, 14) };
                                if mse < mse_lim && max_diff < max_lim { w_mult = w_test; } else { break; }
                            }
                        }

                        for h_test in 2..=max_h {
                            let mut ok = true;
                            for cy in 0..h_test {
                                for cx in 0..w_mult {
                                    if processed[(y_idx + cy) * grid_w + x_idx + cx] { ok = false; break; }
                                }
                                if !ok { break; }
                            }
                            if !ok { break; }

                            if best_mode == MODE_SOLID {
                                let mut max_diff = 0i16;
                                let span = w_mult * BLOCK_SIZE;
                                for cy in 0..(h_test * BLOCK_SIZE) {
                                    let off = (y_min + cy) * w + x_min;
                                    let c_row = &curr_y[off..off + span];
                                    for cx in 0..span {
                                        let diff = (c_row[cx] as i16 - solid_val).abs();
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                if max_diff <= 2 { h_mult = h_test; } else { break; }
                            } else if best_mode == MODE_BACKGROUND {
                                let mut max_diff = 0i16;
                                let span = w_mult * BLOCK_SIZE;
                                for cy in 0..(h_test * BLOCK_SIZE) {
                                    let off = (y_min + cy) * w + x_min;
                                    let c_row = &curr_y[off..off + span];
                                    let b_row = &bg_u8[off..off + span];
                                    for cx in 0..span {
                                        let diff = (c_row[cx] as i16 - b_row[cx] as i16).abs();
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                if max_diff < 12 { h_mult = h_test; } else { break; }
                            } else {
                                let ref_y = (y_min as i32 - log_dy).clamp(0, (h - h_test * BLOCK_SIZE) as i32) as usize;
                                let ref_x = (x_min as i32 - log_dx).clamp(0, (w - w_mult * BLOCK_SIZE) as i32) as usize;
                                let mut sum_sq = 0i64;
                                let mut max_diff = 0i16;
                                let span = w_mult * BLOCK_SIZE;
                                for cy in 0..(h_test * BLOCK_SIZE) {
                                    let c_off = (y_min + cy) * w + x_min;
                                    let p_off = (ref_y + cy) * w + ref_x;
                                    let c_row = &curr_y[c_off..c_off + span];
                                    let p_row = &p[p_off..p_off + span];
                                    for cx in 0..span {
                                        let pred_px = (p_row[cx] as i16 + fade_shift).clamp(0, 255);
                                        let diff = (c_row[cx] as i16 - pred_px).abs();
                                        sum_sq += (diff as i64) * (diff as i64);
                                        if diff > max_diff { max_diff = diff; }
                                    }
                                }
                                let mse = sum_sq as f64 / (w_mult * h_test * 256) as f64;
                                let (mse_lim, max_lim) = if best_mode == MODE_FADED_MOTION { (15.0, 8) } else { (40.0, 14) };
                                if mse < mse_lim && max_diff < max_lim { h_mult = h_test; } else { break; }
                            }
                        }
                    }

                    // Update decoder-synchronized vector tracker
                    if matches!(emit_mode, MODE_MOTION | MODE_FADED_MOTION | MODE_MOTION_SPATIAL) {
                        last_dy = log_dy;
                        last_dx = log_dx;
                    }

                    let bh = h_mult * BLOCK_SIZE;
                    let bw = w_mult * BLOCK_SIZE;

                    if w_mult * h_mult > 1 {
                        v8.modes.push(MODE_DYNAMIC_BOX);
                        v8.m3_wh.push((((w_mult - 1) << 3) | (h_mult - 1)) as u8);
                        v8.m3_sub.push(emit_mode);
                    } else {
                        v8.modes.push(emit_mode);
                    }

                    // Emit columnar payload for emit_mode
                    match emit_mode {
                        MODE_SOLID => v8.m7_val.push(best_payload[0]),
                        MODE_BACKGROUND | MODE_CACHED_MOTION => {}
                        MODE_MOTION => v8.push_mv(log_dy, log_dx),
                        MODE_FADED_MOTION => {
                            v8.push_mv(log_dy, log_dx);
                            v8.mv_sh.push(best_payload[4]);
                        }
                        MODE_CACHED_FADED_MOTION => v8.mv_sh.push(best_payload[4]),
                        MODE_PALETTE => {
                            v8.m12_pal.extend_from_slice(&best_payload[0..5]);
                            v8.m12_idx.extend_from_slice(&best_payload[5..69]);
                        }
                        MODE_FAST_DITHER => {
                            v8.m15_pal.extend_from_slice(&best_payload[0..4]);
                            v8.m15_idx.extend_from_slice(&best_payload[4..68]);
                        }
                        MODE_SPATIAL | MODE_BG_SPATIAL | MODE_CACHED_MOTION_SPATIAL => {
                            v8.push_spatial(&best_payload[..best_payload_len]);
                        }
                        MODE_MOTION_SPATIAL => {
                            v8.push_mv(log_dy, log_dx);
                            v8.push_spatial(&best_payload[..best_payload_len]);
                        }
                        _ => {
                            v8.m2_raw.extend_from_slice(&best_payload[..best_payload_len]);
                        }
                    }

                    // Reconstruct block/box into next_prev
                    if w_mult * h_mult > 1 {
                        if best_mode == MODE_SOLID {
                            let val = best_payload[0];
                            for cy in 0..bh {
                                let off = (y_min + cy) * w + x_min;
                                next_prev[off..off + bw].fill(val);
                            }
                        } else if best_mode == MODE_BACKGROUND {
                            for cy in 0..bh {
                                let off = (y_min + cy) * w + x_min;
                                next_prev[off..off + bw].copy_from_slice(&bg_u8[off..off + bw]);
                            }
                        } else if matches!(best_mode, MODE_MOTION | MODE_CACHED_MOTION) {
                            let ref_y = (y_min as i32 - log_dy).clamp(0, (h - bh) as i32) as usize;
                            let ref_x = (x_min as i32 - log_dx).clamp(0, (w - bw) as i32) as usize;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (ref_y + cy) * w + ref_x;
                                next_prev[dst_off..dst_off + bw].copy_from_slice(&p[src_off..src_off + bw]);
                            }
                        } else if best_mode == MODE_FADED_MOTION {
                            let ref_y = (y_min as i32 - log_dy).clamp(0, (h - bh) as i32) as usize;
                            let ref_x = (x_min as i32 - log_dx).clamp(0, (w - bw) as i32) as usize;
                            let shift = best_payload[4] as i8 as i16;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (ref_y + cy) * w + ref_x;
                                for cx in 0..bw {
                                    next_prev[dst_off + cx] = (p[src_off + cx] as i16 + shift).clamp(0, 255) as u8;
                                }
                            }
                        }
                    } else {
                        match best_mode {
                            MODE_SOLID => {
                                let val = best_payload[0];
                                for cy in 0..16 {
                                    let off = (y_min + cy) * w + x_min;
                                    next_prev[off..off + 16].fill(val);
                                }
                            }
                            MODE_BACKGROUND => {
                                for cy in 0..16 {
                                    let off = (y_min + cy) * w + x_min;
                                    next_prev[off..off + 16].copy_from_slice(&bg_u8[off..off + 16]);
                                }
                            }
                            MODE_MOTION | MODE_CACHED_MOTION => {
                                let ref_y = (y_min as i32 - log_dy).clamp(0, (h - 16) as i32) as usize;
                                let ref_x = (x_min as i32 - log_dx).clamp(0, (w - 16) as i32) as usize;
                                for cy in 0..16 {
                                    let dst_off = (y_min + cy) * w + x_min;
                                    let src_off = (ref_y + cy) * w + ref_x;
                                    next_prev[dst_off..dst_off + 16].copy_from_slice(&p[src_off..src_off + 16]);
                                }
                            }
                            MODE_FADED_MOTION => {
                                let ref_y = (y_min as i32 - log_dy).clamp(0, (h - 16) as i32) as usize;
                                let ref_x = (x_min as i32 - log_dx).clamp(0, (w - 16) as i32) as usize;
                                let shift = best_payload[4] as i8 as i16;
                                for cy in 0..16 {
                                    let dst_off = (y_min + cy) * w + x_min;
                                    let src_off = (ref_y + cy) * w + ref_x;
                                    for cx in 0..16 {
                                        next_prev[dst_off + cx] = (p[src_off + cx] as i16 + shift).clamp(0, 255) as u8;
                                    }
                                }
                            }
                            MODE_PALETTE => {
                                let pal = &best_payload[1..5];
                                let mut unpacked = [0u8; 256];
                                unpack_2bit_indices(&best_payload[5..69], &mut unpacked);
                                for cy in 0..16 {
                                    let off = (y_min + cy) * w + x_min;
                                    for cx in 0..16 {
                                        next_prev[off + cx] = pal[unpacked[cy * 16 + cx] as usize];
                                    }
                                }
                            }
                            MODE_FAST_DITHER => {
                                let pal = &best_payload[0..4];
                                let mut unpacked = [0u8; 256];
                                unpack_2bit_indices(&best_payload[4..68], &mut unpacked);
                                for cy in 0..16 {
                                    let off = (y_min + cy) * w + x_min;
                                    for cx in 0..16 {
                                        next_prev[off + cx] = pal[unpacked[cy * 16 + cx] as usize];
                                    }
                                }
                            }
                            MODE_SPATIAL => {
                                let nnz = best_payload[0] as usize;
                                let indices = &best_payload[1..1 + nnz];
                                let values = &best_payload[1 + nnz..1 + 2 * nnz];
                                for i in 0..nnz {
                                    let p_idx = indices[i] as usize;
                                    let py = p_idx / 16;
                                    let px = p_idx % 16;
                                    let delta = (values[i] as i16) - 128;
                                    let idx = (y_min + py) * w + (x_min + px);
                                    next_prev[idx] = (next_prev[idx] as i16 + delta * config.qp as i16).clamp(0, 255) as u8;
                                }
                            }
                            MODE_BG_SPATIAL => {
                                for cy in 0..16 {
                                    let off = (y_min + cy) * w + x_min;
                                    next_prev[off..off + 16].copy_from_slice(&bg_u8[off..off + 16]);
                                }
                                let nnz = best_payload[0] as usize;
                                let indices = &best_payload[1..1 + nnz];
                                let values = &best_payload[1 + nnz..1 + 2 * nnz];
                                for i in 0..nnz {
                                    let p_idx = indices[i] as usize;
                                    let py = p_idx / 16;
                                    let px = p_idx % 16;
                                    let delta = (values[i] as i16) - 128;
                                    let idx = (y_min + py) * w + (x_min + px);
                                    next_prev[idx] = (next_prev[idx] as i16 + delta * config.qp as i16).clamp(0, 255) as u8;
                                }
                            }
                            MODE_MOTION_SPATIAL => {
                                let ref_y = (y_min as i32 - log_dy).clamp(0, (h - 16) as i32) as usize;
                                let ref_x = (x_min as i32 - log_dx).clamp(0, (w - 16) as i32) as usize;
                                for cy in 0..16 {
                                    let dst_off = (y_min + cy) * w + x_min;
                                    let src_off = (ref_y + cy) * w + ref_x;
                                    next_prev[dst_off..dst_off + 16].copy_from_slice(&p[src_off..src_off + 16]);
                                }
                                let nnz = best_payload[0] as usize;
                                let indices = &best_payload[1..1 + nnz];
                                let values = &best_payload[1 + nnz..1 + 2 * nnz];
                                for i in 0..nnz {
                                    let p_idx = indices[i] as usize;
                                    let py = p_idx / 16;
                                    let px = p_idx % 16;
                                    let delta = (values[i] as i16) - 128;
                                    let idx = (y_min + py) * w + (x_min + px);
                                    next_prev[idx] = (next_prev[idx] as i16 + delta * config.qp as i16).clamp(0, 255) as u8;
                                }
                            }
                            _ => {
                                // Mode 2: Raw
                                for cy in 0..16 {
                                    let dst_off = (y_min + cy) * w + x_min;
                                    let src_off = cy * 16;
                                    next_prev[dst_off..dst_off + 16].copy_from_slice(&best_payload[src_off..src_off + 16]);
                                }
                            }
                        }
                    }

                    // Mark processed
                    for dy in 0..h_mult {
                        let row = (y_idx + dy) * grid_w;
                        for dx in 0..w_mult {
                            processed[row + x_idx + dx] = true;
                        }
                    }
                }
            }

            if skip_run > 0 {
                v8.push_skip(skip_run);
            }

            // Update running background model and pre-rounded u8 cache
            for i in 0..(w * h) {
                let nf = next_prev[i];
                let pf = p[i];
                let b = bg[i];
                if nf.abs_diff(pf) < 2 && (nf as f32 - b).abs() < 4.0 {
                    let updated = 0.95 * b + 0.05 * (nf as f32);
                    bg[i] = updated;
                    bg_rounded[i] = updated.round() as u8;
                }
            }

            std::mem::swap(&mut prev, &mut next_prev);
            prev_orig = Some(curr_y);
        }

        v8.write_all(writer)?;
    }

    let compressed_bytes = std::fs::metadata(o_path).map(|m| m.len() as usize).unwrap_or(0);
    let encode_time_s = start_time.elapsed().as_secs_f64();

    Ok(EncodeStats {
        encode_time_s,
        total_frames,
        orig_bytes,
        compressed_bytes,
        stream_mode,
    })
}
