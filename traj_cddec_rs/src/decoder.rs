use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::Instant;
use anyhow::{bail, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use image::{imageops, ImageFormat};
use rayon::prelude::*;

use crate::bitstream::{BitstreamVersion, NamHeader, StreamMode};
use crate::boundary::decode_boundary_stream;
use crate::modes::*;

#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub width: usize,
    pub height: usize,
    pub total_frames: usize,
    pub is_rgb: bool,
    pub frames: Vec<Vec<u8>>,
    pub dec_time_s: f64,
}

// Convert 16-bit half precision float to 32-bit single precision float
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let mut m = mant;
            let mut e = 0;
            while (m & 0x400) == 0 {
                m <<= 1;
                e += 1;
            }
            let exp_f32 = 127 - 15 - e + 1;
            let mant_f32 = (m & 0x3FF) << 13;
            f32::from_bits((sign << 31) | (exp_f32 << 23) | mant_f32)
        }
    } else if exp == 31 {
        let exp_f32 = 255;
        let mant_f32 = if mant != 0 { 0x400000 } else { 0 };
        f32::from_bits((sign << 31) | (exp_f32 << 23) | mant_f32)
    } else {
        let exp_f32 = exp + 127 - 15;
        let mant_f32 = mant << 13;
        f32::from_bits((sign << 31) | (exp_f32 << 23) | mant_f32)
    }
}

pub fn decode_file<P: AsRef<Path>>(encoded_path: P) -> Result<DecodedVideo> {
    let start_time = Instant::now();
    let file = File::open(encoded_path.as_ref())
        .with_context(|| format!("Failed to open encoded file: {:?}", encoded_path.as_ref()))?;
    let mut reader = BufReader::new(file);

    let header = NamHeader::read(&mut reader)?;
    let h = header.height as usize;
    let w = header.width as usize;
    let total_frames = header.total_frames as usize;
    let qp = header.qp as i16;
    let has_bg = header.has_bg;

    if header.version == BitstreamVersion::V8 {
        return decode_v8_macroblock(&mut reader, w, h, total_frames, qp, has_bg, start_time);
    }

    let mut stream = zstd::stream::read::Decoder::new(reader)
        .context("Failed to initialize Zstandard decompression stream")?;

    let dct = DctEngine::new();
    let mut reconstructed_frames = Vec::with_capacity(total_frames);
    let mut is_rgb = false;

    match header.stream_mode {
        StreamMode::LayeredTrajectory => {
            is_rgb = true;
            let mut sub_mode_buf = [0u8; 1];
            stream.read_exact(&mut sub_mode_buf)?;
            let sub_mode = sub_mode_buf[0];

            if sub_mode == 1 {
                // Per-frame downscaled crop mode
                for _ in 0..total_frames {
                    // Start with solid white RGB (255, 255, 255)
                    let mut frame_rgb = vec![255u8; w * h * 3];

                    let mut has_b_buf = [0u8; 1];
                    stream.read_exact(&mut has_b_buf)?;
                    let has_b = has_b_buf[0];

                    if has_b > 0 {
                        let bx = stream.read_i16::<LittleEndian>()? as i32;
                        let by = stream.read_i16::<LittleEndian>()? as i32;
                        let bw = stream.read_i16::<LittleEndian>()? as usize;
                        let bh = stream.read_i16::<LittleEndian>()? as usize;
                        let enc_len = stream.read_u16::<LittleEndian>()? as usize;

                        let mut raw_b = vec![0u8; enc_len];
                        stream.read_exact(&mut raw_b)?;

                        if let Ok(img) = image::load_from_memory_with_format(&raw_b, ImageFormat::WebP) {
                            let mut gray_img = img.to_luma8();
                            if gray_img.width() as usize != bw || gray_img.height() as usize != bh {
                                gray_img = imageops::resize(
                                    &gray_img,
                                    bw as u32,
                                    bh as u32,
                                    imageops::FilterType::CatmullRom, // Bicubic equivalent
                                );
                            }

                            for cy in 0..bh {
                                for cx in 0..bw {
                                    let py = (by + cy as i32) as usize;
                                    let px = (bx + cx as i32) as usize;
                                    if py < h && px < w {
                                        let pixel_val = gray_img.get_pixel(cx as u32, cy as u32)[0];
                                        if pixel_val < 240 {
                                            let idx = (py * w + px) * 3;
                                            frame_rgb[idx] = pixel_val;
                                            frame_rgb[idx + 1] = pixel_val;
                                            frame_rgb[idx + 2] = pixel_val;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut has_r_buf = [0u8; 1];
                    stream.read_exact(&mut has_r_buf)?;
                    let has_r = has_r_buf[0];

                    if has_r > 0 {
                        let enc_len = stream.read_u16::<LittleEndian>()? as usize;
                        let mut raw_r = vec![0u8; enc_len];
                        stream.read_exact(&mut raw_r)?;

                        if let Ok(img) = image::load_from_memory_with_format(&raw_r, ImageFormat::WebP) {
                            let floor_h = h.saturating_sub(844);
                            let floor_w = 280.min(w.saturating_sub(600));

                            let mut rgb_img = img.to_rgb8();
                            if rgb_img.width() as usize != floor_w || rgb_img.height() as usize != floor_h {
                                rgb_img = imageops::resize(
                                    &rgb_img,
                                    floor_w as u32,
                                    floor_h as u32,
                                    imageops::FilterType::Triangle, // Bilinear
                                );
                            }

                            for cy in 0..floor_h {
                                for cx in 0..floor_w {
                                    let py = 844 + cy;
                                    let px = 600 + cx;
                                    if py < h && px < w {
                                        let p = rgb_img.get_pixel(cx as u32, cy as u32);
                                        let idx = (py * w + px) * 3;
                                        frame_rgb[idx] = p[0];
                                        frame_rgb[idx + 1] = p[1];
                                        frame_rgb[idx + 2] = p[2];
                                    }
                                }
                            }
                        }
                    }

                    reconstructed_frames.push(frame_rgb);
                }
            } else {
                // Legacy template mode
                let num_templates = sub_mode as usize;
                let mut templates = Vec::with_capacity(num_templates);
                for _ in 0..num_templates {
                    let w_sz = stream.read_u32::<LittleEndian>()? as usize;
                    let mut w_bytes = vec![0u8; w_sz];
                    stream.read_exact(&mut w_bytes)?;
                    let img = image::load_from_memory_with_format(&w_bytes, ImageFormat::WebP)?.to_luma8();
                    templates.push(img);
                }

                for _ in 0..total_frames {
                    let mut frame_rgb = vec![255u8; w * h * 3];
                    let mut has_b_buf = [0u8; 1];
                    stream.read_exact(&mut has_b_buf)?;
                    let has_b = has_b_buf[0];

                    if has_b > 0 {
                        let bx = stream.read_i16::<LittleEndian>()? as i32;
                        let by = stream.read_i16::<LittleEndian>()? as i32;
                        let bw = stream.read_i16::<LittleEndian>()? as usize;
                        let bh = stream.read_i16::<LittleEndian>()? as usize;
                        let t_idx = (has_b as usize - 1).min(num_templates - 1);
                        let templ = &templates[t_idx];
                        let scaled = imageops::resize(templ, bw as u32, bh as u32, imageops::FilterType::Triangle);

                        for cy in 0..bh {
                            for cx in 0..bw {
                                let py = (by + cy as i32) as usize;
                                let px = (bx + cx as i32) as usize;
                                if py < h && px < w {
                                    let pixel_val = scaled.get_pixel(cx as u32, cy as u32)[0];
                                    if pixel_val < 240 {
                                        let idx = (py * w + px) * 3;
                                        frame_rgb[idx] = pixel_val;
                                        frame_rgb[idx + 1] = pixel_val;
                                        frame_rgb[idx + 2] = pixel_val;
                                    }
                                }
                            }
                        }
                    }

                    let mut has_r_buf = [0u8; 1];
                    stream.read_exact(&mut has_r_buf)?;
                    let has_r = has_r_buf[0];
                    if has_r > 0 {
                        let enc_len = stream.read_u16::<LittleEndian>()? as usize;
                        let mut raw_r = vec![0u8; enc_len];
                        stream.read_exact(&mut raw_r)?;
                        if let Ok(img) = image::load_from_memory_with_format(&raw_r, ImageFormat::WebP) {
                            let rgb_img = img.to_rgb8();
                            let rh = rgb_img.height() as usize;
                            let rw = rgb_img.width() as usize;
                            for cy in 0..rh {
                                for cx in 0..rw {
                                    let py = 844 + cy;
                                    let px = 600 + cx;
                                    if py < h && px < w {
                                        let p = rgb_img.get_pixel(cx as u32, cy as u32);
                                        let idx = (py * w + px) * 3;
                                        frame_rgb[idx] = p[0];
                                        frame_rgb[idx + 1] = p[1];
                                        frame_rgb[idx + 2] = p[2];
                                    }
                                }
                            }
                        }
                    }
                    reconstructed_frames.push(frame_rgb);
                }
            }
        }

        StreamMode::BoundaryObject => {
            is_rgb = false;
            let boundary_frames = decode_boundary_stream(&mut stream, w, h, total_frames)?;
            reconstructed_frames.extend(boundary_frames);
        }

        StreamMode::Macroblock => {
            let grid_h = h / BLOCK_SIZE;
            let grid_w = w / BLOCK_SIZE;
            let mut prev = vec![0u8; w * h];
            let mut next_frame = vec![0u8; w * h];
            let mut bg_model = vec![0.0f32; w * h];
            let mut bg_u8 = vec![0u8; w * h];
            let mut processed = vec![false; grid_h * grid_w];
            let mut mode_data = Vec::new();
            let mut payload_data = Vec::new();
            let mut frame_type_buf = [0u8; 1];

            loop {
                match stream.read_exact(&mut frame_type_buf) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                    Err(e) => return Err(e.into()),
                }

                let frame_type = frame_type_buf[0];
                if frame_type == 0 {
                    // I-frame (Keyframe)
                    let size = stream.read_u32::<LittleEndian>()? as usize;
                    let mut raw_pixels = vec![0u8; size];
                    stream.read_exact(&mut raw_pixels)?;

                    let copy_len = (w * h).min(raw_pixels.len());
                    prev[..copy_len].copy_from_slice(&raw_pixels[..copy_len]);
                    bg_u8[..copy_len].copy_from_slice(&raw_pixels[..copy_len]);
                    for i in 0..copy_len {
                        bg_model[i] = raw_pixels[i] as f32;
                    }

                    reconstructed_frames.push(prev.clone());
                } else if frame_type == 1 {
                    // P-frame
                    next_frame.copy_from_slice(&prev);
                    processed.fill(false);
                    let mut last_dy = 0i32;
                    let mut last_dx = 0i32;
                    let mut skip_remaining = 0usize;

                    let len_modes = stream.read_u32::<LittleEndian>()? as usize;
                    let len_payloads = stream.read_u32::<LittleEndian>()? as usize;

                    mode_data.resize(len_modes, 0);
                    stream.read_exact(&mut mode_data)?;

                    payload_data.resize(len_payloads, 0);
                    stream.read_exact(&mut payload_data)?;

                    let mut mode_idx = 0usize;
                    let mut pay_idx = 0usize;

                    for y_idx in 0..grid_h {
                        for x_idx in 0..grid_w {
                            let g_idx = y_idx * grid_w + x_idx;
                            if processed[g_idx] {
                                continue;
                            }
                            if skip_remaining > 0 {
                                skip_remaining -= 1;
                                if skip_remaining == 0 {
                                    continue;
                                }
                                processed[g_idx] = true;
                                continue;
                            }

                            let y_min = y_idx * BLOCK_SIZE;
                            let x_min = x_idx * BLOCK_SIZE;

                            if mode_idx >= mode_data.len() {
                                break;
                            }
                            let flag = mode_data[mode_idx];
                            mode_idx += 1;

                            if flag == MODE_SKIP {
                                skip_remaining = u16::from_le_bytes([
                                    payload_data[pay_idx],
                                    payload_data[pay_idx + 1],
                                ]) as usize;
                                pay_idx += 2;
                                skip_remaining -= 1;
                                processed[g_idx] = true;
                                continue;
                            }

                            let mut w_mult = 1usize;
                            let mut h_mult = 1usize;
                            let mut current_mode = flag;

                            if flag == MODE_DYNAMIC_BOX {
                                w_mult = payload_data[pay_idx] as usize;
                                h_mult = payload_data[pay_idx + 1] as usize;
                                current_mode = payload_data[pay_idx + 2];
                                pay_idx += 3;
                            }

                            let bh = h_mult * BLOCK_SIZE;
                            let bw = w_mult * BLOCK_SIZE;
                            let y_max = y_min + bh;
                            let x_max = x_min + bw;

                            match current_mode {
                                MODE_SOLID => {
                                    let val = payload_data[pay_idx];
                                    pay_idx += 1;
                                    for cy in y_min..y_max {
                                        let row_start = cy * w;
                                        next_frame[row_start + x_min..row_start + x_max].fill(val);
                                    }
                                }
                                MODE_BACKGROUND => {
                                    for cy in y_min..y_max {
                                        let off = cy * w + x_min;
                                        next_frame[off..off + bw].copy_from_slice(&bg_u8[off..off + bw]);
                                    }
                                }
                                MODE_MOTION => {
                                    let dy = i16::from_le_bytes([
                                        payload_data[pay_idx],
                                        payload_data[pay_idx + 1],
                                    ]) as i32;
                                    let dx = i16::from_le_bytes([
                                        payload_data[pay_idx + 2],
                                        payload_data[pay_idx + 3],
                                    ]) as i32;
                                    pay_idx += 4;

                                    let src_y = (y_min as i32 - dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                                    let src_x = (x_min as i32 - dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;

                                    for cy in 0..bh {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let src_off = (src_y + cy) * w + src_x;
                                        next_frame[dst_off..dst_off + bw].copy_from_slice(&prev[src_off..src_off + bw]);
                                    }
                                    last_dy = dy;
                                    last_dx = dx;
                                }
                                MODE_CACHED_MOTION => {
                                    let src_y = (y_min as i32 - last_dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                                    let src_x = (x_min as i32 - last_dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;

                                    for cy in 0..bh {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let src_off = (src_y + cy) * w + src_x;
                                        next_frame[dst_off..dst_off + bw].copy_from_slice(&prev[src_off..src_off + bw]);
                                    }
                                }
                                MODE_FADED_MOTION => {
                                    let dy = i16::from_le_bytes([
                                        payload_data[pay_idx],
                                        payload_data[pay_idx + 1],
                                    ]) as i32;
                                    let dx = i16::from_le_bytes([
                                        payload_data[pay_idx + 2],
                                        payload_data[pay_idx + 3],
                                    ]) as i32;
                                    let shift = payload_data[pay_idx + 4] as i8 as i16;
                                    pay_idx += 5;

                                    let src_y = (y_min as i32 - dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                                    let src_x = (x_min as i32 - dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;

                                    for cy in 0..bh {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let src_off = (src_y + cy) * w + src_x;
                                        let dst_row = &mut next_frame[dst_off..dst_off + bw];
                                        let src_row = &prev[src_off..src_off + bw];
                                        for cx in 0..bw {
                                            dst_row[cx] = (src_row[cx] as i16 + shift).clamp(0, 255) as u8;
                                        }
                                    }
                                    last_dy = dy;
                                    last_dx = dx;
                                }
                                MODE_DCT_LOW => {
                                    let mut coeffs_4x4 = [[0.0f32; 4]; 4];
                                    for i in 0..4 {
                                        for j in 0..4 {
                                            let raw_u16 = u16::from_le_bytes([
                                                payload_data[pay_idx],
                                                payload_data[pay_idx + 1],
                                            ]);
                                            pay_idx += 2;
                                            coeffs_4x4[i][j] = f16_to_f32(raw_u16);
                                        }
                                    }
                                    let idct_block = dct.idct_low_4x4(&coeffs_4x4);
                                    for cy in 0..16 {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        for cx in 0..16 {
                                            next_frame[dst_off + cx] = idct_block[cy][cx].clamp(0.0, 255.0).round() as u8;
                                        }
                                    }
                                }
                                MODE_DCT_MID => {
                                    let mut coeffs_8x8 = [[0.0f32; 8]; 8];
                                    for i in 0..8 {
                                        for j in 0..8 {
                                            let raw_u16 = u16::from_le_bytes([
                                                payload_data[pay_idx],
                                                payload_data[pay_idx + 1],
                                            ]);
                                            pay_idx += 2;
                                            coeffs_8x8[i][j] = f16_to_f32(raw_u16);
                                        }
                                    }
                                    let idct_block = dct.idct_mid_8x8(&coeffs_8x8);
                                    for cy in 0..16 {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        for cx in 0..16 {
                                            next_frame[dst_off + cx] = idct_block[cy][cx].clamp(0.0, 255.0).round() as u8;
                                        }
                                    }
                                }
                                MODE_FAST_DITHER => {
                                    let palette = [
                                        payload_data[pay_idx],
                                        payload_data[pay_idx + 1],
                                        payload_data[pay_idx + 2],
                                        payload_data[pay_idx + 3],
                                    ];
                                    pay_idx += 4;
                                    let packed = &payload_data[pay_idx..pay_idx + 64];
                                    pay_idx += 64;

                                    let mut unpacked = [0u8; 256];
                                    unpack_2bit_indices(packed, &mut unpacked);

                                    for cy in 0..16 {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let p_row = cy * 16;
                                        let dst_row = &mut next_frame[dst_off..dst_off + 16];
                                        for cx in 0..16 {
                                            dst_row[cx] = palette[unpacked[p_row + cx] as usize];
                                        }
                                    }
                                }
                                MODE_PALETTE => {
                                    let _num_colors = payload_data[pay_idx];
                                    pay_idx += 1;
                                    let palette = [
                                        payload_data[pay_idx],
                                        payload_data[pay_idx + 1],
                                        payload_data[pay_idx + 2],
                                        payload_data[pay_idx + 3],
                                    ];
                                    pay_idx += 4;
                                    let packed = &payload_data[pay_idx..pay_idx + 64];
                                    pay_idx += 64;

                                    let mut unpacked = [0u8; 256];
                                    unpack_2bit_indices(packed, &mut unpacked);

                                    for cy in 0..16 {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let p_row = cy * 16;
                                        let dst_row = &mut next_frame[dst_off..dst_off + 16];
                                        for cx in 0..16 {
                                            dst_row[cx] = palette[unpacked[p_row + cx] as usize];
                                        }
                                    }
                                }
                                MODE_SPATIAL => {
                                    let nnz = payload_data[pay_idx] as usize;
                                    pay_idx += 1;

                                    if nnz < 128 {
                                        let indices = &payload_data[pay_idx..pay_idx + nnz];
                                        pay_idx += nnz;
                                        let values = &payload_data[pay_idx..pay_idx + nnz];
                                        pay_idx += nnz;

                                        for i in 0..nnz {
                                            let p_idx = indices[i] as usize;
                                            let py = p_idx / 16;
                                            let px = p_idx % 16;
                                            let delta = (values[i] as i16) - 128;
                                            let dst_idx = (y_min + py) * w + (x_min + px);
                                            next_frame[dst_idx] = (next_frame[dst_idx] as i16 + delta * qp).clamp(0, 255) as u8;
                                        }
                                    } else {
                                        let data = &payload_data[pay_idx..pay_idx + 256];
                                        pay_idx += 256;
                                        for py in 0..16 {
                                            let dst_off = (y_min + py) * w + x_min;
                                            let p_row = py * 16;
                                            let dst_row = &mut next_frame[dst_off..dst_off + 16];
                                            for px in 0..16 {
                                                let delta = (data[p_row + px] as i16) - 128;
                                                dst_row[px] = (dst_row[px] as i16 + delta * qp).clamp(0, 255) as u8;
                                            }
                                        }
                                    }
                                }
                                MODE_RAW => {
                                    let len = bh * bw;
                                    let raw = &payload_data[pay_idx..pay_idx + len];
                                    pay_idx += len;

                                    for cy in 0..bh {
                                        let dst_off = (y_min + cy) * w + x_min;
                                        let src_off = cy * bw;
                                        next_frame[dst_off..dst_off + bw].copy_from_slice(&raw[src_off..src_off + bw]);
                                    }
                                }
                                other => {
                                    bail!("Unknown macroblock mode encountered: {}", other);
                                }
                            }

                            // Mark processed for boxing
                            for dy in 0..h_mult {
                                let row = (y_idx + dy) * grid_w;
                                for dx in 0..w_mult {
                                    processed[row + x_idx + dx] = true;
                                }
                            }
                        }
                    }

                    // Background model update
                    if has_bg {
                        for i in 0..(w * h) {
                            let nf = next_frame[i];
                            let pf = prev[i];
                            let bg = bg_model[i];
                            if nf.abs_diff(pf) < 2 && (nf as f32 - bg).abs() < 4.0 {
                                let updated = 0.95 * bg + 0.05 * (nf as f32);
                                bg_model[i] = updated;
                                bg_u8[i] = updated as u8;
                            }
                        }
                    }

                    std::mem::swap(&mut prev, &mut next_frame);
                    reconstructed_frames.push(prev.clone());
                }
            }
        }
    }

    let dec_time_s = start_time.elapsed().as_secs_f64();

    Ok(DecodedVideo {
        width: w,
        height: h,
        total_frames: reconstructed_frames.len(),
        is_rgb,
        frames: reconstructed_frames,
        dec_time_s,
    })
}

#[inline]
fn read_v8_varint(buf: &[u8], idx: &mut usize) -> usize {
    let b0 = buf[*idx] as usize;
    *idx += 1;
    if b0 < 128 {
        b0
    } else {
        let b1 = buf[*idx] as usize;
        *idx += 1;
        (b0 & 0x7F) | (b1 << 7)
    }
}

#[inline]
fn read_v8_mv_component(buf: &[u8], idx: &mut usize) -> i32 {
    let b0 = buf[*idx] as i8;
    *idx += 1;
    if b0 != -128 {
        b0 as i32
    } else {
        let v = i16::from_le_bytes([buf[*idx], buf[*idx + 1]]);
        *idx += 2;
        v as i32
    }
}

#[inline]
fn apply_v8_spatial(
    next_frame: &mut [u8],
    w: usize,
    x_min: usize,
    y_min: usize,
    qp: i16,
    m1_nnz: &[u8],
    nnz_idx: &mut usize,
    m1_pos: &[u8],
    pos_idx: &mut usize,
    m1_val: &[u8],
    val_idx: &mut usize,
) {
    let nnz = m1_nnz[*nnz_idx] as usize;
    *nnz_idx += 1;

    if nnz < 128 {
        let mut cur_p = 0u8;
        for k in 0..nnz {
            let d = m1_pos[*pos_idx];
            *pos_idx += 1;
            cur_p = if k == 0 { d } else { cur_p + d };
            let val = m1_val[*val_idx];
            *val_idx += 1;
            let py = (cur_p as usize) / 16;
            let px = (cur_p as usize) % 16;
            let delta = (val as i16) - 128;
            let dst_idx = (y_min + py) * w + (x_min + px);
            next_frame[dst_idx] = (next_frame[dst_idx] as i16 + delta * qp).clamp(0, 255) as u8;
        }
    } else {
        for py in 0..16 {
            let dst_off = (y_min + py) * w + x_min;
            let dst_row = &mut next_frame[dst_off..dst_off + 16];
            for px in 0..16 {
                let delta = (m1_val[*val_idx] as i16) - 128;
                *val_idx += 1;
                dst_row[px] = (dst_row[px] as i16 + delta * qp).clamp(0, 255) as u8;
            }
        }
    }
}

fn decode_v8_macroblock<R: Read>(
    reader: &mut R,
    w: usize,
    h: usize,
    total_frames: usize,
    qp: i16,
    has_bg: bool,
    start_time: Instant,
) -> Result<DecodedVideo> {
    let mut raw_blobs = Vec::with_capacity(V8_STREAM_COUNT);
    for _ in 0..V8_STREAM_COUNT {
        let len = reader.read_u32::<LittleEndian>()? as usize;
        let mut blob = vec![0u8; len];
        if len > 0 {
            reader.read_exact(&mut blob)?;
        }
        raw_blobs.push(blob);
    }

    let streams: Vec<Vec<u8>> = raw_blobs
        .par_iter()
        .map(|blob| -> Result<Vec<u8>> {
            if blob.is_empty() {
                return Ok(Vec::new());
            }
            let mut dec = zstd::stream::read::Decoder::new(&blob[..])
                .context("Failed to initialize V8 Zstd decoder")?;
            let mut out = Vec::new();
            dec.read_to_end(&mut out)?;
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;

    let frame_types = &streams[0];
    let iframes = &streams[1];
    let modes = &streams[2];
    let skip_var = &streams[3];
    let m3_wh = &streams[4];
    let m3_sub = &streams[5];
    let mv_dy = &streams[6];
    let mv_dx = &streams[7];
    let mv_sh = &streams[8];
    let m7_val = &streams[9];
    let m12_pal = &streams[10];
    let m12_idx = &streams[11];
    let m15_pal = &streams[12];
    let m15_idx = &streams[13];
    let m1_nnz = &streams[14];
    let m1_pos = &streams[15];
    let m1_val = &streams[16];
    let m2_raw = &streams[17];
    let dct_coeffs = &streams[18];

    let dct = DctEngine::new();
    let grid_h = h / BLOCK_SIZE;
    let grid_w = w / BLOCK_SIZE;
    let frame_pixels = w * h;

    let mut prev = vec![0u8; frame_pixels];
    let mut next_frame = vec![0u8; frame_pixels];
    let mut bg_model = vec![0.0f32; frame_pixels];
    let mut bg_u8 = vec![0u8; frame_pixels];
    let mut processed = vec![false; grid_h * grid_w];
    let mut reconstructed_frames = Vec::with_capacity(total_frames);

    let mut ifr_off = 0usize;
    let mut mode_idx = 0usize;
    let mut skip_idx = 0usize;
    let mut m3_idx = 0usize;
    let mut dy_idx = 0usize;
    let mut dx_idx = 0usize;
    let mut sh_idx = 0usize;
    let mut m7_idx = 0usize;
    let mut m12_p_idx = 0usize;
    let mut m12_i_idx = 0usize;
    let mut m15_p_idx = 0usize;
    let mut m15_i_idx = 0usize;
    let mut nnz_idx = 0usize;
    let mut pos_idx = 0usize;
    let mut val_idx = 0usize;
    let mut m2_idx = 0usize;
    let mut dct_idx = 0usize;

    for &ft in frame_types {
        if ft == 0 || ft == 2 {
            let slice = &iframes[ifr_off..ifr_off + frame_pixels];
            ifr_off += frame_pixels;
            if ft == 2 {
                decode_paeth_frame(slice, w, h, &mut prev);
            } else {
                prev.copy_from_slice(slice);
            }
            bg_u8.copy_from_slice(&prev);
            for i in 0..frame_pixels {
                bg_model[i] = prev[i] as f32;
            }
            reconstructed_frames.push(prev.clone());
        } else if ft == 1 {
            next_frame.copy_from_slice(&prev);
            processed.fill(false);
            let mut last_dy = 0i32;
            let mut last_dx = 0i32;
            let mut skip_remaining = 0usize;

            for y_idx in 0..grid_h {
                for x_idx in 0..grid_w {
                    let g_idx = y_idx * grid_w + x_idx;
                    if processed[g_idx] {
                        continue;
                    }
                    if skip_remaining > 0 {
                        skip_remaining -= 1;
                        processed[g_idx] = true;
                        continue;
                    }

                    let flag = modes[mode_idx];
                    mode_idx += 1;

                    if flag == MODE_SKIP {
                        let run = read_v8_varint(skip_var, &mut skip_idx);
                        skip_remaining = run - 1;
                        processed[g_idx] = true;
                        continue;
                    }

                    let y_min = y_idx * BLOCK_SIZE;
                    let x_min = x_idx * BLOCK_SIZE;

                    let (w_mult, h_mult, current_mode) = if flag == MODE_DYNAMIC_BOX {
                        let wh = m3_wh[m3_idx];
                        let sub = m3_sub[m3_idx];
                        m3_idx += 1;
                        (((wh >> 3) & 7) as usize + 1, (wh & 7) as usize + 1, sub)
                    } else {
                        (1usize, 1usize, flag)
                    };

                    let bh = h_mult * BLOCK_SIZE;
                    let bw = w_mult * BLOCK_SIZE;
                    let y_max = y_min + bh;
                    let x_max = x_min + bw;

                    match current_mode {
                        MODE_SOLID => {
                            let val = m7_val[m7_idx];
                            m7_idx += 1;
                            for cy in y_min..y_max {
                                let row_start = cy * w;
                                next_frame[row_start + x_min..row_start + x_max].fill(val);
                            }
                        }
                        MODE_BACKGROUND => {
                            for cy in y_min..y_max {
                                let off = cy * w + x_min;
                                next_frame[off..off + bw].copy_from_slice(&bg_u8[off..off + bw]);
                            }
                        }
                        MODE_MOTION => {
                            let dy = read_v8_mv_component(mv_dy, &mut dy_idx);
                            let dx = read_v8_mv_component(mv_dx, &mut dx_idx);
                            let src_y = (y_min as i32 - dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                            let src_x = (x_min as i32 - dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                next_frame[dst_off..dst_off + bw].copy_from_slice(&prev[src_off..src_off + bw]);
                            }
                            last_dy = dy;
                            last_dx = dx;
                        }
                        MODE_CACHED_MOTION => {
                            let src_y = (y_min as i32 - last_dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                            let src_x = (x_min as i32 - last_dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                next_frame[dst_off..dst_off + bw].copy_from_slice(&prev[src_off..src_off + bw]);
                            }
                        }
                        MODE_FADED_MOTION => {
                            let dy = read_v8_mv_component(mv_dy, &mut dy_idx);
                            let dx = read_v8_mv_component(mv_dx, &mut dx_idx);
                            let shift = mv_sh[sh_idx] as i8 as i16;
                            sh_idx += 1;
                            let src_y = (y_min as i32 - dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                            let src_x = (x_min as i32 - dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                let dst_row = &mut next_frame[dst_off..dst_off + bw];
                                let src_row = &prev[src_off..src_off + bw];
                                for cx in 0..bw {
                                    dst_row[cx] = (src_row[cx] as i16 + shift).clamp(0, 255) as u8;
                                }
                            }
                            last_dy = dy;
                            last_dx = dx;
                        }
                        MODE_CACHED_FADED_MOTION => {
                            let shift = mv_sh[sh_idx] as i8 as i16;
                            sh_idx += 1;
                            let src_y = (y_min as i32 - last_dy).clamp(0, (h.saturating_sub(bh)) as i32) as usize;
                            let src_x = (x_min as i32 - last_dx).clamp(0, (w.saturating_sub(bw)) as i32) as usize;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                let dst_row = &mut next_frame[dst_off..dst_off + bw];
                                let src_row = &prev[src_off..src_off + bw];
                                for cx in 0..bw {
                                    dst_row[cx] = (src_row[cx] as i16 + shift).clamp(0, 255) as u8;
                                }
                            }
                        }
                        MODE_DCT_LOW => {
                            let mut coeffs_4x4 = [[0.0f32; 4]; 4];
                            for i in 0..4 {
                                for j in 0..4 {
                                    let raw_u16 = u16::from_le_bytes([dct_coeffs[dct_idx], dct_coeffs[dct_idx + 1]]);
                                    dct_idx += 2;
                                    coeffs_4x4[i][j] = f16_to_f32(raw_u16);
                                }
                            }
                            let idct_block = dct.idct_low_4x4(&coeffs_4x4);
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                for cx in 0..16 {
                                    next_frame[dst_off + cx] = idct_block[cy][cx].clamp(0.0, 255.0).round() as u8;
                                }
                            }
                        }
                        MODE_DCT_MID => {
                            let mut coeffs_8x8 = [[0.0f32; 8]; 8];
                            for i in 0..8 {
                                for j in 0..8 {
                                    let raw_u16 = u16::from_le_bytes([dct_coeffs[dct_idx], dct_coeffs[dct_idx + 1]]);
                                    dct_idx += 2;
                                    coeffs_8x8[i][j] = f16_to_f32(raw_u16);
                                }
                            }
                            let idct_block = dct.idct_mid_8x8(&coeffs_8x8);
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                for cx in 0..16 {
                                    next_frame[dst_off + cx] = idct_block[cy][cx].clamp(0.0, 255.0).round() as u8;
                                }
                            }
                        }
                        MODE_FAST_DITHER => {
                            let palette = [
                                m15_pal[m15_p_idx],
                                m15_pal[m15_p_idx + 1],
                                m15_pal[m15_p_idx + 2],
                                m15_pal[m15_p_idx + 3],
                            ];
                            m15_p_idx += 4;
                            let packed = &m15_idx[m15_i_idx..m15_i_idx + 64];
                            m15_i_idx += 64;
                            let mut unpacked = [0u8; 256];
                            unpack_2bit_indices(packed, &mut unpacked);
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                let p_row = cy * 16;
                                let dst_row = &mut next_frame[dst_off..dst_off + 16];
                                for cx in 0..16 {
                                    dst_row[cx] = palette[unpacked[p_row + cx] as usize];
                                }
                            }
                        }
                        MODE_PALETTE => {
                            let _num_colors = m12_pal[m12_p_idx];
                            let palette = [
                                m12_pal[m12_p_idx + 1],
                                m12_pal[m12_p_idx + 2],
                                m12_pal[m12_p_idx + 3],
                                m12_pal[m12_p_idx + 4],
                            ];
                            m12_p_idx += 5;
                            let packed = &m12_idx[m12_i_idx..m12_i_idx + 64];
                            m12_i_idx += 64;
                            let mut unpacked = [0u8; 256];
                            unpack_2bit_indices(packed, &mut unpacked);
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                let p_row = cy * 16;
                                let dst_row = &mut next_frame[dst_off..dst_off + 16];
                                for cx in 0..16 {
                                    dst_row[cx] = palette[unpacked[p_row + cx] as usize];
                                }
                            }
                        }
                        MODE_SPATIAL => {
                            apply_v8_spatial(
                                &mut next_frame, w, x_min, y_min, qp,
                                m1_nnz, &mut nnz_idx, m1_pos, &mut pos_idx, m1_val, &mut val_idx,
                            );
                        }
                        MODE_BG_SPATIAL => {
                            for cy in 0..16 {
                                let off = (y_min + cy) * w + x_min;
                                next_frame[off..off + 16].copy_from_slice(&bg_u8[off..off + 16]);
                            }
                            apply_v8_spatial(
                                &mut next_frame, w, x_min, y_min, qp,
                                m1_nnz, &mut nnz_idx, m1_pos, &mut pos_idx, m1_val, &mut val_idx,
                            );
                        }
                        MODE_MOTION_SPATIAL => {
                            let dy = read_v8_mv_component(mv_dy, &mut dy_idx);
                            let dx = read_v8_mv_component(mv_dx, &mut dx_idx);
                            let src_y = (y_min as i32 - dy).clamp(0, (h.saturating_sub(16)) as i32) as usize;
                            let src_x = (x_min as i32 - dx).clamp(0, (w.saturating_sub(16)) as i32) as usize;
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                next_frame[dst_off..dst_off + 16].copy_from_slice(&prev[src_off..src_off + 16]);
                            }
                            last_dy = dy;
                            last_dx = dx;
                            apply_v8_spatial(
                                &mut next_frame, w, x_min, y_min, qp,
                                m1_nnz, &mut nnz_idx, m1_pos, &mut pos_idx, m1_val, &mut val_idx,
                            );
                        }
                        MODE_CACHED_MOTION_SPATIAL => {
                            let src_y = (y_min as i32 - last_dy).clamp(0, (h.saturating_sub(16)) as i32) as usize;
                            let src_x = (x_min as i32 - last_dx).clamp(0, (w.saturating_sub(16)) as i32) as usize;
                            for cy in 0..16 {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = (src_y + cy) * w + src_x;
                                next_frame[dst_off..dst_off + 16].copy_from_slice(&prev[src_off..src_off + 16]);
                            }
                            apply_v8_spatial(
                                &mut next_frame, w, x_min, y_min, qp,
                                m1_nnz, &mut nnz_idx, m1_pos, &mut pos_idx, m1_val, &mut val_idx,
                            );
                        }
                        MODE_RAW => {
                            let len = bh * bw;
                            let raw = &m2_raw[m2_idx..m2_idx + len];
                            m2_idx += len;
                            for cy in 0..bh {
                                let dst_off = (y_min + cy) * w + x_min;
                                let src_off = cy * bw;
                                next_frame[dst_off..dst_off + bw].copy_from_slice(&raw[src_off..src_off + bw]);
                            }
                        }
                        other => {
                            bail!("Unknown V8 macroblock mode encountered: {}", other);
                        }
                    }

                    for dy in 0..h_mult {
                        let row = (y_idx + dy) * grid_w;
                        for dx in 0..w_mult {
                            processed[row + x_idx + dx] = true;
                        }
                    }
                }
            }

            if has_bg {
                for i in 0..frame_pixels {
                    let nf = next_frame[i];
                    let pf = prev[i];
                    let bg = bg_model[i];
                    if nf.abs_diff(pf) < 2 && (nf as f32 - bg).abs() < 4.0 {
                        let updated = 0.95 * bg + 0.05 * (nf as f32);
                        bg_model[i] = updated;
                        bg_u8[i] = updated.round() as u8;
                    }
                }
            }

            std::mem::swap(&mut prev, &mut next_frame);
            reconstructed_frames.push(prev.clone());
        } else {
            bail!("Unknown V8 frame type: {}", ft);
        }
    }

    let dec_time_s = start_time.elapsed().as_secs_f64();

    Ok(DecodedVideo {
        width: w,
        height: h,
        total_frames: reconstructed_frames.len(),
        is_rgb: false,
        frames: reconstructed_frames,
        dec_time_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v8_varint_and_mv_roundtrip() {
        // Test varint boundary values <128 and >=128
        let mut buf = Vec::new();
        for &val in &[1usize, 127, 128, 300, 8040] {
            if val < 128 {
                buf.push(val as u8);
            } else {
                buf.push(((val & 0x7F) as u8) | 0x80);
                buf.push((val >> 7) as u8);
            }
        }
        let mut idx = 0;
        assert_eq!(read_v8_varint(&buf, &mut idx), 1);
        assert_eq!(read_v8_varint(&buf, &mut idx), 127);
        assert_eq!(read_v8_varint(&buf, &mut idx), 128);
        assert_eq!(read_v8_varint(&buf, &mut idx), 300);
        assert_eq!(read_v8_varint(&buf, &mut idx), 8040);
        assert_eq!(idx, buf.len());

        // Test mv component encoding in [-127..127] and outside
        let mut mv_buf = Vec::new();
        for &mv in &[0i32, -127, 127, -128, 300, -512] {
            if (-127..=127).contains(&mv) {
                mv_buf.push(mv as i8 as u8);
            } else {
                mv_buf.push(-128i8 as u8);
                mv_buf.extend_from_slice(&(mv as i16).to_le_bytes());
            }
        }
        let mut m_idx = 0;
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), 0);
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), -127);
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), 127);
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), -128);
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), 300);
        assert_eq!(read_v8_mv_component(&mv_buf, &mut m_idx), -512);
        assert_eq!(m_idx, mv_buf.len());
    }
}
