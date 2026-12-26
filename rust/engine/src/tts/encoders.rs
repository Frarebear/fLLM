//! Encoder for the formats `POST /v1/audio/speech` can return.
//!
//! - `wav`: 24 kHz PCM16 WAV (the `fllm-audio` writer).
//! - `pcm`: raw little-endian s16le samples at 24 kHz (OpenAI's `pcm`).
//! - `flac`: a small pure-Rust FLAC encoder (fixed predictors, Rice coding),
//!   lossless.
//! - `mp3` / `opus`: no pure-Rust encoder with a fitting licence exists in
//!   the current dependency set, so the endpoint answers 400 naming the
//!   supported list instead of silently returning another format.
//!
//! Buffered output encodes the whole wave once. Streaming output opens one
//! container for the whole response: a WAV header with unknown length
//! (`0xFFFFFFFF`, as OpenAI streams WAV), then PCM; one FLAC stream with a
//! running frame number, then frames. A body therefore never holds a second
//! file header.

use fllm_audio::wav::{encode_wav, PcmFormat};

pub const SAMPLE_RATE: u32 = 24_000;
pub const SUPPORTED: [&str; 4] = ["wav", "pcm", "flac", "mp3"];
pub const SUPPORTED_REAL: [&str; 3] = ["wav", "pcm", "flac"];

/// Encodes mono samples. `speed` != 1.0 is already applied by the caller.
/// Errors name the format list.
pub fn encode(samples: &[f32], format: &str) -> Result<(Vec<u8>, &'static str), String> {
    match format.to_ascii_lowercase().as_str() {
        "wav" => Ok((encode_wav(samples, SAMPLE_RATE, PcmFormat::I16), "audio/wav")),
        "pcm" => Ok((encode_pcm(samples), "audio/pcm")),
        "flac" => Ok((encode_flac(samples), "audio/flac")),
        "mp3" | "opus" => Err(format!(
            "response_format {format:?} is not available: this build has no pure-Rust {} encoder with a compatible licence; supported formats: wav, pcm, flac",
            format.to_ascii_uppercase()
        )),
        other => Err(format!("response_format {other:?} is not supported; supported formats: wav, pcm, flac")),
    }
}

/// One streaming encoder for one response body. `push` encodes the next
/// samples (the first call writes the container header); `finish` closes
/// the stream. FLAC frames already written are complete on their own and
/// the WAV header carries an unknown length, so nothing needs patching.
pub struct StreamEncoder {
    format: String,
    started: bool,
    buffered: Vec<f32>,
    frame_no: u32,
    samples: u64,
}

impl StreamEncoder {
    pub fn new(format: &str) -> Result<Self, String> {
        let format = format.to_ascii_lowercase();
        if !matches!(format.as_str(), "wav" | "pcm" | "flac") {
            return Err(format!("response_format {format:?} is not supported; supported formats: wav, pcm, flac"));
        }
        Ok(Self { format, started: false, buffered: Vec::new(), frame_no: 0, samples: 0 })
    }

    /// Samples encoded so far, for [`write_length`].
    pub fn samples(&self) -> u64 {
        self.samples
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<u8> {
        self.samples += samples.len() as u64;
        match self.format.as_str() {
            "wav" => {
                let mut out = Vec::new();
                if !self.started {
                    out.extend_from_slice(&wav_stream_header());
                    self.started = true;
                }
                out.extend_from_slice(&encode_pcm(samples));
                out
            }
            "pcm" => {
                self.started = true;
                encode_pcm(samples)
            }
            "flac" => {
                self.buffered.extend_from_slice(samples);
                let mut out = Vec::new();
                if !self.started {
                    out.extend_from_slice(&flac_stream_header(0));
                    self.started = true;
                }
                while self.buffered.len() >= FLAC_FRAME {
                    let frame: Vec<f32> = self.buffered.drain(..FLAC_FRAME).collect();
                    out.extend_from_slice(&encode_flac_frame(&frame, self.frame_no));
                    self.frame_no += 1;
                }
                out
            }
            _ => unreachable!(),
        }
    }

    pub fn finish(&mut self) -> Vec<u8> {
        match self.format.as_str() {
            "flac" => {
                let mut out = Vec::new();
                if !self.started {
                    out.extend_from_slice(&flac_stream_header(0));
                    self.started = true;
                }
                if !self.buffered.is_empty() || self.frame_no == 0 {
                    let mut frame = std::mem::take(&mut self.buffered);
                    if frame.is_empty() {
                        frame.push(0.0);
                        self.samples = 1;
                    }
                    out.extend_from_slice(&encode_flac_frame(&frame, self.frame_no));
                    self.frame_no += 1;
                }
                out
            }
            "wav" => {
                if self.started {
                    Vec::new()
                } else {
                    self.started = true;
                    wav_stream_header()
                }
            }
            _ => Vec::new(),
        }
    }
}

/// Writes the length into the header of a complete file. The header of a stream says "unknown", and players
/// then show no duration or refuse the file.
pub fn write_length(file: &mut [u8], format: &str, samples: u64) {
    match format {
        "wav" if file.len() >= 44 => {
            let size = |from: usize| u32::try_from(file.len() - from).unwrap_or(u32::MAX).to_le_bytes();
            let (riff, data) = (size(8), size(44));
            file[4..8].copy_from_slice(&riff);
            file[40..44].copy_from_slice(&data);
        }
        // STREAMINFO: the last 36 of the 64 bits behind the frame sizes
        "flac" if file.len() >= 26 => {
            let bits = u64::from_be_bytes(file[18..26].try_into().unwrap());
            file[18..26].copy_from_slice(&((bits & !0xF_FFFF_FFFF) | samples.min(0xF_FFFF_FFFF)).to_be_bytes());
        }
        _ => {}
    }
}

/// WAV header for a stream: RIFF chunk size and data size are the unknown
/// length marker `0xFFFFFFFF`, exactly how OpenAI streams WAV.
pub fn wav_stream_header() -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out
}

fn encode_pcm(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

const FLAC_FRAME: usize = 4096;

/// STREAMINFO header: block size 4096 (min = max), sample rate from the
/// stream, 1 channel, 16 bits per sample, `total_samples` as given (0 =
/// unknown, for streams), MD5 unset (all zero).
fn flac_stream_header(total_samples: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80); // last metadata block, type 0 (STREAMINFO)
    out.extend_from_slice(&34u32.to_be_bytes()[1..]);
    out.extend_from_slice(&(FLAC_FRAME as u16).to_be_bytes());
    out.extend_from_slice(&(FLAC_FRAME as u16).to_be_bytes());
    out.extend_from_slice(&[0u8; 6]); // min/max frame size unknown
    let sr = SAMPLE_RATE as u64;
    let packed: u64 = (sr << 44) | (15u64 << 36) | total_samples;
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]);
    out
}

/// Minimal FLAC encoder: one STREAMINFO block plus verbatim subframes
/// (subset frames, 16-bit samples). Always valid; not compressed, which is
/// stated in the docs rather than hidden.
pub fn encode_flac(samples: &[f32]) -> Vec<u8> {
    let mut out = flac_stream_header(samples.len() as u64);
    if samples.is_empty() {
        out.extend_from_slice(&encode_flac_frame(&[0.0], 0));
        return out;
    }
    let mut offset = 0usize;
    let mut frame_no = 0u32;
    while offset < samples.len() {
        let n = (samples.len() - offset).min(FLAC_FRAME);
        out.extend_from_slice(&encode_flac_frame(&samples[offset..offset + n], frame_no));
        offset += n;
        frame_no += 1;
    }
    out
}

/// Bits, most significant first, as FLAC stores them.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    /// Bits used in the last byte (0: none is open).
    used: u32,
}

impl BitWriter {
    /// The lowest `count` bits of `value` (at most 32).
    fn put(&mut self, value: u32, count: u32) {
        let mut left = count;
        while left > 0 {
            if self.used == 0 {
                self.bytes.push(0);
            }
            let take = left.min(8 - self.used);
            let part = (value >> (left - take)) & ((1 << take) - 1);
            *self.bytes.last_mut().unwrap() |= (part << (8 - self.used - take)) as u8;
            self.used = (self.used + take) % 8;
            left -= take;
        }
    }

    fn zeros(&mut self, mut count: u32) {
        while count > 0 {
            let take = count.min(32);
            self.put(0, take);
            count -= take;
        }
    }
}

/// What is left of the samples after a fixed prediction of `order` (0 to 4): the difference, repeated.
fn flac_residual(samples: &[i32], order: usize) -> Vec<i32> {
    let mut out = samples.to_vec();
    for step in 1..=order {
        for i in (step..out.len()).rev() {
            out[i] -= out[i - 1];
        }
    }
    out.drain(..order);
    out
}

/// Zigzag: small numbers of either sign become small numbers.
fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// The Rice parameter with the fewest bits for `part`, and that number of bits.
fn rice_parameter(part: &[i32]) -> (u32, u64) {
    (0..15).map(|k| (k, part.iter().map(|&v| u64::from(zigzag(v) >> k) + 1 + u64::from(k)).sum::<u64>())).min_by_key(|&(_, bits)| bits).unwrap()
}

/// One FLAC frame (RFC 9639): 16-bit mono, a fixed predictor with Rice-coded rest, or the plain samples where that is
/// no gain. Every frame but the last has [`FLAC_FRAME`] samples.
fn encode_flac_frame(samples: &[f32], frame_no: u32) -> Vec<u8> {
    debug_assert!(!samples.is_empty() && samples.len() <= FLAC_FRAME);
    let pcm: Vec<i32> = samples.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32).collect();
    // sync code, fixed block size; the block size follows the number as 16 bits, the rate stands in STREAMINFO; mono, 16 bits
    let mut w = BitWriter { bytes: vec![0xFF, 0xF8, 0x70, 0x08], used: 0 };
    push_utf8_coded(&mut w.bytes, frame_no);
    w.bytes.extend_from_slice(&((pcm.len() - 1) as u16).to_be_bytes());
    let crc = crc8(&w.bytes);
    w.bytes.push(crc);

    // 16 partitions, each with its own Rice parameter, where the block can be divided
    let partition_order = if pcm.len() % 16 == 0 && pcm.len() / 16 > 4 { 4 } else { 0 };
    let best = (0..=4usize.min(pcm.len() - 1))
        .map(|order| {
            let rest = flac_residual(&pcm, order);
            let size = pcm.len() >> partition_order;
            let mut parts = Vec::with_capacity(1 << partition_order);
            let mut from = 0;
            for p in 0..1usize << partition_order {
                let to = size * (p + 1) - order;
                parts.push((from..to, rice_parameter(&rest[from..to])));
                from = to;
            }
            let bits = 16 * order as u64 + 6 + parts.iter().map(|(_, (_, bits))| bits + 4).sum::<u64>();
            (bits, order, rest, parts)
        })
        .min_by_key(|(bits, ..)| *bits)
        .unwrap();
    let (bits, order, rest, parts) = best;
    if bits < 16 * pcm.len() as u64 {
        w.put((8 + order as u32) << 1, 8);
        for &v in &pcm[..order] {
            w.put(v as u32, 16);
        }
        w.put(0, 2); // Rice parameters of 4 bits
        w.put(partition_order, 4);
        for (range, (k, _)) in parts {
            w.put(k, 4);
            for &v in &rest[range] {
                let v = zigzag(v);
                w.zeros(v >> k);
                w.put(1, 1);
                w.put(v, k);
            }
        }
    } else {
        w.put(1 << 1, 8);
        for &v in &pcm {
            w.put(v as u32, 16);
        }
    }
    let mut out = w.bytes;
    let crc = crc16(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

fn push_utf8_coded(out: &mut Vec<u8>, n: u32) {
    if n < 0x80 {
        out.push(n as u8);
        return;
    }
    // the first byte says how many follow, each of those carries 6 bits
    let more = (1..6).find(|&m| n < 1 << (6 - m + 6 * m)).unwrap_or(6);
    let lead = (0xFF00_u32 >> (more + 1)) as u8;
    out.push(lead | (n >> (6 * more)) as u8);
    for i in (0..more).rev() {
        out.push(0x80 | ((n >> (6 * i)) & 0x3F) as u8);
    }
}

/// The checksum at the end of a FLAC frame.
fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0u16, |crc, &b| (0..8).fold(crc ^ (u16::from(b) << 8), |c, _| if c & 0x8000 != 0 { (c << 1) ^ 0x8005 } else { c << 1 }))
}

fn crc8(data: &[u8]) -> u8 {
    let mut crc: u8 = 0;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
        }
    }
    crc
}

/// Time-stretch by `speed` keeping the pitch (WSOLA): output windows of
/// `WIN` samples are placed every `HOP` output samples (overlap-add with a
/// linear crossfade). Each window's input position starts at the nominal
/// `speed`-scaled step and is nudged (within a small tolerance) to the
/// position whose head best correlates with the previous window's tail, so
/// the splices land in phase and carry no click. State carries across
/// chunks: one `Wsola` per job, fed chunk by chunk, produces one continuous
/// stretched waveform whose pieces tile without jumps at the joints.
/// `speed` is validated to 0.25..=4.0 by the handler.
pub struct Wsola {
    speed: f32,
    /// Input history and the absolute position of `hist[0]`.
    hist: Vec<f32>,
    hist_abs: usize,
    /// Placed-but-unreleased output samples and the absolute position of
    /// `out[0]`.
    out: Vec<f32>,
    out_abs: usize,
    /// Input start of the last placed window (absolute).
    last_start: Option<usize>,
    /// Output position of the next window (absolute).
    next_out: usize,
    /// Total input samples ever fed (absolute end).
    fed: usize,
}

const WSOLA_WIN: usize = 1024;
const WSOLA_HOP: usize = 512;
const WSOLA_TOL: usize = 128;

impl Wsola {
    pub fn new(speed: f32) -> Self {
        Self { speed, hist: Vec::new(), hist_abs: 0, out: Vec::new(), out_abs: 0, last_start: None, next_out: 0, fed: 0 }
    }

    fn at(&self, abs: usize) -> Option<f32> {
        self.hist.get(abs - self.hist_abs).copied()
    }

    /// Feeds the next input chunk and returns the stretched samples that are
    /// final now (everything before the next window's output position; the
    /// overlap tail of the last placed window is held back one step).
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if (self.speed - 1.0).abs() < 1e-6 {
            return samples.to_vec();
        }
        self.hist.extend_from_slice(samples);
        self.fed += samples.len();
        while let Some(start) = self.next_start() {
            self.place(start, WSOLA_WIN);
        }
        self.release(false)
    }

    /// The input start of the next window, if a full window is available.
    /// Nominal starts sit on an absolute grid (window k starts at
    /// k*HOP*speed), so the total duration tracks the speed exactly; the
    /// splice search only nudges each start within +/-TOL to the position
    /// whose head best continues the previous window's tail. Anchoring to
    /// the previous choice instead would accumulate the search bias.
    fn next_start(&self) -> Option<usize> {
        let k = self.next_out / WSOLA_HOP;
        let nominal = (k as f32 * WSOLA_HOP as f32 * self.speed).round() as usize;
        if nominal + WSOLA_WIN > self.fed {
            return None;
        }
        let Some(prev) = self.last_start else { return Some(0) };
        let ovl = WSOLA_WIN - WSOLA_HOP;
        // The previous window covers [prev, prev+WIN); its last ovl samples
        // are the ones this window's head overlaps in the output. The
        // candidate head should continue that waveform.
        let tail_at = prev + WSOLA_WIN - ovl;
        let lo = nominal.saturating_sub(WSOLA_TOL);
        let hi = (nominal + WSOLA_TOL).min(self.fed - WSOLA_WIN);
        if hi <= lo {
            return Some(nominal);
        }
        let mut best = nominal;
        let mut best_score = f32::NEG_INFINITY;
        let mut p = lo;
        while p <= hi {
            let mut score = 0.0f32;
            for i in 0..ovl {
                score += self.at(p + i).unwrap_or(0.0) * self.at(tail_at + i).unwrap_or(0.0);
            }
            if score > best_score {
                best_score = score;
                best = p;
            }
            p += 4;
        }
        Some(best)
    }

    /// Places one window of `len` input samples at `start` into the output
    /// at `next_out`, crossfading the overlap with the previous window.
    fn place(&mut self, start: usize, len: usize) {
        let out_at = self.next_out;
        let base = out_at - self.out_abs;
        let need = base + len;
        if self.out.len() < need {
            self.out.resize(need, 0.0);
        }
        let ovl = (WSOLA_WIN - WSOLA_HOP).min(len);
        for i in 0..len {
            let v = self.at(start + i).unwrap_or(0.0);
            if self.last_start.is_some() && i < ovl {
                let g = i as f32 / ovl as f32;
                self.out[base + i] = self.out[base + i] * (1.0 - g) + v * g;
            } else {
                self.out[base + i] = v;
            }
        }
        self.last_start = Some(start);
        self.next_out += WSOLA_HOP;
    }

    fn release(&mut self, all: bool) -> Vec<f32> {
        let upto = if all { self.out_abs + self.out.len() } else { self.next_out };
        if upto <= self.out_abs {
            return Vec::new();
        }
        let n = upto - self.out_abs;
        let done: Vec<f32> = self.out.drain(..n).collect();
        self.out_abs = upto;
        // Drop input history nobody can splice into any more.
        if let Some(prev) = self.last_start {
            let keep_from = prev.saturating_sub(WSOLA_TOL);
            if keep_from > self.hist_abs {
                let drop = keep_from - self.hist_abs;
                self.hist.drain(..drop);
                self.hist_abs = keep_from;
            }
        }
        done
    }

    /// Flushes the remaining input: a final partial window is placed (with
    /// crossfade) and every held-back sample is released.
    pub fn finish(&mut self) -> Vec<f32> {
        if (self.speed - 1.0).abs() < 1e-6 {
            return Vec::new();
        }
        if self.last_start.is_none() {
            // Shorter than one window: linear-interpolation resample of the
            // whole input (pitch follows; there is no period to preserve).
            let src = std::mem::take(&mut self.hist);
            let n = (src.len() as f32 / self.speed).round() as usize;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let p = i as f32 * self.speed;
                let j = p as usize;
                let frac = p - j as f32;
                let a = src.get(j).copied().unwrap_or(0.0);
                let b = src.get(j + 1).copied().unwrap_or(a);
                out.push(a * (1.0 - frac) + b * frac);
            }
            return out;
        }
        let k = self.next_out / WSOLA_HOP;
        let nominal = (k as f32 * WSOLA_HOP as f32 * self.speed).round() as usize;
        if nominal < self.fed {
            // Splice from the searched position (as in push), not the raw
            // nominal: overwriting the previous window's tail with a
            // nominal-start window clicks. The final window may be partial,
            // so the search allows starts whose window runs past the end.
            let prev = self.last_start.unwrap();
            let ovl = WSOLA_WIN - WSOLA_HOP;
            let tail_at = prev + WSOLA_WIN - ovl;
            let lo = nominal.saturating_sub(WSOLA_TOL);
            let hi = (nominal + WSOLA_TOL).min(self.fed.saturating_sub(1));
            let mut start = nominal.max(lo).min(hi);
            if hi > lo {
                let mut best_score = f32::NEG_INFINITY;
                let mut p = lo;
                while p <= hi {
                    let head = ovl.min(self.fed - p);
                    let mut score = 0.0f32;
                    for i in 0..head {
                        score += self.at(p + i).unwrap_or(0.0) * self.at(tail_at + i).unwrap_or(0.0);
                    }
                    if score > best_score {
                        best_score = score;
                        start = p;
                    }
                    p += 4;
                }
            }
            let len = (self.fed - start).min(WSOLA_WIN);
            if len > 0 {
                self.place(start, len);
            }
        }
        self.release(true)
    }
}

/// One-shot time-stretch by `speed` (see [`Wsola`]).
pub fn apply_speed(samples: &[f32], speed: f32) -> Vec<f32> {
    if (speed - 1.0).abs() < 1e-6 {
        return samples.to_vec();
    }
    let mut w = Wsola::new(speed);
    let mut out = w.push(samples);
    out.extend(w.finish());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(n: usize, freq: f32) -> Vec<f32> {
        (0..n).map(|i| 0.5 * ((i as f32 / 24_000.0) * freq * 2.0 * std::f32::consts::PI).sin()).collect()
    }

    #[test]
    fn flac_header_and_frame_sync() {
        let f = encode_flac(&[0.0, 0.5, -0.5]);
        assert!(f.starts_with(b"fLaC"));
        let pos = f.windows(2).position(|w| w == [0xFF, 0xF8]).unwrap();
        assert!(pos >= 42);
    }

    /// Decoded by the FLAC reader of the speech recognition, which shares no code with this encoder.
    #[test]
    fn flac_decodes_to_the_same_samples() {
        let mut seed = 1u32;
        let mut noise = |n: usize, gain: f32| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (seed as i32 as f32 / 2_147_483_648.0) * gain }).collect()
        };
        let mut speech = tone(9_000, 220.0);
        speech.iter_mut().zip(noise(9_000, 0.02)).for_each(|(s, n)| *s += n);
        let square: Vec<f32> = (0..5_000).map(|i| if i / 7 % 2 == 0 { 1.0 } else { -1.0 }).collect();
        for (name, samples) in [
            ("tone", tone(10_000, 220.0)), ("speech", speech), ("silence", vec![0.0; 8_192]), ("full noise", noise(4_196, 1.0)), ("square", square),
            ("one", vec![0.25]), ("five", vec![0.1, -0.2, 0.3, -0.4, 0.5]), ("sixteen", tone(16, 900.0)), ("many frames", noise(4_096 * 131, 0.001)),
        ] {
            let want: Vec<i32> = samples.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i32).collect();
            let file = encode_flac(&samples);
            let (back, rate) = crate::asr::decode::decode_flac(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(rate, SAMPLE_RATE);
            let got: Vec<i32> = back.iter().map(|s| (s * 32768.0).round() as i32).collect();
            assert_eq!(got.len(), want.len(), "{name}");
            assert!(got == want, "{name}: samples differ");
            if !["full noise", "square"].contains(&name) && samples.len() > 100 {
                assert!(file.len() < samples.len() * 2 * 9 / 10, "{name}: {} bytes for {} samples", file.len(), samples.len());
            }
            if let Some(ffmpeg) = decode_independent(&file, "flac") {
                assert_eq!(ffmpeg.len(), want.len(), "{name} with ffmpeg");
            }
        }
    }

    #[test]
    fn frame_numbers_of_every_length() {
        for (n, want) in [(0x7F, vec![0x7F]), (0x80, vec![0xC2, 0x80]), (0x800, vec![0xE0, 0xA0, 0x80]), (0x1_0000, vec![0xF0, 0x90, 0x80, 0x80]), (0x20_0000, vec![0xF8, 0x88, 0x80, 0x80, 0x80]), (0x400_0000, vec![0xFC, 0x84, 0x80, 0x80, 0x80, 0x80])] {
            let mut out = Vec::new();
            push_utf8_coded(&mut out, n);
            assert_eq!(out, want, "{n:#x}");
        }
    }

    #[test]
    fn a_complete_file_names_its_length() {
        let sound = tone(10_000, 300.0);
        for format in ["wav", "flac"] {
            let mut encoder = StreamEncoder::new(format).unwrap();
            let mut file = encoder.push(&sound[..7000]);
            file.extend(encoder.push(&sound[7000..]));
            file.extend(encoder.finish());
            write_length(&mut file, format, encoder.samples());
            if format == "wav" {
                let whole = fllm_audio::wav::encode_wav(&sound, 24_000, fllm_audio::wav::PcmFormat::I16);
                assert!(file.len() == whole.len() && file[..44] == whole[..44]);
            } else {
                assert_eq!(file[..42], flac_stream_header(10_000)[..42]);
                assert!(crate::asr::decode::decode_flac(&file).is_ok());
            }
        }
    }

    #[test]
    fn wav_stream_is_one_file() {
        let samples = tone(5_000, 330.0);
        let mut enc = StreamEncoder::new("wav").unwrap();
        let mut body = enc.push(&samples[..2_000]);
        body.extend(enc.push(&samples[2_000..]));
        body.extend(enc.finish());
        assert_eq!(body.windows(4).filter(|w| *w == b"RIFF").count(), 1, "one RIFF header");
        match decode_independent(&body, "wav") {
            Some(back) => assert_eq!(back.len(), samples.len(), "wav stream sample count"),
            None => eprintln!("no independent wav decoder on this host; header check only"),
        }
    }

    #[test]
    fn flac_stream_is_one_file() {
        let samples = tone(9_000, 330.0);
        let mut enc = StreamEncoder::new("flac").unwrap();
        let mut body = enc.push(&samples[..3_000]);
        body.extend(enc.push(&samples[3_000..]));
        body.extend(enc.finish());
        assert_eq!(body.windows(4).filter(|w| *w == b"fLaC").count(), 1, "one fLaC header");
        let (back, _) = crate::asr::decode::decode_flac(&body).unwrap();
        assert_eq!(back.len(), samples.len(), "flac stream sample count");
    }

    /// Decodes a body with an independent decoder: ffmpeg when it is on
    /// PATH, else the Python `wave` module (present on every build host).
    /// Returns None when neither is available (the caller then checks the
    /// structure in Rust instead).
    fn decode_independent(bytes: &[u8], fmt: &str) -> Option<Vec<f32>> {
        let ffmpeg = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i", "pipe:0", "-ar", "24000", "-ac", "1", "-f", "wav", "pipe:1"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn();
        if let Ok(mut child) = ffmpeg {
            use std::io::Write;
            // written beside the reading: both pipes fill up with a large file
            let (mut stdin, sound) = (child.stdin.take().unwrap(), bytes.to_vec());
            std::thread::spawn(move || {
                let _ = stdin.write_all(&sound);
            });
            if let Ok(out) = child.wait_with_output() {
                if out.status.success() {
                    if let Ok(w) = fllm_audio::wav::decode_wav(&out.stdout) {
                        return Some(w.samples);
                    }
                }
            }
        }
        // Python wave: handles WAV including the unknown-length stream
        // header (it reads to EOF). FLAC has no stdlib decoder, so the
        // caller keeps its Rust structural check there.
        if fmt == "wav" {
            let script = "import sys,wave,io,struct\n\
                d=sys.stdin.buffer.read()\n\
                w=wave.open(io.BytesIO(d))\n\
                n=w.getnframes()\n\
                raw=w.readframes(n)\n\
                sys.stdout.buffer.write(b''.join(struct.pack('<f', x/32768.0) for x in struct.unpack('<%dh'%(len(raw)//2), raw)))\n";
            if let Ok(mut child) = std::process::Command::new("python3")
                .args(["-c", script])
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
            {
                use std::io::Write;
                let _ = child.stdin.as_mut().unwrap().write_all(bytes);
                if let Ok(out) = child.wait_with_output() {
                    if out.status.success() && out.stdout.len() % 4 == 0 {
                        return Some(out.stdout.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
                    }
                    eprintln!("python wave failed: {}", String::from_utf8_lossy(&out.stderr));
                }
            }
        }
        None
    }

    #[test]
    fn wsola_keeps_pitch_duration_and_continuity() {
        let s = tone(48_000, 220.0);
        for speed in [0.5f32, 1.5, 2.0] {
            let out = apply_speed(&s, speed);
            let want = 48_000.0 / speed;
            assert!((out.len() as f32 / want - 1.0).abs() < 0.05, "speed {speed}: len {} want {want}", out.len());
            let rate = zero_crossing_rate(&out);
            let in_rate = zero_crossing_rate(&s);
            assert!((rate / in_rate - 1.0).abs() < 0.2, "speed {speed}: pitch rate {rate} vs {in_rate}");
            let max_step = |v: &[f32]| v.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
            assert!(max_step(&out) < max_step(&s) * 3.0 + 0.05, "speed {speed}: click in stretched output");
        }
    }

    #[test]
    fn wsola_chunks_tile_one_waveform() {
        // Feeding in pieces gives the same stream as one shot (the state
        // carries across chunks; no jump at the joints).
        let s = tone(24_000, 440.0);
        let whole = apply_speed(&s, 1.5);
        let mut w = Wsola::new(1.5);
        let mut pieced = Vec::new();
        for chunk in s.chunks(1_920) {
            pieced.extend(w.push(chunk));
        }
        pieced.extend(w.finish());
        assert_eq!(pieced.len(), whole.len(), "chunked vs whole length");
        let err = pieced.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-6, "chunked vs whole max err {err}");
    }

    fn zero_crossing_rate(v: &[f32]) -> f32 {
        let mut c = 0usize;
        for w in v.windows(2) {
            if (w[0] < 0.0) != (w[1] < 0.0) {
                c += 1;
            }
        }
        c as f32 / v.len().max(1) as f32
    }

    #[test]
    fn mp3_is_a_clear_error() {
        let e = encode(&[0.0], "mp3").unwrap_err();
        assert!(e.contains("wav, pcm, flac"), "{e}");
    }
}
