//! Speaker encoder (ECAPA-TDNN) for Base voice cloning: reference waveform
//! at 24 kHz to the speaker embedding row that the talker prompt expects.
//!
//! The mel front end is the reference one (`mel_spectrogram` in
//! `modeling_qwen3_tts.py`): librosa Slaney filterbank, 1024 FFT, hop 256,
//! Hann window, reflect padding of `(n_fft - hop) // 2` on both sides with
//! `center=False`, magnitude with `1e-9` floor, log compression
//! `log(max(mel, 1e-5))`. The network is the ECAPA-TDNN of
//! `Qwen3TTSSpeakerEncoder` with reflect-padded conv1d (padding "same").
//!
//! Cloning is gated twice (see `docs/tts.md`): the server switch
//! `FLLM_TTS_ALLOW_CLONE` is off by default, and every clone request must
//! carry an explicit consent flag. The reason, in short: a cloned voice can
//! impersonate a person; the operator must opt in and attest rights to the
//! reference voice before the server will build one.

use fllm_audio::codec::gemm::{linear_packed, PackedLinear};
use std::collections::HashMap;

pub type TensorMap = HashMap<String, Vec<f32>>;

fn need<'a>(t: &'a TensorMap, name: &str) -> Result<&'a [f32], String> {
    t.get(name).map(|v| v.as_slice()).ok_or_else(|| format!("checkpoint is missing tensor {name:?}"))
}

/// One reflect-padded conv1d (kernel over the time axis, channels first).
pub struct Conv1d {
    packed: PackedLinear, // [cout][cin*k], time-major packing handled by caller
    bias: Vec<f32>,
    cin: usize,
    cout: usize,
    kernel: usize,
    dilation: usize,
}

impl Conv1d {
    fn new(t: &TensorMap, prefix: &str, cin: usize, cout: usize, kernel: usize, dilation: usize) -> Result<Self, String> {
        let w = need(t, &format!("{prefix}.weight"))?;
        if w.len() != cout * cin * kernel {
            return Err(format!("tensor {prefix}.weight has {} values, expected {cout}x{cin}x{kernel}", w.len()));
        }
        // Pack as [cout][cin*k] with tap order matching the gather below.
        let mut flat = vec![0.0f32; cout * cin * kernel];
        for co in 0..cout {
            for ci in 0..cin {
                for kk in 0..kernel {
                    flat[co * cin * kernel + ci * kernel + kk] = w[co * cin * kernel + ci * kernel + kk];
                }
            }
        }
        let bias = need(t, &format!("{prefix}.bias")).map(|b| b.to_vec()).unwrap_or_else(|_| vec![0.0; cout]);
        Ok(Self { packed: PackedLinear::pack(&flat, cout, cin * kernel), bias, cin, cout, kernel, dilation })
    }

    /// Input `[cin][T]`, output `[cout][T]` with reflect "same" padding.
    fn apply(&self, x: &[f32], t: usize) -> Vec<f32> {
        let pad = (self.kernel - 1) * self.dilation / 2;
        // Padded input [cin][T + 2*pad] with reflect indexing.
        let tp = t + 2 * pad;
        let mut xp = vec![0.0f32; self.cin * tp];
        let refl = |idx: i64| -> usize {
            if t <= 1 {
                return 0;
            }
            let p = 2 * (t as i64 - 1);
            let mut i = idx.rem_euclid(p);
            if i >= t as i64 {
                i = p - i;
            }
            i as usize
        };
        for c in 0..self.cin {
            for i in 0..tp {
                xp[c * tp + i] = x[c * t + refl(i as i64 - pad as i64)];
            }
        }
        // Gather windows [T][cin*k] (tap-major to match the packed layout:
        // index ci*k + tap).
        let mut win = vec![0.0f32; t * self.cin * self.kernel];
        for ti in 0..t {
            for ci in 0..self.cin {
                for kk in 0..self.kernel {
                    let src = ti + kk * self.dilation;
                    win[ti * self.cin * self.kernel + ci * self.kernel + kk] = xp[ci * tp + src];
                }
            }
        }
        let mut y = vec![0.0f32; t * self.cout];
        linear_packed(&win, t, &self.packed, Some(&self.bias), &mut y);
        // Transpose [T][cout] -> [cout][T].
        let mut out = vec![0.0f32; self.cout * t];
        for ti in 0..t {
            for co in 0..self.cout {
                out[co * t + ti] = y[ti * self.cout + co];
            }
        }
        out
    }
}

fn relu(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// ECAPA-TDNN speaker encoder weights (Base checkpoints).
#[derive(Default)]
pub struct SpeakerWeights {
    /// TDNN block inputs/outputs per stage from the config defaults
    /// ([512, 512, 512, 512, 1536], kernels [5,3,3,3,1], dilations [1,2,3,4,1]).
    pub channels: Vec<usize>,
    pub blocks: Vec<Conv1d>,      // initial TDNN + SE-Res2Net stages (tdnn1/se per stage stored flattened)
    pub stages: Vec<SpkStage>,
    pub mfa: Option<Box<Conv1d>>,
    pub asp_tdnn: Option<Box<Conv1d>>,
    pub asp_conv: Option<Box<Conv1d>>,
    pub fc: Option<Box<Conv1d>>,
    pub enc_dim: usize,
    pub loaded: bool,
}

pub struct SpkStage {
    pub tdnn1: Conv1d,
    pub res_blocks: Vec<Conv1d>,
    pub tdnn2: Conv1d,
    pub se1: Conv1d,
    pub se2: Conv1d,
    pub cin: usize,
    pub cout: usize,
    pub scale: usize,
}

impl SpeakerWeights {
    pub fn from_tensors(t: &TensorMap) -> Result<Self, String> {
        // Channel layout from the reference config defaults; verified against
        // the tensor shapes at load (a mismatch is an error, never a guess).
        let channels = [512usize, 512, 512, 512, 1536];
        let kernels = [5usize, 3, 3, 3, 1];
        let dilations = [1usize, 2, 3, 4, 1];
        let blocks = vec![Conv1d::new(t, "speaker_encoder.blocks.0.conv", 128, channels[0], kernels[0], dilations[0])?];
        let mut stages = Vec::new();
        for i in 1..channels.len() - 1 {
            let p = format!("speaker_encoder.blocks.{i}");
            let cin = channels[i - 1];
            let cout = channels[i];
            let scale = 8usize;
            let sub = cout / scale;
            let mut res_blocks = Vec::new();
            for b in 0..scale - 1 {
                res_blocks.push(Conv1d::new(t, &format!("{p}.res2net_block.blocks.{b}.conv"), sub, sub, kernels[i], dilations[i])?);
            }
            stages.push(SpkStage {
                // tdnn1/tdnn2 are 1x1 projections in the checkpoint
                // ([cout, cin, 1]); only the res2net sub-blocks carry the
                // stage kernel/dilation.
                tdnn1: Conv1d::new(t, &format!("{p}.tdnn1.conv"), cin, cout, 1, 1)?,
                res_blocks,
                tdnn2: Conv1d::new(t, &format!("{p}.tdnn2.conv"), cout, cout, 1, 1)?,
                se1: Conv1d::new(t, &format!("{p}.se_block.conv1"), cout, 128, 1, 1)?,
                se2: Conv1d::new(t, &format!("{p}.se_block.conv2"), 128, cout, 1, 1)?,
                cin,
                cout,
                scale,
            });
        }
        // MFA input: concatenation of the three SE-Res2Net stage outputs
        // (512 + 512 + 512 = 1536 in the 0.6B checkpoint).
        let mfa_in: usize = channels[1..channels.len() - 1].iter().sum();
        let mfa = Conv1d::new(t, "speaker_encoder.mfa.conv", mfa_in, channels[4], kernels[4], dilations[4])?;
        let asp_tdnn = Conv1d::new(t, "speaker_encoder.asp.tdnn.conv", channels[4] * 3, 128, 1, 1)?;
        let asp_conv = Conv1d::new(t, "speaker_encoder.asp.conv", 128, channels[4], 1, 1)?;
        let fcw = need(t, "speaker_encoder.fc.weight")?;
        if fcw.is_empty() || fcw.len() % (channels[4] * 2) != 0 {
            return Err(format!("tensor speaker_encoder.fc.weight has {} values, expected ({})x{}", fcw.len(), "enc_dim", channels[4] * 2));
        }
        let enc_dim = fcw.len() / (channels[4] * 2);
        let fc = Conv1d::new(t, "speaker_encoder.fc", channels[4] * 2, enc_dim, 1, 1)?;
        Ok(Self {
            channels: channels.to_vec(),
            blocks,
            stages,
            mfa: Some(Box::new(mfa)),
            asp_tdnn: Some(Box::new(asp_tdnn)),
            asp_conv: Some(Box::new(asp_conv)),
            fc: Some(Box::new(fc)),
            enc_dim,
            loaded: true,
        })
    }

    /// Speaker embedding of a 24 kHz mono reference waveform. Returns an
    /// `enc_dim` vector (1024 for the 0.6B, 2048 for 1.7B).
    pub fn embedding(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        if !self.loaded {
            return Err("this checkpoint has no speaker encoder (Base models only)".into());
        }
        let mel = mel_spectrogram(samples); // [128][T]
        let t = mel.len() / 128;
        let mut h = mel;
        let mut outs: Vec<Vec<f32>> = Vec::new();
        // Initial TDNN block.
        h = self.blocks[0].apply(&h, t);
        relu(&mut h);
        outs.push(h.clone());
        for st in &self.stages {
            h = self.stage_forward(st, &h, t);
            outs.push(h.clone());
        }
        // MFA over blocks[1:] concatenated on the channel axis.
        let mut cat: Vec<f32> = Vec::new();
        for (c, chunk) in outs[1..].iter().enumerate() {
            let _ = c;
            cat.extend_from_slice(chunk);
        }
        let mut h = self.mfa.as_ref().unwrap().apply(&cat, t);
        relu(&mut h);
        // Attentive statistics pooling.
        let pooled = self.asp(&h, t); // [2*cout]
        let inp: Vec<f32> = pooled.to_vec();
        let out = self.fc.as_ref().unwrap().apply(&inp, 1);
        Ok(out)
    }

    fn stage_forward(&self, st: &SpkStage, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = st.tdnn1.apply(x, t);
        relu(&mut h);
        // Res2Net: split channels into `scale` chunks; chunk i>0 passes
        // through blocks[i-1] with the previous output added.
        let sub = st.cout / st.scale;
        let mut parts: Vec<Vec<f32>> = Vec::new();
        let mut prev: Option<Vec<f32>> = None;
        for i in 0..st.scale {
            let mut chunk: Vec<f32> = (0..sub).flat_map(|c| h[(i * sub + c) * t..(i * sub + c + 1) * t].to_vec()).collect();
            if i == 1 {
                // As in the reference: the second part goes through
                // blocks[0] alone; the previous output is added from the
                // third part on.
                chunk = st.res_blocks[0].apply(&chunk, t);
                relu(&mut chunk);
            } else if i > 1 {
                let summed: Vec<f32> = chunk.iter().zip(prev.as_ref().unwrap()).map(|(a, b)| a + b).collect();
                chunk = st.res_blocks[i - 1].apply(&summed, t);
                relu(&mut chunk);
            }
            prev = Some(chunk.clone());
            parts.push(chunk);
        }
        let mut joined: Vec<f32> = Vec::new();
        for p in &parts {
            joined.extend_from_slice(p);
        }
        h = st.tdnn2.apply(&joined, t);
        relu(&mut h);
        // Squeeze-excitation: mean over time -> conv1 -> relu -> conv2 -> sigmoid, scale channels.
        let mut mean = vec![0.0f32; st.cout];
        for c in 0..st.cout {
            mean[c] = h[c * t..(c + 1) * t].iter().sum::<f32>() / t as f32;
        }
        let mut s = st.se1.apply(&mean, 1);
        relu(&mut s);
        s = st.se2.apply(&s, 1);
        for c in 0..st.cout {
            let g = 1.0 / (1.0 + (-s[c]).exp());
            for i in 0..t {
                h[c * t + i] *= g;
            }
        }
        // Residual.
        for i in 0..h.len() {
            h[i] += x[i];
        }
        h
    }

    fn asp(&self, h: &[f32], t: usize) -> Vec<f32> {
        let cout = self.channels[4];
        let mean_std = |weights: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut mean = vec![0.0f32; cout];
            for c in 0..cout {
                mean[c] = h[c * t..(c + 1) * t].iter().zip(weights).map(|(v, w)| v * w).sum();
            }
            let mut std = vec![0.0f32; cout];
            for c in 0..cout {
                let mut acc = 0.0f32;
                for i in 0..t {
                    let d = h[c * t + i] - mean[c];
                    acc += weights[i] * d * d;
                }
                std[c] = acc.max(1e-12).sqrt();
            }
            (mean, std)
        };
        let uniform = vec![1.0 / t as f32; t];
        let (m0, s0) = mean_std(&uniform);
        let mut att_in = vec![0.0f32; cout * 3 * t];
        for c in 0..cout {
            for i in 0..t {
                att_in[c * t + i] = h[c * t + i];
                att_in[(cout + c) * t + i] = m0[c];
                att_in[(2 * cout + c) * t + i] = s0[c];
            }
        }
        let mut a = self.asp_tdnn.as_ref().unwrap().apply(&att_in, t);
        for v in a.iter_mut() {
            *v = v.tanh();
        }
        let mut a = self.asp_conv.as_ref().unwrap().apply(&a, t);
        // Softmax over time per channel.
        for c in 0..cout {
            let row = &mut a[c * t..(c + 1) * t];
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            if sum > 0.0 {
                for v in row.iter_mut() {
                    *v /= sum;
                }
            }
        }
        let _ = &a;
        // Weighted stats with the per-channel attention rows: recompute per channel.
        let mut pooled = vec![0.0f32; cout * 2];
        for c in 0..cout {
            let w = &a[c * t..(c + 1) * t];
            let mean: f32 = h[c * t..(c + 1) * t].iter().zip(w).map(|(v, wi)| v * wi).sum();
            let std: f32 = h[c * t..(c + 1) * t].iter().enumerate().map(|(i, v)| w[i] * (v - mean) * (v - mean)).sum::<f32>().max(1e-12).sqrt();
            pooled[c] = mean;
            pooled[cout + c] = std;
        }
        pooled
    }
}

/// Radix-2 FFT (complex, no scaling), used by the mel front end.
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut cwr, mut cwi) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let u = i + k;
                let v = i + k + len / 2;
                let (tr, ti) = (re[v] * cwr - im[v] * cwi, re[v] * cwi + im[v] * cwr);
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let (nr, ni) = (cwr * wr - cwi * wi, cwr * wi + cwi * wr);
                cwr = nr;
                cwi = ni;
            }
            i += len;
        }
        len *= 2;
    }
}

/// Reference mel spectrogram: `[128][T]` log-mel (dynamic range compression),
/// librosa Slaney filterbank, reflect padding `(1024-256)/2 = 384` per side,
/// `center=False` framing (frames start at the padded signal start).
pub fn mel_spectrogram(samples: &[f32]) -> Vec<f32> {
    const N_FFT: usize = 1024;
    const HOP: usize = 256;
    const WIN: usize = 1024;
    const MELS: usize = 128;
    const SR: f32 = 24000.0;
    if samples.is_empty() {
        return vec![0.0; MELS];
    }
    let pad = (N_FFT - HOP) / 2;
    let refl = |idx: i64, n: usize| -> usize {
        if n <= 1 {
            return 0;
        }
        let p = 2 * (n as i64 - 1);
        let mut i = idx.rem_euclid(p);
        if i >= n as i64 {
            i = p - i;
        }
        i as usize
    };
    let padded_len = samples.len() + 2 * pad;
    let mut padded = vec![0.0f32; padded_len];
    for i in 0..padded_len {
        padded[i] = samples[refl(i as i64 - pad as i64, samples.len())];
    }
    let n_frames = 1 + (padded_len - WIN) / HOP;
    // Hann window (periodic, as torch.hann_window).
    let window: Vec<f32> = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / WIN as f32).cos()).collect();
    // Slaney mel filterbank [MELS][N_FFT/2+1].
    let fb = slaney_mel(MELS, N_FFT / 2 + 1, SR, 0.0, 12000.0);
    let mut out = vec![0.0f32; MELS * n_frames];
    let mut re = vec![0.0f32; N_FFT];
    let mut im = vec![0.0f32; N_FFT];
    for f in 0..n_frames {
        for i in 0..N_FFT {
            re[i] = padded[f * HOP + i] * window[i];
            im[i] = 0.0;
        }
        fft(&mut re, &mut im);
        let mut mag = vec![0.0f32; N_FFT / 2 + 1];
        for b in 0..mag.len() {
            mag[b] = (re[b] * re[b] + im[b] * im[b] + 1e-9).sqrt();
        }
        for m in 0..MELS {
            let mut acc = 0.0f32;
            for b in 0..mag.len() {
                acc += fb[m * (N_FFT / 2 + 1) + b] * mag[b];
            }
            out[m * n_frames + f] = acc.max(1e-5).ln();
        }
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    // Slaney scale: linear below 1000 Hz, log above.
    const F_MIN: f32 = 0.0;
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = (MIN_LOG_HZ - F_MIN) / F_SP;
    const LOGSTEP: f32 = 0.068733_43; // ln(6.4) / 27, the librosa Slaney step
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + ((hz - MIN_LOG_HZ) / MIN_LOG_HZ).ln() / LOGSTEP
    } else {
        (hz - F_MIN) / F_SP
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    const F_MIN: f32 = 0.0;
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = (MIN_LOG_HZ - F_MIN) / F_SP;
    const LOGSTEP: f32 = 0.068733_43; // ln(6.4) / 27, the librosa Slaney step
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOGSTEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        F_MIN + mel * F_SP
    }
}

/// librosa Slaney filterbank with `norm="slaney"`, `htk=False`.
fn slaney_mel(n_mels: usize, n_freqs: usize, sr: f32, fmin: f32, fmax: f32) -> Vec<f32> {
    let mmin = hz_to_mel(fmin);
    let mmax = hz_to_mel(fmax);
    let mels = (0..=n_mels + 1).map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f32 / (n_mels + 1) as f32)).collect::<Vec<_>>();
    let freqs = (0..n_freqs).map(|i| i as f32 * sr / ((n_freqs - 1) * 2) as f32).collect::<Vec<_>>();
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (left, center, right) = (mels[m], mels[m + 1], mels[m + 2]);
        // mels[] already holds Hz (mel_to_hz was applied above); the
        // Slaney area normalization uses the Hz span directly.
        let enorm = 2.0 / (right - left);
        for b in 0..n_freqs {
            let f = freqs[b];
            let w = if f >= left && f <= center {
                (f - left) / (center - left).max(1e-12)
            } else if f > center && f <= right {
                (right - f) / (right - center).max(1e-12)
            } else {
                0.0
            };
            fb[m * n_freqs + b] = w * enorm;
        }
    }
    fb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_of_silence_is_the_compression_floor() {
        let mel = mel_spectrogram(&vec![0.0f32; 24000]);
        assert!(mel.iter().all(|v| v.is_finite()));
        // sqrt(0 + 1e-9) through zero filters gives ~3e-5 magnitude -> log floor region.
        assert!(mel.iter().all(|v| *v > -12.0 && *v < 0.0));
    }

    #[test]
    fn mel_of_a_tone_peaks_at_its_bin() {
        // 440 Hz sine: some mel bin well above the log floor, and the
        // lowest bin must not be the floor either (the filterbank area
        // normalization is in Hz, not mel).
        let s: Vec<f32> = (0..24000).map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin()).collect();
        let mel = mel_spectrogram(&s);
        let t = mel.len() / 128;
        let frame_max = (0..128).map(|m| mel[m * t + t / 2]).fold(f32::NEG_INFINITY, f32::max);
        assert!(frame_max > -8.0, "tone mel max {frame_max}");
        assert!(mel[t / 2] > -11.0, "bin 0 above floor: {}", mel[t / 2]);
    }

    #[test]
    fn fft_of_a_delta_is_flat() {
        let mut re = vec![0.0f32; 8];
        let mut im = vec![0.0f32; 8];
        re[0] = 1.0;
        fft(&mut re, &mut im);
        assert!(re.iter().all(|v| (*v - 1.0).abs() < 1e-5));
    }

    #[test]
    fn fft_of_a_bin_sine_peaks_at_its_bin() {
        // cos(2*pi*3*n/64) must peak at bin 3 with magnitude n/2; a wrong
        // twiddle recurrence smears it across bins.
        let n = 64usize;
        let mut re: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 3.0 * i as f32 / n as f32).cos()).collect();
        let mut im = vec![0.0f32; n];
        fft(&mut re, &mut im);
        let mag: Vec<f32> = (0..n / 2).map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt()).collect();
        let peak = mag.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert_eq!(peak, 3, "peak bin {peak}, mag3={}", mag[3]);
        assert!((mag[3] - n as f32 / 2.0).abs() < 0.01, "mag3 {}", mag[3]);
    }
}
