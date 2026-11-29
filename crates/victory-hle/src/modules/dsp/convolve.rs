// From ReTerryDavis/ReVIctory 4de287b4d (zeex64).
//! Convolution for the DSP's convolution streams: uniformly partitioned
//! overlap-add with FFTs of twice the stream's block.
//!
//! The title hands the DSP an impulse response straight from its audio
//! assets and convolves blocks in place with it: the reverb submixes
//! (`Convolution_Reverb`, `Convolution_ER`) and the effects that
//! `audImpulseResponseSound`s load into submixes (message 0x578), which may
//! be inserted on a sound's path (speakers of a TV or a phone). Which layout
//! the hardware takes is not documented, so the response is looked at when
//! a stream is activated ([`analyse`]): plain samples (one channel after the
//! other or interleaved), or spectra of partitions (`P + 1` complex bins
//! each, whose DC and Nyquist bins have no imaginary part).

/// An in-place iterative radix-2 FFT over split real and imaginary parts.
pub struct Fft {
    n: usize,
    /// `exp(-2 pi i k / n)` for `k < n / 2`.
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u32>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n >= 2);
        let bits = n.trailing_zeros();
        let rev = (0..n as u32)
            .map(|i| i.reverse_bits() >> (32 - bits))
            .collect();
        let (cos, sin) = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Fft { n, cos, sin, rev }
    }

    /// Forward transform (no scaling); `inverse` conjugates the twiddles
    /// and scales by `1 / n`.
    pub fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert!(re.len() == n && im.len() == n);
        for i in 0..n {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
        if inverse {
            let scale = 1.0 / n as f32;
            re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
        }
    }
}

/// How an impulse response is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Samples; with two channels, `planar` is one channel after the other
    /// (else interleaved).
    Samples { planar: bool },
    /// Per channel (one after the other), partitions of `P + 1` complex
    /// bins, real and imaginary interleaved.
    Spectra,
}

/// What [`analyse`] found in an impulse response.
#[derive(Debug, Clone, Copy)]
pub struct Analysis {
    pub finite: bool,
    pub peak: f32,
    pub peak_at: usize,
    /// The layout it most likely has; `None` when it looks like neither.
    pub layout: Option<Layout>,
}

/// Looks at `ir` (`channels` of them) for streams of `p`-frame blocks.
pub fn analyse(ir: &[f32], channels: usize, p: usize) -> Analysis {
    let finite = ir.iter().all(|v| v.is_finite());
    let (peak_at, peak) =
        ir.iter()
            .map(|v| v.abs())
            .enumerate()
            .fold(
                (0, 0.0f32),
                |best, (i, v)| if v > best.1 { (i, v) } else { best },
            );
    let layout = if !finite || ir.is_empty() {
        None
    } else if looks_like_spectra(ir, channels, p) {
        Some(Layout::Spectra)
    } else if peak <= 4.0 {
        // Normalized samples; spectra of partitions with any energy have
        // bins well above that.
        Some(Layout::Samples {
            planar: channels == 2 && looks_planar(ir),
        })
    } else {
        None
    };
    Analysis {
        finite,
        peak,
        peak_at,
        layout,
    }
}

/// Partitions of `p + 1` interleaved complex bins: every partition with
/// energy has exactly zero imaginary parts at DC and Nyquist, which samples
/// (lengths not a multiple of `2p + 2`) essentially never have.
fn looks_like_spectra(ir: &[f32], channels: usize, p: usize) -> bool {
    let part = 2 * (p + 1);
    if !ir.len().is_multiple_of(channels * part) {
        return false;
    }
    let mut with_energy = 0;
    for chunk in ir.chunks_exact(part) {
        if chunk.iter().all(|&v| v == 0.0) {
            continue;
        }
        if chunk[1] != 0.0 || chunk[part - 1] != 0.0 {
            return false;
        }
        with_energy += 1;
    }
    with_energy > 0
}

/// Two channels one after the other: the second starts with its direct
/// sound, louder than the tail that ends the first. Interleaved ones have
/// tail on both sides of the middle.
fn looks_planar(ir: &[f32]) -> bool {
    let half = ir.len() / 2;
    let window = (half / 8).clamp(1, 2048);
    let energy = |s: &[f32]| s.iter().map(|v| v * v).sum::<f32>();
    let end_of_first = energy(&ir[half - window..half]);
    let start_of_second = energy(&ir[half..half + window]);
    start_of_second > 4.0 * end_of_first.max(f32::MIN_POSITIVE)
}

/// One stream's convolution state.
pub struct Convolver {
    p: usize,
    fft: Fft,
    /// Stream channels.
    channels: usize,
    /// Partitions per response channel.
    parts: usize,
    /// Per response channel, partition spectra (bins `0..=p`).
    h_re: Vec<Vec<f32>>,
    h_im: Vec<Vec<f32>>,
    /// Per stream channel, the last `parts` input spectra, newest at `at`.
    x_re: Vec<Vec<f32>>,
    x_im: Vec<Vec<f32>>,
    at: usize,
    /// Per stream channel, the second half of the last block's result.
    tail: Vec<Vec<f32>>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Convolver {
    /// A convolver of `p`-frame blocks of `channels` channels with `ir`
    /// (`ir_channels` channels laid out as `layout`), keeping at most
    /// `max_taps` taps of each channel.
    pub fn new(
        ir: &[f32],
        ir_channels: usize,
        layout: Layout,
        p: usize,
        channels: usize,
        max_taps: usize,
    ) -> Convolver {
        let n = 2 * p;
        let fft = Fft::new(n);
        let bins = p + 1;
        let ir_channels = ir_channels.clamp(1, 2);
        let per_channel = ir.len() / ir_channels;
        let max_parts = max_taps.div_ceil(p).max(1);
        let (mut h_re, mut h_im) = (Vec::new(), Vec::new());
        let parts;
        match layout {
            Layout::Samples { planar } => {
                let taps = per_channel.min(max_parts * p);
                parts = taps.div_ceil(p).max(1);
                // A truncated response fades out over its last partition.
                let fade_from = if taps < per_channel {
                    taps.saturating_sub(p)
                } else {
                    taps
                };
                for c in 0..ir_channels {
                    let tap = |i: usize| -> f32 {
                        let v = if ir_channels == 1 {
                            ir[i]
                        } else if planar {
                            ir[c * per_channel + i]
                        } else {
                            ir[i * 2 + c]
                        };
                        if i >= fade_from {
                            v * (taps - i) as f32 / (taps - fade_from) as f32
                        } else {
                            v
                        }
                    };
                    let (mut cre, mut cim) = (vec![0.0; parts * bins], vec![0.0; parts * bins]);
                    let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
                    for k in 0..parts {
                        re.fill(0.0);
                        im.fill(0.0);
                        for (j, v) in re.iter_mut().take(p).enumerate() {
                            let i = k * p + j;
                            if i < taps {
                                *v = tap(i);
                            }
                        }
                        fft.run(&mut re, &mut im, false);
                        cre[k * bins..][..bins].copy_from_slice(&re[..bins]);
                        cim[k * bins..][..bins].copy_from_slice(&im[..bins]);
                    }
                    h_re.push(cre);
                    h_im.push(cim);
                }
            }
            Layout::Spectra => {
                let part = 2 * bins;
                parts = (per_channel / part).clamp(1, max_parts);
                for c in 0..ir_channels {
                    let base = &ir[c * per_channel..];
                    let (mut cre, mut cim) = (vec![0.0; parts * bins], vec![0.0; parts * bins]);
                    for k in 0..parts.min(per_channel / part) {
                        for b in 0..bins {
                            cre[k * bins + b] = base[k * part + 2 * b];
                            cim[k * bins + b] = base[k * part + 2 * b + 1];
                        }
                    }
                    h_re.push(cre);
                    h_im.push(cim);
                }
            }
        }
        Convolver {
            p,
            fft,
            channels,
            parts,
            h_re,
            h_im,
            x_re: vec![vec![0.0; parts * bins]; channels],
            x_im: vec![vec![0.0; parts * bins]; channels],
            at: 0,
            tail: vec![vec![0.0; p]; channels],
            re: vec![0.0; n],
            im: vec![0.0; n],
        }
    }

    pub fn partitions(&self) -> usize {
        self.parts
    }

    /// Convolves one block: `input` and `output` hold `p` frames of each
    /// channel, one channel after the other; channel `c` is scaled by
    /// `gains[c]`.
    pub fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let (p, bins, n) = (self.p, self.p + 1, 2 * self.p);
        self.at = (self.at + self.parts - 1) % self.parts;
        for c in 0..self.channels {
            let (re, im) = (&mut self.re, &mut self.im);
            re.fill(0.0);
            im.fill(0.0);
            re[..p].copy_from_slice(&input[c * p..][..p]);
            self.fft.run(re, im, false);
            let slot = self.at * bins;
            self.x_re[c][slot..][..bins].copy_from_slice(&re[..bins]);
            self.x_im[c][slot..][..bins].copy_from_slice(&im[..bins]);

            // Y = sum over partitions k of X[now - k] H[k], bins 0..=p.
            let h = c.min(self.h_re.len() - 1);
            let (hr, hi) = (&self.h_re[h], &self.h_im[h]);
            let (xr, xi) = (&self.x_re[c], &self.x_im[c]);
            re.fill(0.0);
            im.fill(0.0);
            for k in 0..self.parts {
                let x = ((self.at + k) % self.parts) * bins;
                let hk = k * bins;
                for b in 0..bins {
                    let (ar, ai) = (xr[x + b], xi[x + b]);
                    let (br, bi) = (hr[hk + b], hi[hk + b]);
                    re[b] += ar * br - ai * bi;
                    im[b] += ar * bi + ai * br;
                }
            }
            // A real result: the other half mirrors the first.
            for b in 1..p {
                re[n - b] = re[b];
                im[n - b] = -im[b];
            }
            self.fft.run(re, im, true);
            let gain = gains[c.min(1)];
            let out = &mut output[c * p..][..p];
            let tail = &mut self.tail[c];
            for j in 0..p {
                out[j] = (re[j] + tail[j]) * gain;
                tail[j] = re[p + j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(x: &[f32], h: &[f32]) -> Vec<f32> {
        (0..x.len())
            .map(|i| {
                (0..h.len())
                    .filter(|&k| k <= i)
                    .map(|k| x[i - k] * h[k])
                    .sum()
            })
            .collect()
    }

    fn signal(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn fft_round_trips() {
        let fft = Fft::new(64);
        let x = signal(64, 1);
        let (mut re, mut im) = (x.clone(), vec![0.0; 64]);
        fft.run(&mut re, &mut im, false);
        // DC is the sum.
        assert!((re[0] - x.iter().sum::<f32>()).abs() < 1e-4);
        fft.run(&mut re, &mut im, true);
        for (a, b) in re.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn matches_direct_convolution_across_partitions() {
        let p = 16;
        let h = signal(50, 7); // 4 partitions, the last one partial
        let x = signal(p * 6, 3);
        let want = direct(&x, &h);
        let mut conv = Convolver::new(&h, 1, Layout::Samples { planar: false }, p, 1, 1 << 20);
        assert_eq!(conv.partitions(), 4);
        let mut got = vec![0.0; x.len()];
        for (i, block) in x.chunks(p).enumerate() {
            conv.process(block, &mut got[i * p..][..p], [1.0, 1.0]);
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn stereo_responses_planar_and_interleaved() {
        let p = 8;
        let (hl, hr) = (signal(20, 11), signal(20, 12));
        let planar: Vec<f32> = hl.iter().chain(&hr).copied().collect();
        let interleaved: Vec<f32> = hl.iter().zip(&hr).flat_map(|(&l, &r)| [l, r]).collect();
        let (xl, xr) = (signal(p * 4, 5), signal(p * 4, 6));
        let (wl, wr) = (direct(&xl, &hl), direct(&xr, &hr));
        for (ir, planar) in [(&planar, true), (&interleaved, false)] {
            let mut conv = Convolver::new(ir, 2, Layout::Samples { planar }, p, 2, 1 << 20);
            for i in 0..4 {
                let input: Vec<f32> = xl[i * p..][..p]
                    .iter()
                    .chain(&xr[i * p..][..p])
                    .copied()
                    .collect();
                let mut out = vec![0.0; 2 * p];
                conv.process(&input, &mut out, [1.0, 0.5]);
                for j in 0..p {
                    assert!((out[j] - wl[i * p + j]).abs() < 1e-4);
                    assert!((out[p + j] - 0.5 * wr[i * p + j]).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn spectra_convolve_like_their_samples() {
        let p = 8;
        let h = signal(24, 9);
        // The same response as partition spectra, as `analyse` expects them.
        let fft = Fft::new(2 * p);
        let mut spectra = Vec::new();
        for part in h.chunks(p) {
            let (mut re, mut im) = (vec![0.0; 2 * p], vec![0.0; 2 * p]);
            re[..part.len()].copy_from_slice(part);
            fft.run(&mut re, &mut im, false);
            for b in 0..=p {
                spectra.push(re[b]);
                // Exactly zero, as the hardware's tools would write it.
                spectra.push(if b == 0 || b == p { 0.0 } else { im[b] });
            }
        }
        assert_eq!(analyse(&spectra, 1, p).layout, Some(Layout::Spectra));
        let x = signal(p * 5, 2);
        let want = direct(&x, &h);
        let mut conv = Convolver::new(&spectra, 1, Layout::Spectra, p, 1, 1 << 20);
        let mut got = vec![0.0; x.len()];
        for (i, block) in x.chunks(p).enumerate() {
            conv.process(block, &mut got[i * p..][..p], [1.0, 1.0]);
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn analysis_tells_layouts_apart() {
        // A decaying stereo response, one channel after the other.
        let decay = |n: usize, seed| -> Vec<f32> {
            signal(n, seed)
                .iter()
                .enumerate()
                .map(|(i, v)| v * (-(i as f32) / 200.0).exp())
                .collect()
        };
        let (l, r) = (decay(3000, 1), decay(3000, 2));
        let planar: Vec<f32> = l.iter().chain(&r).copied().collect();
        let interleaved: Vec<f32> = l.iter().zip(&r).flat_map(|(&a, &b)| [a, b]).collect();
        assert_eq!(
            analyse(&planar, 2, 1024).layout,
            Some(Layout::Samples { planar: true })
        );
        assert_eq!(
            analyse(&interleaved, 2, 1024).layout,
            Some(Layout::Samples { planar: false })
        );
        assert_eq!(
            analyse(&l, 1, 1024).layout,
            Some(Layout::Samples { planar: false })
        );
        // Loud, unrecognised data is not taken for samples.
        let loud: Vec<f32> = signal(4096, 3).iter().map(|v| v * 100.0).collect();
        assert_eq!(analyse(&loud, 1, 1024).layout, None);
        assert_eq!(analyse(&[f32::NAN, 0.0], 1, 1024).layout, None);
    }

    #[test]
    fn long_responses_are_truncated_with_a_fade() {
        let p = 16;
        let h = vec![1.0; p * 10];
        let conv = Convolver::new(&h, 1, Layout::Samples { planar: false }, p, 1, p * 3);
        assert_eq!(conv.partitions(), 3);
    }
}
