//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Convolution streams are convolved here ([`convolve`]): the title runs
//! them in place on a submix's blocks and puts the result back, so a
//! convolution left silent silences everything that goes through it, not
//! only reverb: the effects an `audImpulseResponseSound` loads into a
//! submix (message 0x578, the title's `FUN_14007cf90`), such as the
//! speakers of the world's TVs and of phones. Which layout the hardware
//! takes impulse responses in is not documented; each stream's response is
//! looked at when it is activated and the choice is logged
//! (`VICTORY_DSP_CONVOLUTION`: `auto`, the default; `samples` to convolve
//! any response as samples; `dry` to pass blocks through unconvolved; `0`
//! for silence, as before). Responses are cut at `VICTORY_DSP_IR_S`
//! seconds (6), since a block is convolved on the title's mixer thread (a
//! 6 s stereo response takes about 0.6 ms per 1024-frame block, 21 ms of
//! sound, in a release build).
//!
//! Other block transforms (mono streams without a response) are not
//! computed: their outputs are silence.
// shortcut: other transforms output zeros; the title's only one (four
// channels of 1024 floats, `FUN_1443b3980`) never reads its output back
// into a mix.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

// From ReTerryDavis/ReVIctory 4de287b4d (convolution streams convolved).
mod convolve;

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use convolve::{Convolver, Layout};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

/// What convolution streams do (`VICTORY_DSP_CONVOLUTION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Convolve responses whose layout is recognised; others are silent.
    Auto,
    /// Convolve every response as samples.
    Samples,
    /// Pass blocks through.
    Dry,
    Silent,
}

fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "auto" | "1") => Mode::Auto,
        Some("samples" | "time") => Mode::Samples,
        Some("dry") => Mode::Dry,
        Some("0" | "silent") => Mode::Silent,
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_DSP_CONVOLUTION: expected auto, samples, dry or 0");
            Mode::Auto
        }
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_DSP_CONVOLUTION").ok().as_deref());
        tracing::info!(?mode, max_ir_s = max_ir_seconds(), "audio DSP convolution");
        mode
    })
}

/// Longest response kept, in seconds (`VICTORY_DSP_IR_S`).
fn max_ir_seconds() -> f32 {
    static S: OnceLock<f32> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_DSP_IR_S")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|s| *s > 0.0)
            .unwrap_or(6.0)
    })
}

/// The DSP runs at 48 kHz.
const RATE: f32 = 48_000.0;

/// Activations logged at info level; later ones go to the debug log.
static ACTIVATIONS: AtomicU32 = AtomicU32::new(0);
const LOGGED_ACTIVATIONS: u32 = 48;

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
/// The response has two channels (the title's `FUN_14003b770` sets it for
/// responses whose asset has two).
const STEREO_RESPONSE: u32 = 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    work: Work,
    flow: Flow,
}

/// What a stream's commands do with their blocks.
enum Work {
    Silence,
    Dry,
    Convolve(Box<Convolver>),
}

/// What went through a stream, for the log.
#[derive(Default)]
struct Flow {
    /// Its activation number.
    id: u32,
    blocks: u64,
    /// Blocks with any sound in.
    heard: u64,
    peak_in: f32,
    peak_out: f32,
}

impl Flow {
    fn note(&mut self, input: &[f32], output: &[f32]) {
        let peak = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let (pin, pout) = (peak(input), peak(output));
        self.blocks += 1;
        if pin > 0.0 {
            self.heard += 1;
            if self.heard == 1 && self.id < LOGGED_ACTIVATIONS {
                tracing::info!(
                    stream = self.id,
                    peak_in = pin,
                    peak_out = pout,
                    "audio DSP stream: first block with sound"
                );
            }
        }
        self.peak_in = self.peak_in.max(pin);
        self.peak_out = self.peak_out.max(pout);
    }
}

/// What a convolution stream does with `ir`, logged.
fn convolution_work(desc: &StreamDesc, id: u32) -> Work {
    let (options, frames, channels, ir_floats, ir) =
        (desc.options, desc.frames, desc.channels, desc.ir_floats, desc.ir);
    let ir_channels = if options & STEREO_RESPONSE != 0 { 2 } else { 1 };
    let ir: &[f32] = if ir.is_null() || ir_floats == 0 {
        &[]
    } else {
        // SAFETY: the title's response, `ir_floats` floats long.
        unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) }
    };
    let p = frames as usize;
    let analysis = convolve::analyse(ir, ir_channels, p);
    let mode = mode();
    let layout = match mode {
        Mode::Auto => analysis.layout,
        Mode::Samples => Some(analysis.layout.unwrap_or(Layout::Samples { planar: false })),
        Mode::Dry | Mode::Silent => None,
    };
    let max_taps = (max_ir_seconds() * RATE) as usize;
    let work = match (mode, layout) {
        (Mode::Dry, _) => Work::Dry,
        (_, Some(layout)) if !ir.is_empty() => Work::Convolve(Box::new(Convolver::new(
            ir,
            ir_channels,
            layout,
            p,
            channels as usize,
            max_taps,
        ))),
        _ => Work::Silence,
    };
    let (what, partitions) = match &work {
        Work::Silence => ("silence", 0),
        Work::Dry => ("dry", 0),
        Work::Convolve(c) => ("convolved", c.partitions()),
    };
    let head: Vec<f32> = ir.iter().take(6).copied().collect();
    macro_rules! log {
        ($level:ident) => {
            tracing::$level!(
                stream = id,
                options,
                frames,
                channels,
                ir_channels,
                ir_floats,
                ir_ms = ir_floats as f32 / ir_channels as f32 / RATE * 1000.0,
                peak = analysis.peak,
                peak_at = analysis.peak_at,
                ?head,
                layout = ?analysis.layout,
                partitions,
                what,
                "audio DSP convolution stream"
            )
        };
    }
    if id < LOGGED_ACTIVATIONS {
        log!(info);
    } else {
        log!(debug);
    }
    if what == "silence" && mode == Mode::Auto && id < LOGGED_ACTIVATIONS {
        tracing::warn!(
            stream = id,
            finite = analysis.finite,
            "audio DSP: impulse response layout not recognised; this convolution stays silent \
             (VICTORY_DSP_CONVOLUTION=samples or dry to try)"
        );
    }
    work
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let id = ACTIVATIONS.fetch_add(1, Ordering::Relaxed);
    let work = if kind == CONVOLUTION {
        convolution_work(desc, id)
    } else {
        Work::Silence
    };
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        work,
        flow: Flow {
            id,
            ..Flow::default()
        },
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    let flow = &stream.flow;
    if !matches!(stream.work, Work::Silence) && flow.id < LOGGED_ACTIVATIONS {
        tracing::info!(
            stream = flow.id,
            blocks = flow.blocks,
            with_sound = flow.heard,
            peak_in = flow.peak_in,
            peak_out = flow.peak_out,
            "audio DSP stream deactivated"
        );
    }
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Completes the command at once: its output block is the input convolved
/// (or passed through, or silence; see the module comment).
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    if !command.output.is_null() {
        let samples = (stream.frames * stream.channels) as usize;
        // SAFETY: the title's output buffer holds one block of the stream,
        // one channel after the other (the title's `FUN_1443b2a40` reads
        // it back that way).
        let output = unsafe { std::slice::from_raw_parts_mut(command.output, samples) };
        let input = (!command.input.is_null())
            // SAFETY: as the output; the input block may be the output.
            .then(|| unsafe { std::slice::from_raw_parts(command.input, samples) }.to_vec());
        let gains = command.gains;
        match (&mut stream.work, &input) {
            (Work::Convolve(conv), Some(input)) => conv.process(input, output, gains),
            (Work::Dry, Some(input)) => {
                let frames = stream.frames as usize;
                for (i, (o, v)) in output.iter_mut().zip(input).enumerate() {
                    *o = v * gains[(i / frames).min(1)];
                }
            }
            _ => output.fill(0.0),
        }
        if let (false, Some(input)) = (matches!(stream.work, Work::Silence), &input) {
            stream.flow.note(input, output);
        }
    }
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe { ((*status).completed, (*status).result) };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // A response that delays by 3 samples and halves, given in place
        // (input and output the same block, as the title's submix does).
        let mut ir = vec![0f32; 0x800];
        ir[3] = 0.5;
        let desc = StreamDesc {
            ir: ir.as_ptr(),
            ..desc
        };
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut block: Vec<f32> = (0..0x800).map(|i| (i % 7) as f32 / 7.0).collect();
        let original = block.clone();
        let command = Command {
            gains: [1.0, 1.0],
            input: block.as_ptr(),
            output: block.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for channel in 0..2 {
            let (got, sent) = (&block[channel * 0x400..][..0x400], &original[channel * 0x400..][..0x400]);
            assert!(got[..3].iter().all(|v| v.abs() < 1e-5));
            for i in 3..0x400 {
                assert!((got[i] - 0.5 * sent[i - 3]).abs() < 1e-4);
            }
        }
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
