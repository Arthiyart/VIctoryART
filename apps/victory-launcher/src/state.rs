//! The launcher's remembered choices (`%LOCALAPPDATA%\VIctory\launcher.json`,
//! the same file and keys the former PowerShell launcher used) and the
//! repository lookup. Platform-neutral so it can be unit-tested.

use std::path::{Path, PathBuf};

pub const PLAY_SCRIPT: &str = "Play-VIctory.cmd";
pub const GAME_EXE: &str = "game_scarlett_master.exe";
pub const FFX_FRAMEGEN_DLL: &str = "amd_fidelityfx_framegeneration_dx12.dll";
pub const FFX_UPSCALER_DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";

/// FSR 4 choices: (value of `VICTORY_FSR_4K`, label). `off` is the title's
/// own upscaler (no `VICTORY_FSR_4K`).
pub const FSR_CHOICES: [(&str, &str); 6] = [
    ("off", "Non (upscaler du jeu)"),
    ("ultra-performance", "Ultra performance"),
    ("performance", "Performance"),
    ("balanced", "Moyen (équilibré)"),
    ("quality", "Élevé (qualité)"),
    ("native", "Natif (anti-aliasing)"),
];
pub const DEFAULT_GAME_FOLDER: &str = "game";

/// The output sizes the title has a display mode for (its own list).
pub const OUTPUT_MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// The largest of the title's output sizes that fits a screen of
/// `width` x `height` pixels (1280x720 on a smaller one).
/// FSR sharpening choices: (value of `VICTORY_FSR_SHARPNESS`, label);
/// `game` keeps the title's own.
pub const SHARPNESS_CHOICES: [(&str, &str); 6] = [
    ("game", "Celle du jeu"),
    ("0", "Aucune (0 %)"),
    ("0.25", "Légère (25 %)"),
    ("0.5", "Moyenne (50 %)"),
    ("0.75", "Forte (75 %)"),
    ("1", "Maximale (100 %)"),
];

/// Output size choices: `auto` (the screen's) or one of [`OUTPUT_MODES`]
/// as `WxH`; above the screen the picture is made larger and shrunk to
/// it (sharper, slower).
pub const RESOLUTION_CHOICES: [(&str, &str); 6] = [
    ("auto", "Auto (écran)"),
    ("1280x720", "1280 x 720 (720p)"),
    ("1664x936", "1664 x 936"),
    ("1920x1080", "1920 x 1080 (1080p)"),
    ("2560x1440", "2560 x 1440 (2K)"),
    ("3840x2160", "3840 x 2160 (4K)"),
];

/// `WxH` as numbers.
pub fn parse_size(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

pub fn output_for_screen(width: u32, height: u32) -> (u32, u32) {
    OUTPUT_MODES
        .iter()
        .rev()
        .copied()
        .find(|&(w, h)| w <= width && h <= height)
        .unwrap_or(OUTPUT_MODES[0])
}

/// The title's own upscaler's render scale for an output height: native
/// up to 1440 lines, 2/3 above (4K renders 2560x1440, as before).
pub fn own_render_scale(height: u32) -> f32 {
    if height <= 1440 { 1.0 } else { 2.0 / 3.0 }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    /// `series-s` or `series-x`.
    pub console: String,
    pub ray_tracing: bool,
    pub frame_gen: bool,
    /// One of [`FSR_CHOICES`]' values; `off` without FSR 4.
    pub fsr: String,
    /// One of [`SHARPNESS_CHOICES`]' values.
    pub sharpness: String,
    /// One of [`RESOLUTION_CHOICES`]' values.
    pub resolution: String,
    /// Keyboard and mouse played as a pad (`VICTORY_KBM_PC=1`).
    pub kbm: bool,
    /// Empty when never chosen here.
    pub game_dir: String,
}

impl Default for State {
    fn default() -> Self {
        Self {
            console: "series-x".into(),
            ray_tracing: false,
            frame_gen: false,
            fsr: "off".into(),
            sharpness: "game".into(),
            resolution: "auto".into(),
            kbm: false,
            game_dir: String::new(),
        }
    }
}

impl State {
    pub fn series_x(&self) -> bool {
        self.console == "series-x"
    }

    /// Reads the file's text like the PowerShell launcher did: known keys
    /// override the defaults, nulls and unknown keys are ignored, values are
    /// coerced (`[bool]`, `[string]`), anything malformed keeps the defaults.
    pub fn parse(text: &str) -> State {
        let mut state = State::default();
        if let Some(fields) = parse_flat_object(text) {
            for (key, value) in fields {
                match (key.as_str(), value) {
                    (_, Value::Null) => {}
                    ("console", v) => state.console = v.as_string(),
                    ("rayTracing", v) => state.ray_tracing = v.as_bool(),
                    ("frameGen", v) => state.frame_gen = v.as_bool(),
                    ("fsr", v) => state.fsr = v.as_string(),
                    ("sharpness", v) => state.sharpness = v.as_string(),
                    ("resolution", v) => state.resolution = v.as_string(),
                    ("kbm", v) => state.kbm = v.as_bool(),
                    ("gameDir", v) => state.game_dir = v.as_string(),
                    _ => {}
                }
            }
        }
        state.console = if state.console.eq_ignore_ascii_case("series-s") {
            "series-s"
        } else {
            "series-x"
        }
        .into();
        if !FSR_CHOICES.iter().any(|(v, _)| *v == state.fsr) {
            state.fsr = "off".into();
        }
        if !SHARPNESS_CHOICES.iter().any(|(v, _)| *v == state.sharpness) {
            state.sharpness = "game".into();
        }
        if !RESOLUTION_CHOICES.iter().any(|(v, _)| *v == state.resolution) {
            state.resolution = "auto".into();
        }
        state
    }

    /// The index of [`State::sharpness`] in [`SHARPNESS_CHOICES`].
    pub fn sharpness_index(&self) -> usize {
        SHARPNESS_CHOICES.iter().position(|(v, _)| *v == self.sharpness).unwrap_or(0)
    }

    /// The index of [`State::resolution`] in [`RESOLUTION_CHOICES`].
    pub fn resolution_index(&self) -> usize {
        RESOLUTION_CHOICES.iter().position(|(v, _)| *v == self.resolution).unwrap_or(0)
    }

    /// The index of [`State::fsr`] in [`FSR_CHOICES`].
    pub fn fsr_index(&self) -> usize {
        FSR_CHOICES.iter().position(|(v, _)| *v == self.fsr).unwrap_or(0)
    }

    /// The same layout `ConvertTo-Json` wrote.
    pub fn to_json(&self) -> String {
        format!(
            "{{\r\n    \"console\":  {},\r\n    \"rayTracing\":  {},\r\n    \"frameGen\":  {},\r\n    \"fsr\":  {},\r\n    \"sharpness\":  {},\r\n    \"resolution\":  {},\r\n    \"kbm\":  {},\r\n    \"gameDir\":  {}\r\n}}\r\n",
            json_string(&self.console),
            self.ray_tracing,
            self.frame_gen,
            json_string(&self.fsr),
            json_string(&self.sharpness),
            json_string(&self.resolution),
            self.kbm,
            json_string(&self.game_dir)
        )
    }
}

/// The repository: the first of `start` and its parents holding
/// `Play-VIctory.cmd` (the exe sits at the root of a release, or in
/// `target\release\` of a checkout).
pub fn find_repo(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(PLAY_SCRIPT).is_file())
        .map(Path::to_path_buf)
}

/// The game folder as Play-VIctory.cmd will look for it.
pub fn game_dir(state: &State, env_game_dir: Option<&str>, repo: &Path) -> PathBuf {
    if !state.game_dir.is_empty() {
        return PathBuf::from(&state.game_dir);
    }
    if let Some(dir) = env_game_dir.filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
    }
    repo.join("..").join(DEFAULT_GAME_FOLDER)
}

pub fn has_game(dir: &Path) -> bool {
    dir.join(GAME_EXE).is_file()
}

#[derive(Debug, Clone, PartialEq)]
enum Value {
    Str(String),
    Bool(bool),
    Num(String),
    Null,
    Other,
}

impl Value {
    fn as_bool(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            Value::Str(s) => !s.is_empty(),
            Value::Num(n) => n.parse::<f64>().map(|v| v != 0.0).unwrap_or(false),
            Value::Null => false,
            Value::Other => true,
        }
    }
    fn as_string(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Num(n) => n.clone(),
            Value::Null | Value::Other => String::new(),
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

/// The top-level object's key/value pairs; nested values are skipped.
fn parse_flat_object(text: &str) -> Option<Vec<(String, Value)>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
    };
    p.ws();
    p.eat(b'{')?;
    let mut fields = Vec::new();
    p.ws();
    if p.peek() == Some(b'}') {
        p.i += 1;
    } else {
        loop {
            p.ws();
            let key = p.string()?;
            p.ws();
            p.eat(b':')?;
            let value = p.value(0)?;
            fields.push((key, value));
            p.ws();
            match p.next()? {
                b',' => continue,
                b'}' => break,
                _ => return None,
            }
        }
    }
    p.ws();
    (p.i == p.s.len()).then_some(fields)
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.i += 1;
        Some(c)
    }
    fn eat(&mut self, c: u8) -> Option<()> {
        (self.next()? == c).then_some(())
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }
    fn literal(&mut self, word: &[u8]) -> Option<()> {
        let end = self.i + word.len();
        (self.s.get(self.i..end)? == word).then(|| self.i = end)
    }
    fn hex4(&mut self) -> Option<u32> {
        let digits = std::str::from_utf8(self.s.get(self.i..self.i + 4)?).ok()?;
        self.i += 4;
        u32::from_str_radix(digits, 16).ok()
    }
    fn string(&mut self) -> Option<String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        loop {
            match self.next()? {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let c = match self.next()? {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) {
                                self.literal(b"\\u")?;
                                let lo = self.hex4()?;
                                char::from_u32(
                                    0x10000
                                        + ((hi - 0xD800) << 10)
                                        + (lo.checked_sub(0xDC00)? & 0x3FF),
                                )?
                            } else {
                                char::from_u32(hi)?
                            }
                        }
                        _ => return None,
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
                c => out.push(c),
            }
        }
    }
    fn value(&mut self, depth: u32) -> Option<Value> {
        if depth > 32 {
            return None;
        }
        self.ws();
        match self.peek()? {
            b'"' => self.string().map(Value::Str),
            b't' => self.literal(b"true").map(|_| Value::Bool(true)),
            b'f' => self.literal(b"false").map(|_| Value::Bool(false)),
            b'n' => self.literal(b"null").map(|_| Value::Null),
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                while matches!(
                    self.peek(),
                    Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                ) {
                    self.i += 1;
                }
                Some(Value::Num(
                    String::from_utf8_lossy(&self.s[start..self.i]).into_owned(),
                ))
            }
            open @ (b'[' | b'{') => {
                let close = if open == b'[' { b']' } else { b'}' };
                self.i += 1;
                self.ws();
                if self.peek() == Some(close) {
                    self.i += 1;
                    return Some(Value::Other);
                }
                loop {
                    if open == b'{' {
                        self.ws();
                        self.string()?;
                        self.ws();
                        self.eat(b':')?;
                    }
                    self.value(depth + 1)?;
                    self.ws();
                    match self.next()? {
                        b',' => continue,
                        c if c == close => return Some(Value::Other),
                        _ => return None,
                    }
                }
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_powershell_output() {
        let text = "\u{feff}{\r\n    \"console\":  \"series-x\",\r\n    \"rayTracing\":  true,\r\n    \"frameGen\":  false,\r\n    \"gameDir\":  \"D:\\\\Games\\\\GTA6 \\u0027copy\\u0027\"\r\n}\r\n";
        let s = State::parse(text);
        assert_eq!(
            s,
            State {
                console: "series-x".into(),
                ray_tracing: true,
                frame_gen: false,
                fsr: "off".into(),
                sharpness: "game".into(),
                resolution: "auto".into(),
                kbm: false,
                game_dir: "D:\\Games\\my 'copy'".into()
            }
        );
    }

    #[test]
    fn round_trips() {
        let s = State {
            console: "series-x".into(),
            ray_tracing: true,
            frame_gen: true,
            fsr: "balanced".into(),
            sharpness: "0.5".into(),
            resolution: "3840x2160".into(),
            kbm: true,
            game_dir: "C:\\Jeux\\\"é\"".into(),
        };
        assert_eq!(State::parse(&s.to_json()), s);
        assert_eq!(State::parse(&State::default().to_json()), State::default());
    }

    #[test]
    fn defaults_and_coercion() {
        assert_eq!(State::parse(""), State::default());
        assert_eq!(State::parse("{ broken"), State::default());
        assert_eq!(State::parse("[1,2]"), State::default());
        assert_eq!(State::parse("{} x"), State::default());
        let s = State::parse(
            r#"{"console":"Xbox","rayTracing":1,"frameGen":null,"gameDir":null,"extra":{"a":[1,{"b":2}]}}"#,
        );
        assert_eq!(
            s,
            State {
                ray_tracing: true,
                ..State::default()
            }
        );
        assert_eq!(
            State::parse(r#"{"console":"SERIES-X"}"#).console,
            "series-x"
        );
        assert!(
            State::parse(r#"{"rayTracing":"false"}"#).ray_tracing,
            "PowerShell [bool] of a non-empty string"
        );
        assert_eq!(State::parse(r#"{"fsr":"turbo"}"#).fsr, "off");
        assert_eq!(State::parse(r#"{"fsr":"native"}"#).fsr_index(), 5);
        assert_eq!(State::parse(r#"{"resolution":"800x600"}"#).resolution, "auto");
        assert_eq!(State::parse(r#"{"sharpness":"2"}"#).sharpness, "game");
        assert_eq!(State::parse(r#"{"resolution":"2560x1440"}"#).resolution_index(), 4);
        assert_eq!(parse_size("2560x1440"), Some((2560, 1440)));
    }

    #[test]
    fn finds_repo_upwards() {
        let root = tempfile::tempdir().unwrap();
        let release = root.path().join("target").join("release");
        std::fs::create_dir_all(&release).unwrap();
        assert_eq!(find_repo(&release), None);
        std::fs::write(root.path().join(PLAY_SCRIPT), "@echo off\r\n").unwrap();
        assert_eq!(find_repo(&release).as_deref(), Some(root.path()));
        assert_eq!(find_repo(root.path()).as_deref(), Some(root.path()));
    }

    #[test]
    fn output_follows_the_screen() {
        assert_eq!(output_for_screen(1920, 1080), (1920, 1080));
        assert_eq!(output_for_screen(2560, 1440), (2560, 1440));
        assert_eq!(output_for_screen(3840, 2160), (3840, 2160));
        assert_eq!(output_for_screen(3440, 1440), (2560, 1440));
        assert_eq!(output_for_screen(1920, 1200), (1920, 1080));
        assert_eq!(output_for_screen(1366, 768), (1280, 720));
        assert_eq!(output_for_screen(1024, 600), (1280, 720));
        assert_eq!(own_render_scale(1080), 1.0);
        assert_eq!(own_render_scale(2160), 2.0 / 3.0);
    }

    #[test]
    fn game_dir_precedence() {
        let repo = Path::new("C:\\r");
        let mut s = State::default();
        assert_eq!(
            game_dir(&s, None, repo),
            repo.join("..").join(DEFAULT_GAME_FOLDER)
        );
        assert_eq!(
            game_dir(&s, Some("D:\\env"), repo),
            PathBuf::from("D:\\env")
        );
        s.game_dir = "D:\\chosen".into();
        assert_eq!(
            game_dir(&s, Some("D:\\env"), repo),
            PathBuf::from("D:\\chosen")
        );
    }
}
