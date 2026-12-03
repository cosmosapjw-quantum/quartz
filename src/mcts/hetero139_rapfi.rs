//! Research-only common evaluator experiment. Both arms use an actual,
//! separately loaded Rapfi mix9svq NN; no alpha-beta teacher or fallback.
use crate::{
    game::{EvalResult, Evaluator, GameState},
    games::Gomoku15,
};
use serde_json::{json, Value};
use std::io::BufReader;
use std::io::{BufRead, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::time::Instant;
#[derive(Clone)]
struct Output {
    board: String,
    side: i8,
    w: f32,
    l: f32,
    d: f32,
    p: Vec<f32>,
}
impl Output {
    fn json(&self) -> Value {
        json!({"board":self.board,"player":self.side,"win":self.w,"loss":self.l,"draw":self.d,"value":self.w-self.l,"policy":self.p})
    }
}
fn parse(line: &str, id: u64, board: &str, side: i8) -> Result<Output, String> {
    let t: Vec<_> = line.split_whitespace().collect();
    if t.len() != 232
        || t[0] != "QZ_RESULT"
        || t[1].parse::<u64>().ok() != Some(id)
        || t[2].parse::<usize>().ok() != Some(board.bytes().filter(|&c| c != b'0').count())
        || t[3].parse::<i8>().ok() != Some(side)
    {
        return Err("bridge response identity/length mismatch".into());
    }
    let x: Vec<f32> = t[4..]
        .iter()
        .map(|v| v.parse::<f32>().map_err(|_| "invalid float".to_string()))
        .collect::<Result<_, _>>()?;
    if x.iter().any(|v| !v.is_finite() || *v < 0.)
        || (x[..3].iter().sum::<f32>() - 1.).abs() > 1e-5
        || (x[3..].iter().sum::<f32>() - 1.).abs() > 1e-5
    {
        return Err("invalid WDL/policy distribution".into());
    }
    let p = x[3..].to_vec();
    if board.bytes().zip(&p).any(|(c, v)| c != b'0' && *v != 0.) {
        return Err("occupied action prior".into());
    }
    Ok(Output {
        board: board.into(),
        side,
        w: x[0],
        l: x[1],
        d: x[2],
        p,
    })
}
struct Bridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    seq: u64,
    calls: u64,
    elapsed_ns: u128,
    first: Option<Output>,
}
impl Bridge {
    fn read(&mut self) -> Result<String, String> {
        let mut line = String::new();
        for _ in 0..128 {
            line.clear();
            let n = self
                .stdout
                .by_ref()
                .take(65536)
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            if n == 0 || !line.ends_with('\n') {
                return Err("bridge EOF or oversized line".into());
            }
            if line.starts_with("MESSAGE ") {
                continue;
            }
            return Ok(line.trim_end().to_owned());
        }
        Err("too many bridge messages".into())
    }
    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.stdin, "{line}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| e.to_string())
    }
    fn open() -> Result<Self, String> {
        let exe =
            std::env::var_os("QUARTZ_RAPFI_EVAL_EXE").ok_or("missing QUARTZ_RAPFI_EVAL_EXE")?;
        let weight = std::env::var_os("QUARTZ_RAPFI_EVAL_WEIGHT")
            .ok_or("missing QUARTZ_RAPFI_EVAL_WEIGHT")?;
        let cwd = std::path::Path::new(&weight)
            .parent()
            .ok_or("missing model directory")?;
        let mut child = Command::new(exe)
            .arg("--quartz-eval")
            .arg(&weight)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| e.to_string())?;
        let stdin = child.stdin.take().ok_or("missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing stdout")?);
        let mut b = Self {
            child,
            stdin,
            stdout,
            seq: 0,
            calls: 0,
            elapsed_ns: 0,
            first: None,
        };
        if b.read()? != "QZ_READY 250615 mix9svq freestyle15" {
            return Err("wrong Rapfi evaluator handshake".into());
        }
        Ok(b)
    }
    fn reset(&mut self) -> Result<(), String> {
        self.send("RESET")?;
        if self.read()? != "QZ_RESET" {
            return Err("reset not acknowledged".into());
        }
        self.calls = 0;
        self.elapsed_ns = 0;
        self.first = None;
        Ok(())
    }
    fn eval(&mut self, s: &Gomoku15) -> Result<Output, String> {
        let board: String = s
            .board_state_record()
            .iter()
            .map(|v| (b'0' + u8::try_from(*v).expect("board encoding")) as char)
            .collect();
        self.seq += 1;
        let id = self.seq;
        let t = Instant::now();
        self.send(&format!("EVAL {id} {board}"))?;
        let line = self.read()?;
        let a = parse(&line, id, &board, s.current_player())?;
        self.elapsed_ns += t.elapsed().as_nanos();
        self.calls += 1;
        if self.first.is_none() {
            self.first = Some(a.clone());
        }
        Ok(a)
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.send("QUIT");
        let _ = self.child.wait();
    }
}
pub(super) struct SharedEval(Mutex<Bridge>);
impl SharedEval {
    pub(super) fn cpu_ns(&self) -> u64 {
        let b = self.0.lock().unwrap();
        let mut clk: libc::clockid_t = 0;
        assert_eq!(
            unsafe { libc::clock_getcpuclockid(b.child.id() as libc::pid_t, &mut clk) },
            0
        );
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        assert_eq!(unsafe { libc::clock_gettime(clk, &mut t) }, 0);
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    pub(super) fn open() -> Result<Self, String> {
        Ok(Self(Mutex::new(Bridge::open()?)))
    }
    pub(super) fn reset(&self) -> Result<(), String> {
        self.0.lock().unwrap().reset()
    }
}
impl Evaluator<Gomoku15> for SharedEval {
    fn evaluate(&self, s: &Gomoku15) -> EvalResult<u16> {
        assert!(!s.is_terminal());
        let a = self
            .0
            .lock()
            .unwrap()
            .eval(s)
            .expect("Rapfi evaluator failed; no fallback");
        let legal = s.legal_moves();
        assert!(!legal.is_empty());
        let policy = legal.into_iter().map(|m| (m, a.p[m as usize])).collect();
        EvalResult {
            policy,
            value: a.w - a.l,
        }
    }
}
