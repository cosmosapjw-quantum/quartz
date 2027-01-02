//! Origin166 Co-Evolution CLI & Search Harness (`--coevol166`).
//!
//! Connects all 7 game families (including native bitboard `Othello6`/`Othello8`),
//! AVX2/FMA CPU search observers (`observer166`), explicit mathematical meta-controllers
//! (`controller166`), Batched Frontier GPU IPC (`StaticGpuCache166`), and Origin165
//! `Tie162::Eb` final root selection — while leaving all legacy `Origin165` code paths untouched.

use crate::game::{EvalResult, Evaluator, GameState};
use crate::games::go::GoRuleset;
use crate::games::gomoku15::GomokuVariant;
use crate::games::gomoku_openings::{generate_fair_opening_book_15, FairOpeningConfig};
use crate::games::othello::solve_othello_exact;
use crate::games::{Chess, Go, Gomoku, Gomoku15, Othello6, Othello8, TicTacToe};
use crate::mcts::controller166::{
    ComputeAction166, ControllerMode166, ControllerState166, StaticGpuCache166,
    StaticGpuCacheKey166, StaticGpuEvalEntry166,
};
use crate::mcts::eval::ShortRollout;
use crate::mcts::node::atomic_f64_load;
use crate::mcts::observer166::{
    expected_param_count, step_observer, ObserverKind, ObserverModel166, ObserverPrediction166,
    ObserverState166, OBS_X_DIM,
};
use crate::mcts::tie162::{decide162, Edge162, Tie162};
use crate::mcts::{MctsConfig, MctsEngine};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[path = "hetero139_gravity.rs"]
mod gravity;
#[path = "hetero139_hex.rs"]
mod hex;

pub(crate) use gravity::Gravity;
pub(crate) use hex::Hex;

fn lane_id_of(lane: &str) -> u16 {
    match lane {
        "tictactoe" => 1,
        "othello6" => 2,
        "othello8" => 3,
        "gravity_connect4" => 4,
        "hex5" => 5,
        "chess" => 6,
        "gomoku7" => 7,
        "gomoku15_omok" => 8,
        "go9_cn" => 9,
        _ => 99,
    }
}

/// Fast deterministic SplitMix64 PRNG (zero allocation).
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self { Self(seed ^ 0x9e37_79b9_7f4a_7c15) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_usize(&mut self, n: usize) -> usize { (self.next_u64() as usize) % n.max(1) }
}

/// Serialize once. A ChildStdin formatter otherwise forwards tiny chunks to the pipe.
#[allow(dead_code)]
fn write_request169(out: &mut impl Write, request: &Value) -> std::io::Result<()> {
    let mut payload = serde_json::to_vec(request)?;
    payload.push(b'\n');
    out.write_all(&payload)?;
    out.flush()
}

const BIN_REQ_MAGIC170: &[u8; 8] = b"QZ170B01";
const BIN_RESP_MAGIC170: &[u8; 8] = b"QZ170R01";
const BIN_REQ_MAGIC173: &[u8; 8] = b"QZ173B01";
const BIN_RESP_MAGIC173: &[u8; 8] = b"QZ173R01";
const BIN_HDR_SIZE173: usize = 48;
const MAX_FRAME_BYTES173: usize = 32 * 1024 * 1024;
const MAX_HELLO_LINE173: usize = 65536;

/// Linux host monotonic clock in nanoseconds (matches Python `time.monotonic_ns()`).
#[inline]
pub(crate) fn mono_now_ns173() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec.max(0) as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec.max(0) as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NegotiatedFrame173 {
    Qz173 { conn_epoch: u64 },
    Legacy170,
}

/// FNV-1a 64-bit hash over item count and legal move ordering (matches `worker_v13.py`).
fn compute_input_order_hash173(items: &[BinReqItem170<'_>]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    const PRIME: u64 = 0x0000_0100_0000_01b3u64;
    h = (h ^ (items.len() as u64)).wrapping_mul(PRIME);
    for it in items {
        h = (h ^ (it.legal.len() as u64)).wrapping_mul(PRIME);
        for &a in it.legal {
            h = (h ^ ((a as u64) & 0xffff_ffff)).wrapping_mul(PRIME);
        }
    }
    h
}

fn encode_bin_request173(
    buf: &mut Vec<u8>,
    lane_id: u16,
    weights_digest: u64,
    conn_epoch: u64,
    call_seq: u64,
    deadline_mono_ns: u64,
    items: &[BinReqItem170<'_>],
) {
    let body_bytes: usize = items
        .iter()
        .map(|it| 16 + 4 * it.legal.len() + 4 * it.planes.len())
        .sum();
    let total_bytes = BIN_HDR_SIZE173 + body_bytes;
    buf.clear();
    buf.reserve(total_bytes);
    buf.extend_from_slice(BIN_REQ_MAGIC173);
    buf.extend_from_slice(&(total_bytes as u32).to_le_bytes());
    buf.push(1u8); // cmd = eval_batch
    buf.push(lane_id as u8);
    buf.extend_from_slice(&(items.len() as u16).to_le_bytes());
    buf.extend_from_slice(&weights_digest.to_le_bytes());
    buf.extend_from_slice(&conn_epoch.to_le_bytes());
    buf.extend_from_slice(&call_seq.to_le_bytes());
    buf.extend_from_slice(&deadline_mono_ns.to_le_bytes());
    for it in items {
        buf.push(it.player as u8);
        buf.push(0u8);
        buf.extend_from_slice(&it.ply.to_le_bytes());
        buf.extend_from_slice(&it.n_actions.to_le_bytes());
        buf.extend_from_slice(&(it.planes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(it.legal.len() as u32).to_le_bytes());
        for &a in it.legal {
            buf.extend_from_slice(&(a as u32).to_le_bytes());
        }
        for &x in it.planes {
            buf.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    debug_assert_eq!(buf.len(), total_bytes);
}

fn encode_bin_quit173(weights_digest: u64, conn_epoch: u64, call_seq: u64) -> [u8; BIN_HDR_SIZE173] {
    let mut b = [0u8; BIN_HDR_SIZE173];
    b[0..8].copy_from_slice(BIN_REQ_MAGIC173);
    b[8..12].copy_from_slice(&(BIN_HDR_SIZE173 as u32).to_le_bytes());
    b[12] = 2u8; // cmd = quit
    b[16..24].copy_from_slice(&weights_digest.to_le_bytes());
    b[24..32].copy_from_slice(&conn_epoch.to_le_bytes());
    b[32..40].copy_from_slice(&call_seq.to_le_bytes());
    b
}

struct BinResp173 {
    weights_digest: u64,
    conn_epoch: u64,
    call_seq: u64,
    input_order_hash: u64,
    expired_skipped: bool,
    items: Vec<(f32, Vec<f32>)>,
    worker_timings_ns: [u64; 5],
}

fn parse_bin_response173(frame: &[u8]) -> Result<BinResp173, String> {
    if frame.len() < BIN_HDR_SIZE173 {
        return Err("truncated QZ173R01 header".to_string());
    }
    if &frame[0..8] != BIN_RESP_MAGIC173 {
        return Err("bad QZ173R01 magic".to_string());
    }
    let total_bytes = u32::from_le_bytes(frame[8..12].try_into().unwrap()) as usize;
    let status = u16::from_le_bytes(frame[12..14].try_into().unwrap());
    let n_items = u16::from_le_bytes(frame[14..16].try_into().unwrap()) as usize;
    let weights_digest = u64::from_le_bytes(frame[16..24].try_into().unwrap());
    let conn_epoch = u64::from_le_bytes(frame[24..32].try_into().unwrap());
    let call_seq = u64::from_le_bytes(frame[32..40].try_into().unwrap());
    let input_order_hash = u64::from_le_bytes(frame[40..48].try_into().unwrap());
    if total_bytes != frame.len() || total_bytes < BIN_HDR_SIZE173 || total_bytes > MAX_FRAME_BYTES173 {
        return Err("bad QZ173R01 total_bytes".to_string());
    }
    let expired_skipped = (status & 2) != 0;
    if expired_skipped && n_items != 0 {
        return Err("QZ173R01 expired_skipped with non-zero n_items".to_string());
    }
    let payload = &frame[BIN_HDR_SIZE173..];
    let mut off = 0usize;
    let mut items = Vec::with_capacity(n_items);
    for _ in 0..n_items {
        if off + 8 > payload.len() {
            return Err("truncated QZ173R01 item header".to_string());
        }
        let n_legal = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        let value = f32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap());
        off += 8;
        let pbytes = n_legal
            .checked_mul(4)
            .ok_or_else(|| "overflow QZ173R01 policy length".to_string())?;
        if off + pbytes > payload.len() {
            return Err("truncated QZ173R01 policy payload".to_string());
        }
        let mut probs = Vec::with_capacity(n_legal);
        for k in 0..n_legal {
            probs.push(f32::from_le_bytes(payload[off + 4 * k..off + 4 * k + 4].try_into().unwrap()));
        }
        off += pbytes;
        items.push((value, probs));
    }
    let mut worker_timings_ns = [0u64; 5];
    if (status & 1) != 0 {
        if off + 40 != payload.len() {
            return Err("QZ173R01 timing trailer length mismatch".to_string());
        }
        for i in 0..5 {
            worker_timings_ns[i] = u64::from_le_bytes(payload[off + 8 * i..off + 8 * i + 8].try_into().unwrap());
        }
        off += 40;
    }
    if off != payload.len() {
        return Err("unconsumed trailing QZ173R01 bytes".to_string());
    }
    Ok(BinResp173 {
        weights_digest,
        conn_epoch,
        call_seq,
        input_order_hash,
        expired_skipped,
        items,
        worker_timings_ns,
    })
}

// A full AF_UNIX queue must not block P8. Reject EAGAIN without retry.
#[cfg(target_os = "linux")]
fn connect_bounded173(path: &str) -> io::Result<UnixStream> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let bytes = path.as_bytes();
    // SAFETY: sockaddr_un contains only integers. Keep a trailing null.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.is_empty() || bytes.contains(&0) || bytes.len() >= addr.sun_path.len() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    addr.sun_family = libc::AF_UNIX as _;
    for (dst, src) in addr.sun_path.iter_mut().zip(bytes) {
        *dst = *src as _;
    }
    // SAFETY: successful socket() returns a new fd owned solely by stream.
    let fd = unsafe {
        libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC, 0)
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    // SAFETY: initialized sockaddr_un remains live through connect.
    let rc = unsafe {
        libc::connect(stream.as_raw_fd(), (&addr as *const libc::sockaddr_un).cast(),
                      std::mem::size_of_val(&addr) as libc::socklen_t)
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(stream)
}

#[test]
#[cfg(target_os = "linux")]
fn bounded173_connect_uses_nonblocking_descriptor() {
    use std::os::unix::net::UnixListener;
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("worker.sock");
    let listener = UnixListener::bind(&p).unwrap();
    let mut client = connect_bounded173(p.to_str().unwrap()).unwrap();
    let (_server, _) = listener.accept().unwrap();
    assert_eq!(std::io::Read::read(&mut client, &mut [0]).unwrap_err().kind(), io::ErrorKind::WouldBlock);
    assert!(connect_bounded173("").is_err());
}

fn poll_wait_fd173(fd: i32, events: i16, deadline_mono_ns: Option<u64>) -> io::Result<()> {
    loop {
        let timeout_ms: i32 = match deadline_mono_ns {
            None => -1,
            Some(dl) => {
                let now = mono_now_ns173();
                if now >= dl {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "unix gpu ipc deadline exceeded"));
                }
                let rem_ns = dl - now;
                let ms = (rem_ns.saturating_add(999_999) / 1_000_000).min(i32::MAX as u64);
                ms.max(1) as i32
            }
        };
        let mut pfd = libc::pollfd {
            fd,
            events,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc > 0 {
            if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                && (pfd.revents & events) == 0
            {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "unix gpu socket hangup/error"));
            }
            return Ok(());
        }
        if rc == 0 {
            if let Some(dl) = deadline_mono_ns {
                if mono_now_ns173() >= dl {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "unix gpu ipc poll timeout"));
                }
            }
            continue;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

struct UnixConn173 {
    stream: UnixStream,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    frame_mode: NegotiatedFrame173,
    call_seq: u64,
}

impl UnixConn173 {
    fn connect_and_hello(
        sock_path: &str,
        expected_wdig: Option<u64>,
        expected_wsha: Option<&str>,
        deadline_mono_ns: Option<u64>,
    ) -> Result<(Self, u64, Option<String>), String> {
        if let Some(dl) = deadline_mono_ns {
            if mono_now_ns173() >= dl {
                return Err("connect deadline already expired".to_string());
            }
        }
        #[cfg(target_os = "linux")]
        let connection = if deadline_mono_ns.is_some() {
            connect_bounded173(sock_path)
        } else {
            UnixStream::connect(sock_path)
        };
        #[cfg(not(target_os = "linux"))]
        let connection = UnixStream::connect(sock_path);
        let stream = connection
            .map_err(|e| format!("connect gpu unix socket {sock_path}: {e}"))?;
        stream
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking gpu unix socket: {e}"))?;
        let mut conn = Self {
            stream,
            rx_buf: Vec::with_capacity(65536),
            rx_pos: 0,
            frame_mode: NegotiatedFrame173::Legacy170,
            call_seq: 0,
        };
        let hello = conn
            .read_line_until(deadline_mono_ns, MAX_HELLO_LINE173)
            .map_err(|e| format!("gpu hello read: {e}"))?;
        let hv: Value = serde_json::from_str(&hello)
            .map_err(|e| format!("gpu hello json {hello:?}: {e}"))?;
        let wdig = hv["weights_digest"].as_u64().unwrap_or(1);
        let wsha = hv
            .get("weights_sha256")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        if let Some(exp_d) = expected_wdig {
            if wdig != exp_d {
                return Err(format!("reconnect weights_digest mismatch: got {wdig} != expected {exp_d}"));
            }
        }
        if let Some(exp_s) = expected_wsha {
            if wsha.as_deref() != Some(exp_s) {
                return Err(format!(
                    "reconnect weights_sha256 mismatch: got {:?} != expected {}",
                    wsha, exp_s
                ));
            }
        }
        let frame_mode = match hv.get("protocol") {
            None => NegotiatedFrame173::Legacy170,
            Some(v) => match v.as_str() {
                Some("QZ170") => NegotiatedFrame173::Legacy170,
                Some("QZ173") => {
                    let epoch = hv
                        .get("conn_epoch")
                        .and_then(|e| e.as_u64())
                        .filter(|&e| e > 0)
                        .ok_or_else(|| "QZ173 hello missing positive conn_epoch".to_string())?;
                    NegotiatedFrame173::Qz173 { conn_epoch: epoch }
                }
                Some(other) => {
                    return Err(format!("unsupported gpu worker protocol: {other:?}"));
                }
                None => return Err("gpu hello 'protocol' must be a string".to_string()),
            },
        };
        conn.frame_mode = frame_mode;
        Ok((conn, wdig, wsha))
    }

    fn write_all_until(&mut self, bytes: &[u8], deadline_mono_ns: Option<u64>) -> io::Result<()> {
        let fd = self.stream.as_raw_fd();
        let mut sent = 0usize;
        while sent < bytes.len() {
            match self.stream.write(&bytes[sent..]) {
                Ok(0) => {
                    return Err(io::Error::new(io::ErrorKind::WriteZero, "unix write returned 0"));
                }
                Ok(n) => sent += n,
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if let Some(dl) = deadline_mono_ns {
                        if mono_now_ns173() >= dl {
                            return Err(io::Error::new(io::ErrorKind::TimedOut, "unix write deadline exceeded"));
                        }
                    }
                    poll_wait_fd173(fd, libc::POLLOUT, deadline_mono_ns)?;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn compact_rx(&mut self) {
        if self.rx_pos > 0 {
            if self.rx_pos >= self.rx_buf.len() {
                self.rx_buf.clear();
                self.rx_pos = 0;
            } else if self.rx_pos >= 32768 {
                self.rx_buf.drain(..self.rx_pos);
                self.rx_pos = 0;
            }
        }
    }

    fn fill_rx_until(&mut self, deadline_mono_ns: Option<u64>) -> io::Result<()> {
        let fd = self.stream.as_raw_fd();
        self.compact_rx();
        let mut tmp = [0u8; 65536];
        loop {
            match self.stream.read(&mut tmp) {
                Ok(0) => {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unix gpu worker EOF"));
                }
                Ok(n) => {
                    self.rx_buf.extend_from_slice(&tmp[..n]);
                    return Ok(());
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if let Some(dl) = deadline_mono_ns {
                        if mono_now_ns173() >= dl {
                            return Err(io::Error::new(io::ErrorKind::TimedOut, "unix read deadline exceeded"));
                        }
                    }
                    poll_wait_fd173(fd, libc::POLLIN, deadline_mono_ns)?;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn read_exact_until(&mut self, dst: &mut [u8], deadline_mono_ns: Option<u64>) -> io::Result<()> {
        let mut got = 0usize;
        while got < dst.len() {
            let avail = self.rx_buf.len() - self.rx_pos;
            if avail > 0 {
                let take = avail.min(dst.len() - got);
                dst[got..got + take].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + take]);
                self.rx_pos += take;
                got += take;
                continue;
            }
            self.fill_rx_until(deadline_mono_ns)?;
        }
        self.compact_rx();
        Ok(())
    }

    fn read_line_until(&mut self, deadline_mono_ns: Option<u64>, max_len: usize) -> io::Result<String> {
        loop {
            if let Some(rel) = self.rx_buf[self.rx_pos..].iter().position(|&b| b == b'\n') {
                let end = self.rx_pos + rel + 1;
                if rel + 1 > max_len {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "unix line exceeds max_len"));
                }
                let line = String::from_utf8(self.rx_buf[self.rx_pos..end].to_vec())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf-8 in unix line"))?;
                self.rx_pos = end;
                self.compact_rx();
                return Ok(line);
            }
            if self.rx_buf.len() - self.rx_pos > max_len {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unix line exceeds max_len"));
            }
            self.fill_rx_until(deadline_mono_ns)?;
        }
    }

    fn read_bin_resp170_until(&mut self, deadline_mono_ns: Option<u64>) -> io::Result<BinResp170> {
        let mut hdr = [0u8; 24];
        self.read_exact_until(&mut hdr, deadline_mono_ns)?;
        if &hdr[0..8] != BIN_RESP_MAGIC170 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad QZ170R01 magic"));
        }
        let total_bytes = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if total_bytes < 24 || total_bytes > MAX_FRAME_BYTES173 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad QZ170R01 total_bytes"));
        }
        let mut full = vec![0u8; total_bytes];
        full[..24].copy_from_slice(&hdr);
        self.read_exact_until(&mut full[24..], deadline_mono_ns)?;
        let mut cur = io::Cursor::new(&full[..]);
        read_bin_response170(&mut cur)
    }

    fn read_bin_resp173_until(&mut self, deadline_mono_ns: Option<u64>) -> io::Result<BinResp173> {
        let mut hdr = [0u8; BIN_HDR_SIZE173];
        self.read_exact_until(&mut hdr, deadline_mono_ns)?;
        if &hdr[0..8] != BIN_RESP_MAGIC173 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad QZ173R01 magic"));
        }
        let total_bytes = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if total_bytes < BIN_HDR_SIZE173 || total_bytes > MAX_FRAME_BYTES173 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad QZ173R01 total_bytes"));
        }
        let mut full = vec![0u8; total_bytes];
        full[..BIN_HDR_SIZE173].copy_from_slice(&hdr);
        self.read_exact_until(&mut full[BIN_HDR_SIZE173..], deadline_mono_ns)?;
        parse_bin_response173(&full)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn send_quit_best_effort(&mut self, wdig: u64, proto: WireProtocol170) {
        let dl = Some(mono_now_ns173().saturating_add(5_000_000));
        match self.frame_mode {
            NegotiatedFrame173::Qz173 { conn_epoch } if proto.uses_bin_in() => {
                let q = encode_bin_quit173(wdig, conn_epoch, self.call_seq.wrapping_add(1));
                let _ = self.write_all_until(&q, dl);
            }
            _ if proto.uses_bin_in() => {
                let q = encode_bin_quit170();
                let _ = self.write_all_until(&q, dl);
            }
            _ => {
                let _ = self.write_all_until(b"{\"cmd\":\"quit\"}\n", dl);
            }
        }
    }
}

fn validate_batch_items_atomic173(
    items: &[(f32, Vec<f32>)],
    miss_legals: &[Vec<usize>],
) -> Result<Vec<Vec<(usize, f32)>>, String> {
    if items.len() != miss_legals.len() {
        return Err(format!(
            "batch item count mismatch: got {} != expected {}",
            items.len(),
            miss_legals.len()
        ));
    }
    let mut validated = Vec::with_capacity(items.len());
    for (pos, (val, pvec)) in items.iter().enumerate() {
        if !val.is_finite() || !(-1.05..=1.05).contains(val) {
            return Err(format!("invalid value {} at item {}", val, pos));
        }
        let leg = &miss_legals[pos];
        if pvec.len() != leg.len() {
            return Err(format!(
                "policy length mismatch at item {}: got {} != expected {}",
                pos,
                pvec.len(),
                leg.len()
            ));
        }
        let mut probs = Vec::with_capacity(leg.len());
        let mut sum = 0.0f64;
        for (&a, &pr) in leg.iter().zip(pvec.iter()) {
            if !pr.is_finite() || pr < -1e-5 {
                return Err(format!("invalid policy prob {} at item {}", pr, pos));
            }
            let clamped = if pr < 0.0 { 0.0 } else { pr };
            sum += pr as f64;
            probs.push((a, clamped));
        }
        if !leg.is_empty() && (sum - 1.0).abs() > 1e-2 {
            return Err(format!("policy sum {} out of range at item {}", sum, pos));
        }
        validated.push(probs);
    }
    Ok(validated)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WireProtocol170 {
    JsonPipe,
    JsonUnix,
    BinInUnix,
    BinIoUnix,
    BinIoFastUnix,
}

impl WireProtocol170 {
    #[inline]
    fn uses_bin_in(self) -> bool {
        matches!(self, Self::BinInUnix | Self::BinIoUnix | Self::BinIoFastUnix)
    }
    #[inline]
    fn uses_bin_out(self) -> bool {
        matches!(self, Self::BinIoUnix | Self::BinIoFastUnix)
    }
}

struct BinReqItem170<'a> {
    player: i8,
    ply: u16,
    n_actions: u32,
    legal: &'a [usize],
    planes: &'a [f32],
}

/// Encode length-checked IEEE-754 binary request frame `QZ170B01` preserving exact legal order.
fn encode_bin_request170(
    buf: &mut Vec<u8>,
    lane_id: u16,
    weights_digest: u64,
    items: &[BinReqItem170<'_>],
) {
    let body_bytes: usize = items
        .iter()
        .map(|it| 16 + 4 * it.legal.len() + 4 * it.planes.len())
        .sum();
    let total_bytes = 24 + body_bytes;
    buf.clear();
    buf.reserve(total_bytes);
    buf.extend_from_slice(BIN_REQ_MAGIC170);
    buf.extend_from_slice(&(total_bytes as u32).to_le_bytes());
    buf.push(1u8); // cmd = eval_batch
    buf.push(lane_id as u8);
    buf.extend_from_slice(&(items.len() as u16).to_le_bytes());
    buf.extend_from_slice(&weights_digest.to_le_bytes());
    for it in items {
        buf.push(it.player as u8);
        buf.push(0u8);
        buf.extend_from_slice(&it.ply.to_le_bytes());
        buf.extend_from_slice(&it.n_actions.to_le_bytes());
        buf.extend_from_slice(&(it.planes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(it.legal.len() as u32).to_le_bytes());
        for &a in it.legal {
            buf.extend_from_slice(&(a as u32).to_le_bytes());
        }
        for &x in it.planes {
            buf.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    debug_assert_eq!(buf.len(), total_bytes);
}

fn encode_bin_quit170() -> [u8; 24] {
    let mut b = [0u8; 24];
    b[0..8].copy_from_slice(BIN_REQ_MAGIC170);
    b[8..12].copy_from_slice(&24u32.to_le_bytes());
    b[12] = 2u8; // cmd = quit
    b
}

struct BinResp170 {
    weights_digest: u64,
    items: Vec<(f32, Vec<f32>)>,
    worker_timings_ns: [u32; 5],
}

/// Read and strictly validate length-checked packed binary response frame `QZ170R01`.
fn read_bin_response170(reader: &mut impl Read) -> std::io::Result<BinResp170> {
    let mut hdr = [0u8; 24];
    reader.read_exact(&mut hdr)?;
    if &hdr[0..8] != BIN_RESP_MAGIC170 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad QZ170R01 magic"));
    }
    let total_bytes = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let status = u16::from_le_bytes(hdr[12..14].try_into().unwrap());
    let n_items = u16::from_le_bytes(hdr[14..16].try_into().unwrap()) as usize;
    let weights_digest = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    if total_bytes < 24 || total_bytes > 64 * 1024 * 1024 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad QZ170R01 total_bytes"));
    }
    let mut payload = vec![0u8; total_bytes - 24];
    reader.read_exact(&mut payload)?;
    let mut off = 0usize;
    let mut items = Vec::with_capacity(n_items);
    for _ in 0..n_items {
        if off + 8 > payload.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated item header"));
        }
        let n_legal = u32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as usize;
        let value = f32::from_le_bytes(payload[off + 4..off + 8].try_into().unwrap());
        off += 8;
        let pbytes = 4 * n_legal;
        if off + pbytes > payload.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated policy payload"));
        }
        let mut probs = Vec::with_capacity(n_legal);
        for k in 0..n_legal {
            let p = f32::from_le_bytes(payload[off + 4 * k..off + 4 * k + 4].try_into().unwrap());
            probs.push(p);
        }
        off += pbytes;
        items.push((value, probs));
    }
    let mut worker_timings_ns = [0u32; 5];
    if (status & 1) != 0 {
        if off + 20 != payload.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "timing trailer length mismatch"));
        }
        for i in 0..5 {
            worker_timings_ns[i] = u32::from_le_bytes(payload[off + 4 * i..off + 4 * i + 4].try_into().unwrap());
        }
        off += 20;
    }
    if off != payload.len() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unconsumed trailing response bytes"));
    }
    Ok(BinResp170 { weights_digest, items, worker_timings_ns })
}

#[derive(Clone, Debug, Serialize)]
struct CallTiming170 {
    n_states: u32,
    key_encode_ns: u64,
    ser_ns: u64,
    send_ns: u64,
    wait_recv_ns: u64,
    resp_parse_cache_ns: u64,
    total_ns: u64,
    worker_timings_ns: [u64; 5],
}

enum GpuTransport170 {
    Pipe {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
        poisoned: bool,
    },
    Unix {
        sock_path: String,
        expected_wdig: u64,
        expected_wsha: Option<String>,
        conn: Option<UnixConn173>,
        poisoned: bool,
    },
}

impl GpuTransport170 {
    fn frame_mode(&self) -> NegotiatedFrame173 {
        match self {
            Self::Unix { conn: Some(c), .. } => c.frame_mode,
            _ => NegotiatedFrame173::Legacy170,
        }
    }

    fn ensure_unix_conn(&mut self, deadline_mono_ns: Option<u64>) -> Result<(), String> {
        if let Self::Unix {
            sock_path,
            expected_wdig,
            expected_wsha,
            conn,
            poisoned,
        } = self
        {
            if conn.is_none() {
                let (c, _, _) = UnixConn173::connect_and_hello(
                    sock_path,
                    Some(*expected_wdig),
                    expected_wsha.as_deref(),
                    deadline_mono_ns,
                )?;
                *conn = Some(c);
                *poisoned = false;
            }
        }
        Ok(())
    }

    fn dispose_unix_conn(&mut self) {
        if let Self::Unix { conn, poisoned, .. } = self {
            *conn = None;
            *poisoned = true;
        }
    }

    fn next_call_seq(&mut self) -> u64 {
        if let Self::Unix { conn: Some(c), .. } = self {
            c.call_seq = c.call_seq.wrapping_add(1);
            c.call_seq
        } else {
            0
        }
    }

    fn write_all_flush_until(&mut self, bytes: &[u8], deadline_mono_ns: Option<u64>) -> io::Result<()> {
        match self {
            Self::Pipe { stdin, .. } => {
                stdin.write_all(bytes)?;
                stdin.flush()
            }
            Self::Unix { conn: Some(c), .. } => c.write_all_until(bytes, deadline_mono_ns),
            Self::Unix { conn: None, .. } => {
                Err(io::Error::new(io::ErrorKind::NotConnected, "unix gpu connection closed"))
            }
        }
    }

    fn read_line_str_until(&mut self, line: &mut String, deadline_mono_ns: Option<u64>) -> io::Result<usize> {
        line.clear();
        match self {
            Self::Pipe { stdout, .. } => stdout.read_line(line),
            Self::Unix { conn: Some(c), .. } => {
                let s = c.read_line_until(deadline_mono_ns, MAX_FRAME_BYTES173)?;
                let n = s.len();
                *line = s;
                Ok(n)
            }
            Self::Unix { conn: None, .. } => {
                Err(io::Error::new(io::ErrorKind::NotConnected, "unix gpu connection closed"))
            }
        }
    }

    fn read_bin_resp170_until(&mut self, deadline_mono_ns: Option<u64>) -> io::Result<BinResp170> {
        match self {
            Self::Pipe { stdout, .. } => read_bin_response170(stdout),
            Self::Unix { conn: Some(c), .. } => c.read_bin_resp170_until(deadline_mono_ns),
            Self::Unix { conn: None, .. } => {
                Err(io::Error::new(io::ErrorKind::NotConnected, "unix gpu connection closed"))
            }
        }
    }

    fn read_bin_resp173_until(&mut self, deadline_mono_ns: Option<u64>) -> io::Result<BinResp173> {
        match self {
            Self::Unix { conn: Some(c), .. } => c.read_bin_resp173_until(deadline_mono_ns),
            _ => Err(io::Error::new(io::ErrorKind::Unsupported, "QZ173R01 only supported on Unix")),
        }
    }
}

/// Persistent Batched Frontier GPU IPC Worker + `StaticGpuCache166` (§11 I_cache_inv).
struct GpuPipeInner {
    transport: GpuTransport170,
    proto: WireProtocol170,
    fast_cache_precheck: bool,
    trace_latency: bool,
    tx_buf: Vec<u8>,
    cache: StaticGpuCache166,
    gpu_calls: u64,
    gpu_states_sent: u64,
    gpu_wall_ns: u64,
    last_call_ns: u64,
    tier1_ema_ns: u64,
    tier12_ema_ns: u64,
    call_traces: Vec<CallTiming170>,
}

impl Drop for GpuPipeInner {
    fn drop(&mut self) {
        let wdig = self.cache.active_weights_digest;
        let proto = self.proto;
        match &mut self.transport {
            GpuTransport170::Unix { conn, poisoned, .. } => {
                if !*poisoned {
                    if let Some(c) = conn.as_mut() {
                        c.send_quit_best_effort(wdig, proto);
                    }
                }
                *conn = None;
            }
            GpuTransport170::Pipe { child, stdin, poisoned, .. } => {
                if *poisoned {
                    let _ = child.kill();
                    let _ = child.try_wait();
                } else {
                    if proto.uses_bin_in() {
                        let q = encode_bin_quit170();
                        let _ = stdin.write_all(&q);
                    } else {
                        let _ = stdin.write_all(b"{\"cmd\":\"quit\"}\n");
                    }
                    let _ = stdin.flush();
                    let _ = child.wait();
                }
            }
        }
    }
}

struct BatchedGpuEval {
    lane: String,
    lane_id: u16,
    weights_digest: u64,
    weights_sha256: Option<String>,
    inner: Option<Arc<Mutex<GpuPipeInner>>>,
}

/// Cache on exact model inputs in addition to rule, revision and model identity.
fn input_bytes169(planes: &[f32], ply: u16, n: usize, legal: &[usize]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(18 + 4 * planes.len() + 8 * legal.len());
    bytes.extend_from_slice(&ply.to_le_bytes());
    bytes.extend_from_slice(&(n as u64).to_le_bytes());
    bytes.extend_from_slice(&(planes.len() as u64).to_le_bytes());
    for x in planes { bytes.extend_from_slice(&x.to_bits().to_le_bytes()); }
    for &a in legal { bytes.extend_from_slice(&(a as u64).to_le_bytes()); }
    bytes
}

fn key169_from_parts<G: GameState>(
    s: &G,
    lane_id: u16,
    weights_digest: u64,
    ply: u16,
    planes: &[f32],
    moves: &[usize],
) -> StaticGpuCacheKey166 {
    StaticGpuCacheKey166 {
        lane_id,
        encoder_rev: s.eval_encoder_revision(),
        weights_digest,
        player: s.current_player(),
        state_hash: s.tt_hash(),
        canonical_board: input_bytes169(planes, ply, s.num_actions(), moves),
    }
}

fn key169<G: GameState>(s: &G, lane_id: u16, weights_digest: u64, ply: u16) -> StaticGpuCacheKey166 {
    let moves: Vec<_> = s.legal_moves().iter().map(|&m| s.move_to_idx(m)).collect();
    let planes = s.encode_planes();
    key169_from_parts(s, lane_id, weights_digest, ply, &planes, &moves)
}

impl BatchedGpuEval {
    fn new_cpu_only(lane: &str, _seed: u64) -> Self {
        Self {
            lane: lane.to_string(),
            lane_id: lane_id_of(lane),
            weights_digest: 0,
            weights_sha256: None,
            inner: None,
        }
    }

    fn clear_cache(&self) {
        if let Some(p) = &self.inner {
            p.lock().cache.clear();
        }
    }

    fn spawn(lane: &str, cmd_spec: &str, seed: u64) -> Result<Self, String> {
        if cmd_spec == "none" || cmd_spec.is_empty() {
            return Ok(Self::new_cpu_only(lane, seed));
        }
        let env_fast = std::env::var("Q170_CACHE_FAST").ok().map(|v| v == "1");
        let trace_latency = std::env::var_os("Q170_TRACE_LATENCY").is_some();

        let unix_spec = if let Some(p) = cmd_spec.strip_prefix("bin_io_fast_unix:") {
            Some((WireProtocol170::BinIoFastUnix, p))
        } else if let Some(p) = cmd_spec.strip_prefix("bin_io_unix:") {
            Some((WireProtocol170::BinIoUnix, p))
        } else if let Some(p) = cmd_spec.strip_prefix("bin_in_unix:") {
            Some((WireProtocol170::BinInUnix, p))
        } else if let Some(p) = cmd_spec.strip_prefix("json_unix:") {
            Some((WireProtocol170::JsonUnix, p))
        } else {
            None
        };

        let (transport, proto, wdig, wsha) = if let Some((proto, sock_path)) = unix_spec {
            let dl = Some(mono_now_ns173().saturating_add(5_000_000_000));
            let (conn, wdig, wsha) = UnixConn173::connect_and_hello(sock_path, None, None, dl)?;
            (
                GpuTransport170::Unix {
                    sock_path: sock_path.to_string(),
                    expected_wdig: wdig,
                    expected_wsha: wsha.clone(),
                    conn: Some(conn),
                    poisoned: false,
                },
                proto,
                wdig,
                wsha,
            )
        } else {
            let parts: Vec<&str> = cmd_spec.split_whitespace().collect();
            if parts.is_empty() {
                return Ok(Self::new_cpu_only(lane, seed));
            }
            let mut child = Command::new(parts[0])
                .args(&parts[1..])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| format!("spawn gpu server {cmd_spec}: {e}"))?;
            let stdin = child.stdin.take().ok_or("missing child stdin")?;
            let mut stdout = BufReader::new(child.stdout.take().ok_or("missing child stdout")?);
            let mut hello = String::new();
            stdout.read_line(&mut hello).map_err(|e| format!("gpu hello read: {e}"))?;
            let hv: Value = serde_json::from_str(&hello).map_err(|e| format!("gpu hello json {hello:?}: {e}"))?;
            let wdig = hv["weights_digest"].as_u64().unwrap_or(1);
            let wsha = hv
                .get("weights_sha256")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            (
                GpuTransport170::Pipe { child, stdin, stdout, poisoned: false },
                WireProtocol170::JsonPipe,
                wdig,
                wsha,
            )
        };
        let fast_cache_precheck = env_fast.unwrap_or(matches!(proto, WireProtocol170::BinIoFastUnix));
        let inner = GpuPipeInner {
            transport,
            proto,
            fast_cache_precheck,
            trace_latency,
            tx_buf: Vec::with_capacity(262144),
            cache: StaticGpuCache166::new(8192, wdig),
            gpu_calls: 0,
            gpu_states_sent: 0,
            gpu_wall_ns: 0,
            last_call_ns: 0,
            tier1_ema_ns: 0,
            tier12_ema_ns: 0,
            call_traces: Vec::new(),
        };
        Ok(Self {
            lane: lane.to_string(),
            lane_id: lane_id_of(lane),
            weights_digest: wdig,
            weights_sha256: wsha,
            inner: Some(Arc::new(Mutex::new(inner))),
        })
    }

    /// Batch-evaluate `states` (skipping any cached entries) and return `states[0]`'s eval.
    fn eval_state_batch<G: GameState>(&self, states: &[(G, u16)]) -> Option<(EvalResult<G::Move>, u64)> {
        self.eval_state_batch_deadline(states, None, 0).ok()
    }

    /// Strict deadline-bounded, atomically validated batch evaluation.
    /// `poll_deadline_mono_ns` bounds host socket wait/parse; `wire_deadline_mono_ns` tells the
    /// worker when an optional call may be skipped via `expired_skipped` (0 disables worker-side skip
    /// for mandatory Stage-0 root evaluations while keeping client-side abort bounded).
    /// Disposes the Unix socket immediately on any timeout, EOF, partial frame,
    /// expired_skipped flag, or validation mismatch (zero stale cache commits).
    fn eval_state_batch_deadline<G: GameState>(
        &self,
        states: &[(G, u16)],
        poll_deadline_mono_ns: Option<u64>,
        wire_deadline_mono_ns: u64,
    ) -> Result<(EvalResult<G::Move>, u64), String> {
        let pipe_arc = self.inner.as_ref().ok_or_else(|| "no gpu worker attached".to_string())?;
        if states.is_empty() {
            return Err("empty eval_state_batch".to_string());
        }
        let mut pipe = match poll_deadline_mono_ns {
            None => pipe_arc.lock(),
            Some(dl) => {
                let wait_ns = dl.saturating_sub(mono_now_ns173());
                let guard = pipe_arc.try_lock_for(std::time::Duration::from_nanos(wait_ns))
                    .ok_or_else(|| "gpu lock deadline exceeded".to_string())?;
                if mono_now_ns173() >= dl {
                    return Err("gpu lock deadline exceeded".to_string());
                }
                guard
            }
        };
        let wdig = pipe.cache.active_weights_digest;
        let proto = pipe.proto;
        let fast_pre = pipe.fast_cache_precheck;
        let trace = pipe.trace_latency;
        let t_all = Instant::now();

        let mut keys = Vec::with_capacity(states.len());
        let mut miss_indices = Vec::new();
        let mut miss_legals: Vec<Vec<usize>> = Vec::new();
        let mut miss_planes: Vec<Vec<f32>> = Vec::new();
        let mut miss_meta: Vec<(i8, u16, u32)> = Vec::new();

        for (i, (st, p)) in states.iter().enumerate() {
            if fast_pre {
                let maybe = pipe.cache.may_contain_header(
                    self.lane_id,
                    st.eval_encoder_revision(),
                    wdig,
                    st.current_player(),
                    *p,
                    st.tt_hash(),
                );
                let moves: Vec<usize> = st.legal_moves().into_iter().map(|m| st.move_to_idx(m)).collect();
                let planes = st.encode_planes();
                let k = key169_from_parts(st, self.lane_id, wdig, *p, &planes, &moves);
                let hit = maybe && pipe.cache.get(&k).is_some();
                if !hit {
                    miss_indices.push(i);
                    miss_meta.push((st.current_player(), *p, st.num_actions() as u32));
                    miss_legals.push(moves);
                    miss_planes.push(planes);
                }
                keys.push(k);
            } else {
                let moves: Vec<usize> = st.legal_moves().into_iter().map(|m| st.move_to_idx(m)).collect();
                let planes = st.encode_planes();
                let k = key169_from_parts(st, self.lane_id, wdig, *p, &planes, &moves);
                if pipe.cache.get(&k).is_none() {
                    miss_indices.push(i);
                    miss_meta.push((st.current_player(), *p, st.num_actions() as u32));
                    miss_legals.push(moves);
                    miss_planes.push(planes);
                }
                keys.push(k);
            }
        }
        let key_encode_ns = t_all.elapsed().as_nanos() as u64;

        let mut call_ns = 0u64;
        if !miss_indices.is_empty() {
            if let Err(e) = pipe.transport.ensure_unix_conn(poll_deadline_mono_ns) {
                pipe.transport.dispose_unix_conn();
                return Err(format!("gpu reconnect failed: {e}"));
            }
            let frame_mode = pipe.transport.frame_mode();
            let sent_call_seq = pipe.transport.next_call_seq();
            let t0 = Instant::now();
            let mut worker_timings_ns = [0u64; 5];
            let expected_order_hash: u64;

            let mut tx = std::mem::take(&mut pipe.tx_buf);
            if proto.uses_bin_in() {
                let bin_items: Vec<BinReqItem170<'_>> = (0..miss_indices.len())
                    .map(|j| BinReqItem170 {
                        player: miss_meta[j].0,
                        ply: miss_meta[j].1,
                        n_actions: miss_meta[j].2,
                        legal: &miss_legals[j],
                        planes: &miss_planes[j],
                    })
                    .collect();
                expected_order_hash = compute_input_order_hash173(&bin_items);
                match frame_mode {
                    NegotiatedFrame173::Qz173 { conn_epoch } if proto.uses_bin_out() => {
                        encode_bin_request173(
                            &mut tx,
                            self.lane_id,
                            wdig,
                            conn_epoch,
                            sent_call_seq,
                            wire_deadline_mono_ns,
                            &bin_items,
                        );
                    }
                    _ => {
                        encode_bin_request170(&mut tx, self.lane_id, wdig, &bin_items);
                    }
                }
            } else {
                expected_order_hash = 0;
                let req_items: Vec<Value> = (0..miss_indices.len())
                    .map(|j| {
                        json!({
                            "lane": self.lane,
                            "player": miss_meta[j].0,
                            "ply": miss_meta[j].1,
                            "n_actions": miss_meta[j].2,
                            "legal": miss_legals[j],
                            "planes": miss_planes[j],
                        })
                    })
                    .collect();
                let req = json!({"cmd": "eval_batch", "items": req_items});
                tx.clear();
                let _ = serde_json::to_writer(&mut tx, &req);
                tx.push(b'\n');
            }
            let ser_ns = t0.elapsed().as_nanos() as u64;

            let t_send = Instant::now();
            let send_res = pipe.transport.write_all_flush_until(&tx, poll_deadline_mono_ns);
            let send_ns = t_send.elapsed().as_nanos() as u64;
            pipe.tx_buf = tx;
            if let Err(e) = send_res {
                pipe.transport.dispose_unix_conn();
                if let GpuTransport170::Pipe { poisoned, .. } = &mut pipe.transport {
                    *poisoned = true;
                }
                return Err(format!("gpu send failed: {e}"));
            }

            let t_recv = Instant::now();
            let wait_recv_ns: u64;
            let resp_parse_cache_ns: u64;
            let validated_items: Vec<Vec<(usize, f32)>>;
            let validated_vals: Vec<f32>;

            if proto.uses_bin_out() {
                match frame_mode {
                    NegotiatedFrame173::Qz173 { conn_epoch } => {
                        let resp = match pipe.transport.read_bin_resp173_until(poll_deadline_mono_ns) {
                            Ok(r) => r,
                            Err(e) => {
                                pipe.transport.dispose_unix_conn();
                                return Err(format!("gpu QZ173 recv failed: {e}"));
                            }
                        };
                        wait_recv_ns = t_recv.elapsed().as_nanos() as u64;
                        let t_parse = Instant::now();
                        worker_timings_ns = resp.worker_timings_ns;
                        if resp.expired_skipped {
                            pipe.transport.dispose_unix_conn();
                            return Err("gpu QZ173 worker expired_skipped".to_string());
                        }
                        if resp.weights_digest != wdig {
                            pipe.transport.dispose_unix_conn();
                            return Err(format!(
                                "gpu QZ173 weights_digest mismatch: {} != {}",
                                resp.weights_digest, wdig
                            ));
                        }
                        if resp.conn_epoch != conn_epoch || resp.call_seq != sent_call_seq {
                            pipe.transport.dispose_unix_conn();
                            return Err(format!(
                                "gpu QZ173 correlation mismatch: ep={}/{} seq={}/{}",
                                resp.conn_epoch, conn_epoch, resp.call_seq, sent_call_seq
                            ));
                        }
                        if resp.input_order_hash != expected_order_hash {
                            pipe.transport.dispose_unix_conn();
                            return Err("gpu QZ173 input_order_hash mismatch".to_string());
                        }
                        validated_items = match validate_batch_items_atomic173(&resp.items, &miss_legals) {
                            Ok(v) => v,
                            Err(e) => {
                                pipe.transport.dispose_unix_conn();
                                return Err(format!("gpu QZ173 validation failed: {e}"));
                            }
                        };
                        validated_vals = resp.items.iter().map(|(v, _)| *v).collect();
                        resp_parse_cache_ns = t_parse.elapsed().as_nanos() as u64;
                    }
                    NegotiatedFrame173::Legacy170 => {
                        let resp = match pipe.transport.read_bin_resp170_until(poll_deadline_mono_ns) {
                            Ok(r) => r,
                            Err(e) => {
                                pipe.transport.dispose_unix_conn();
                                if let GpuTransport170::Pipe { poisoned, .. } = &mut pipe.transport {
                                    *poisoned = true;
                                }
                                return Err(format!("gpu QZ170 recv failed: {e}"));
                            }
                        };
                        wait_recv_ns = t_recv.elapsed().as_nanos() as u64;
                        let t_parse = Instant::now();
                        for k in 0..5 {
                            worker_timings_ns[k] = resp.worker_timings_ns[k] as u64;
                        }
                        if resp.weights_digest != wdig {
                            pipe.transport.dispose_unix_conn();
                            return Err(format!(
                                "gpu QZ170 weights_digest mismatch: {} != {}",
                                resp.weights_digest, wdig
                            ));
                        }
                        validated_items = match validate_batch_items_atomic173(&resp.items, &miss_legals) {
                            Ok(v) => v,
                            Err(e) => {
                                pipe.transport.dispose_unix_conn();
                                return Err(format!("gpu QZ170 validation failed: {e}"));
                            }
                        };
                        validated_vals = resp.items.iter().map(|(v, _)| *v).collect();
                        resp_parse_cache_ns = t_parse.elapsed().as_nanos() as u64;
                    }
                }
            } else {
                let mut line = String::new();
                if let Err(e) = pipe.transport.read_line_str_until(&mut line, poll_deadline_mono_ns) {
                    pipe.transport.dispose_unix_conn();
                    if let GpuTransport170::Pipe { poisoned, .. } = &mut pipe.transport {
                        *poisoned = true;
                    }
                    return Err(format!("gpu json recv failed: {e}"));
                }
                wait_recv_ns = t_recv.elapsed().as_nanos() as u64;
                let t_parse = Instant::now();
                let resp: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(e) => {
                        pipe.transport.dispose_unix_conn();
                        return Err(format!("gpu json parse failed: {e}"));
                    }
                };
                if let Some(new_d) = resp["weights_digest"].as_u64() {
                    if new_d != wdig {
                        pipe.transport.dispose_unix_conn();
                        return Err(format!("gpu json weights_digest mismatch: {} != {}", new_d, wdig));
                    }
                }
                if let Some(wt) = resp.get("worker_timings_ns").and_then(Value::as_array) {
                    for (k, v) in wt.iter().take(5).enumerate() {
                        worker_timings_ns[k] = v.as_u64().unwrap_or(0);
                    }
                }
                let arr = resp["results"]
                    .as_array()
                    .ok_or_else(|| "gpu json missing results array".to_string())?;
                if arr.len() != miss_indices.len() {
                    pipe.transport.dispose_unix_conn();
                    return Err(format!(
                        "gpu json batch count mismatch: {} != {}",
                        arr.len(),
                        miss_indices.len()
                    ));
                }
                let mut raw_items = Vec::with_capacity(arr.len());
                for (pos, item) in arr.iter().enumerate() {
                    let val = item["value"]
                        .as_f64()
                        .ok_or_else(|| format!("missing json value at {pos}"))? as f32;
                    let pa = item["policy"]
                        .as_array()
                        .ok_or_else(|| format!("missing json policy at {pos}"))?;
                    let leg = &miss_legals[pos];
                    if pa.len() != leg.len() {
                        pipe.transport.dispose_unix_conn();
                        return Err(format!("json policy length mismatch at {pos}"));
                    }
                    let mut pvec = Vec::with_capacity(pa.len());
                    for (k, pair) in pa.iter().enumerate() {
                        let a = pair[0].as_u64().ok_or_else(|| "bad json action idx".to_string())? as usize;
                        if a != leg[k] {
                            pipe.transport.dispose_unix_conn();
                            return Err(format!("json action order mismatch at {pos}:{k}"));
                        }
                        let pr = pair[1].as_f64().ok_or_else(|| "bad json prob".to_string())? as f32;
                        pvec.push(pr);
                    }
                    raw_items.push((val, pvec));
                }
                validated_items = match validate_batch_items_atomic173(&raw_items, &miss_legals) {
                    Ok(v) => v,
                    Err(e) => {
                        pipe.transport.dispose_unix_conn();
                        return Err(format!("gpu json validation failed: {e}"));
                    }
                };
                validated_vals = raw_items.iter().map(|(v, _)| *v).collect();
                resp_parse_cache_ns = t_parse.elapsed().as_nanos() as u64;
            }

            if poll_deadline_mono_ns.is_some_and(|dl| mono_now_ns173() >= dl) {
                pipe.transport.dispose_unix_conn();
                return Err("gpu deadline expired before cache commit".to_string());
            }
            // Atomic commit: ONLY reached after full response batch passed every check!
            for (pos, &idx) in miss_indices.iter().enumerate() {
                let mut k_ins = keys[idx].clone();
                k_ins.weights_digest = wdig;
                pipe.cache.insert(
                    k_ins,
                    StaticGpuEvalEntry166 {
                        policy_probs: validated_items[pos].clone(),
                        value: validated_vals[pos],
                    },
                );
            }
            call_ns = t0.elapsed().as_nanos() as u64;
            pipe.gpu_calls += 1;
            pipe.gpu_states_sent += miss_indices.len() as u64;
            pipe.gpu_wall_ns += call_ns;
            pipe.last_call_ns = call_ns;
            if miss_indices.len() == 1 {
                pipe.tier1_ema_ns = if pipe.tier1_ema_ns == 0 {
                    call_ns
                } else {
                    (pipe.tier1_ema_ns * 65 + call_ns * 35) / 100
                };
            } else if miss_indices.len() >= 2 {
                pipe.tier12_ema_ns = if pipe.tier12_ema_ns == 0 {
                    call_ns
                } else {
                    (pipe.tier12_ema_ns * 65 + call_ns * 35) / 100
                };
            }
            if trace {
                pipe.call_traces.push(CallTiming170 {
                    n_states: miss_indices.len() as u32,
                    key_encode_ns,
                    ser_ns,
                    send_ns,
                    wait_recv_ns,
                    resp_parse_cache_ns,
                    total_ns: t_all.elapsed().as_nanos() as u64,
                    worker_timings_ns,
                });
            }
        }
        let mut root_key = keys[0].clone();
        root_key.weights_digest = wdig;
        let entry = pipe
            .cache
            .get(&root_key)
            .ok_or_else(|| "root key missing from cache after eval".to_string())?
            .clone();
        let root = &states[0].0;
        let mut policy = Vec::with_capacity(entry.policy_probs.len());
        for (idx, pr) in entry.policy_probs {
            if let Some(mv) = root.idx_to_move(idx) {
                policy.push((mv, pr));
            }
        }
        if policy.is_empty() {
            return Ok((root.uniform_eval(entry.value), call_ns));
        }
        Ok((EvalResult { policy, value: entry.value }, call_ns))
    }

    /// Block-0 frontier prefetch: root + evenly strided legal children in ONE GPU round-trip.
    fn prefetch_frontier<G: GameState>(&self, root: &G, ply: u16, max_children: usize) -> Option<(EvalResult<G::Move>, u64)> {
        self.prefetch_frontier_deadline(root, ply, max_children, None, 0).ok()
    }

    fn prefetch_frontier_deadline<G: GameState>(
        &self,
        root: &G,
        ply: u16,
        max_children: usize,
        poll_deadline_mono_ns: Option<u64>,
        wire_deadline_mono_ns: u64,
    ) -> Result<(EvalResult<G::Move>, u64), String> {
        if self.inner.is_none() {
            return Err("no gpu worker attached".to_string());
        }
        let mut states: Vec<(G, u16)> = Vec::with_capacity(1 + max_children);
        states.push((root.clone(), ply));
        let leg = root.legal_moves();
        let stride = (leg.len() / max_children.max(1)).max(1);
        for &mv in leg.iter().step_by(stride).take(max_children) {
            let child = root.apply_move(mv);
            if !child.is_terminal() {
                states.push((child, ply + 1));
            }
        }
        self.eval_state_batch_deadline(&states, poll_deadline_mono_ns, wire_deadline_mono_ns)
    }

    /// Targeted mid-search GPU prefetch: top-ranked uncached root children + top-2 principal grandchildren.
    fn prefetch_ranked_frontier<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
        max_states: usize,
    ) -> Option<(EvalResult<G::Move>, u64)> {
        if self.inner.is_none() {
            return None;
        }
        let edges = engine.root.read_edges();
        let mut ranked: Vec<(usize, u32, f32)> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.n.load(Ordering::Relaxed), e.p))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));
        let mut states: Vec<(G, u16)> = Vec::with_capacity(1 + max_states);
        states.push((root.clone(), ply));
        // Add top-ranked children first
        for &(i, _, _) in ranked.iter().take(max_states.min(10)) {
            let child = root.apply_move(edges[i].mv);
            if !child.is_terminal() {
                states.push((child, ply + 1));
            }
        }
        // Also expand 2-ply tactical replies under top-2 challengers up to max_states
        for &(i, _, _) in ranked.iter().take(2) {
            if states.len() > max_states { break; }
            let child = root.apply_move(edges[i].mv);
            if child.is_terminal() { continue; }
            let cleg = child.legal_moves();
            let step = (cleg.len() / 3).max(1);
            for &reply in cleg.iter().step_by(step).take(3) {
                if states.len() > max_states { break; }
                let gc = child.apply_move(reply);
                if !gc.is_terminal() {
                    states.push((gc, ply + 2));
                }
            }
        }
        self.eval_state_batch(&states)
    }

    fn is_cached<G: GameState>(&self, state: &G, ply: u16) -> bool {
        let Some(pipe_arc) = &self.inner else {
            return false;
        };
        let mut pipe = pipe_arc.lock();
        let wdig = pipe.cache.active_weights_digest;
        if pipe.fast_cache_precheck
            && !pipe.cache.may_contain_header(
                self.lane_id,
                state.eval_encoder_revision(),
                wdig,
                state.current_player(),
                ply,
                state.tt_hash(),
            )
        {
            return false;
        }
        let k = key169(state, self.lane_id, wdig, ply);
        pipe.cache.get(&k).is_some()
    }

    fn cached_top_moves<G: GameState>(&self, state: &G, ply: u16, limit: usize) -> Vec<G::Move> {
        let Some(pipe_arc) = &self.inner else {
            return Vec::new();
        };
        let mut pipe = pipe_arc.lock();
        let wdig = pipe.cache.active_weights_digest;
        let k = key169(state, self.lane_id, wdig, ply);
        let Some(entry) = pipe.cache.get(&k).cloned() else {
            return Vec::new();
        };
        drop(pipe);
        let mut probs = entry.policy_probs;
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut out = Vec::with_capacity(limit);
        for (idx, _) in probs.into_iter().take(limit) {
            if let Some(mv) = state.idx_to_move(idx) {
                out.push(mv);
            }
        }
        out
    }

    /// Origin172 Stage-0 Prior-Aligned Frontier Prefetch (R02):
    /// - If `|legal| <= 11`: 1 single Tier-12 batch covers `[root + ALL nonterminal children]`.
    /// - If `|legal| > 11`: 1 fast Tier-1 `[root]` call exposes exact NN priors, followed
    ///   immediately by 1 Tier-12 batch of the top-12 highest-prior uncached children BEFORE
    ///   Block 0 can poison `MctsNode.candidates` (`OnceLock`) with `ShortRollout` uniform priors.
    ///
    /// Hang-safety poll grace for mandatory Stage-0 root evaluations (`6.75ms + 78.25ms = 85.0ms`
    /// in P8, strictly `< 100ms` ARENA extreme-stall cap while absorbing host swap/CFS spikes).
    /// Optional follow-up Tier-12 / PV calls remain strictly bounded by `work_dl - H_rem` (`5.65ms`).
    const MANDATORY_ROOT_POLL_GRACE_NS173: u64 = 78_250_000;

    fn prefetch_prior_aligned_stage0<G: GameState>(
        &self,
        root: &G,
        ply: u16,
        budget_ns: u64,
        t_start: Instant,
        hard_budget: bool,
        work_deadline_mono_ns: Option<u64>,
        require_gpu_root: bool,
    ) -> Result<(u32, f32, u32, u32), (&'static str, String)> {
        if self.inner.is_none() {
            return Ok((0, 0.0, 0, 0));
        }
        let leg = root.legal_moves();
        let root_poll_dl = work_deadline_mono_ns.map(|d| d.saturating_add(Self::MANDATORY_ROOT_POLL_GRACE_NS173));
        if leg.len() <= 11 {
            return match self.prefetch_frontier_deadline(root, ply, 11, root_poll_dl, 0) {
                Ok((ev, _)) => Ok((1, ev.value, 0, 0)),
                Err(e) if require_gpu_root => Err(("evaluator_call_failed", e)),
                Err(_) => Ok((0, 0.0, 0, 1)),
            };
        }
        let (ev0, _) = match self.eval_state_batch_deadline(&[(root.clone(), ply)], root_poll_dl, 0) {
            Ok(v) => v,
            Err(e) if require_gpu_root => return Err(("evaluator_call_failed", e)),
            Err(_) => return Ok((0, 0.0, 0, 1)),
        };
        let mut calls = 1u32;
        let mut opt_skipped = 0u32;
        let mut late_dropped = 0u32;
        let rem_ns = match work_deadline_mono_ns {
            Some(dw) => dw.saturating_sub(mono_now_ns173()),
            None => budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64),
        };
        let h_rem_ns = 1_100_000u64;
        let est_t12 = self.est_tier12_ns();
        let allow_opt = if let Some(dw) = work_deadline_mono_ns {
            mono_now_ns173().saturating_add(est_t12).saturating_add(h_rem_ns) <= dw
        } else {
            !hard_budget || rem_ns > 3_600_000
        };
        if allow_opt {
            let mut ranked = ev0.policy;
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut batch: Vec<(G, u16)> = Vec::with_capacity(12);
            for (mv, _) in ranked {
                if batch.len() >= 12 {
                    break;
                }
                let child = root.apply_move(mv);
                if !child.is_terminal() && !self.is_cached(&child, ply + 1) {
                    batch.push((child, ply + 1));
                }
            }
            if !batch.is_empty() {
                let opt_dl = work_deadline_mono_ns.map(|dw| dw.saturating_sub(h_rem_ns));
                match self.eval_state_batch_deadline(&batch, opt_dl, opt_dl.unwrap_or(0)) {
                    Ok(_) => calls += 1,
                    Err(_) => {
                        opt_skipped += 1;
                        late_dropped += 1;
                    }
                }
            }
        } else {
            opt_skipped += 1;
        }
        Ok((calls, ev0.value, opt_skipped, late_dropped))
    }

    /// Origin173 Opportunity-Cost Adaptive Stage-0 Prefetch (R02/R03):
    /// - If `|legal| <= 11`: 1 single Tier-12 batch covers `[root + ALL nonterminal children]`.
    /// - If `|legal| > 11`: 1 fast Tier-1 `[root]` call caches exact NN root priors.
    ///   Fires a follow-up Tier-12 batch of prior-ranked top-12 children ONLY if separate
    ///   Tier-12 cost EMA satisfies deadline and opportunity-cost bounds.
    fn prefetch_stage0_prod<G: GameState>(
        &self,
        root: &G,
        ply: u16,
        budget_ns: u64,
        t_start: Instant,
        hard_budget: bool,
        work_deadline_mono_ns: Option<u64>,
        require_gpu_root: bool,
    ) -> Result<(u32, f32, u32, u32), (&'static str, String)> {
        if self.inner.is_none() {
            return Ok((0, 0.0, 0, 0));
        }
        let leg = root.legal_moves();
        let root_poll_dl = work_deadline_mono_ns.map(|d| d.saturating_add(Self::MANDATORY_ROOT_POLL_GRACE_NS173));
        if leg.len() <= 11 {
            return match self.prefetch_frontier_deadline(root, ply, 11, root_poll_dl, 0) {
                Ok((ev, _)) => Ok((1, ev.value, 0, 0)),
                Err(e) if require_gpu_root => Err(("evaluator_call_failed", e)),
                Err(_) => Ok((0, 0.0, 0, 1)),
            };
        }
        let (ev0, _) = match self.eval_state_batch_deadline(&[(root.clone(), ply)], root_poll_dl, 0) {
            Ok(v) => v,
            Err(e) if require_gpu_root => return Err(("evaluator_call_failed", e)),
            Err(_) => return Ok((0, 0.0, 0, 1)),
        };
        let mut calls = 1u32;
        let mut opt_skipped = 0u32;
        let mut late_dropped = 0u32;
        let rem_ns = match work_deadline_mono_ns {
            Some(dw) => dw.saturating_sub(mono_now_ns173()),
            None => budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64),
        };
        let est_t12 = self.est_tier12_ns();
        let h_rem_ns = 1_100_000u64;
        let deadline_ok = match work_deadline_mono_ns {
            Some(dw) => mono_now_ns173().saturating_add(est_t12).saturating_add(h_rem_ns) <= dw,
            None => true,
        };
        let allow_stage0_t12 =
            deadline_ok && should_allow_stage0_tier12_174(leg.len(), rem_ns, est_t12, hard_budget);
        if allow_stage0_t12 {
            let mut ranked = ev0.policy;
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut batch: Vec<(G, u16)> = Vec::with_capacity(12);
            for (mv, _) in ranked {
                if batch.len() >= 12 {
                    break;
                }
                let child = root.apply_move(mv);
                if !child.is_terminal() && !self.is_cached(&child, ply + 1) {
                    batch.push((child, ply + 1));
                }
            }
            if !batch.is_empty() {
                let opt_dl = work_deadline_mono_ns.map(|dw| dw.saturating_sub(h_rem_ns));
                match self.eval_state_batch_deadline(&batch, opt_dl, opt_dl.unwrap_or(0)) {
                    Ok(_) => calls += 1,
                    Err(_) => {
                        opt_skipped += 1;
                        late_dropped += 1;
                    }
                }
            }
        } else {
            opt_skipped += 1;
        }
        Ok((calls, ev0.value, opt_skipped, late_dropped))
    }

    fn est_tier12_ns(&self) -> u64 {
        let Some(p) = &self.inner else {
            return 0;
        };
        let g = p.lock();
        if g.tier12_ema_ns > 0 {
            g.tier12_ema_ns
        } else if g.tier1_ema_ns > 0 {
            g.tier1_ema_ns.saturating_mul(2).max(900_000)
        } else {
            1_850_000
        }
    }

    fn collect_uncached_pv_frontier<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
        max_states: usize,
    ) -> (Vec<(G, u16)>, Vec<usize>) {
        if self.inner.is_none() || max_states == 0 {
            return (Vec::new(), Vec::new());
        }
        let edges = engine.root.read_edges();
        let mut ranked: Vec<(usize, u32, f32)> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.n.load(Ordering::Relaxed), e.p))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
        });

        let mut states: Vec<(G, u16)> = Vec::with_capacity(max_states);
        let mut touched_edges: Vec<usize> = Vec::with_capacity(max_states);

        // 1. Any uncached top-8 root challengers
        for &(i, _, _) in ranked.iter().take(8) {
            if states.len() >= max_states {
                break;
            }
            let child = root.apply_move(edges[i].mv);
            if !child.is_terminal() && !self.is_cached(&child, ply + 1) {
                states.push((child, ply + 1));
                if !touched_edges.contains(&i) {
                    touched_edges.push(i);
                }
            }
        }

        // 2. Uncached top-NN-prior opponent replies (depth-2 PV grandchildren) under top-3 challengers
        for &(i, _, _) in ranked.iter().take(3) {
            if states.len() >= max_states {
                break;
            }
            let child = root.apply_move(edges[i].mv);
            if child.is_terminal() {
                continue;
            }
            let mut replies = self.cached_top_moves(&child, ply + 1, 5);
            if replies.is_empty() {
                let cleg = child.legal_moves();
                let step = (cleg.len() / 4).max(1);
                replies = cleg.into_iter().step_by(step).take(4).collect();
            }
            let mut added_for_child = 0usize;
            for reply in replies {
                if states.len() >= max_states || added_for_child >= 4 {
                    break;
                }
                let gc = child.apply_move(reply);
                if !gc.is_terminal() && !self.is_cached(&gc, ply + 2) {
                    states.push((gc, ply + 2));
                    added_for_child += 1;
                    if !touched_edges.contains(&i) {
                        touched_edges.push(i);
                    }
                }
            }
        }
        (states, touched_edges)
    }

    fn has_uncached_pv_frontier<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
    ) -> bool {
        let (states, _) = self.collect_uncached_pv_frontier(engine, root, ply, 4);
        states.len() >= 2
    }

    fn prefetch_uncached_pv_frontier<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
        max_states: usize,
        deadline_mono_ns: Option<u64>,
    ) -> Result<(usize, Vec<usize>), String> {
        let (states, touched) = self.collect_uncached_pv_frontier(engine, root, ply, max_states);
        if states.is_empty() {
            return Err("empty pv frontier".to_string());
        }
        let n = states.len();
        self.eval_state_batch_deadline(&states, deadline_mono_ns, deadline_mono_ns.unwrap_or(0))?;
        Ok((n, touched))
    }

    fn prefetch_ranked_frontier_deadline<G: GameState>(
        &self,
        engine: &MctsEngine<G>,
        root: &G,
        ply: u16,
        max_states: usize,
        deadline_mono_ns: Option<u64>,
    ) -> Result<(EvalResult<G::Move>, u64), String> {
        if self.inner.is_none() {
            return Err("no gpu worker attached".to_string());
        }
        let edges = engine.root.read_edges();
        let mut ranked: Vec<(usize, u32, f32)> = edges
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.n.load(Ordering::Relaxed), e.p))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));
        let mut states: Vec<(G, u16)> = Vec::with_capacity(1 + max_states);
        states.push((root.clone(), ply));
        for &(i, _, _) in ranked.iter().take(max_states.min(10)) {
            let child = root.apply_move(edges[i].mv);
            if !child.is_terminal() {
                states.push((child, ply + 1));
            }
        }
        for &(i, _, _) in ranked.iter().take(2) {
            if states.len() > max_states { break; }
            let child = root.apply_move(edges[i].mv);
            if child.is_terminal() { continue; }
            let cleg = child.legal_moves();
            let step = (cleg.len() / 3).max(1);
            for &reply in cleg.iter().step_by(step).take(3) {
                if states.len() > max_states { break; }
                let gc = child.apply_move(reply);
                if !gc.is_terminal() {
                    states.push((gc, ply + 2));
                }
            }
        }
        self.eval_state_batch_deadline(&states, deadline_mono_ns, deadline_mono_ns.unwrap_or(0))
    }

    fn stats(&self) -> (u64, u64, u64, u64, u64) {
        if let Some(p) = &self.inner {
            let g = p.lock();
            (g.gpu_calls, g.gpu_states_sent, g.gpu_wall_ns, g.cache.hits, g.cache.misses)
        } else {
            (0, 0, 0, 0, 0)
        }
    }

    fn last_call_ns(&self) -> u64 {
        self.inner.as_ref().map(|p| p.lock().last_call_ns).unwrap_or(0)
    }

    fn take_traces(&self) -> Vec<CallTiming170> {
        self.inner.as_ref().map(|p| std::mem::take(&mut p.lock().call_traces)).unwrap_or_default()
    }

    fn fast_header_rejects(&self) -> u64 {
        self.inner.as_ref().map(|p| p.lock().cache.fast_header_rejects).unwrap_or(0)
    }
}

/// Fast CPU Evaluator backed by `StaticGpuCache166` (zero-IPC cache hits + ShortRollout fallback on misses).
struct CacheBackedEval {
    lane_id: u16,
    pipe: Option<Arc<Mutex<GpuPipeInner>>>,
    fallback: ShortRollout,
    calls: AtomicU64,
}

impl<G: GameState> Evaluator<G> for CacheBackedEval {
    fn evaluate(&self, state: &G) -> EvalResult<G::Move> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if state.is_terminal() {
            return state.uniform_eval(state.outcome());
        }
        if let Some(pipe_arc) = &self.pipe {
            let Some(ply) = state.model_ply169() else {
                return self.fallback.evaluate(state);
            };
            let mut pipe = pipe_arc.lock();
            let wdig = pipe.cache.active_weights_digest;
            if pipe.fast_cache_precheck
                && !pipe.cache.may_contain_header(
                    self.lane_id,
                    state.eval_encoder_revision(),
                    wdig,
                    state.current_player(),
                    ply,
                    state.tt_hash(),
                )
            {
                drop(pipe);
                return self.fallback.evaluate(state);
            }
            let k = key169(state, self.lane_id, wdig, ply);
            if let Some(entry) = pipe.cache.get(&k).cloned() {
                drop(pipe);
                let mut policy = Vec::with_capacity(entry.policy_probs.len());
                for (idx, pr) in entry.policy_probs {
                    if let Some(mv) = state.idx_to_move(idx) {
                        policy.push((mv, pr));
                    }
                }
                if !policy.is_empty() {
                    return EvalResult { policy, value: entry.value };
                }
                return state.uniform_eval(entry.value);
            }
        }
        self.fallback.evaluate(state)
    }
}

/// Root telemetry snapshot computed in O(|legal_moves|) without heap churn.
#[derive(Clone, Debug)]
struct RootSnapshot166 {
    n_total: u32,
    best_idx: usize,
    second_idx: usize,
    best_move_id: usize,
    gap_12: f32,
    gap_13: f32,
    top1_q: f32,
    top2_q: f32,
    top1_std: f32,
    top2_std: f32,
    visit_shares: Vec<(usize, f32)>,
    kl_visit_prior: f32,
}

fn snapshot_root<G: GameState>(engine: &MctsEngine<G>, root_state: &G) -> RootSnapshot166 {
    let edges = engine.root.read_edges();
    let n_total = engine.root.n_total.load(Ordering::Relaxed);
    if edges.is_empty() {
        return RootSnapshot166 {
            n_total, best_idx: 0, second_idx: 0, best_move_id: 0,
            gap_12: 0.0, gap_13: 0.0, top1_q: 0.0, top2_q: 0.0,
            top1_std: 0.5, top2_std: 0.5, visit_shares: Vec::new(), kl_visit_prior: 0.0,
        };
    }
    let mut e162 = Vec::with_capacity(edges.len());
    let mut ranked: Vec<(usize, u32, f32, f32)> = Vec::with_capacity(edges.len());
    let mut visit_shares = Vec::with_capacity(edges.len());
    let mut kl = 0.0f32;
    let sum_n: u32 = edges.iter().map(|e| e.n.load(Ordering::Relaxed)).sum();
    for (i, e) in edges.iter().enumerate() {
        let n = e.n.load(Ordering::Relaxed);
        let w = atomic_f64_load(&e.w);
        let q = if n > 0 { (w / n as f64) as f32 } else { -0.5 };
        let sig = e.edge_sigma().unwrap_or(0.35);
        let id = root_state.move_to_idx(e.mv);
        e162.push(Edge162 { id, p: e.p, n, w });
        ranked.push((i, n, q, sig));
        if sum_n > 0 && n > 0 {
            let share = n as f32 / sum_n as f32;
            visit_shares.push((id, share));
            kl += share * (share / e.p.max(1e-5)).ln();
        }
    }
    let native = edges.iter().enumerate().max_by_key(|(_, e)| e.n.load(Ordering::Relaxed)).map(|(i, _)| i);
    let eb_idx = decide162(&e162, native).map(|d| d.pick(Tie162::Eb)).unwrap_or(0);
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal)));
    let top1 = eb_idx.min(edges.len() - 1);
    let top2 = ranked.iter().find(|r| r.0 != top1).map(|r| r.0).unwrap_or(top1);
    let top3 = ranked.iter().find(|r| r.0 != top1 && r.0 != top2).map(|r| r.0).unwrap_or(top2);
    let q1 = edges[top1].q();
    let q2 = edges[top2].q();
    let q3 = edges[top3].q();
    RootSnapshot166 {
        n_total,
        best_idx: top1,
        second_idx: top2,
        best_move_id: root_state.move_to_idx(edges[top1].mv),
        gap_12: (q1 - q2).max(0.0),
        gap_13: (q1 - q3).max(0.0),
        top1_q: q1,
        top2_q: q2,
        top1_std: edges[top1].edge_sigma().unwrap_or(0.35),
        top2_std: edges[top2].edge_sigma().unwrap_or(0.35),
        visit_shares,
        kl_visit_prior: kl.clamp(0.0, 8.0),
    }
}

fn build_telemetry_vec(
    snap: &RootSnapshot166,
    prev: Option<&RootSnapshot166>,
    emp_cov_12: f32,
    flips: u32,
    blocks: u32,
    tt_hit_rate: f32,
    elapsed_frac: f32,
    gpu_disagree_or_resid: f32,
    mean_leaf_depth: f32,
) -> [f32; OBS_X_DIM] {
    let mut tv = 0.0f32;
    if let Some(pr) = prev {
        for &(id, s) in &snap.visit_shares {
            let ps = pr.visit_shares.iter().find(|x| x.0 == id).map(|x| x.1).unwrap_or(0.0);
            tv += (s - ps).abs();
        }
        tv *= 0.5;
    }
    let top1_share = snap.visit_shares.iter().map(|x| x.1).fold(0.0f32, f32::max);
    let mut shares_sorted: Vec<f32> = snap.visit_shares.iter().map(|x| x.1).collect();
    shares_sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top2_share = shares_sorted.get(1).copied().unwrap_or(0.0);
    let flip_rate = flips as f32 / (blocks.max(1) as f32);
    let novel_ratio = (1.0 - tt_hit_rate).clamp(0.0, 1.0);
    [
        ((snap.n_total as f32 + 1.0).ln() / 8.0).clamp(0.0, 2.0),
        top1_share.clamp(0.0, 1.0),
        top2_share.clamp(0.0, 1.0),
        snap.gap_12.clamp(-2.0, 2.0),
        snap.gap_13.clamp(-2.0, 2.0),
        snap.top1_std.clamp(0.0, 2.0),
        snap.top2_std.clamp(0.0, 2.0),
        emp_cov_12.clamp(-1.0, 1.0),
        tv.clamp(0.0, 1.0),
        flip_rate.clamp(0.0, 1.0),
        (snap.kl_visit_prior / 4.0).clamp(0.0, 2.0),
        tt_hit_rate.clamp(0.0, 1.0),
        novel_ratio,
        (mean_leaf_depth / 12.0).clamp(0.0, 2.0),
        elapsed_frac.clamp(0.0, 1.5),
        gpu_disagree_or_resid.clamp(-2.0, 2.0),
    ]
}

fn run_block<G: GameState>(
    engine: &MctsEngine<G>, state: &G, eval: &dyn Evaluator<G>, sims: u32, targets: Option<[usize; 2]>,
) -> f32 {
    let mut scratch = super::select::SelectScratch::new(state);
    let (_, stats) = engine.quartz_snapshot();
    let qstate = engine.qstate_from_snapshot(&stats);
    let mut depth = 0;
    for i in 0..sims {
        let forced = targets.map(|edges| edges[usize::from(i >= sims / 2)]);
        depth += engine.iterate_from_edge(&mut scratch, qstate, forced, eval);
    }
    depth as f32 / sims.max(1) as f32
}

#[inline]
pub(crate) fn should_allow_stage0_tier12_174(
    leg_len: usize,
    rem_ns: u64,
    est_t12: u64,
    hard_budget: bool,
) -> bool {
    if !hard_budget {
        return true;
    }
    if rem_ns <= est_t12.saturating_add(1_800_000) {
        return false;
    }
    est_t12.saturating_mul(6) <= rem_ns
        || (leg_len <= 24 && est_t12.saturating_mul(3) <= rem_ns)
}

pub(crate) fn has_cpu_ceiling_gpu_slack174(
    leg_len: usize,
    blocks_done: u32,
    block_sims: u32,
    raw_per_sim_ns: u64,
    rem_ns: u64,
    gpu_call_budget_ns: u64,
    is_vclock: bool,
) -> bool {
    // Full-Frontier Saturation Principle: when leg_len <= 11, Stage-0 prefetch_frontier(root, ply, 11)
    // already saturated 100% of depth-1 children in 1 Tier-12 call; mid-search depth-2/3 PV GPU calls
    // preempt exact terminal ShortRollout(max_depth=10) and force non-PUCT edge visits.
    if is_vclock || leg_len <= 11 || blocks_done < 2 || raw_per_sim_ns == 0 {
        return false;
    }
    let rem_cpu_cap_ns = (64u32.saturating_sub(blocks_done) as u64)
        .saturating_mul(block_sims as u64)
        .saturating_mul(raw_per_sim_ns);
    rem_ns > rem_cpu_cap_ns.saturating_add(gpu_call_budget_ns)
}

fn fpu_for_cardinality173(legal_count: usize) -> f32 {
    if legal_count <= 12 {
        0.0
    } else {
        (0.25 * ((legal_count - 12) as f32 / 36.0)).clamp(0.0, 0.25)
    }
}

fn run_block_guarded<G: GameState>(
    engine: &MctsEngine<G>,
    state: &G,
    eval: &dyn Evaluator<G>,
    sims: u32,
    targets: Option<[usize; 2]>,
    t_start: Instant,
    budget_ns: u64,
    sim_guard_ns: u64,
) -> (f32, u32) {
    run_block_guarded_min(engine, state, eval, sims, targets, t_start, budget_ns, sim_guard_ns, 1)
}

#[allow(clippy::too_many_arguments)]
fn run_block_guarded_min<G: GameState>(
    engine: &MctsEngine<G>,
    state: &G,
    eval: &dyn Evaluator<G>,
    sims: u32,
    targets: Option<[usize; 2]>,
    t_start: Instant,
    budget_ns: u64,
    sim_guard_ns: u64,
    min_sims: u32,
) -> (f32, u32) {
    let mut scratch = super::select::SelectScratch::new(state);
    let (_, stats) = engine.quartz_snapshot();
    let qstate = engine.qstate_from_snapshot(&stats);
    let mut depth = 0u64;
    let mut done = 0u32;
    for i in 0..sims {
        if i >= min_sims
            && (t_start.elapsed().as_nanos() as u64).saturating_add(sim_guard_ns) >= budget_ns
        {
            break;
        }
        let forced = targets.map(|edges| edges[usize::from(i >= sims / 2)]);
        depth += engine.iterate_from_edge(&mut scratch, qstate, forced, eval) as u64;
        done += 1;
    }
    (depth as f32 / done.max(1) as f32, done)
}

/// Spend half the block on each selected root edge, backing up individual leaves.
fn run_focus_top2_block<G: GameState>(
    engine: &MctsEngine<G>,
    root_state: &G,
    eval: &Arc<CacheBackedEval>,
    top1_idx: usize,
    top2_idx: usize,
    half_sims: u32,
) -> f32 {
    let targets = (engine.root.read_edges().len() >= 2).then_some([top1_idx, top2_idx]);
    run_block(engine, root_state, eval.as_ref(), 2 * half_sims, targets)
}

/// Exact simple regret helper for exact-solved games (`tictactoe`, `othello6` endgames).
fn exact_tictactoe_value(s: &TicTacToe) -> i8 {
    if s.is_terminal() {
        let o = s.outcome();
        return if o > 0.5 { 1 } else if o < -0.5 { -1 } else { 0 };
    }
    let mut best = -2i8;
    for mv in s.legal_moves() {
        let v = -exact_tictactoe_value(&s.apply_move(mv));
        if v > best { best = v; }
        if best == 1 { break; }
    }
    best
}

/// Complete a game from `start` with paired common-random-numbers using fast MCTS(24) playouts.
fn paired_playout_outcome<G: GameState>(start: &G, seed: u64, max_plies: usize) -> Option<f32> {
    let root_player = start.current_player();
    let mut s = start.clone();
    let mut rng = Rng64::new(seed);
    for step in 0..max_plies {
        if s.is_terminal() {
            return Some(s.outcome() * (s.current_player() * root_player) as f32);
        }
        let leg = s.legal_moves();
        if leg.is_empty() { break; }
        if leg.len() == 1 {
            s = s.apply_move(leg[0]);
            continue;
        }
        let ev: Arc<dyn Evaluator<G>> = Arc::new(ShortRollout {
            max_depth: 8, draw_value: 0.0, seed: Some(seed ^ (step as u64).wrapping_mul(0x9e37)),
        });
        let eng = MctsEngine::new(s.clone(), ev, MctsConfig::evaluation(1.4));
        for _ in 0..24 { eng.iterate(); }
        let snap = snapshot_root(&eng, &s);
        let mv = s.idx_to_move(snap.best_move_id).unwrap_or(leg[rng.next_usize(leg.len())]);
        s = s.apply_move(mv);
    }
    if s.is_terminal() {
        Some(s.outcome() * (s.current_player() * root_player) as f32)
    } else {
        None
    }
}

// A diagnostic server writes this side channel after flushing the ordinary
// response. The real clock remains distinct from VirtualClock174.
#[derive(serde::Serialize)]
struct BlockSample {
    start_ns: u64,
    cost_ns: u64,
    predicted_per_sim_ns: u64,
    sims: u32,
    action: ComputeAction166,
    observed: bool,
    top_before: usize,
    top_after: usize,
    value_before: f32,
    value_after: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    tactical: Option<TacticalSample>,
}

#[derive(serde::Serialize)]
struct TacticalSample {
    start_ns: u64,
    cost_ns: u64,
    exit: &'static str,
    complete_subset_size: Option<usize>,
}

const TACTICAL_CAP_NS: u64 = 1_200_000;
const SIEVE_GUARD_NS: u64 = 220_000;

#[derive(Clone, Copy)]
struct TacticalClock {
    start: Instant,
    budget_ns: u64,
    hard: bool,
    virtual_mode: bool,
    work_deadline_mono_ns: Option<u64>,
}

impl TacticalClock {
    fn wall(start: Instant, budget_ns: u64, hard: bool) -> Self {
        Self { start, budget_ns, hard, virtual_mode: false, work_deadline_mono_ns: None }
    }

    fn global_stop(self, guard_ns: u64) -> bool {
        if self.virtual_mode { return false; }
        self.work_deadline_mono_ns.is_some_and(|deadline| {
            mono_now_ns173().saturating_add(guard_ns) >= deadline
        }) || (self.hard && (self.start.elapsed().as_nanos() as u64)
            .saturating_add(guard_ns) >= self.budget_ns)
    }

    fn reason(self, local: Instant, guard_ns: u64) -> Option<&'static str> {
        if self.virtual_mode { return None; }
        if self.global_stop(guard_ns) { return Some("request_guard"); }
        if local.elapsed().as_nanos() >= TACTICAL_CAP_NS as u128 { return Some("local_cap"); }
        None
    }
}

thread_local! {
    static BLOCK_SAMPLES: std::cell::RefCell<Option<Vec<BlockSample>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn enable_block_samples() {
    BLOCK_SAMPLES.with(|slot| slot.replace(Some(Vec::with_capacity(64))));
}

pub(crate) fn flush_block_samples(file: &mut std::fs::File) -> std::io::Result<()> {
    use std::io::Write;
    BLOCK_SAMPLES.with(|slot| {
        let mut buffer = slot.borrow_mut();
        let rows = buffer.as_mut().expect("enabled block samples");
        serde_json::to_writer(&mut *file, &rows)?;
        writeln!(file)?;
        rows.clear();
        Ok(())
    })
}

pub(crate) struct SearchRunStats166 {
    pub(crate) chosen_idx: usize,
    pub(crate) total_wall_ns: u64,
    pub(crate) prefetch0_ns: u64,
    pub(crate) block0_ns: u64,
    pub(crate) mandatory_block0_overrun: bool,
    pub(crate) deadline_miss: bool,
    pub(crate) observer_ns: u64,
    pub(crate) blocks: u32,
    pub(crate) sims_total: u32,
    pub(crate) focus_blocks: u32,
    pub(crate) gpu_blocks: u32,
    pub(crate) optional_skipped: u32,
    pub(crate) late_dropped: u32,
    pub(crate) early_stopped: bool,
    pub(crate) conformal_fallback: bool,
    pub(crate) visit_probs: Vec<(usize, f32)>,
    pub(crate) action_qs: Vec<(usize, f32)>,
    pub(crate) visited_action_qs: Vec<(usize, u32, f32)>,
    pub(crate) pre_search_eval_value: Option<f32>,
    pub(crate) root_value: Option<f32>,
}

fn predict_candidates(
    model: &ObserverModel166, state: &ObserverState166, x: &[f32; OBS_X_DIM],
) -> ([ObserverState166; 3], [ObserverPrediction166; 3]) {
    let mut candidates = std::array::from_fn(|_| state.clone());
    let preds = std::array::from_fn(|q| step_observer(model, &mut candidates[q], x, q));
    (candidates, preds)
}

fn commit_candidate(state: &mut ObserverState166, candidates: &mut [ObserverState166; 3], action: ComputeAction166) -> bool {
    let index = match action {
        ComputeAction166::CpuFastBlock => 0,
        ComputeAction166::FocusTop2Block => 1,
        ComputeAction166::GpuEval => 2,
        ComputeAction166::Stop => return false,
    };
    std::mem::swap(state, &mut candidates[index]);
    true
}

#[allow(clippy::too_many_arguments)]
fn run_coevol_search<G: GameState>(
    root_state: &G,
    ply: u16,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    gpu_eval: &BatchedGpuEval,
    query_id: u64,
    seed: u64,
    selective_transfer: bool,
) -> SearchRunStats166 {
    run_coevol_search_ex(
        root_state, ply, budget_us, ctrl_mode, obs_model, obs_state,
        gpu_eval, query_id, seed, selective_transfer, false,
    )
}

#[inline]
fn is_prod_ctrl174(m: ControllerMode166) -> bool {
    matches!(
        m,
        ControllerMode166::QuartzProd | ControllerMode166::QuartzVoiLc174
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VirtualClock174 {
    pub(crate) max_blocks: u32,
    pub(crate) step_ns: u64,
}

#[allow(clippy::too_many_arguments)]
fn run_coevol_search_ex<G: GameState>(
    root_state: &G,
    ply: u16,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    gpu_eval: &BatchedGpuEval,
    query_id: u64,
    seed: u64,
    selective_transfer: bool,
    hard_budget: bool,
) -> SearchRunStats166 {
    run_coevol_search_ex_vclock(
        root_state,
        ply,
        budget_us,
        ctrl_mode,
        obs_model,
        obs_state,
        gpu_eval,
        query_id,
        seed,
        selective_transfer,
        hard_budget,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_coevol_search_ex_vclock<G: GameState>(
    root_state: &G,
    ply: u16,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    gpu_eval: &BatchedGpuEval,
    query_id: u64,
    seed: u64,
    selective_transfer: bool,
    hard_budget: bool,
    vclock: Option<VirtualClock174>,
) -> SearchRunStats166 {
    run_coevol_search_ex_vclock_deadline(
        root_state,
        ply,
        budget_us,
        ctrl_mode,
        obs_model,
        obs_state,
        gpu_eval,
        query_id,
        seed,
        selective_transfer,
        hard_budget,
        vclock,
        None,
        false,
        false, // Non-server callers always require an ordinary search value.
    )
    .expect("non-required evaluator search cannot fail with evaluator_call_failed")
}

#[allow(clippy::too_many_arguments)]
fn run_coevol_search_ex_vclock_deadline<G: GameState>(
    root_state: &G,
    ply: u16,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    gpu_eval: &BatchedGpuEval,
    query_id: u64,
    seed: u64,
    selective_transfer: bool,
    hard_budget: bool,
    vclock: Option<VirtualClock174>,
    work_deadline_mono_ns: Option<u64>,
    require_gpu_root: bool,
    allow_proof_response: bool,
) -> Result<SearchRunStats166, (&'static str, String)> {
    let t_start = Instant::now();
    let is_prod = is_prod_ctrl174(ctrl_mode);
    let root_leg_len = root_state.legal_move_count();
    if root_leg_len <= 1 {
        let chosen = root_state.random_legal_move(0).map(|mv| root_state.move_to_idx(mv));
        let visit_probs = chosen.into_iter().map(|idx| (idx, 1.0)).collect();
        return Ok(SearchRunStats166 {
            chosen_idx: chosen.unwrap_or(root_state.num_actions()),
            total_wall_ns: t_start.elapsed().as_nanos() as u64,
            prefetch0_ns: 0, block0_ns: 0, mandatory_block0_overrun: false, deadline_miss: false,
            observer_ns: 0, blocks: 0, sims_total: 0, focus_blocks: 0, gpu_blocks: 0,
            optional_skipped: 0, late_dropped: 0,
            early_stopped: true, conformal_fallback: false, visit_probs,
            action_qs: vec![], visited_action_qs: vec![], pre_search_eval_value: None,
            root_value: Some(if chosen.is_none() { root_state.outcome() } else { 0.0 }),
        });
    }
    let budget_ns = budget_us.saturating_mul(1000).max(50_000);
    let mut proved_choice = None;
    // Origin173 R04: Game-agnostic O(L) 1-ply immediate-win root shield (zero false positives).
    if is_prod {
        if let Some(win_mv) = find_immediate_win173(root_state) {
            let idx = root_state.move_to_idx(win_mv);
            let wall_ns = t_start.elapsed().as_nanos() as u64;
            return Ok(SearchRunStats166 {
                chosen_idx: idx,
                total_wall_ns: wall_ns,
                prefetch0_ns: 0,
                block0_ns: wall_ns,
                mandatory_block0_overrun: wall_ns > budget_ns,
                deadline_miss: wall_ns > budget_ns,
                observer_ns: 0,
                blocks: 0,
                sims_total: 0,
                focus_blocks: 0,
                gpu_blocks: 0,
                optional_skipped: 0,
                late_dropped: 0,
                early_stopped: true,
                conformal_fallback: false,
                visit_probs: vec![(idx, 1.0)],
                action_qs: vec![(idx, 1.0)],
                visited_action_qs: vec![(idx, 1, 1.0)],
                pre_search_eval_value: None,
                root_value: Some(1.0),
            });
        }
        let clock = TacticalClock { start: t_start, budget_ns, hard: hard_budget, virtual_mode: vclock.is_some(), work_deadline_mono_ns };
        if let Some(proof) = certified_defense(root_state, clock) {
            if allow_proof_response && !require_gpu_root { return Ok(proof); }
            // Legacy schema still evaluates a real tree. A completed certificate
            // survives a later timeout without manufacturing a value or visits.
            proved_choice = Some(proof.chosen_idx);
        }
    }
    if selective_transfer && obs_state.event_seq > 0 {
        obs_state.selective_transfer(query_id, root_state.tt_hash(), 0.5, obs_model);
    } else {
        obs_state.reset_for_root(query_id, root_state.tt_hash(), obs_model.weights_digest, obs_model.lambda_ridge);
    }

    let gpu_avail = gpu_eval.inner.is_some();
    let max_gpu_evals = if matches!(
        ctrl_mode,
        ControllerMode166::BudgetAllocGpu
            | ControllerMode166::QuartzProd
            | ControllerMode166::QuartzVoiLc174
    ) {
        3
    } else {
        2
    };
    let mut ctrl = ControllerState166::new(ctrl_mode, budget_ns, max_gpu_evals);
    // Initial GPU seed if GPU server is attached
    let mut gpu_blocks = 0u32;
    let mut optional_skipped = 0u32;
    let mut late_dropped = 0u32;
    let mut gpu_root_v = 0.0f32;
    let t_pf0 = Instant::now();
    if gpu_avail {
        if is_prod {
            let (calls, rv, opt_sk, late_dr) = gpu_eval.prefetch_stage0_prod(
                root_state,
                ply,
                budget_ns,
                t_start,
                hard_budget && vclock.is_none(),
                work_deadline_mono_ns,
                require_gpu_root,
            )?;
            gpu_root_v = rv;
            gpu_blocks += calls;
            optional_skipped += opt_sk;
            late_dropped += late_dr;
            ctrl.gpu_evals_done += calls;
        } else if ctrl_mode == ControllerMode166::BudgetAllocGpu {
            let (calls, rv, opt_sk, late_dr) = gpu_eval.prefetch_prior_aligned_stage0(
                root_state,
                ply,
                budget_ns,
                t_start,
                hard_budget && vclock.is_none(),
                work_deadline_mono_ns,
                require_gpu_root,
            )?;
            gpu_root_v = rv;
            gpu_blocks += calls;
            optional_skipped += opt_sk;
            late_dropped += late_dr;
            ctrl.gpu_evals_done += calls;
        } else {
            let root_poll_dl = work_deadline_mono_ns.map(|d| d.saturating_add(BatchedGpuEval::MANDATORY_ROOT_POLL_GRACE_NS173));
            match gpu_eval.prefetch_frontier_deadline(root_state, ply, 11, root_poll_dl, 0) {
                Ok((ev0, _)) => {
                    gpu_root_v = ev0.value;
                    gpu_blocks += 1;
                    ctrl.gpu_evals_done += 1;
                }
                Err(e) if require_gpu_root => return Err(("evaluator_call_failed", e)),
                Err(_) => {
                    late_dropped += 1;
                }
            }
        }
    }
    let prefetch0_ns = t_pf0.elapsed().as_nanos() as u64;

    let eval_arc = Arc::new(CacheBackedEval {
        lane_id: gpu_eval.lane_id,
        pipe: gpu_eval.inner.clone(),
        fallback: ShortRollout { max_depth: 10, draw_value: 0.0, seed: Some(seed) },
        calls: AtomicU64::new(0),
    });
    let ev_dyn: Arc<dyn Evaluator<G>> = eval_arc.clone();
    let mut mcts_cfg = MctsConfig::evaluation(1.4);
    if is_prod {
        mcts_cfg.exact_terminal_value = true;
        mcts_cfg.fpu_reduction = fpu_for_cardinality173(root_state.legal_move_count());
    }
    let engine = MctsEngine::new(root_state.clone(), ev_dyn, mcts_cfg);

    let block_sims = 16u32;
    let max_wall_blocks: u32 = if is_prod && hard_budget && vclock.is_none() {
        256
    } else {
        64
    };
    let mut prev_snap: Option<RootSnapshot166> = None;
    let mut flips = 0u32;
    let mut emp_cov = 0.0f32;
    let mut observer_ns = 0u64;
    let mut focus_blocks = 0u32;
    let mut early_stopped = false;
    let mut last_event_blocks = 0u32;
    let mut mean_depth = 0.0;
    let mut block0_ns = 0u64;
    let mut mandatory_block0_overrun = false;
    let mut per_sim_ns_est = 30_000u64;
    let mut raw_per_sim_ns_est = 30_000u64;
    let tracing = BLOCK_SAMPLES.with(|slot| slot.borrow().is_some());
    let mut safe_subset: Option<Vec<usize>> = None;
    let tactical_clock = TacticalClock { start: t_start, budget_ns, hard: hard_budget, virtual_mode: vclock.is_some(), work_deadline_mono_ns };

    loop {
        let elapsed_ns = if let Some(vc) = vclock {
            (ctrl.blocks_done as u64).saturating_mul(vc.step_ns)
        } else {
            t_start.elapsed().as_nanos() as u64
        };
        if let Some(vc) = vclock {
            if ctrl.blocks_done >= vc.max_blocks || (ctrl.blocks_done >= 1 && elapsed_ns >= budget_ns) {
                break;
            }
        } else if ctrl.blocks_done >= 1 {
            let rem_mono = work_deadline_mono_ns.map(|dw| dw.saturating_sub(mono_now_ns173()));
            if elapsed_ns >= budget_ns || rem_mono == Some(0) {
                break;
            }
            if hard_budget {
                let rem_ns = rem_mono
                    .map(|m| m.min(budget_ns.saturating_sub(elapsed_ns)))
                    .unwrap_or_else(|| budget_ns.saturating_sub(elapsed_ns));
                let pad = if is_prod && gpu_avail {
                    if ctrl.blocks_done >= 64 { 650_000 } else { 380_000 }
                } else if is_prod && ctrl.blocks_done >= 64 {
                    650_000
                } else {
                    250_000
                };
                let min_guard = per_sim_ns_est.saturating_mul(2).saturating_add(pad);
                if rem_ns <= min_guard {
                    break;
                }
            }
        }
        let b_t0 = Instant::now();
        // Run initial block or controller-selected action
        let snap_now = snapshot_root(&engine, root_state);
        let mut observed = false;
        let is_guarded = vclock.is_none() && hard_budget && ctrl.blocks_done >= 1;
        let sim_pad = if is_prod && gpu_avail {
            if ctrl.blocks_done >= 64 { 600_000 } else { 340_000 }
        } else if is_prod && ctrl.blocks_done >= 64 {
            600_000
        } else {
            180_000
        };
        let sim_guard = per_sim_ns_est.saturating_mul(2).saturating_add(sim_pad);
        let out_of_time = || is_guarded && ((t_start.elapsed().as_nanos() as u64).saturating_add(sim_guard) >= budget_ns
            || work_deadline_mono_ns.is_some_and(|d| mono_now_ns173().saturating_add(sim_guard) >= d));
        let action = if ctrl.blocks_done == 0 || ctrl_mode == ControllerMode166::FixedV5Eb {
            ComputeAction166::CpuFastBlock
        } else {
            let rem_ns = match (vclock, work_deadline_mono_ns) {
                (None, Some(dw)) => dw
                    .saturating_sub(mono_now_ns173())
                    .min(budget_ns.saturating_sub(elapsed_ns)),
                _ => budget_ns.saturating_sub(elapsed_ns),
            };
            let (_, _, _, hits, misses) = gpu_eval.stats();
            let hit_rate = if hits + misses > 0 { hits as f32 / (hits + misses) as f32 } else { 0.0 };
            let disagree = if gpu_avail { (snap_now.top1_q - gpu_root_v).abs() } else { obs_state.residual_ema };
            let x = build_telemetry_vec(
                &snap_now, prev_snap.as_ref(), emp_cov, flips, ctrl.blocks_done,
                hit_rate, elapsed_ns as f32 / budget_ns as f32, disagree, mean_depth,
            );
            let before = prev_snap.as_ref().expect("completed block has a pre-block snapshot");
            if !ctrl.should_invoke_observer_with_visits(
                x[8],
                (snap_now.gap_12 - before.gap_12).abs(),
                snap_now.best_move_id != before.best_move_id,
                ctrl.blocks_done - last_event_blocks,
                snap_now.n_total,
            ) {
                ComputeAction166::CpuFastBlock
            } else {
                last_event_blocks = ctrl.blocks_done;
                let o_t0 = Instant::now();
                let (mut candidates, preds) = predict_candidates(obs_model, obs_state, &x);
                let top12_share = x[1] + x[2];
                let est_t12 = if let Some(vc) = vclock {
                    vc.step_ns.max(950_000)
                } else if is_prod {
                    gpu_eval.est_tier12_ns().max(950_000)
                } else {
                    gpu_eval.last_call_ns().max(1_100_000)
                };
                let gpu_call_budget_ns = est_t12
                    .saturating_add(per_sim_ns_est.saturating_mul(4))
                    .saturating_add(650_000);
                let cpu_slack = has_cpu_ceiling_gpu_slack174(
                    root_leg_len,
                    ctrl.blocks_done,
                    block_sims,
                    raw_per_sim_ns_est,
                    rem_ns,
                    gpu_call_budget_ns,
                    vclock.is_some(),
                );
                let uncached_pv_ready = match ctrl_mode {
                    ControllerMode166::QuartzProd | ControllerMode166::QuartzVoiLc174 => {
                        gpu_avail
                            && root_leg_len > 11
                            && ctrl.blocks_done >= 2
                            && ctrl.gpu_evals_done < ctrl.max_gpu_evals_per_root
                            && rem_ns > gpu_call_budget_ns
                            && (est_t12.saturating_mul(7) <= rem_ns || cpu_slack)
                            && gpu_eval.has_uncached_pv_frontier(&engine, root_state, ply)
                    }
                    ControllerMode166::BudgetAllocGpu => {
                        gpu_avail
                            && ctrl.blocks_done >= 2
                            && ctrl.gpu_evals_done < ctrl.max_gpu_evals_per_root
                            && rem_ns > gpu_call_budget_ns
                            && gpu_eval.has_uncached_pv_frontier(&engine, root_state, ply)
                    }
                    _ => false,
                };
                let action = ctrl.choose_action_with_context(
                    &preds,
                    snap_now.gap_12,
                    snap_now.top1_std,
                    top12_share,
                    candidates[0].residual_ema,
                    rem_ns,
                    gpu_avail,
                    uncached_pv_ready,
                    gpu_call_budget_ns,
                );
                // Never commit an observer step for work denied after prediction.
                if out_of_time() {
                    observer_ns += o_t0.elapsed().as_nanos() as u64;
                    break;
                }
                observed = commit_candidate(obs_state, &mut candidates, action);
                observer_ns += o_t0.elapsed().as_nanos() as u64;
                action
            }
        };

        if !observed && out_of_time() { break; }
        let mut sims_done_this_blk = block_sims;
        match action {
            ComputeAction166::Stop => {
                early_stopped = true;
                break;
            }
            ComputeAction166::CpuFastBlock => {
                if let Some(ref safe_idxs) = safe_subset {
                    let (d, n) = run_block_safe173(
                        &engine, root_state, eval_arc.as_ref(), block_sims, safe_idxs, 1.4,
                        t_start, budget_ns, sim_guard, is_guarded,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else if is_guarded {
                    let (d, n) = run_block_guarded(
                        &engine, root_state, eval_arc.as_ref(), block_sims, None,
                        t_start, budget_ns, sim_guard,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else if hard_budget && vclock.is_none() {
                    let (d, n) = run_block_guarded_min(
                        &engine, root_state, eval_arc.as_ref(), block_sims, None,
                        t_start, budget_ns,
                        // Keep the existing tactical cap available when admitting
                        // discretionary simulations in the mandatory first block.
                        if is_prod { sim_guard.max(TACTICAL_CAP_NS + SIEVE_GUARD_NS) } else { sim_guard },
                        2,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else {
                    mean_depth = run_block(&engine, root_state, eval_arc.as_ref(), block_sims, None);
                }
            }
            ComputeAction166::FocusTop2Block => {
                focus_blocks += 1;
                if let Some(ref safe_idxs) = safe_subset {
                    let (d, n) = run_block_safe173(
                        &engine, root_state, eval_arc.as_ref(), block_sims, safe_idxs, 1.4,
                        t_start, budget_ns, sim_guard, is_guarded,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else if is_guarded {
                    let targets = (engine.root.read_edges().len() >= 2).then_some([snap_now.best_idx, snap_now.second_idx]);
                    let (d, n) = run_block_guarded(
                        &engine, root_state, eval_arc.as_ref(), block_sims, targets,
                        t_start, budget_ns, sim_guard,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else {
                    mean_depth = run_focus_top2_block(&engine, root_state, &eval_arc, snap_now.best_idx, snap_now.second_idx, block_sims / 2);
                }
            }
            ComputeAction166::GpuEval => {
                let rem_now = match (vclock, work_deadline_mono_ns) {
                    (Some(vc), _) => budget_ns.saturating_sub((ctrl.blocks_done as u64).saturating_mul(vc.step_ns)),
                    (None, Some(dw)) => dw
                        .saturating_sub(mono_now_ns173())
                        .min(budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64)),
                    (None, None) => budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64),
                };
                let gpu_est = if is_prod {
                    gpu_eval.est_tier12_ns().max(950_000)
                } else {
                    gpu_eval.last_call_ns().max(1_100_000)
                };
                let h_rem_ns = per_sim_ns_est.saturating_mul(6).saturating_add(450_000);
                let gpu_min_budget = gpu_est
                    .saturating_add(per_sim_ns_est.saturating_mul(4))
                    .saturating_add(550_000);
                let cpu_slack_now = has_cpu_ceiling_gpu_slack174(
                    root_leg_len,
                    ctrl.blocks_done,
                    block_sims,
                    raw_per_sim_ns_est,
                    rem_now,
                    gpu_min_budget,
                    vclock.is_some(),
                );
                let deadline_ok = match work_deadline_mono_ns {
                    Some(dw) => mono_now_ns173().saturating_add(gpu_est).saturating_add(h_rem_ns) <= dw,
                    None => true,
                };
                let allow_gpu = (!is_guarded
                    || (rem_now > gpu_min_budget
                        && (!is_prod
                            || (root_leg_len > 11
                                && (gpu_est.saturating_mul(7) <= rem_now || cpu_slack_now)))))
                    && deadline_ok;
                let opt_dl = work_deadline_mono_ns.map(|dw| dw.saturating_sub(h_rem_ns));
                let mut touched_edges: Vec<usize> = Vec::new();
                if allow_gpu {
                    if matches!(
                        ctrl_mode,
                        ControllerMode166::BudgetAllocGpu
                            | ControllerMode166::QuartzProd
                            | ControllerMode166::QuartzVoiLc174
                    ) {
                        match gpu_eval.prefetch_uncached_pv_frontier(&engine, root_state, ply, 12, opt_dl) {
                            Ok((_n, touched)) => {
                                touched_edges = touched;
                                gpu_blocks += 1;
                                ctrl.gpu_evals_done += 1;
                            }
                            Err(_) => {
                                optional_skipped += 1;
                                late_dropped += 1;
                            }
                        }
                    } else {
                        match gpu_eval.prefetch_ranked_frontier_deadline(&engine, root_state, ply, 15, opt_dl) {
                            Ok((ev, _)) => {
                                gpu_root_v = ev.value;
                                gpu_blocks += 1;
                                ctrl.gpu_evals_done += 1;
                            }
                            Err(_) => {
                                optional_skipped += 1;
                                late_dropped += 1;
                            }
                        }
                    }
                } else {
                    optional_skipped += 1;
                }
                if !touched_edges.is_empty() {
                    let mut scratch = super::select::SelectScratch::new(root_state);
                    let (_, stats) = engine.quartz_snapshot();
                    let qstate = engine.qstate_from_snapshot(&stats);
                    let mut d_acc = 0u64;
                    let mut done = 0u32;
                    let target_sims = (block_sims / 2).max(touched_edges.len() as u32);
                    for i in 0..target_sims {
                        if i > 0
                            && is_guarded
                            && (t_start.elapsed().as_nanos() as u64)
                                .saturating_add(sim_guard)
                                >= budget_ns
                        {
                            break;
                        }
                        let forced = if (i as usize) < touched_edges.len() {
                            Some(touched_edges[i as usize])
                        } else {
                            None
                        };
                        d_acc += engine.iterate_from_edge(&mut scratch, qstate, forced, eval_arc.as_ref()) as u64;
                        done += 1;
                    }
                    mean_depth = d_acc as f32 / done.max(1) as f32;
                    sims_done_this_blk = done;
                } else if is_guarded {
                    let (d, n) = run_block_guarded(
                        &engine, root_state, eval_arc.as_ref(), block_sims / 2, None,
                        t_start, budget_ns, sim_guard,
                    );
                    mean_depth = d;
                    sims_done_this_blk = n;
                } else {
                    mean_depth = run_block(&engine, root_state, eval_arc.as_ref(), block_sims / 2, None);
                    sims_done_this_blk = block_sims / 2;
                }
            }
        }

        let blk_elapsed_ns = if let Some(vc) = vclock {
            vc.step_ns
        } else {
            b_t0.elapsed().as_nanos() as u64
        };
        let prediction = per_sim_ns_est;
        if sims_done_this_blk > 0 {
            let obs_per_sim = blk_elapsed_ns / sims_done_this_blk as u64;
            per_sim_ns_est = if ctrl.blocks_done == 0 {
                obs_per_sim.max(10_000)
            } else {
                ((per_sim_ns_est * 3 + obs_per_sim) / 4).max(10_000)
            };
            raw_per_sim_ns_est = if ctrl.blocks_done == 0 {
                obs_per_sim.max(100)
            } else {
                ((raw_per_sim_ns_est * 3 + obs_per_sim) / 4).max(100)
            };
        }
        if ctrl.blocks_done == 0 {
            block0_ns = blk_elapsed_ns;
            mandatory_block0_overrun = vclock.is_none() && (t_start.elapsed().as_nanos() as u64) > budget_ns;
        }

        let snap_after = snapshot_root(&engine, root_state);
        if tracing {
            let sample = BlockSample {
                start_ns: b_t0.duration_since(t_start).as_nanos() as u64,
                cost_ns: b_t0.elapsed().as_nanos() as u64,
                predicted_per_sim_ns: prediction,
                sims: sims_done_this_blk,
                action,
                observed,
                top_before: snap_now.best_move_id,
                top_after: snap_after.best_move_id,
                value_before: snap_now.top1_q,
                value_after: snap_after.top1_q,
                tactical: None,
            };
            BLOCK_SAMPLES.with(|slot| slot.borrow_mut().as_mut().unwrap().push(sample));
        }
        let dv = if ctrl.blocks_done > 0 {
            let edges = engine.root.read_edges();
            let dq1 = edges[snap_now.best_idx].q() - snap_now.top1_q;
            let dq2 = edges[snap_now.second_idx].q() - snap_now.top2_q;
            emp_cov = 0.7 * emp_cov + 0.3 * (dq1 * dq2);
            if snap_after.best_move_id != snap_now.best_move_id {
                flips += 1;
            }
            if observed { obs_state.observe_feedback(dq2 - dq1, obs_model); }
            dq1.abs()
        } else {
            0.03
        };
        let blk_ms = blk_elapsed_ns as f32 / 1e6;
        let rem_after = if let Some(vc) = vclock {
            budget_ns.saturating_sub(((ctrl.blocks_done + 1) as u64).saturating_mul(vc.step_ns))
        } else {
            budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64)
        };
        let was_block0 = ctrl.blocks_done == 0;
        ctrl.update_dual_shadow_price(dv, blk_ms, rem_after);
        prev_snap = Some(snap_now);
        if was_block0 && is_prod {
            safe_subset = sieve_root_1ply_losses173(
                &engine,
                root_state,
                tactical_clock,
                tracing,
            );
            if let Some(ref safe_idxs) = safe_subset {
                if safe_idxs.len() == 1 {
                    let only_idx = safe_idxs[0];
                    let needs_visit = engine.root.read_edges()[only_idx].n.load(Ordering::Relaxed) == 0;
                    if needs_visit
                        && (vclock.is_some()
                            || !hard_budget
                            || (t_start.elapsed().as_nanos() as u64)
                                .saturating_add(per_sim_ns_est.saturating_add(sim_guard))
                                < budget_ns)
                    {
                        let mut scratch = super::select::SelectScratch::new(root_state);
                        let (_, stats) = engine.quartz_snapshot();
                        let qstate = engine.qstate_from_snapshot(&stats);
                        let _ = engine.iterate_from_edge(&mut scratch, qstate, Some(only_idx), eval_arc.as_ref());
                    }
                    early_stopped = true;
                    break;
                }
            }
        }
        if ctrl.blocks_done >= max_wall_blocks {
            break;
        }
    }

    let fin = snapshot_root(&engine, root_state);
    let edges = engine.root.read_edges();
    let (final_move_id, visit_probs_out) = if let Some(id) = proved_choice {
        (id, fin.visit_shares)
    } else if let Some(ref safe_idxs) = safe_subset {
        let (best_safe, safe_probs) = select_best_safe_edge173(&engine, root_state, safe_idxs);
        (root_state.move_to_idx(edges[best_safe].mv), safe_probs)
    } else if is_prod && !edges.is_empty() {
        let safe_edge_idx = tactical_safe_veto173(
            &engine,
            root_state,
            fin.best_idx,
            tactical_clock,
        );
        (root_state.move_to_idx(edges[safe_edge_idx].mv), fin.visit_shares)
    } else {
        (fin.best_move_id, fin.visit_shares)
    };
    let mut action_qs = Vec::with_capacity(edges.len());
    let mut visited_action_qs = Vec::with_capacity(edges.len());
    for e in edges {
        let idx = root_state.move_to_idx(e.mv);
        let n = e.n.load(Ordering::Relaxed);
        let q = e.q();
        action_qs.push((idx, q));
        visited_action_qs.push((idx, n, q));
    }
    let total_wall_ns = t_start.elapsed().as_nanos() as u64;
    Ok(SearchRunStats166 {
        chosen_idx: final_move_id,
        total_wall_ns,
        prefetch0_ns,
        block0_ns,
        mandatory_block0_overrun,
        deadline_miss: vclock.is_none() && total_wall_ns > budget_ns,
        observer_ns,
        blocks: ctrl.blocks_done,
        sims_total: fin.n_total,
        focus_blocks,
        gpu_blocks,
        optional_skipped,
        late_dropped,
        early_stopped,
        conformal_fallback: ctrl.conformal_fallback_active,
        visit_probs: visit_probs_out,
        action_qs,
        visited_action_qs,
        pre_search_eval_value: (gpu_avail && gpu_blocks > 0).then_some(gpu_root_v),
        root_value: Some(fin.top1_q),
    })
}

/// Called only after ruling out every own legal immediate win. A legal
/// singleton threat is then the sole move preventing immediate defeat.
/// A singleton policy certificate carries no root value or visit evidence.
fn certified_defense<G: GameState>(root: &G, clock: TacticalClock) -> Option<SearchRunStats166> {
    if clock.global_stop(SIEVE_GUARD_NS) { return None; }
    let local = Instant::now();
    let threats = root.persistent_reply_wins()?;
    if threats.len() != 1 || root.fast_legal_membership(threats[0]) != Some(true)
        || clock.reason(local, SIEVE_GUARD_NS).is_some()
    {
        return None;
    }
    let idx = root.move_to_idx(threats[0]);
    // A move adapter can do work while mapping the index. Check both clocks
    // again before admitting the certificate.
    if clock.reason(local, SIEVE_GUARD_NS).is_some() { return None; }
    let ns = clock.start.elapsed().as_nanos() as u64;
    Some(SearchRunStats166 {
        chosen_idx: idx, total_wall_ns: ns,
        prefetch0_ns: 0, block0_ns: 0, mandatory_block0_overrun: false,
        deadline_miss: !clock.virtual_mode && ns > clock.budget_ns,
        observer_ns: 0, blocks: 0, sims_total: 0, focus_blocks: 0,
        gpu_blocks: 0, optional_skipped: 0, late_dropped: 0, early_stopped: true,
        conformal_fallback: false, visit_probs: vec![(idx, 1.0)],
        action_qs: vec![], visited_action_qs: vec![], pre_search_eval_value: None,
        root_value: None,
    })
}

/// Origin173 R04: Game-agnostic O(L) 1-ply immediate win detector using only `GameState`.
fn find_immediate_win173<G: GameState>(state: &G) -> Option<G::Move> {
    if state.is_terminal() {
        return None;
    }
    for mv in state.legal_moves() {
        if state.is_winning_move(mv) {
            return Some(mv);
        }
    }
    None
}

/// Origin173 R04: Game-agnostic 1-ply opponent refutation finder with O(1) killer-move witness caching.
/// Returns `None` iff `mv` is provably safe (no immediate 1-ply opponent win and not an immediate self-loss).
/// Returns `Some(r)` where `r` is a concrete legal opponent winning reply (or `mv` on immediate self-loss).
fn opponent_winning_reply173<G: GameState>(
    root_state: &G,
    mv: G::Move,
    killer_hint: Option<G::Move>,
) -> Option<G::Move> {
    if root_state.is_winning_move(mv) {
        return None;
    }
    let next = root_state.apply_move(mv);
    if next.is_terminal() {
        let mover_val = next.outcome() * f32::from(next.current_player() * root_state.current_player());
        return if mover_val >= 0.0 { None } else { Some(mv) };
    }
    // A cached witness is useful only when legal *in this child*. For games
    // with an exact membership oracle, avoid building all replies on a hit.
    // All misses and unknowns retain the original exhaustive fallback.
    if let Some(rk) = killer_hint {
        if next.fast_legal_membership(rk) == Some(true) && next.is_winning_move(rk) {
            return Some(rk);
        }
    }
    let leg = next.legal_moves();
    if let Some(rk) = killer_hint {
        if leg.contains(&rk) && next.is_winning_move(rk) {
            return Some(rk);
        }
    }
    leg.into_iter().find(|&r| next.is_winning_move(r))
}

/// Origin173 R04: Game-agnostic bounded-budget 1-ply blunder veto with Killer-Refutation caching.
/// If the top selected move allows an immediate 1-ply opponent win, scans ALL root edges in
/// `(visits desc, Q desc, prior desc)` order using the killer witness for O(1) rejection of
/// non-blocking moves and promotes the highest-ranked provably safe candidate within a strict
/// 1,200 us local cap and 90 us HardBudget deadline guard. Zero false positives on any deterministic game.
fn tactical_safe_veto173<G: GameState>(
    engine: &MctsEngine<G>,
    root_state: &G,
    selected_idx: usize,
    clock: TacticalClock,
) -> usize {
    let edges = engine.root.read_edges();
    if edges.is_empty() || selected_idx >= edges.len() {
        return selected_idx;
    }
    let fast_guard_ns = 80_000u64;
    let scan_guard_ns = 90_000u64;
    if clock.global_stop(fast_guard_ns) {
        return selected_idx;
    }
    let t_veto = Instant::now();
    let Some(mut killer) = opponent_winning_reply173(root_state, edges[selected_idx].mv, None) else {
        return selected_idx;
    };
    // The reply is only a hint. A candidate must be a legal root edge and
    // independently pass the complete refutation test. Retain ranking whenever
    // the regular scan finishes within budget.
    let emergency = if clock.hard && !clock.virtual_mode && clock.reason(t_veto, scan_guard_ns).is_none() {
        edges.iter().position(|e| e.mv == killer).filter(|&i| {
            i != selected_idx && opponent_winning_reply173(root_state, edges[i].mv, None).is_none()
                && clock.reason(t_veto, scan_guard_ns).is_none()
        })
    } else { None };
    let mut ranked: Vec<(usize, u32, f32, f32)> = edges
        .iter()
        .enumerate()
        .map(|(i, e)| (i, e.n.load(Ordering::Relaxed), e.q(), e.p))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
    });
    for &(idx, _, _, _) in &ranked {
        if idx == selected_idx {
            continue;
        }
        if clock.reason(t_veto, scan_guard_ns).is_some() {
            return emergency.unwrap_or(selected_idx);
        }
        if emergency == Some(idx) { return idx; }
        match opponent_winning_reply173(root_state, edges[idx].mv, Some(killer)) {
            None if clock.reason(t_veto, scan_guard_ns).is_none() => return idx,
            None => return emergency.unwrap_or(selected_idx),
            Some(r2) => killer = r2,
        }
    }
    selected_idx
}

/// Origin173 C09 Fix R-3: Game-agnostic Killer-Witness Root Threat Sieve (recovering & strengthening
/// Origin115 `prune_root_loss` to 2-ply forced-loss dominance using only `GameState`).
/// Probes two distinct low/mid-prior moves first (~8 us on quiet boards -> None).
/// When an active 1-ply opponent threat witness is detected, partitions root edges into safe vs
/// 1-ply-losing under strict 1,200 us local cap, 220 us HardBudget scan guard, and bottleneck caps; returns None if aborted.
fn sieve_root_1ply_losses173<G: GameState>(
    engine: &MctsEngine<G>,
    root_state: &G,
    clock: TacticalClock,
    trace: bool,
) -> Option<Vec<usize>> {
    let local = Instant::now();
    let mut reason = "no_subset";
    let result = sieve_scan173(engine, root_state, clock, local, &mut reason);
    if trace {
        let sample = TacticalSample {
            start_ns: local.duration_since(clock.start).as_nanos() as u64,
            cost_ns: local.elapsed().as_nanos() as u64,
            exit: if result.is_some() { "complete" } else { reason },
            complete_subset_size: result.as_ref().map(Vec::len),
        };
        BLOCK_SAMPLES.with(|slot| {
            if let Some(block) = slot.borrow_mut().as_mut().and_then(|v| v.last_mut()) {
                block.tactical = Some(sample);
            }
        });
    }
    result
}

fn sieve_scan173<G: GameState>(
    engine: &MctsEngine<G>, root_state: &G, clock: TacticalClock,
    t_sieve: Instant, reason: &mut &'static str,
) -> Option<Vec<usize>> {
    let edges = engine.root.read_edges();
    let n_edges = edges.len();
    if n_edges < 2 {
        return None;
    }
    if clock.global_stop(250_000) {
        *reason = "request_guard";
        return None;
    }
    if let Some(wins) = root_state.persistent_reply_wins() {
        let safe: Vec<usize> = edges.iter().enumerate().filter_map(|(i, e)| {
            (wins.is_empty() || (wins.len() == 1 && wins[0] == e.mv)
                || root_state.is_winning_move(e.mv)).then_some(i)
        }).collect();
        if let Some(stop) = clock.reason(t_sieve, SIEVE_GUARD_NS) {
            *reason = stop;
            return None;
        }
        *reason = if safe.is_empty() { "all_refuted" } else { "no_pruning" };
        return (!safe.is_empty() && safe.len() < n_edges).then_some(safe);
    }
    let probe_a = n_edges - 1;
    let probe_b = (n_edges - 1) / 2; // strictly < probe_a for all n_edges >= 2
    let rep_a = opponent_winning_reply173(root_state, edges[probe_a].mv, None);
    let (mut killer, rep_b_checked) = if let Some(ka) = rep_a {
        (ka, None)
    } else {
        let rep_b = opponent_winning_reply173(root_state, edges[probe_b].mv, None);
        match rep_b {
            Some(kb) => (kb, Some(true)),
            None => return None,
        }
    };
    let max_safe = if n_edges > 32 { 16 } else { n_edges - 1 };
    let mut safe_indices = Vec::with_capacity(max_safe.min(n_edges) + 1);
    for idx in 0..n_edges {
        if idx == probe_a {
            if rep_a.is_none() {
                safe_indices.push(idx);
                if safe_indices.len() > max_safe {
                    return None;
                }
            }
            continue;
        }
        if idx == probe_b {
            if let Some(is_loss) = rep_b_checked {
                if !is_loss {
                    safe_indices.push(idx);
                    if safe_indices.len() > max_safe {
                        return None;
                    }
                }
                continue;
            }
        }
        if let Some(stop) = clock.reason(t_sieve, SIEVE_GUARD_NS) {
            *reason = stop;
            return None;
        }
        match opponent_winning_reply173(root_state, edges[idx].mv, Some(killer)) {
            None => {
                safe_indices.push(idx);
                if safe_indices.len() > max_safe {
                    return None;
                }
            }
            Some(r2) => killer = r2,
        }
    }
    if let Some(stop) = clock.reason(t_sieve, SIEVE_GUARD_NS) {
        *reason = stop;
        return None;
    }
    if safe_indices.is_empty() || safe_indices.len() >= n_edges {
        None
    } else {
        Some(safe_indices)
    }
}

/// Standard PUCT over a verified non-empty safe root-edge subset with renormalized priors.
fn pick_puct_among_safe173<G: GameState>(
    engine: &MctsEngine<G>,
    safe_indices: &[usize],
    c_puct: f32,
) -> usize {
    let edges = engine.root.read_edges();
    let mut p_sum = 0.0f32;
    let mut n_safe_total = 0u32;
    for &idx in safe_indices {
        p_sum += edges[idx].p.max(0.0);
        n_safe_total += edges[idx].n.load(Ordering::Relaxed);
    }
    let inv_p = if p_sum > 1e-8 { 1.0 / p_sum } else { 0.0 };
    let sqrt_n = ((n_safe_total.max(1)) as f32).sqrt();
    let mut best_idx = safe_indices[0];
    let mut best_score = f32::NEG_INFINITY;
    for &idx in safe_indices {
        let e = &edges[idx];
        let n = e.n.load(Ordering::Relaxed);
        let q = if let Some(tv) = e.child.terminal_value {
            -tv
        } else if n > 0 {
            (atomic_f64_load(&e.w) / n as f64) as f32
        } else {
            0.0
        };
        let p_norm = if inv_p > 0.0 {
            e.p.max(0.0) * inv_p
        } else {
            1.0 / (safe_indices.len() as f32)
        };
        let score = q + c_puct * p_norm * sqrt_n / (1.0 + n as f32);
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    best_idx
}

#[allow(clippy::too_many_arguments)]
fn run_block_safe173<G: GameState>(
    engine: &MctsEngine<G>,
    state: &G,
    eval: &dyn Evaluator<G>,
    sims: u32,
    safe_indices: &[usize],
    c_puct: f32,
    t_start: Instant,
    budget_ns: u64,
    sim_guard_ns: u64,
    guarded: bool,
) -> (f32, u32) {
    let mut scratch = super::select::SelectScratch::new(state);
    let (_, stats) = engine.quartz_snapshot();
    let qstate = engine.qstate_from_snapshot(&stats);
    let mut depth = 0u64;
    let mut done = 0u32;
    for i in 0..sims {
        if guarded
            && i > 0
            && (t_start.elapsed().as_nanos() as u64).saturating_add(sim_guard_ns) >= budget_ns
        {
            break;
        }
        let forced = Some(pick_puct_among_safe173(engine, safe_indices, c_puct));
        depth += engine.iterate_from_edge(&mut scratch, qstate, forced, eval) as u64;
        done += 1;
    }
    (depth as f32 / done.max(1) as f32, done)
}

fn select_best_safe_edge173<G: GameState>(
    engine: &MctsEngine<G>,
    root_state: &G,
    safe_indices: &[usize],
) -> (usize, Vec<(usize, f32)>) {
    let edges = engine.root.read_edges();
    let mut e162 = Vec::with_capacity(safe_indices.len());
    let mut sum_n = 0u32;
    for &idx in safe_indices {
        let e = &edges[idx];
        let n = e.n.load(Ordering::Relaxed);
        let w = atomic_f64_load(&e.w);
        sum_n += n;
        e162.push(Edge162 {
            id: root_state.move_to_idx(e.mv),
            p: e.p,
            n,
            w,
        });
    }
    let native = e162.iter().enumerate().max_by_key(|(_, e)| e.n).map(|(i, _)| i);
    let pick_pos = decide162(&e162, native).map(|d| d.pick(Tie162::Eb)).unwrap_or(0);
    let best_idx = safe_indices[pick_pos.min(safe_indices.len() - 1)];
    let probs = if sum_n > 0 {
        safe_indices
            .iter()
            .filter_map(|&idx| {
                let n = edges[idx].n.load(Ordering::Relaxed);
                (n > 0).then_some((root_state.move_to_idx(edges[idx].mv), n as f32 / sum_n as f32))
            })
            .collect()
    } else {
        vec![(root_state.move_to_idx(edges[best_idx].mv), 1.0)]
    };
    (best_idx, probs)
}

fn run_counterfactual_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_roots: usize,
    seed: u64,
    exact_kind: Option<&str>,
) {
    let mut rng = Rng64::new(seed);
    let max_open_plies = match lane {
        "tictactoe" => 4,
        "othello6" => 18,
        "othello8" => 24,
        "gravity_connect4" => 12,
        "hex5" => 8,
        "chess" => 16,
        "gomoku7" => 10,
        "gomoku15_omok" => 12,
        "go9_cn" => 14,
        _ => 10,
    };
    let playout_cap = match lane {
        "tictactoe" => 12,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 44,
        "hex5" => 28,
        "chess" => 48,
        "gomoku7" => 44,
        "gomoku15_omok" => 48,
        "go9_cn" => 52,
        _ => 40,
    };
    let mut root_id = 0usize;
    let mut attempts = 0usize;
    while root_id < n_roots && attempts < n_roots * 6 {
        attempts += 1;
        let mut s = initial.clone();
        let target_ply = 1 + rng.next_usize(max_open_plies);
        for _ in 0..target_ply {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 {
            continue;
        }
        let split = if root_id % 5 == 0 { "test" } else if root_id % 5 == 1 { "cal" } else { "train" };
        let eval_base = Arc::new(CacheBackedEval {
            lane_id: lane_id_of(lane),
            pipe: None,
            fallback: ShortRollout { max_depth: 8, draw_value: 0.0, seed: Some(seed ^ (root_id as u64)) },
            calls: AtomicU64::new(0),
        });
        let engine = MctsEngine::new(s.clone(), eval_base.clone(), MctsConfig::evaluation(1.4));
        let mut prev_snap: Option<RootSnapshot166> = None;
        let mut flips = 0u32;
        let mut emp_cov = 0.0f32;
        let mut seq_steps = Vec::new();
        // Run 4 sequential blocks of 16 sims collecting trajectory x_0..x_3
        let n_blocks = 4u32;
        let mut mean_depth = 0.0;
        for blk in 0..n_blocks {
            let t0 = Instant::now();
            // Randomly assign computation type q in {0: cpu_fast, 1: focus_top2, 2: deeper_eval} with uniform propensity 1/3
            let q_id = rng.next_usize(3);
            let snap_before = if blk > 0 { snapshot_root(&engine, &s) } else {
                mean_depth = run_block(&engine, &s, eval_base.as_ref(), 16, None);
                snapshot_root(&engine, &s)
            };
            let x_t = build_telemetry_vec(
                &snap_before, prev_snap.as_ref(), emp_cov, flips, blk + 1,
                0.0, (blk + 1) as f32 / (n_blocks as f32 + 1.0), 0.0, mean_depth,
            );
            // Branch A: immediate move decision before additional computation q
            let a0_idx = snap_before.best_move_id;
            // Execute randomized computation q (Branch B)
            let b_t0 = Instant::now();
            match q_id {
                0 => {
                    mean_depth = run_block(&engine, &s, eval_base.as_ref(), 16, None);
                }
                1 => {
                    mean_depth = run_focus_top2_block(&engine, &s, &eval_base, snap_before.best_idx, snap_before.second_idx, 8);
                }
                _ => {
                    // Deeper tactical rollout simulation (high-fidelity proxy for GPU evaluation)
                    let deep_eval = Arc::new(CacheBackedEval {
                        lane_id: lane_id_of(lane),
                        pipe: None,
                        fallback: ShortRollout { max_depth: 20, draw_value: 0.0, seed: Some(seed ^ 0x55aa ^ (blk as u64)) },
                        calls: AtomicU64::new(0),
                    });
                    mean_depth = run_focus_top2_block(&engine, &s, &deep_eval, snap_before.best_idx, snap_before.second_idx, 12);
                }
            }
            let cost_us = (b_t0.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
            let snap_after = snapshot_root(&engine, &s);
            let a_q_idx = snap_after.best_move_id;
            let flipped = a_q_idx != a0_idx;
            if flipped { flips += 1; }

            // Compute relative Q update D = delta_a_challenger - delta_a0
            let edges = engine.root.read_edges();
            let q_a0_after = edges.iter().find(|e| s.move_to_idx(e.mv) == a0_idx).map(|e| e.q()).unwrap_or(snap_before.top1_q);
            let q_a1_after = edges.get(snap_before.second_idx).map(|e| e.q()).unwrap_or(snap_after.top2_q);
            let delta_a0 = q_a0_after - snap_before.top1_q;
            let delta_a1 = q_a1_after - snap_before.top2_q;
            let d_rel = delta_a1 - delta_a0;
            emp_cov = 0.7 * emp_cov + 0.3 * (delta_a0 * delta_a1);
            let surrogate_gain = (d_rel - snap_before.gap_12).max(0.0);

            // Realized terminal decision gain G = U_{a_q} - U_{a0} (0 if move unchanged; paired CRN or exact solver if flipped!)
            let (realized_gain, identified) = if !flipped {
                (0.0f32, true)
            } else {
                let s_a0 = s.apply_move(s.idx_to_move(a0_idx).unwrap());
                let s_aq = s.apply_move(s.idx_to_move(a_q_idx).unwrap());
                let crn_seed = seed ^ ((root_id as u64) << 16) ^ (blk as u64);
                let u_a0 = paired_playout_outcome(&s_a0, crn_seed, playout_cap);
                let u_aq = paired_playout_outcome(&s_aq, crn_seed, playout_cap);
                (u_a0.unwrap_or(0.0) - u_aq.unwrap_or(0.0), u_a0.is_some() && u_aq.is_some())
            };
            let _ = t0;
            seq_steps.push(json!({
                "t": blk,
                "x": x_t,
                "q_id": q_id,
                "propensity": 1.0 / 3.0,
                "gap_12": snap_before.gap_12,
                "d_rel": d_rel,
                "delta_a0": delta_a0,
                "delta_a1": delta_a1,
                "flipped": flipped,
                "surrogate_gain": surrogate_gain,
                "realized_gain": realized_gain,
                "terminal_gain": identified.then_some(realized_gain),
                "cost_us": cost_us,
                "a0": a0_idx,
                "a_q": a_q_idx,
            }));
            prev_snap = Some(snap_before);
        }
        println!("{}", json!({
            "lane": lane,
            "root_id": root_id,
            "split": split,
            "exact_oracle": exact_kind,
            "policy_version": "origin166_cf_v1",
            "steps": seq_steps,
        }));
        root_id += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_selfplay_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_games: usize,
    seed: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
    budget_us: u64,
    max_plies_override: Option<usize>,
) {
    let mut rng = Rng64::new(seed);
    let max_plies: usize = max_plies_override.unwrap_or_else(|| match lane {
        "tictactoe" => 9,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 42,
        "hex5" => 26,
        "chess" => 64,
        "gomoku7" => 48,
        "gomoku15_omok" => 64,
        "go9_cn" => 72,
        _ => 48,
    });
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut qid = 1u64;
    for g in 0..n_games {
        let mut s = initial.clone();
        let mut traj = Vec::new();
        for ply in 0..max_plies {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            let st = run_coevol_search(
                &s, ply as u16, budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, qid, seed ^ (qid * 31), false,
            );
            qid += 1;
            let leg_idx: Vec<usize> = leg.iter().map(|&m| s.move_to_idx(m)).collect();
            let planes = s.encode_planes();
            // Small opening diversity (plies < 3) for teacher-free exploration
            let chosen_idx = if ply < 2 && leg_idx.len() > 1 && (rng.next_u64() % 4 == 0) {
                leg_idx[rng.next_usize(leg_idx.len())]
            } else {
                st.chosen_idx
            };
            traj.push((
                s.current_player(),
                ply,
                s.num_actions(),
                leg_idx,
                planes,
                st.visit_probs,
                st.action_qs,
                st.root_value,
            ));
            let mv = s.idx_to_move(chosen_idx).unwrap_or(leg[0]);
            s = s.apply_move(mv);
        }
        let term_val_p1 = if s.is_terminal() {
            s.outcome() * (s.current_player() as f32)
        } else {
            0.0
        };
        let total_len = traj.len();
        for (idx, (player, ply, n_act, leg_idx, planes, vprobs, aqs, rv)) in traj.into_iter().enumerate() {
            let steps_left = (total_len - 1 - idx) as i32;
            let disc = 0.95f32.powi(steps_left);
            let z_player = term_val_p1 * (player as f32);
            // A proof-only policy has no value and cannot enter this legacy stream.
            let td_val = 0.65 * disc * z_player + 0.35 * rv.expect("legacy selfplay requires a value");
            println!("{}", json!({
                "lane": lane,
                "game_id": g,
                "ply": ply,
                "player": player,
                "n_actions": n_act,
                "legal": leg_idx,
                "planes": planes,
                "visit_probs": vprobs,
                "action_qs": aqs,
                "value_target": td_val.clamp(-1.0, 1.0),
                "terminal_z": z_player,
                "finished": s.is_terminal(),
                "plies": total_len,
            }));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_arena_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_pairs: usize,
    seed: u64,
    budget_us: u64,
    a_ctrl: ControllerMode166,
    a_obs: &ObserverModel166,
    a_gpu: &BatchedGpuEval,
    b_ctrl: ControllerMode166,
    b_obs: &ObserverModel166,
    b_gpu: &BatchedGpuEval,
    selective_transfer_a: bool,
    hard_budget: bool,
) {
    let mut rng = Rng64::new(seed);
    let full_term = std::env::var("Q174_ARENA_FULL_TERM").ok().as_deref() == Some("1");
    let max_plies: usize = if full_term {
        match lane {
            "tictactoe" => 9,
            "othello6" => 40,
            "othello8" => 68,
            "gravity_connect4" => 42,
            "hex5" => 26,
            "chess" => 450,
            "gomoku7" => 49,
            "gomoku15_omok" => 225,
            "go9_cn" => 400,
            _ => 120,
        }
    } else {
        match lane {
            "tictactoe" => 9,
            "othello6" => 40,
            "othello8" => 68,
            "gravity_connect4" => 42,
            "hex5" => 26,
            "chess" => 60,
            "gomoku7" => 48,
            "gomoku15_omok" => 60,
            "go9_cn" => 64,
            _ => 48,
        }
    };
    let mut obs_a = ObserverState166::new(0, 0, 0, a_obs);
    let mut obs_b = ObserverState166::new(1, 0, 0, b_obs);
    let mut censored = 0u32;
    let mut wins_a = 0u32;
    let mut draws = 0u32;
    let mut losses_a = 0u32;
    let mut wall_a_ns = 0u64;
    let mut wall_b_ns = 0u64;
    let mut obs_a_ns = 0u64;
    let mut obs_b_ns = 0u64;
    let mut stops_a = 0u32;
    let mut focus_a = 0u32;
    let mut blocks_a = 0u32;
    let mut sims_a = 0u64;
    let mut gpu_blocks_a = 0u32;
    let mut conf_fb_a = 0u32;
    let trace169 = std::env::var_os("Q169_PROFILE").is_some() || hard_budget;
    let trace_lat = std::env::var_os("Q170_TRACE_LATENCY").is_some();
    let mut timings169: Vec<(usize, bool, usize, bool, u64, u64)> = Vec::new();
    let mut timings170: Vec<Value> = Vec::new();
    let mut scores169: Vec<(usize, bool, Option<f32>)> = Vec::new();
    let mut moves_a = 0u32;
    let mut moves_b = 0u32;
    let mut block0_overruns_a = 0u32;
    let mut block0_overruns_b = 0u32;
    let mut deadline_misses_a = 0u32;
    let mut deadline_misses_b = 0u32;
    let mut qid = 1u64;

    let open_plies: usize = if lane == "tictactoe" { 1 } else { 2 };
    let est_moves_per_side = ((max_plies.saturating_sub(open_plies) + 1) / 2).max(2) as u64;
    let total_game_bank_ns = est_moves_per_side.saturating_mul(budget_us.saturating_mul(1000));

    for pair in 0..n_pairs {
        // Generate shared opening for paired color-swapped match
        let mut open_s = initial.clone();
        for _ in 0..open_plies {
            if open_s.is_terminal() { break; }
            let leg = open_s.legal_moves();
            if leg.is_empty() { break; }
            open_s = open_s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        for swap in [false, true] {
            if hard_budget {
                a_gpu.clear_cache();
                b_gpu.clear_cache();
            }
            let mut s = open_s.clone();
            let a_player: i8 = if swap { -1 } else { 1 };
            let mut bank_a_ns = total_game_bank_ns;
            let mut bank_b_ns = total_game_bank_ns;
            obs_a.reset_for_root(qid, s.tt_hash(), a_obs.weights_digest, a_obs.lambda_ridge);
            obs_b.reset_for_root(qid, s.tt_hash(), b_obs.weights_digest, b_obs.lambda_ridge);
            for ply in open_plies..max_plies {
                if s.is_terminal() { break; }
                let leg = s.legal_moves();
                if leg.is_empty() { break; }
                let rem_side_moves = ((max_plies.saturating_sub(ply) + 1) / 2).max(1) as u64;
                let is_a = s.current_player() == a_player;
                let st = if is_a {
                    moves_a += 1;
                    let move_budget_us = if hard_budget {
                        budget_us
                    } else {
                        let nominal_ns = (bank_a_ns / rem_side_moves).max(150_000);
                        if a_ctrl == ControllerMode166::FixedV5Eb {
                            (nominal_ns / 1000).max(150)
                        } else {
                            ((nominal_ns.saturating_mul(9) / 5).min(bank_a_ns.max(150_000)) / 1000).max(150)
                        }
                    };
                    let r = run_coevol_search_ex(
                        &s, ply as u16, move_budget_us, a_ctrl, a_obs, &mut obs_a, a_gpu,
                        qid, seed ^ (pair as u64 * 17) ^ (ply as u64), selective_transfer_a, hard_budget,
                    );
                    if r.mandatory_block0_overrun { block0_overruns_a += 1; }
                    if r.deadline_miss { deadline_misses_a += 1; }
                    if trace169 {
                        timings169.push((pair, swap, ply, is_a, move_budget_us, r.total_wall_ns));
                        timings170.push(json!([
                            pair, swap, ply, true, move_budget_us, r.total_wall_ns,
                            r.prefetch0_ns, r.block0_ns, r.mandatory_block0_overrun, r.deadline_miss,
                            r.blocks, r.sims_total, r.gpu_blocks
                        ]));
                    }
                    bank_a_ns = bank_a_ns.saturating_sub(r.total_wall_ns);
                    wall_a_ns += r.total_wall_ns;
                    obs_a_ns += r.observer_ns;
                    if r.early_stopped { stops_a += 1; }
                    focus_a += r.focus_blocks;
                    blocks_a += r.blocks;
                    sims_a += r.sims_total as u64;
                    gpu_blocks_a += r.gpu_blocks;
                    if r.conformal_fallback { conf_fb_a += 1; }
                    r
                } else {
                    moves_b += 1;
                    let move_budget_us = if hard_budget {
                        budget_us
                    } else {
                        let nominal_ns = (bank_b_ns / rem_side_moves).max(150_000);
                        if b_ctrl == ControllerMode166::FixedV5Eb {
                            (nominal_ns / 1000).max(150)
                        } else {
                            ((nominal_ns.saturating_mul(9) / 5).min(bank_b_ns.max(150_000)) / 1000).max(150)
                        }
                    };
                    let r = run_coevol_search_ex(
                        &s, ply as u16, move_budget_us, b_ctrl, b_obs, &mut obs_b, b_gpu,
                        qid, seed ^ (pair as u64 * 17) ^ (ply as u64), false, hard_budget,
                    );
                    if r.mandatory_block0_overrun { block0_overruns_b += 1; }
                    if r.deadline_miss { deadline_misses_b += 1; }
                    if trace169 {
                        timings169.push((pair, swap, ply, is_a, move_budget_us, r.total_wall_ns));
                        timings170.push(json!([
                            pair, swap, ply, false, move_budget_us, r.total_wall_ns,
                            r.prefetch0_ns, r.block0_ns, r.mandatory_block0_overrun, r.deadline_miss,
                            r.blocks, r.sims_total, r.gpu_blocks
                        ]));
                    }
                    bank_b_ns = bank_b_ns.saturating_sub(r.total_wall_ns);
                    wall_b_ns += r.total_wall_ns;
                    obs_b_ns += r.observer_ns;
                    r
                };
                qid += 1;
                let mv = match s.idx_to_move(st.chosen_idx) {
                    Some(m) if leg.contains(&m) => m,
                    _ => {
                        if std::env::var("Q174_STRICT_LEGAL").ok().as_deref() == Some("1") {
                            panic!(
                                "Q174_STRICT_LEGAL violation: illegal chosen_idx={} on lane={}",
                                st.chosen_idx, lane
                            );
                        }
                        leg[0]
                    }
                };
                s = s.apply_move(mv);
            }
            if !s.is_terminal() { censored += 1; }
            let res_a = if s.is_terminal() {
                s.outcome() * (s.current_player() * a_player) as f32
            } else {
                0.0
            };
            if trace169 { scores169.push((pair, swap, s.is_terminal().then_some(res_a))); }
            if res_a > 0.5 { wins_a += 1; } else if res_a < -0.5 { losses_a += 1; } else { draws += 1; }
        }
    }
    let total = (wins_a + draws + losses_a).max(1) as f64;
    let score_a = (wins_a as f64 + 0.5 * draws as f64) / total;
    let (ag_calls, ag_states, ag_ns, ag_hits, ag_misses) = a_gpu.stats();
    let (bg_calls, bg_states, bg_ns, bg_hits, bg_misses) = b_gpu.stats();
    let mut record169 = json!({
        "lane": lane,
        "hard_budget": hard_budget,
        "budget_us": budget_us,
        "games": wins_a + draws + losses_a, "censored_in_draws": censored,
        "wins_a": wins_a, "draws": draws, "losses_a": losses_a,
        "score_a": score_a,
        "a_ctrl": a_ctrl.name(), "a_obs": a_obs.kind.name(),
        "b_ctrl": b_ctrl.name(), "b_obs": b_obs.kind.name(),
        "wall_a_ms": wall_a_ns as f64 / 1e6, "wall_b_ms": wall_b_ns as f64 / 1e6,
        "obs_a_ms": obs_a_ns as f64 / 1e6, "obs_b_ms": obs_b_ns as f64 / 1e6,
        "moves_a": moves_a, "moves_b": moves_b,
        "block0_overruns_a": block0_overruns_a, "block0_overruns_b": block0_overruns_b,
        "deadline_misses_a": deadline_misses_a, "deadline_misses_b": deadline_misses_b,
        "early_stops_a": stops_a, "focus_blocks_a": focus_a,
        "blocks_a": blocks_a, "sims_a": sims_a, "gpu_blocks_a": gpu_blocks_a, "conformal_fallbacks_a": conf_fb_a,
        "gpu_a": {"calls": ag_calls, "states": ag_states, "wall_ms": ag_ns as f64 / 1e6, "cache_hits": ag_hits, "cache_misses": ag_misses, "fast_header_rejects": a_gpu.fast_header_rejects()},
        "gpu_b": {"calls": bg_calls, "states": bg_states, "wall_ms": bg_ns as f64 / 1e6, "cache_hits": bg_hits, "cache_misses": bg_misses, "fast_header_rejects": b_gpu.fast_header_rejects()},
    });
    if trace169 {
        record169["move_times169"] = json!(timings169);
        record169["move_times170"] = json!(timings170);
        record169["paired_scores169"] = json!(scores169);
    }
    if trace_lat {
        record169["gpu_call_traces_a"] = json!(a_gpu.take_traces());
        record169["gpu_call_traces_b"] = json!(b_gpu.take_traces());
    }
    println!("{}", record169);
}

fn eval_exact_regret_othello6(
    n_pos: usize,
    seed: u64,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
    hard_budget: bool,
) {
    let mut rng = Rng64::new(seed);
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut sum_reg = 0.0f64;
    let mut count = 0usize;
    let mut attempts = 0usize;
    let mut pool_ns = (n_pos as u64).saturating_mul(budget_us.saturating_mul(1000));
    let mut total_wall_ns = 0u64;
    let mut early_stopped_positions = 0u32;
    let mut total_sims = 0u64;
    let mut total_focus_blocks = 0u64;
    while count < n_pos && attempts < n_pos * 10 {
        attempts += 1;
        let mut s = Othello6::initial();
        while !s.is_terminal() && s.empty_count() > 10 {
            let leg = s.legal_moves();
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 { continue; }
        let mut best_v = -2i8;
        let mut mv_vals = Vec::new();
        let mut ok = true;
        for mv in s.legal_moves() {
            let mut nodes = 150_000u64;
            if let Some(v) = solve_othello_exact(&s.apply_move(mv), &mut nodes) {
                let u = -v;
                if u > best_v { best_v = u; }
                mv_vals.push((mv, u));
            } else {
                ok = false;
                break;
            }
        }
        if !ok { continue; }
        let pos_budget_us = if hard_budget {
            budget_us
        } else {
            let rem_pos = (n_pos - count).max(1) as u64;
            let nom_ns = (pool_ns / rem_pos).max(150_000);
            if ctrl_mode == ControllerMode166::FixedV5Eb {
                (nom_ns / 1000).max(150)
            } else {
                ((nom_ns.saturating_mul(17) / 10).min(pool_ns.max(150_000)) / 1000).max(150)
            }
        };
        let st = run_coevol_search_ex(&s, s.ply() as u16, pos_budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, count as u64 + 1, seed ^ (count as u64), false, hard_budget);
        pool_ns = pool_ns.saturating_sub(st.total_wall_ns);
        total_wall_ns += st.total_wall_ns;
        if st.early_stopped { early_stopped_positions += 1; }
        total_sims += st.sims_total as u64;
        total_focus_blocks += st.focus_blocks as u64;
        let chosen_u = mv_vals.iter().find(|x| x.0 == st.chosen_idx).map(|x| x.1).unwrap_or(-1);
        sum_reg += (best_v - chosen_u) as f64;
        count += 1;
    }
    println!("{}", json!({
        "lane": "othello6", "positions": count, "ctrl": ctrl_mode.name(), "obs": obs_model.kind.name(),
        "hard_budget": hard_budget,
        "mean_exact_simple_regret": sum_reg / (count.max(1) as f64),
        "total_wall_ms": total_wall_ns as f64 / 1e6,
        "early_stopped_positions": early_stopped_positions,
        "total_sims": total_sims,
        "total_focus_blocks": total_focus_blocks,
    }));
}

fn eval_exact_regret_ttt(
    n_pos: usize,
    seed: u64,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    gpu_eval: &BatchedGpuEval,
    hard_budget: bool,
) {
    let mut rng = Rng64::new(seed);
    let mut obs_state = ObserverState166::new(0, 0, 0, obs_model);
    let mut sum_reg = 0.0f64;
    let mut count = 0usize;
    let mut attempts = 0usize;
    let mut pool_ns = (n_pos as u64).saturating_mul(budget_us.saturating_mul(1000));
    let mut total_wall_ns = 0u64;
    let mut early_stopped_positions = 0u32;
    let mut total_sims = 0u64;
    let mut total_focus_blocks = 0u64;
    while count < n_pos && attempts < n_pos * 10 {
        attempts += 1;
        let mut s = TicTacToe::initial();
        let plies = 1 + rng.next_usize(4);
        for _ in 0..plies {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
        }
        if s.is_terminal() || s.legal_move_count() < 2 { continue; }
        let mut best_v = -2i8;
        let mut mv_vals = Vec::new();
        for mv in s.legal_moves() {
            let u = -exact_tictactoe_value(&s.apply_move(mv));
            if u > best_v { best_v = u; }
            mv_vals.push((s.move_to_idx(mv), u));
        }
        let pos_budget_us = if hard_budget {
            budget_us
        } else {
            let rem_pos = (n_pos - count).max(1) as u64;
            let nom_ns = (pool_ns / rem_pos).max(150_000);
            if ctrl_mode == ControllerMode166::FixedV5Eb {
                (nom_ns / 1000).max(150)
            } else {
                ((nom_ns.saturating_mul(17) / 10).min(pool_ns.max(150_000)) / 1000).max(150)
            }
        };
        let st = run_coevol_search_ex(&s, plies as u16, pos_budget_us, ctrl_mode, obs_model, &mut obs_state, gpu_eval, count as u64 + 1, seed ^ (count as u64), false, hard_budget);
        pool_ns = pool_ns.saturating_sub(st.total_wall_ns);
        total_wall_ns += st.total_wall_ns;
        if st.early_stopped { early_stopped_positions += 1; }
        total_sims += st.sims_total as u64;
        total_focus_blocks += st.focus_blocks as u64;
        let chosen_u = mv_vals.iter().find(|x| x.0 == st.chosen_idx).map(|x| x.1).unwrap_or(-1);
        sum_reg += (best_v - chosen_u) as f64;
        count += 1;
    }
    println!("{}", json!({
        "lane": "tictactoe", "positions": count, "ctrl": ctrl_mode.name(), "obs": obs_model.kind.name(),
        "hard_budget": hard_budget,
        "mean_exact_simple_regret": sum_reg / (count.max(1) as f64),
        "total_wall_ms": total_wall_ns as f64 / 1e6,
        "early_stopped_positions": early_stopped_positions,
        "total_sims": total_sims,
        "total_focus_blocks": total_focus_blocks,
    }));
}

fn load_obs(kind_str: &str, path_str: &str) -> ObserverModel166 {
    if kind_str == "stat" || path_str == "none" {
        let k = ObserverKind::parse(kind_str).unwrap_or(ObserverKind::Stat);
        if k == ObserverKind::Stat { ObserverModel166::stat() } else { ObserverModel166::synthetic(k) }
    } else {
        ObserverModel166::load(Path::new(path_str)).expect("load QZ166OBS")
    }
}

macro_rules! dispatch_lane {
    ($lane:expr, $call:ident $(, $arg:expr)*) => {
        match $lane {
            "tictactoe" => $call("tictactoe", TicTacToe::initial() $(, $arg)*),
            "othello6" => $call("othello6", Othello6::initial() $(, $arg)*),
            "othello8" => $call("othello8", Othello8::initial() $(, $arg)*),
            "gravity_connect4" => $call("gravity_connect4", Gravity::initial() $(, $arg)*),
            "hex5" => $call("hex5", Hex::initial() $(, $arg)*),
            "chess" => $call("chess", Chess::standard() $(, $arg)*),
            "gomoku7" => $call("gomoku7", Gomoku::new_with_win(7, 4) $(, $arg)*),
            "gomoku15_omok" => $call("gomoku15_omok", Gomoku15::new(GomokuVariant::Omok) $(, $arg)*),
            "go9_cn" => $call("go9_cn", Go::new_with_rules(9, 7.5, GoRuleset::Chinese) $(, $arg)*),
            other => panic!("unknown coevol166 lane: {other}"),
        }
    };
}

fn bench_gpu_wire170_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_warmup: usize,
    n_meas: usize,
    seed: u64,
    cmd_spec: &str,
) {
    let gpu = BatchedGpuEval::spawn(lane, cmd_spec, seed).expect("bench gpu spawn");
    if let Some(p) = &gpu.inner {
        p.lock().trace_latency = true;
    }
    let mut rng = Rng64::new(seed);
    let max_open = match lane {
        "tictactoe" => 3,
        "othello6" => 14,
        "othello8" => 20,
        "gravity_connect4" => 10,
        "hex5" => 6,
        "chess" => 14,
        "gomoku7" => 8,
        "gomoku15_omok" => 10,
        "go9_cn" => 12,
        _ => 8,
    };
    let mut roots: Vec<(G, u16)> = Vec::with_capacity(16);
    for _ in 0..256 {
        if roots.len() >= 16 { break; }
        let mut s = initial.clone();
        let p = 1 + rng.next_usize(max_open);
        let mut actual_ply = 0u16;
        for _ in 0..p {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
            actual_ply += 1;
        }
        if !s.is_terminal() && s.legal_move_count() >= 2 {
            roots.push((s, actual_ply));
        }
    }
    assert!(!roots.is_empty(), "failed to sample nonterminal roots for {lane}");

    let mut parity_samples = Vec::new();
    let mut mcts_backup_ns: Vec<u64> = Vec::with_capacity(n_meas);
    let mut req_total_ns: Vec<u64> = Vec::with_capacity(n_meas);
    let t_wall0 = Instant::now();
    let mut total_states = 0u64;

    for i in 0..(n_warmup + n_meas) {
        let (ref root, ply) = roots[i % roots.len()];
        gpu.clear_cache();
        let t_req = Instant::now();
        let res = gpu.prefetch_frontier(root, ply, 11).expect("gpu prefetch failed");
        let dt_req = t_req.elapsed().as_nanos() as u64;

        // Also time one root expansion + 1-sim backup consuming the cached root eval
        let t_bk = Instant::now();
        let eval_arc = Arc::new(CacheBackedEval {
            lane_id: gpu.lane_id,
            pipe: gpu.inner.clone(),
            fallback: ShortRollout { max_depth: 10, draw_value: 0.0, seed: Some(seed ^ (i as u64)) },
            calls: AtomicU64::new(0),
        });
        let ev_dyn: Arc<dyn Evaluator<G>> = eval_arc.clone();
        let engine = MctsEngine::new(root.clone(), ev_dyn, MctsConfig::evaluation(1.4));
        engine.iterate();
        let _snap = snapshot_root(&engine, root);
        let dt_bk = t_bk.elapsed().as_nanos() as u64;

        if i == n_warmup - 1 || (n_warmup == 0 && i == 0) {
            let _ = gpu.take_traces();
        }
        if i >= n_warmup {
            req_total_ns.push(dt_req);
            mcts_backup_ns.push(dt_bk);
            total_states += 12;
            if parity_samples.len() < 3 {
                let mut pol: Vec<(usize, f32)> = res.0.policy.iter().map(|&(m, pr)| (root.move_to_idx(m), pr)).collect();
                pol.sort_by_key(|x| x.0);
                parity_samples.push(json!({
                    "root_idx": i % roots.len(),
                    "value": res.0.value,
                    "policy": pol,
                }));
            }
        }
    }
    let wall_meas_s = t_wall0.elapsed().as_secs_f64();
    let traces = gpu.take_traces();
    let (calls, states, gpu_ns, hits, misses) = gpu.stats();
    println!("{}", json!({
        "lane": lane,
        "n_warmup": n_warmup,
        "n_meas": n_meas,
        "wall_total_s": wall_meas_s,
        "gpu_calls": calls,
        "gpu_states": states,
        "gpu_wall_ms": gpu_ns as f64 / 1e6,
        "cache_hits": hits,
        "cache_misses": misses,
        "fast_header_rejects": gpu.fast_header_rejects(),
        "req_total_ns": req_total_ns,
        "mcts_backup_ns": mcts_backup_ns,
        "traces": traces,
        "parity_samples": parity_samples,
        "est_states": total_states,
    }));
}

fn eval_fork_action_utility<G: GameState>(
    s: &G,
    action_idx: usize,
    crn_seed: u64,
    playout_cap: usize,
) -> Option<f32> {
    let mv = s.idx_to_move(action_idx)?;
    let child = s.apply_move(mv);
    let u_child = paired_playout_outcome(&child, crn_seed, playout_cap)?;
    // Negamax sign flip: child outcome is from child's current_player perspective
    Some(u_child * (child.current_player() * s.current_player()) as f32)
}

fn run_counterfactual_fork170_lane<G: GameState>(
    lane: &str,
    initial: G,
    n_roots: usize,
    seed: u64,
    gpu_cmd: &str,
) {
    let gpu = BatchedGpuEval::spawn(lane, gpu_cmd, seed).expect("fork gpu spawn");
    let gpu_avail = gpu.inner.is_some();
    let mut rng = Rng64::new(seed);
    let max_open_plies = match lane {
        "tictactoe" => 4,
        "othello6" => 18,
        "othello8" => 24,
        "gravity_connect4" => 12,
        "hex5" => 8,
        "chess" => 16,
        "gomoku7" => 10,
        "gomoku15_omok" => 12,
        "go9_cn" => 14,
        _ => 10,
    };
    let playout_cap = match lane {
        "tictactoe" => 12,
        "othello6" => 40,
        "othello8" => 68,
        "gravity_connect4" => 44,
        "hex5" => 28,
        "chess" => 48,
        "gomoku7" => 44,
        "gomoku15_omok" => 48,
        "go9_cn" => 52,
        _ => 40,
    };

    let make_base_engine = |s: &G, root_seed: u64| -> (MctsEngine<G>, Arc<CacheBackedEval>, RootSnapshot166, f32) {
        let ev = Arc::new(CacheBackedEval {
            lane_id: lane_id_of(lane),
            pipe: None,
            fallback: ShortRollout { max_depth: 8, draw_value: 0.0, seed: Some(root_seed) },
            calls: AtomicU64::new(0),
        });
        let eng = MctsEngine::new(s.clone(), ev.clone(), MctsConfig::evaluation(1.4));
        let d = run_block(&eng, s, ev.as_ref(), 16, None);
        let snap = snapshot_root(&eng, s);
        (eng, ev, snap, d)
    };

    let mut root_id = 0usize;
    let mut attempts = 0usize;
    while root_id < n_roots && attempts < n_roots * 6 {
        attempts += 1;
        let mut s = initial.clone();
        let target_ply = 1 + rng.next_usize(max_open_plies);
        let mut actual_ply = 0u16;
        for _ in 0..target_ply {
            if s.is_terminal() { break; }
            let leg = s.legal_moves();
            if leg.is_empty() { break; }
            s = s.apply_move(leg[rng.next_usize(leg.len())]);
            actual_ply += 1;
        }
        if s.is_terminal() || s.legal_move_count() < 2 {
            continue;
        }
        let rseed = seed ^ (root_id as u64).wrapping_mul(0x9e37);

        // 1. Base prefix (stop) & q0 branch
        let (eng_q0, ev_q0, snap_base, _d0) = make_base_engine(&s, rseed);
        let a_base = snap_base.best_move_id;
        let t_q0 = Instant::now();
        let d_q0 = run_block(&eng_q0, &s, ev_q0.as_ref(), 16, None);
        let c_q0_us = (t_q0.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
        let snap_q0 = snapshot_root(&eng_q0, &s);
        let a_q0 = snap_q0.best_move_id;
        let s1_flip = a_q0 != a_base;
        let x_after_q0 = build_telemetry_vec(
            &snap_q0, Some(&snap_base), 0.0, u32::from(s1_flip), 2, 0.0, 0.4, 0.0, d_q0,
        );

        // 2. Skip-q0 branch: direct_q2 from identical base tree!
        let (eng_dq2, _ev_dq2, snap_dq2_pre, _) = make_base_engine(&s, rseed);
        let deep_ev_dq2 = Arc::new(CacheBackedEval {
            lane_id: lane_id_of(lane),
            pipe: None,
            fallback: ShortRollout { max_depth: 20, draw_value: 0.0, seed: Some(rseed ^ 0x55aa) },
            calls: AtomicU64::new(0),
        });
        let t_dq2 = Instant::now();
        let _ = run_focus_top2_block(&eng_dq2, &s, &deep_ev_dq2, snap_dq2_pre.best_idx, snap_dq2_pre.second_idx, 12);
        let c_dq2_us = (t_dq2.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
        let a_direct_q2 = snapshot_root(&eng_dq2, &s).best_move_id;

        // 3. Post-q0 second branches: (q0, q0), (q0, q1), (q0, q2) from identical replay of base + q0
        let mut a_q0_r = [0usize; 3];
        let mut c_q0_r_us = [0.0f64; 3];
        for r in 0..3usize {
            let (eng_r, ev_r, _sb, _) = make_base_engine(&s, rseed);
            let _ = run_block(&eng_r, &s, ev_r.as_ref(), 16, None);
            let sp = snapshot_root(&eng_r, &s);
            let tr = Instant::now();
            match r {
                0 => { let _ = run_block(&eng_r, &s, ev_r.as_ref(), 16, None); }
                1 => { let _ = run_focus_top2_block(&eng_r, &s, &ev_r, sp.best_idx, sp.second_idx, 8); }
                _ => {
                    let deep_ev = Arc::new(CacheBackedEval {
                        lane_id: lane_id_of(lane),
                        pipe: None,
                        fallback: ShortRollout { max_depth: 20, draw_value: 0.0, seed: Some(rseed ^ 0x55aa ^ 1) },
                        calls: AtomicU64::new(0),
                    });
                    let _ = run_focus_top2_block(&eng_r, &s, &deep_ev, sp.best_idx, sp.second_idx, 12);
                }
            }
            c_q0_r_us[r] = (tr.elapsed().as_nanos() as f64 / 1000.0).max(1.0);
            a_q0_r[r] = snapshot_root(&eng_r, &s).best_move_id;
        }

        // 4. Optional live incremental GPU prefetch branch (q0, q2_gpu)
        let mut a_q0_gpu: Option<usize> = None;
        let mut c_q0_gpu_us: Option<f64> = None;
        if gpu_avail {
            gpu.clear_cache();
            let (eng_g, _ev_g, _sb, _) = make_base_engine(&s, rseed);
            let ev_base_g = Arc::new(CacheBackedEval {
                lane_id: lane_id_of(lane),
                pipe: None,
                fallback: ShortRollout { max_depth: 8, draw_value: 0.0, seed: Some(rseed) },
                calls: AtomicU64::new(0),
            });
            let _ = run_block(&eng_g, &s, ev_base_g.as_ref(), 16, None);
            let tg = Instant::now();
            let _ = gpu.prefetch_ranked_frontier(&eng_g, &s, actual_ply, 15);
            let ev_cached = Arc::new(CacheBackedEval {
                lane_id: lane_id_of(lane),
                pipe: gpu.inner.clone(),
                fallback: ShortRollout { max_depth: 8, draw_value: 0.0, seed: Some(rseed ^ 0x7711) },
                calls: AtomicU64::new(0),
            });
            let _ = run_block(&eng_g, &s, ev_cached.as_ref(), 8, None);
            c_q0_gpu_us = Some((tg.elapsed().as_nanos() as f64 / 1000.0).max(1.0));
            a_q0_gpu = Some(snapshot_root(&eng_g, &s).best_move_id);
        }

        // 5. Evaluate every distinct chosen action once under identical CRN seed!
        let crn_seed = seed ^ ((root_id as u64) << 16) ^ 0xA5A5;
        let mut uniq = vec![a_base, a_q0, a_direct_q2, a_q0_r[0], a_q0_r[1], a_q0_r[2]];
        if let Some(ag) = a_q0_gpu { uniq.push(ag); }
        uniq.sort_unstable();
        uniq.dedup();
        let mut u_map = std::collections::HashMap::new();
        for a in uniq {
            u_map.insert(a, eval_fork_action_utility(&s, a, crn_seed, playout_cap));
        }

        let u_get = |a: usize| -> Option<f32> { u_map.get(&a).copied().flatten() };
        println!("{}", json!({
            "lane": lane,
            "root_id": root_id,
            "ply": actual_ply,
            "s1_flip": s1_flip,
            "x_after_q0": x_after_q0,
            "actions": {
                "base": a_base,
                "q0": a_q0,
                "direct_q2": a_direct_q2,
                "q0_q0": a_q0_r[0],
                "q0_q1": a_q0_r[1],
                "q0_q2": a_q0_r[2],
                "q0_gpu": a_q0_gpu,
            },
            "costs_us": {
                "q0": c_q0_us,
                "direct_q2": c_dq2_us,
                "q0_q0": c_q0_r_us[0],
                "q0_q1": c_q0_r_us[1],
                "q0_q2": c_q0_r_us[2],
                "q0_gpu": c_q0_gpu_us,
            },
            "utilities": {
                "base": u_get(a_base),
                "q0": u_get(a_q0),
                "direct_q2": u_get(a_direct_q2),
                "q0_q0": u_get(a_q0_r[0]),
                "q0_q1": u_get(a_q0_r[1]),
                "q0_q2": u_get(a_q0_r[2]),
                "q0_gpu": a_q0_gpu.and_then(u_get),
            },
        }));
        root_id += 1;
    }
}

struct RapfiBridge170 {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    seq: u64,
    calls: u64,
    eval_wall_ns: u64,
    first_req_ns: Option<u64>,
}

impl RapfiBridge170 {
    fn read_reply(&mut self) -> Result<String, String> {
        let mut line = String::new();
        for _ in 0..128 {
            line.clear();
            let n = self.stdout.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("rapfi EOF".into());
            }
            if line.starts_with("MESSAGE ") {
                continue;
            }
            return Ok(line.trim_end().to_owned());
        }
        Err("rapfi too many messages".into())
    }

    fn send(&mut self, cmd: &str) -> Result<(), String> {
        writeln!(self.stdin, "{cmd}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| e.to_string())
    }

    fn open(exe: &str, weight: &str) -> Result<(Self, u64), String> {
        let t0 = Instant::now();
        let cwd = Path::new(weight).parent().ok_or("missing rapfi weight dir")?;
        let mut child = Command::new(exe)
            .arg("--quartz-eval")
            .arg(weight)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn rapfi: {e}"))?;
        let stdin = child.stdin.take().ok_or("rapfi missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("rapfi missing stdout")?);
        let mut b = Self {
            child, stdin, stdout, seq: 0, calls: 0, eval_wall_ns: 0, first_req_ns: None,
        };
        let hello = b.read_reply()?;
        if hello != "QZ_READY 250615 mix9svq freestyle15" {
            return Err(format!("unexpected rapfi hello: {hello}"));
        }
        Ok((b, t0.elapsed().as_nanos() as u64))
    }

    fn reset(&mut self) -> Result<(), String> {
        self.send("RESET")?;
        let r = self.read_reply()?;
        if r != "QZ_RESET" {
            return Err(format!("rapfi reset mismatch: {r}"));
        }
        Ok(())
    }

    fn eval_state(&mut self, s: &Gomoku15) -> Result<EvalResult<u16>, String> {
        let board: String = s
            .board_state_record()
            .iter()
            .map(|&v| (b'0' + u8::try_from(v).unwrap_or(0)) as char)
            .collect();
        self.seq += 1;
        let id = self.seq;
        let t0 = Instant::now();
        self.send(&format!("EVAL {id} {board}"))?;
        let reply = self.read_reply()?;
        let dt = t0.elapsed().as_nanos() as u64;
        if self.first_req_ns.is_none() {
            self.first_req_ns = Some(dt);
        }
        self.calls += 1;
        self.eval_wall_ns += dt;
        let toks: Vec<&str> = reply.split_whitespace().collect();
        if toks.len() != 232 || toks[0] != "QZ_RESULT" || toks[1].parse::<u64>().ok() != Some(id) {
            return Err(format!("bad rapfi response: {reply}"));
        }
        let w: f32 = toks[4].parse().map_err(|_| "bad w")?;
        let l: f32 = toks[5].parse().map_err(|_| "bad l")?;
        let legal = s.legal_moves();
        let mut policy = Vec::with_capacity(legal.len());
        for mv in legal {
            let p: f32 = toks[7 + mv as usize].parse().unwrap_or(0.0);
            policy.push((mv, p));
        }
        Ok(EvalResult { policy, value: w - l })
    }
}

impl Drop for RapfiBridge170 {
    fn drop(&mut self) {
        let _ = self.send("QUIT");
        let _ = self.child.wait();
    }
}

struct SharedRapfiEval170(Mutex<RapfiBridge170>);
impl Evaluator<Gomoku15> for SharedRapfiEval170 {
    fn evaluate(&self, state: &Gomoku15) -> EvalResult<u16> {
        if state.is_terminal() {
            return state.uniform_eval(state.outcome());
        }
        self.0.lock().eval_state(state).expect("rapfi eval failed")
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rapfi_search170(
    root_state: &Gomoku15,
    budget_us: u64,
    ctrl_mode: ControllerMode166,
    obs_model: &ObserverModel166,
    obs_state: &mut ObserverState166,
    rapfi_eval: &Arc<SharedRapfiEval170>,
    query_id: u64,
) -> SearchRunStats166 {
    let t_start = Instant::now();
    if root_state.legal_move_count() <= 1 {
        let chosen = root_state.random_legal_move(0).map(|mv| root_state.move_to_idx(mv));
        return SearchRunStats166 {
            chosen_idx: chosen.unwrap_or(root_state.num_actions()),
            total_wall_ns: t_start.elapsed().as_nanos() as u64,
            prefetch0_ns: 0, block0_ns: 0, mandatory_block0_overrun: false, deadline_miss: false,
            observer_ns: 0, blocks: 0, sims_total: 0, focus_blocks: 0, gpu_blocks: 0,
            optional_skipped: 0, late_dropped: 0,
            early_stopped: true, conformal_fallback: false,
            visit_probs: chosen.into_iter().map(|i| (i, 1.0)).collect(),
            action_qs: vec![], visited_action_qs: vec![], pre_search_eval_value: None,
            root_value: Some(0.0),
        };
    }
    let budget_ns = budget_us.saturating_mul(1000).max(50_000);
    let is_prod = is_prod_ctrl174(ctrl_mode);
    if is_prod {
        if let Some(win_mv) = find_immediate_win173(root_state) {
            let idx = root_state.move_to_idx(win_mv);
            let wall_ns = t_start.elapsed().as_nanos() as u64;
            return SearchRunStats166 {
                chosen_idx: idx,
                total_wall_ns: wall_ns,
                prefetch0_ns: 0,
                block0_ns: wall_ns,
                mandatory_block0_overrun: wall_ns > budget_ns,
                deadline_miss: wall_ns > budget_ns,
                observer_ns: 0,
                blocks: 0,
                sims_total: 0,
                focus_blocks: 0,
                gpu_blocks: 0,
                optional_skipped: 0,
                late_dropped: 0,
                early_stopped: true,
                conformal_fallback: false,
                visit_probs: vec![(idx, 1.0)],
                action_qs: vec![(idx, 1.0)],
                visited_action_qs: vec![(idx, 1, 1.0)],
                pre_search_eval_value: None,
                root_value: Some(1.0),
            };
        }
    }
    obs_state.reset_for_root(query_id, root_state.tt_hash(), obs_model.weights_digest, obs_model.lambda_ridge);
    let mut ctrl = ControllerState166::new(ctrl_mode, budget_ns, 0);
    let ev_dyn: Arc<dyn Evaluator<Gomoku15>> = rapfi_eval.clone();
    let mut mcts_cfg = MctsConfig::evaluation(1.4);
    if is_prod {
        mcts_cfg.exact_terminal_value = true;
        mcts_cfg.fpu_reduction = fpu_for_cardinality173(root_state.legal_move_count());
    }
    let engine = MctsEngine::new(root_state.clone(), ev_dyn, mcts_cfg);

    let block_sims = 8u32; // ~8 * 0.21ms ~= 1.7ms/block -> cleanly fits multiple blocks inside 8ms!
    let mut prev_snap: Option<RootSnapshot166> = None;
    let mut flips = 0u32;
    let mut emp_cov = 0.0f32;
    let mut observer_ns = 0u64;
    let mut focus_blocks = 0u32;
    let mut early_stopped = false;
    let mut last_event_blocks = 0u32;
    let mut mean_depth = 0.0f32;
    let mut block0_ns = 0u64;
    let mut mandatory_block0_overrun = false;
    let mut per_sim_ns_est = 250_000u64;
    let mut safe_subset: Option<Vec<usize>> = None;

    let rapfi_guard_pad = 300_000u64;
    loop {
        let elapsed_ns = t_start.elapsed().as_nanos() as u64;
        if ctrl.blocks_done >= 1 {
            let rem_ns = budget_ns.saturating_sub(elapsed_ns);
            if elapsed_ns >= budget_ns || rem_ns <= per_sim_ns_est.saturating_add(rapfi_guard_pad) {
                break;
            }
        }
        let b_t0 = Instant::now();
        // Fast path for QuartzProd when observer cannot fire (no GPU budget left and n_total < 64):
        // skips redundant per-block 223-edge snapshot_root allocations/sorts and O(|V|^2) telemetry.
        let cur_n_total = engine.root.n_total.load(Ordering::Relaxed);
        let skip_snap_prod = is_prod
            && (ctrl.blocks_done == 0
                || (ctrl.gpu_evals_done >= ctrl.max_gpu_evals_per_root
                    && (ctrl.blocks_done < 4 || cur_n_total < 64)));
        let mut observed = false;
        let (snap_now_opt, action) = if skip_snap_prod {
            (None, ComputeAction166::CpuFastBlock)
        } else {
            let snap_now = snapshot_root(&engine, root_state);
            let act = if ctrl.blocks_done == 0 || ctrl_mode == ControllerMode166::FixedV5Eb {
                ComputeAction166::CpuFastBlock
            } else if let Some(before) = prev_snap.as_ref() {
                let rem_ns = budget_ns.saturating_sub(elapsed_ns);
                let x = build_telemetry_vec(
                    &snap_now, Some(before), emp_cov, flips, ctrl.blocks_done,
                    0.0, elapsed_ns as f32 / budget_ns as f32, obs_state.residual_ema, mean_depth,
                );
                if !ctrl.should_invoke_observer_with_visits(
                    x[8],
                    (snap_now.gap_12 - before.gap_12).abs(),
                    snap_now.best_move_id != before.best_move_id,
                    ctrl.blocks_done - last_event_blocks,
                    snap_now.n_total,
                ) {
                    ComputeAction166::CpuFastBlock
                } else {
                    last_event_blocks = ctrl.blocks_done;
                    let o_t0 = Instant::now();
                    let (mut candidates, preds) = predict_candidates(obs_model, obs_state, &x);
                    let a = ctrl.choose_action_with_context(
                        &preds,
                        snap_now.gap_12,
                        snap_now.top1_std,
                        x[1] + x[2],
                        candidates[0].residual_ema,
                        rem_ns,
                        false,
                        false,
                        u64::MAX,
                    );
                    observed = commit_candidate(obs_state, &mut candidates, a);
                    observer_ns += o_t0.elapsed().as_nanos() as u64;
                    a
                }
            } else {
                ComputeAction166::CpuFastBlock
            };
            (Some(snap_now), act)
        };

        let is_guarded = ctrl.blocks_done >= 1;
        let sim_guard = per_sim_ns_est.saturating_add(rapfi_guard_pad);
        let sims_done;
        match action {
            ComputeAction166::Stop => { early_stopped = true; break; }
            ComputeAction166::FocusTop2Block => {
                focus_blocks += 1;
                if let Some(ref safe_idxs) = safe_subset {
                    let (d, n) = run_block_safe173(&engine, root_state, rapfi_eval.as_ref(), block_sims, safe_idxs, 1.4, t_start, budget_ns, sim_guard, is_guarded);
                    mean_depth = d; sims_done = n;
                } else {
                    let snap_ref = snap_now_opt.as_ref().expect("focus requires snapshot");
                    let targets = (engine.root.read_edges().len() >= 2).then_some([snap_ref.best_idx, snap_ref.second_idx]);
                    if is_guarded {
                        let (d, n) = run_block_guarded(&engine, root_state, rapfi_eval.as_ref(), block_sims, targets, t_start, budget_ns, sim_guard);
                        mean_depth = d; sims_done = n;
                    } else {
                        mean_depth = run_block(&engine, root_state, rapfi_eval.as_ref(), block_sims, targets);
                        sims_done = block_sims;
                    }
                }
            }
            _ => {
                if let Some(ref safe_idxs) = safe_subset {
                    let (d, n) = run_block_safe173(&engine, root_state, rapfi_eval.as_ref(), block_sims, safe_idxs, 1.4, t_start, budget_ns, sim_guard, is_guarded);
                    mean_depth = d; sims_done = n;
                } else if is_guarded {
                    let (d, n) = run_block_guarded(&engine, root_state, rapfi_eval.as_ref(), block_sims, None, t_start, budget_ns, sim_guard);
                    mean_depth = d; sims_done = n;
                } else {
                    mean_depth = run_block(&engine, root_state, rapfi_eval.as_ref(), block_sims, None);
                    sims_done = block_sims;
                }
            }
        }
        let blk_ns = b_t0.elapsed().as_nanos() as u64;
        if sims_done > 0 {
            let obs_s = blk_ns / sims_done as u64;
            per_sim_ns_est = if ctrl.blocks_done == 0 { obs_s.max(50_000) } else { ((per_sim_ns_est * 3 + obs_s) / 4).max(50_000) };
        }
        if ctrl.blocks_done == 0 {
            block0_ns = blk_ns;
            mandatory_block0_overrun = (t_start.elapsed().as_nanos() as u64) > budget_ns;
        }
        let dv = if let Some(ref snap_now) = snap_now_opt {
            let snap_after = snapshot_root(&engine, root_state);
            if ctrl.blocks_done > 0 {
                let edges = engine.root.read_edges();
                let dq1 = edges[snap_now.best_idx].q() - snap_now.top1_q;
                let dq2 = edges[snap_now.second_idx].q() - snap_now.top2_q;
                emp_cov = 0.7 * emp_cov + 0.3 * (dq1 * dq2);
                if snap_after.best_move_id != snap_now.best_move_id { flips += 1; }
                if observed { obs_state.observe_feedback(dq2 - dq1, obs_model); }
                dq1.abs()
            } else { 0.03 }
        } else {
            0.03
        };
        let rem_after = budget_ns.saturating_sub(t_start.elapsed().as_nanos() as u64);
        let was_block0 = ctrl.blocks_done == 0;
        ctrl.update_dual_shadow_price(dv, blk_ns as f32 / 1e6, rem_after);
        if let Some(snap_now) = snap_now_opt {
            prev_snap = Some(snap_now);
        }
        if was_block0 && is_prod {
            safe_subset = sieve_root_1ply_losses173(&engine, root_state, TacticalClock::wall(t_start, budget_ns, true), false);
            if let Some(ref safe_idxs) = safe_subset {
                if safe_idxs.len() == 1 {
                    let only_idx = safe_idxs[0];
                    let needs_visit = engine.root.read_edges()[only_idx].n.load(Ordering::Relaxed) == 0;
                    if needs_visit
                        && (t_start.elapsed().as_nanos() as u64)
                            .saturating_add(per_sim_ns_est.saturating_add(rapfi_guard_pad))
                            < budget_ns
                    {
                        let mut scratch = super::select::SelectScratch::new(root_state);
                        let (_, stats) = engine.quartz_snapshot();
                        let qstate = engine.qstate_from_snapshot(&stats);
                        let _ = engine.iterate_from_edge(&mut scratch, qstate, Some(only_idx), rapfi_eval.as_ref());
                    }
                    early_stopped = true;
                    break;
                }
            }
        }
        if ctrl.blocks_done >= 32 { break; }
    }
    let fin = snapshot_root(&engine, root_state);
    let edges = engine.root.read_edges();
    let (chosen_idx, visit_probs_out) = if let Some(ref safe_idxs) = safe_subset {
        let (best_safe, safe_probs) = select_best_safe_edge173(&engine, root_state, safe_idxs);
        (root_state.move_to_idx(edges[best_safe].mv), safe_probs)
    } else if is_prod && !edges.is_empty() {
        let safe_idx = tactical_safe_veto173(&engine, root_state, fin.best_idx, TacticalClock::wall(t_start, budget_ns, true));
        (root_state.move_to_idx(edges[safe_idx].mv), fin.visit_shares)
    } else {
        (fin.best_move_id, fin.visit_shares)
    };
    let total_wall_ns = t_start.elapsed().as_nanos() as u64;
    SearchRunStats166 {
        chosen_idx,
        total_wall_ns,
        prefetch0_ns: 0,
        block0_ns,
        mandatory_block0_overrun,
        deadline_miss: total_wall_ns > budget_ns,
        observer_ns,
        blocks: ctrl.blocks_done,
        sims_total: fin.n_total,
        focus_blocks,
        gpu_blocks: 0,
        optional_skipped: 0,
        late_dropped: 0,
        early_stopped,
        conformal_fallback: ctrl.conformal_fallback_active,
        visit_probs: visit_probs_out,
        action_qs: vec![],
        visited_action_qs: vec![],
        pre_search_eval_value: None,
        root_value: Some(fin.top1_q),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_arena_rapfi170(
    n_pairs: usize,
    seed: u64,
    budget_us: u64,
    a_ctrl: ControllerMode166,
    a_obs: &ObserverModel166,
    b_ctrl: ControllerMode166,
    b_obs: &ObserverModel166,
    rapfi_exe: &str,
    rapfi_weight: &str,
) {
    run_arena_rapfi_mode(
        n_pairs, seed, budget_us, a_ctrl, a_obs, b_ctrl, b_obs, rapfi_exe, rapfi_weight, "freestyle",
    );
}

#[allow(clippy::too_many_arguments)]
fn run_arena_rapfi_mode(
    n_pairs: usize,
    seed: u64,
    budget_us: u64,
    a_ctrl: ControllerMode166,
    a_obs: &ObserverModel166,
    b_ctrl: ControllerMode166,
    b_obs: &ObserverModel166,
    rapfi_exe: &str,
    rapfi_weight: &str,
    opening_mode: &str,
) {
    let (ba, boot_a_ns) = RapfiBridge170::open(rapfi_exe, rapfi_weight).expect("open rapfi A");
    let (bb, boot_b_ns) = RapfiBridge170::open(rapfi_exe, rapfi_weight).expect("open rapfi B");
    let eval_a = Arc::new(SharedRapfiEval170(Mutex::new(ba)));
    let eval_b = Arc::new(SharedRapfiEval170(Mutex::new(bb)));

    let use_fair_opening = opening_mode == "freestyle_fair" || opening_mode == "fair";
    let fair_book = if use_fair_opening {
        Some(
            generate_fair_opening_book_15(
                GomokuVariant::Freestyle,
                &FairOpeningConfig::default_15(),
                n_pairs,
                seed,
            )
            .expect("generate D4-unique fair opening book"),
        )
    } else {
        None
    };

    let mut rng = Rng64::new(seed);
    let max_plies = if std::env::var("Q174_ARENA_FULL_TERM").ok().as_deref() == Some("1") {
        225usize
    } else {
        60usize
    };
    let default_open_plies = 2usize;
    let mut obs_a = ObserverState166::new(0, 0, 0, a_obs);
    let mut obs_b = ObserverState166::new(1, 0, 0, b_obs);
    let mut wins_a = 0u32;
    let mut draws = 0u32;
    let mut losses_a = 0u32;
    let mut censored = 0u32;
    let mut wall_a_ns = 0u64;
    let mut wall_b_ns = 0u64;
    let mut moves_a = 0u32;
    let mut moves_b = 0u32;
    let mut block0_overruns_a = 0u32;
    let mut block0_overruns_b = 0u32;
    let mut deadline_misses_a = 0u32;
    let mut deadline_misses_b = 0u32;
    let mut focus_blocks_a = 0u32;
    let mut timings170 = Vec::new();
    let mut scores169 = Vec::new();
    let mut opening_plies_used = Vec::with_capacity(n_pairs);
    let mut qid = 1u64;

    for pair in 0..n_pairs {
        let (open_s, open_plies) = if let Some(ref book) = fair_book {
            let item = &book[pair];
            (item.state.clone(), item.moves.len())
        } else {
            let mut st = Gomoku15::freestyle();
            for _ in 0..default_open_plies {
                let leg = st.legal_moves();
                st = st.apply_move(leg[rng.next_usize(leg.len())]);
            }
            (st, default_open_plies)
        };
        opening_plies_used.push(open_plies);
        for swap in [false, true] {
            eval_a.0.lock().reset().expect("rapfi A reset");
            eval_b.0.lock().reset().expect("rapfi B reset");
            let mut s = open_s.clone();
            let a_player: i8 = if swap { -1 } else { 1 };
            obs_a.reset_for_root(qid, s.tt_hash(), a_obs.weights_digest, a_obs.lambda_ridge);
            obs_b.reset_for_root(qid, s.tt_hash(), b_obs.weights_digest, b_obs.lambda_ridge);
            for ply in open_plies..max_plies {
                if s.is_terminal() { break; }
                let leg = s.legal_moves();
                if leg.is_empty() { break; }
                let is_a = s.current_player() == a_player;
                let r = if is_a {
                    moves_a += 1;
                    let r = run_rapfi_search170(&s, budget_us, a_ctrl, a_obs, &mut obs_a, &eval_a, qid);
                    wall_a_ns += r.total_wall_ns;
                    focus_blocks_a += r.focus_blocks;
                    if r.mandatory_block0_overrun { block0_overruns_a += 1; }
                    if r.deadline_miss { deadline_misses_a += 1; }
                    r
                } else {
                    moves_b += 1;
                    let r = run_rapfi_search170(&s, budget_us, b_ctrl, b_obs, &mut obs_b, &eval_b, qid);
                    wall_b_ns += r.total_wall_ns;
                    if r.mandatory_block0_overrun { block0_overruns_b += 1; }
                    if r.deadline_miss { deadline_misses_b += 1; }
                    r
                };
                timings170.push(json!([
                    pair, swap, ply, is_a, budget_us, r.total_wall_ns,
                    0u64, r.block0_ns, r.mandatory_block0_overrun, r.deadline_miss,
                    r.blocks, r.sims_total, 0u32
                ]));
                qid += 1;
                let mv = s.idx_to_move(r.chosen_idx).unwrap_or(leg[0]);
                s = s.apply_move(mv);
            }
            if !s.is_terminal() { censored += 1; }
            let res_a = if s.is_terminal() { s.outcome() * (s.current_player() * a_player) as f32 } else { 0.0 };
            scores169.push((pair, swap, s.is_terminal().then_some(res_a)));
            if res_a > 0.5 { wins_a += 1; } else if res_a < -0.5 { losses_a += 1; } else { draws += 1; }
        }
    }
    let ga = eval_a.0.lock();
    let gb = eval_b.0.lock();
    let total = (wins_a + draws + losses_a).max(1) as f64;
    let lane_label = if use_fair_opening { "gomoku15_free_fair" } else { "gomoku15_free" };
    println!("{}", json!({
        "lane": lane_label,
        "opening_mode": opening_mode,
        "opening_plies": opening_plies_used,
        "evaluator": "rapfi_nnue_quartz_eval",
        "hard_budget": true,
        "budget_us": budget_us,
        "games": wins_a + draws + losses_a,
        "censored_in_draws": censored,
        "wins_a": wins_a, "draws": draws, "losses_a": losses_a,
        "score_a": (wins_a as f64 + 0.5 * draws as f64) / total,
        "a_ctrl": a_ctrl.name(), "a_obs": a_obs.kind.name(),
        "b_ctrl": b_ctrl.name(), "b_obs": b_obs.kind.name(),
        "boot_a_ms": boot_a_ns as f64 / 1e6, "boot_b_ms": boot_b_ns as f64 / 1e6,
        "first_req_a_ms": ga.first_req_ns.unwrap_or(0) as f64 / 1e6,
        "first_req_b_ms": gb.first_req_ns.unwrap_or(0) as f64 / 1e6,
        "wall_a_ms": wall_a_ns as f64 / 1e6, "wall_b_ms": wall_b_ns as f64 / 1e6,
        "moves_a": moves_a, "moves_b": moves_b,
        "block0_overruns_a": block0_overruns_a, "block0_overruns_b": block0_overruns_b,
        "deadline_misses_a": deadline_misses_a, "deadline_misses_b": deadline_misses_b,
        "focus_blocks_a": focus_blocks_a,
        "rapfi_a": {"calls": ga.calls, "eval_wall_ms": ga.eval_wall_ns as f64 / 1e6},
        "rapfi_b": {"calls": gb.calls, "eval_wall_ms": gb.eval_wall_ns as f64 / 1e6},
        "move_times170": timings170,
        "paired_scores169": scores169,
    }));
}

fn othello_verify<const N: usize>(n: usize) {
    let mut rng = Rng64::new(16602);
    for g in 0..n {
        let mut s = crate::games::Othello::<N>::initial();
        let mut moves = Vec::new();
        let mut legal_trace = Vec::new();
        while !s.is_terminal() {
            let leg = s.legal_moves();
            let mv = leg[rng.next_usize(leg.len())];
            legal_trace.push(leg);
            moves.push(mv);
            s = s.apply_move(mv);
        }
        let final_p1 = s.outcome() * (s.current_player() as f32);
        println!("{}", json!({"game": g, "moves": moves, "legal_trace": legal_trace, "outcome_p1": final_p1}));
    }
}

fn emit_position_v13<G: GameState>(lane: &str, mut s: G, indices: &[usize]) {
    for &i in indices {
        assert!(!s.is_terminal());
        let m = s.idx_to_move(i).expect("idx_to_move out of range");
        assert!(s.legal_moves().contains(&m));
        s = s.apply_move(m);
    }
    let legal: Vec<usize> = s.legal_moves().into_iter().map(|m| s.move_to_idx(m)).collect();
    let outcome_p1 = if s.is_terminal() {
        s.outcome() * (s.current_player() as f32)
    } else {
        0.0
    };
    println!(
        "{}",
        json!({
            "lane": lane,
            "player": s.current_player(),
            "legal": legal,
            "n_actions": s.num_actions(),
            "planes": s.encode_planes(),
            "finished": s.is_terminal(),
            "outcome_p1": outcome_p1,
        })
    );
}

pub(crate) fn cli(args: &[String]) {
    assert!(!args.is_empty(), "--coevol166 <subcommand> ...");
    if args[0] == "planes" {
        for line in std::io::stdin().lock().lines() {
            let text = line.expect("read planes line");
            if text.trim().is_empty() {
                continue;
            }
            let (lane, ms): (String, Vec<usize>) = serde_json::from_str(&text).expect("parse planes json");
            dispatch_lane!(lane.as_str(), emit_position_v13, &ms);
        }
        return;
    }
    match args[0].as_str() {
        "chess_codec_verify" => {
            // Count complete tuples, not just action IDs: encoding collisions
            // with different underlying native moves remain visible to Python.
            let mut tuples = std::collections::BTreeMap::new();
            let mut rng = Rng64::new(167);
            let mut plies = 0;
            for _ in 0..500 {
                let mut state = Chess::initial();
                while !state.is_terminal() {
                    let moves = state.legal_moves();
                    for &mv in &moves {
                        let under = if mv.is_promotion() && mv.promo_piece() != 4 { mv.promo_piece() } else { 0 };
                        let row = (state.current_player(), state.move_to_idx(mv), mv.from_sq(), mv.to_sq(), under);
                        *tuples.entry(row).or_insert(0u64) += 1;
                    }
                    state.apply_move_in_place_no_undo(moves[rng.next_usize(moves.len())]);
                    plies += 1;
                }
            }
            let counts: Vec<_> = tuples.into_iter().collect();
            println!("{}", json!({"seed":167, "games":500, "plies":plies, "tuples":counts}));
        }
        "othello_verify" => {
            let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(500);
            match args.get(2).map(String::as_str) {
                None | Some("8") => othello_verify::<8>(n),
                Some("6") => othello_verify::<6>(n),
                other => panic!("unsupported Othello board size: {other:?}"),
            }
        }
        "bench_observer" => {
            let iters: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);
            let kinds = [
                ObserverKind::Stat, ObserverKind::Mlp, ObserverKind::Lstm,
                ObserverKind::LstmResidual, ObserverKind::Ctm, ObserverKind::PlasticCtm,
                ObserverKind::CmmKoopman,
            ];
            let mut results = serde_json::Map::new();
            let x = [0.25f32; OBS_X_DIM];
            for k in kinds {
                let m = if k == ObserverKind::Stat { ObserverModel166::stat() } else { ObserverModel166::synthetic(k) };
                let mut st = ObserverState166::new(0, 1, 1, &m);
                let mut acc = 0.0f32;
                let t0 = Instant::now();
                for i in 0..iters {
                    let p = step_observer(&m, &mut st, &x, i % 3);
                    acc += p.pred_gain;
                    if i % 8 == 7 { st.observe_feedback(0.05, &m); }
                }
                let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
                results.insert(k.name().to_string(), json!({
                    "params": expected_param_count(k),
                    "ns_per_tick": ns,
                    "us_per_tick": ns / 1000.0,
                    "checksum": acc,
                }));
            }
            println!("{}", json!({"schema": "origin166_observer_bench/v1", "iters": iters, "avx2_fma": crate::mcts::observer166::avx2_fma_available(), "observers": results}));
        }
        "verify_parity" => {
            let model_path = Path::new(&args[1]);
            let seq_path = Path::new(&args[2]);
            let m = ObserverModel166::load(model_path).expect("load observer");
            let seq: Value = serde_json::from_str(&std::fs::read_to_string(seq_path).unwrap()).unwrap();
            let mut out_seqs = Vec::new();
            for (si, s_item) in seq["sequences"].as_array().unwrap().iter().enumerate() {
                let mut st = ObserverState166::new(0, si as u64 + 1, si as u64 + 1, &m);
                let mut preds = Vec::new();
                for step in s_item.as_array().unwrap() {
                    let mut x = [0.0f32; OBS_X_DIM];
                    for (i, v) in step["x"].as_array().unwrap().iter().enumerate().take(OBS_X_DIM) {
                        x[i] = v.as_f64().unwrap() as f32;
                    }
                    let q_idx = step["q_id"].as_u64().unwrap() as usize;
                    let p = step_observer(&m, &mut st, &x, q_idx);
                    if let Some(fb) = step.get("feedback").and_then(Value::as_f64) {
                        st.observe_feedback(fb as f32, &m);
                    }
                    preds.push(p);
                }
                out_seqs.push(preds);
            }
            println!("{}", json!({"kind": m.kind.name(), "sequences": out_seqs}));
        }
        "counterfactual" => {
            let lane = args[1].as_str();
            let n_roots: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let ex = match lane { "tictactoe" => Some("minimax"), "othello6" => Some("alphabeta"), "gravity_connect4" => Some("pons"), _ => None };
            dispatch_lane!(lane, run_counterfactual_lane, n_roots, seed, ex);
        }
        "selfplay_data" => {
            let lane = args[1].as_str();
            let n_games: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let ctrl = ControllerMode166::parse(&args[4]).unwrap();
            let obs = load_obs(&args[5], &args[6]);
            let gpu = BatchedGpuEval::spawn(lane, &args[7], seed).expect("gpu spawn");
            let budget_us: u64 = args[8].parse().unwrap();
            let max_plies_override: Option<usize> = args.get(9).and_then(|s| s.parse().ok());
            dispatch_lane!(lane, run_selfplay_lane, n_games, seed, ctrl, &obs, &gpu, budget_us, max_plies_override);
        }
        "arena" | "arena170" => {
            let lane = args[1].as_str();
            let n_pairs: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let budget_us: u64 = args[4].parse().unwrap();
            let a_ctrl = ControllerMode166::parse(&args[5]).unwrap();
            let a_obs = load_obs(&args[6], &args[7]);
            let a_gpu = BatchedGpuEval::spawn(lane, &args[8], seed).expect("gpu a");
            let b_ctrl = ControllerMode166::parse(&args[9]).unwrap();
            let b_obs = load_obs(&args[10], &args[11]);
            let b_gpu = BatchedGpuEval::spawn(lane, &args[12], seed ^ 0x777).expect("gpu b");
            let flag = args.get(13).map(String::as_str).unwrap_or("");
            let sel_tr = flag == "transfer" || flag == "transfer_hard";
            let hard_budget = args[0] == "arena170" || flag == "hard" || flag == "transfer_hard"
                || args.get(14).map(String::as_str) == Some("hard");
            dispatch_lane!(lane, run_arena_lane, n_pairs, seed, budget_us, a_ctrl, &a_obs, &a_gpu, b_ctrl, &b_obs, &b_gpu, sel_tr, hard_budget);
        }
        "bench_gpu_wire170" => {
            let lane = args[1].as_str();
            let n_warmup: usize = args[2].parse().unwrap();
            let n_meas: usize = args[3].parse().unwrap();
            let seed: u64 = args[4].parse().unwrap();
            let cmd_spec = args[5].as_str();
            dispatch_lane!(lane, bench_gpu_wire170_lane, n_warmup, n_meas, seed, cmd_spec);
        }
        "counterfactual_fork170" => {
            let lane = args[1].as_str();
            let n_roots: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let gpu_cmd = args.get(4).map(String::as_str).unwrap_or("none");
            dispatch_lane!(lane, run_counterfactual_fork170_lane, n_roots, seed, gpu_cmd);
        }
        "arena_rapfi170" | "arena_rapfi172" => {
            let n_pairs: usize = args[1].parse().unwrap();
            let seed: u64 = args[2].parse().unwrap();
            let budget_us: u64 = args[3].parse().unwrap();
            let a_ctrl = ControllerMode166::parse(&args[4]).unwrap();
            let a_obs = load_obs(&args[5], &args[6]);
            let b_ctrl = ControllerMode166::parse(&args[7]).unwrap();
            let b_obs = load_obs(&args[8], &args[9]);
            let rapfi_exe = args[10].as_str();
            let rapfi_weight = args[11].as_str();
            let opening_mode = args.get(12).map(String::as_str).unwrap_or("freestyle");
            run_arena_rapfi_mode(
                n_pairs, seed, budget_us, a_ctrl, &a_obs, b_ctrl, &b_obs, rapfi_exe, rapfi_weight, opening_mode,
            );
        }
        "exact_regret" => {
            let lane = args[1].as_str();
            let n_pos: usize = args[2].parse().unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let budget_us: u64 = args[4].parse().unwrap();
            let ctrl = ControllerMode166::parse(&args[5]).unwrap();
            let obs = load_obs(&args[6], &args[7]);
            let gpu = BatchedGpuEval::spawn(lane, &args[8], seed).expect("gpu");
            let hard_budget = args.get(9).map(String::as_str) == Some("hard");
            match lane {
                "othello6" => eval_exact_regret_othello6(n_pos, seed, budget_us, ctrl, &obs, &gpu, hard_budget),
                "tictactoe" => eval_exact_regret_ttt(n_pos, seed, budget_us, ctrl, &obs, &gpu, hard_budget),
                other => panic!("exact_regret supports othello6/tictactoe, got {other}"),
            }
        }
        "parity_move" => {
            // Origin174 C04: single-move deterministic trace parity entrypoint calling the exact
            // shared `run_coevol_search_ex_vclock` kernel with VirtualClock174.
            let lane = args[1].as_str();
            let ctrl = ControllerMode166::parse(&args[2]).unwrap();
            let seed: u64 = args[3].parse().unwrap();
            let budget_us: u64 = args[4].parse().unwrap();
            let max_blocks: u32 = args[5].parse().unwrap();
            let step_ns: u64 = args[6].parse().unwrap();
            let ply: u16 = args[7].parse().unwrap();
            let moves_csv = args.get(8).map(String::as_str).unwrap_or("");
            let gpu_spec = args.get(9).map(String::as_str).unwrap_or("none");
            let obs_path = args.get(10).map(String::as_str).unwrap_or("stat");
            let obs = if obs_path == "stat" || obs_path.is_empty() {
                ObserverModel166::stat()
            } else {
                ObserverModel166::load(Path::new(obs_path)).expect("load observer")
            };
            let gpu = BatchedGpuEval::spawn(lane, gpu_spec, seed).expect("spawn gpu");
            let vc = VirtualClock174 { max_blocks, step_ns };
            fn run_one_parity<G: GameState>(
                lane: &str,
                init_st: G,
                ctrl: ControllerMode166,
                obs: &ObserverModel166,
                gpu: &BatchedGpuEval,
                seed: u64,
                budget_us: u64,
                vc: VirtualClock174,
                ply: u16,
                moves_csv: &str,
            ) {
                let mut obs_st = ObserverState166::new(0, 0, 0, obs);
                let run_single = |seg: &str, qid: u64, obs_state: &mut ObserverState166| -> Value {
                    let mut st = init_st.clone();
                    let seg_t = seg.trim();
                    let mut step_count = 0u16;
                    if !seg_t.is_empty() && seg_t != "-" {
                        for tok in seg_t.split(',') {
                            let t = tok.trim();
                            if t.is_empty() { continue; }
                            let idx: usize = t.parse().expect("move idx");
                            let mv = st.idx_to_move(idx).expect("legal move idx");
                            st = st.apply_move(mv);
                            step_count = step_count.saturating_add(1);
                        }
                    }
                    let eff_ply = if ply > 0 { ply } else { st.model_ply169().unwrap_or(step_count) };
                    let r = run_coevol_search_ex_vclock(
                        &st, eff_ply, budget_us, ctrl, obs, obs_state, gpu, qid, seed, false, true, Some(vc),
                    );
                    json!({
                        "lane": lane,
                        "controller_mode": ctrl.name(),
                        "move": r.chosen_idx,
                        "blocks": r.blocks,
                        "sims_total": r.sims_total,
                        "focus_blocks": r.focus_blocks,
                        "gpu_blocks": r.gpu_blocks,
                        "early_stopped": r.early_stopped,
                        "root_value": r.root_value,
                        "visit_probs": r.visit_probs,
                        "fpu_reduction": if is_prod_ctrl174(ctrl) { fpu_for_cardinality173(st.legal_move_count()) } else { 0.0 },
                    })
                };
                if moves_csv.contains(';') {
                    let mut out = Vec::new();
                    for (qi, seg) in moves_csv.split(';').enumerate() {
                        out.push(run_single(seg, (qi as u64) + 1, &mut obs_st));
                    }
                    println!("{}", Value::Array(out));
                } else {
                    println!("{}", run_single(moves_csv, 1, &mut obs_st));
                }
            }
            dispatch_lane!(lane, run_one_parity, ctrl, &obs, &gpu, seed, budget_us, vc, ply, moves_csv);
        }
        other => panic!("unknown --coevol166 subcommand: {other}"),
    }
}

pub(crate) fn sha256_file_hex174(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let dig = hmac_sha256::Hash::hash(&bytes);
    let mut s = String::with_capacity(64);
    for b in dig {
        s.push_str(&format!("{:02x}", b));
    }
    Ok(s)
}

pub(crate) struct ServerSearchOutcome174 {
    pub(crate) chosen_idx: usize,
    pub(crate) stats: SearchRunStats166,
    pub(crate) search_path: &'static str,
    pub(crate) controller_mode: &'static str,
    pub(crate) evaluator_loaded: bool,
    pub(crate) evaluator_kind: String,
    pub(crate) evaluator_sha256: Option<String>,
    pub(crate) weights_digest: u64,
    pub(crate) observer_kind: &'static str,
    pub(crate) observer_sha256: Option<String>,
    pub(crate) fpu_reduction: f32,
}

pub(crate) struct ServerProdRuntime174 {
    gpu_by_lane: std::collections::HashMap<String, (String, BatchedGpuEval, Option<String>)>,
    rapfi: Option<(String, String, Arc<SharedRapfiEval170>, String)>,
    obs_model: ObserverModel166,
    obs_path: Option<String>,
    obs_sha256: Option<String>,
    obs_state: ObserverState166,
    require_evaluator: bool,
    query_seq: u64,
}

impl ServerProdRuntime174 {
    pub(crate) fn new() -> Self {
        let obs_model = ObserverModel166::stat();
        let obs_state = ObserverState166::new(0, 0, 0, &obs_model);
        let req_ev = std::env::var("QUARTZ174_REQUIRE_EVALUATOR").ok().as_deref() == Some("1");
        Self {
            gpu_by_lane: std::collections::HashMap::new(),
            rapfi: None,
            obs_model,
            obs_path: None,
            obs_sha256: None,
            obs_state,
            require_evaluator: req_ev,
            query_seq: 1,
        }
    }

    pub(crate) fn configure(
        &mut self,
        lane: Option<&str>,
        gpu_spec: Option<&str>,
        evaluator_path: Option<&str>,
        rapfi_exe: Option<&str>,
        rapfi_weight: Option<&str>,
        observer_path: Option<&str>,
        require_evaluator: Option<bool>,
        clear_cache: bool,
    ) -> Result<Value, String> {
        if let Some(req) = require_evaluator {
            self.require_evaluator = req;
        }
        if let Some(op) = observer_path {
            if op == "stat" || op.is_empty() {
                self.obs_model = ObserverModel166::stat();
                self.obs_path = None;
                self.obs_sha256 = None;
            } else {
                let p = Path::new(op);
                let sha = sha256_file_hex174(p)?;
                let m = ObserverModel166::load(p).map_err(|e| format!("load observer {}: {}", op, e))?;
                self.obs_model = m;
                self.obs_path = Some(op.to_string());
                self.obs_sha256 = Some(sha);
            }
            self.obs_state = ObserverState166::new(0, 0, 0, &self.obs_model);
        }

        let mut ev_sha: Option<String> = None;
        let mut wdig: u64 = 0;

        if let (Some(l), Some(spec)) = (lane, gpu_spec) {
            if spec == "none" || spec.is_empty() {
                self.gpu_by_lane.remove(l);
            } else {
                let g = BatchedGpuEval::spawn(l, spec, 174)?;
                let file_sha = match evaluator_path {
                    Some(ep) if !ep.is_empty() => Some(sha256_file_hex174(Path::new(ep))?),
                    _ => g.weights_sha256.clone(),
                };
                if let (Some(ref fsha), Some(ref hsha)) = (&file_sha, &g.weights_sha256) {
                    if fsha != hsha {
                        return Err(format!(
                            "evaluator weight SHA mismatch: file={} != worker_hello={}",
                            fsha, hsha
                        ));
                    }
                }
                ev_sha = file_sha.clone();
                wdig = g.weights_digest;
                self.gpu_by_lane.insert(l.to_string(), (spec.to_string(), g, file_sha));
            }
        }

        if let (Some(exe), Some(wt)) = (rapfi_exe, rapfi_weight) {
            let wsha = sha256_file_hex174(Path::new(wt))?;
            let (br, _boot_ns) = RapfiBridge170::open(exe, wt)?;
            let shared = Arc::new(SharedRapfiEval170(Mutex::new(br)));
            ev_sha = Some(wsha.clone());
            self.rapfi = Some((exe.to_string(), wt.to_string(), shared, wsha));
        }

        if clear_cache {
            for (_, g, _) in self.gpu_by_lane.values() {
                g.clear_cache();
            }
            if let Some((_, _, ref r, _)) = self.rapfi {
                let _ = r.0.lock().reset();
            }
            // v1.2 C9: the thread-local pool of recycled TT buckets is kept. Pooled buckets carry no search
            // state (TtBucket::drop resets every occupied slot and the arena), so clearing it only made the
            // next search re-allocate and re-fill every bucket; `clear_tt_pool: true` releases it.
            self.obs_state = ObserverState166::new(0, 0, 0, &self.obs_model);
            self.query_seq = 1;
        }

        Ok(json!({
            "configured": true,
            "lane": lane,
            "evaluator_sha256": ev_sha,
            "weights_digest": wdig,
            "observer_kind": self.obs_model.kind.name(),
            "observer_sha256": self.obs_sha256,
            "require_evaluator": self.require_evaluator,
            "tt_reuse_enabled": std::env::var("QUARTZ163_TT_REUSE").ok().as_deref() != Some("0"),
        }))
    }

    pub(crate) fn resolve_lane_key(&self, exact: &'static str, fallback: &'static str) -> &'static str {
        if self.gpu_by_lane.contains_key(exact) {
            exact
        } else {
            fallback
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_server_move<G: GameState>(
        &mut self,
        lane: &str,
        state: &G,
        ply: u16,
        budget_us: u64,
        ctrl_mode: ControllerMode166,
        hard_budget: bool,
        seed: u64,
        vclock: Option<VirtualClock174>,
        req_require_eval: Option<bool>,
        requested_eval_kind: Option<&str>,
        work_deadline_mono_ns: Option<u64>,
        allow_proof_response: bool,
    ) -> Result<ServerSearchOutcome174, (&'static str, String)> {
        let need_eval = req_require_eval.unwrap_or(self.require_evaluator)
            || matches!(requested_eval_kind, Some("gpu" | "nn" | "rapfi"));

        let qid = self.query_seq;
        self.query_seq = self.query_seq.wrapping_add(1);

        let fpu = if is_prod_ctrl174(ctrl_mode) {
            fpu_for_cardinality173(state.legal_move_count())
        } else {
            0.0
        };

        if let Some((_, gpu, sha_opt)) = self.gpu_by_lane.get(lane) {
            let stats = run_coevol_search_ex_vclock_deadline(
                state,
                ply,
                budget_us,
                ctrl_mode,
                &self.obs_model,
                &mut self.obs_state,
                gpu,
                qid,
                seed,
                false,
                hard_budget,
                vclock,
                work_deadline_mono_ns,
                need_eval,
                allow_proof_response,
            )?;
            return Ok(ServerSearchOutcome174 {
                chosen_idx: stats.chosen_idx,
                stats,
                search_path: "coevol166::run_coevol_search_ex",
                controller_mode: ctrl_mode.name(),
                evaluator_loaded: true,
                evaluator_kind: "gpu_socket_batched".to_string(),
                evaluator_sha256: sha_opt.clone(),
                weights_digest: gpu.weights_digest,
                observer_kind: self.obs_model.kind.name(),
                observer_sha256: self.obs_sha256.clone(),
                fpu_reduction: fpu,
            });
        }

        if need_eval {
            return Err((
                "evaluator_not_loaded",
                format!(
                    "production evaluator required for lane='{}' controller_mode='{}', but none loaded (configure via cmd='configure_prod')",
                    lane,
                    ctrl_mode.name()
                ),
            ));
        }

        let cpu_only = BatchedGpuEval::new_cpu_only(lane, seed);
        let stats = run_coevol_search_ex_vclock_deadline(
            state,
            ply,
            budget_us,
            ctrl_mode,
            &self.obs_model,
            &mut self.obs_state,
            &cpu_only,
            qid,
            seed,
            false,
            hard_budget,
            vclock,
            work_deadline_mono_ns,
            false,
            allow_proof_response,
        )?;
        Ok(ServerSearchOutcome174 {
            chosen_idx: stats.chosen_idx,
            stats,
            search_path: "coevol166::run_coevol_search_ex",
            controller_mode: ctrl_mode.name(),
            evaluator_loaded: false,
            evaluator_kind: "none_seeded_rollout".to_string(),
            evaluator_sha256: None,
            weights_digest: 0,
            observer_kind: self.obs_model.kind.name(),
            observer_sha256: self.obs_sha256.clone(),
            fpu_reduction: fpu,
        })
    }

    pub(crate) fn run_server_rapfi_move(
        &mut self,
        state: &Gomoku15,
        budget_us: u64,
        ctrl_mode: ControllerMode166,
    ) -> Result<ServerSearchOutcome174, (&'static str, String)> {
        let Some((_, _, ref eval_arc, ref wsha)) = self.rapfi else {
            return Err((
                "evaluator_not_loaded",
                "rapfi evaluator requested but not loaded (configure via cmd='configure_prod')".to_string(),
            ));
        };
        let qid = self.query_seq;
        self.query_seq = self.query_seq.wrapping_add(1);
        let fpu = if is_prod_ctrl174(ctrl_mode) {
            fpu_for_cardinality173(state.legal_move_count())
        } else {
            0.0
        };
        let stats = run_rapfi_search170(
            state,
            budget_us,
            ctrl_mode,
            &self.obs_model,
            &mut self.obs_state,
            eval_arc,
            qid,
        );
        Ok(ServerSearchOutcome174 {
            chosen_idx: stats.chosen_idx,
            stats,
            search_path: "coevol166::run_rapfi_search170",
            controller_mode: ctrl_mode.name(),
            evaluator_loaded: true,
            evaluator_kind: "rapfi_nnue_quartz_eval".to_string(),
            evaluator_sha256: Some(wsha.clone()),
            weights_digest: 0,
            observer_kind: self.obs_model.kind.name(),
            observer_sha256: self.obs_sha256.clone(),
            fpu_reduction: fpu,
        })
    }

    pub(crate) fn has_rapfi(&self) -> bool {
        self.rapfi.is_some()
    }
}

pub(crate) fn sample_openings_json174(lane: &str, n_pairs: usize, seed: u64) -> Result<Value, String> {
    if n_pairs == 0 || n_pairs > 2048 {
        return Err(format!("n_pairs={} out of range 1..=2048", n_pairs));
    }
    if lane == "gomoku15_freestyle_fair" {
        let book = generate_fair_opening_book_15(
            GomokuVariant::Freestyle,
            &FairOpeningConfig::default_15(),
            n_pairs,
            seed,
        )
        .map_err(|e| format!("fair opening book failed: {}", e))?;
        let openings: Vec<Value> = book
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let mvs: Vec<u64> = item.moves.iter().map(|&m| m as u64).collect();
                json!({
                    "pair_id": i,
                    "moves": mvs,
                    "open_plies": item.moves.len(),
                    "next_player": item.state.current_player(),
                    "opening_hash": format!("{:016x}", item.state.tt_hash()),
                })
            })
            .collect();
        return Ok(json!({"lane": lane, "seed": seed, "n_pairs": n_pairs, "openings": openings}));
    }
    if lane == "chess" {
        let mut rng = Rng64::new(seed);
        let mut openings = Vec::with_capacity(n_pairs);
        for pair in 0..n_pairs {
            let mut st = Chess::standard();
            let mut ucis = Vec::with_capacity(2);
            for _ in 0..2 {
                if st.is_terminal() { break; }
                let leg = st.legal_moves();
                if leg.is_empty() { break; }
                let mv = leg[rng.next_usize(leg.len())];
                ucis.push(mv.to_uci());
                st = st.apply_move(mv);
            }
            openings.push(json!({
                "pair_id": pair,
                "moves": ucis,
                "open_plies": ucis.len(),
                "next_player": st.current_player(),
                "opening_hash": format!("{:016x}", st.tt_hash()),
            }));
        }
        return Ok(json!({"lane": lane, "seed": seed, "n_pairs": n_pairs, "openings": openings}));
    }

    fn sample_idx_openings<G: GameState>(
        lane: &str,
        initial: G,
        open_plies: usize,
        n_pairs: usize,
        seed: u64,
    ) -> Value {
        let mut rng = Rng64::new(seed);
        let mut openings = Vec::with_capacity(n_pairs);
        for pair in 0..n_pairs {
            let mut st = initial.clone();
            let mut mvs = Vec::with_capacity(open_plies);
            for _ in 0..open_plies {
                if st.is_terminal() { break; }
                let leg = st.legal_moves();
                if leg.is_empty() { break; }
                let mv = leg[rng.next_usize(leg.len())];
                mvs.push(st.move_to_idx(mv) as u64);
                st = st.apply_move(mv);
            }
            openings.push(json!({
                "pair_id": pair,
                "moves": mvs,
                "open_plies": mvs.len(),
                "next_player": st.current_player(),
                "opening_hash": format!("{:016x}", st.tt_hash()),
            }));
        }
        json!({"lane": lane, "seed": seed, "n_pairs": n_pairs, "openings": openings})
    }

    let val = match lane {
        "tictactoe" => sample_idx_openings(lane, TicTacToe::initial(), 1, n_pairs, seed),
        "othello6" => sample_idx_openings(lane, Othello6::initial(), 2, n_pairs, seed),
        "othello8" => sample_idx_openings(lane, Othello8::initial(), 2, n_pairs, seed),
        "gravity_connect4" => sample_idx_openings(lane, Gravity::initial(), 2, n_pairs, seed),
        "hex5" => sample_idx_openings(lane, Hex::initial(), 2, n_pairs, seed),
        "gomoku7" => sample_idx_openings(lane, Gomoku::new_with_win(7, 4), 2, n_pairs, seed),
        "gomoku15_omok" => sample_idx_openings(lane, Gomoku15::new(GomokuVariant::Omok), 2, n_pairs, seed),
        "gomoku15_freestyle" => sample_idx_openings(lane, Gomoku15::freestyle(), 2, n_pairs, seed),
        "go9_cn" => sample_idx_openings(lane, Go::new_with_options(9, 7.5, GoRuleset::Chinese, GoRuleset::Chinese.scoring(), false), 2, n_pairs, seed),
        _ => return Err(format!("unknown lane for sample_openings: {}", lane)),
    };
    Ok(val)
}

#[cfg(test)]
mod regression167 {
    use super::*;

    #[test]
    fn counterfactual_queries_isolated_and_commit_chosen_action() {
        let model = ObserverModel166::synthetic(ObserverKind::Lstm);
        let mut initial = ObserverState166::new(1, 2, 3, &model);
        let x = [0.1; OBS_X_DIM];
        step_observer(&model, &mut initial, &x, 2);
        for (q, action) in [ComputeAction166::CpuFastBlock, ComputeAction166::FocusTop2Block,
            ComputeAction166::GpuEval].into_iter().enumerate() {
            let mut expected = initial.clone();
            let pred = step_observer(&model, &mut expected, &x, q);
            let mut state = initial.clone();
            let (mut candidates, preds) = predict_candidates(&model, &state, &x);
            assert_eq!(preds[q].mean_rel_gap_delta, pred.mean_rel_gap_delta);
            assert!(commit_candidate(&mut state, &mut candidates, action));
            assert_eq!(state.event_seq, initial.event_seq + 1);
            assert_eq!(state.h, expected.h);
            assert_eq!(state.c, expected.c);
            state.observe_feedback(pred.mean_rel_gap_delta, &model);
            assert_eq!(state.residual_ema, 0.0);
        }
    }

    #[test]
    fn event_driven_tv_nonzero_and_no_duplicate_feedback() {
        let s = TicTacToe::initial();
        let eval = Arc::new(CacheBackedEval { lane_id: lane_id_of("tictactoe"), pipe: None,
            fallback: ShortRollout { max_depth: 10, draw_value: 0.0, seed: Some(167) },
            calls: AtomicU64::new(0) });
        let engine = MctsEngine::new(s.clone(), eval.clone(), MctsConfig::evaluation(1.4));
        let mut positive = 0;
        for k in 1..=20 {
            let before = snapshot_root(&engine, &s);
            let depth = run_block(&engine, &s, eval.as_ref(), 16, None);
            let after = snapshot_root(&engine, &s);
            let x = build_telemetry_vec(&after, Some(&before), 0.0, 0, k, 0.0, 0.0, 0.0, depth);
            positive += usize::from(x[8] > 0.0);
            assert!(x[13] > 0.0);
        }
        assert!(positive > 6);
        let ctrl = ControllerState166::new(ControllerMode166::EventDrivenBlock, 100000, 1);
        assert!(!ctrl.should_invoke_observer(0.0, 0.0, false, 3));
        assert!(ctrl.should_invoke_observer(0.0, 0.0, false, 4));
        let model = ObserverModel166::stat();
        let mut state = ObserverState166::new(0, 0, s.tt_hash(), &model);
        step_observer(&model, &mut state, &[0.1; OBS_X_DIM], 1);
        state.observe_feedback(0.4, &model);
        let once = state.residual_ema;
        state.observe_feedback(0.9, &model);
        assert_eq!(once, state.residual_ema);
    }

    #[test]
    fn joseph_rls_psd_f32_ill_conditioned_and_forced_move_short_circuit() {
        const D: usize = super::super::observer166::OBS_PHI_DIM;
        let model = ObserverModel166::synthetic(ObserverKind::LstmResidual);
        let mut state = ObserverState166::new(0, 0, 0, &model);
        // Diagonal spectrum spans eight decades. Sylvester's criterion via
        // Cholesky tests strict positive definiteness of the *stored f32* P.
        for i in 0..D { state.ridge_p[i * D + i] = 10f32.powf(-8.0 * i as f32 / (D - 1) as f32); }
        let mut rng = Rng64::new(167);
        for _ in 0..10000 {
            let phi = std::array::from_fn(|_| (rng.next_usize(2001) as f32 - 1000.) / 1000.);
            state.ridge_update(&phi, 0.125);
            let mut l = [[0.0f64; D]; D];
            for i in 0..D {
                for j in 0..=i {
                    let p = state.ridge_p[i * D + j];
                    assert_eq!(p, state.ridge_p[j * D + i]);
                    let residual = f64::from(p) - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
                    if i == j {
                        assert!(residual > 0.0);
                        l[i][j] = residual.sqrt();
                    } else { l[i][j] = residual / l[j][j]; }
                }
            }
        }
        let mut s = TicTacToe::initial();
        for action in [0, 1, 2, 4, 3, 5, 7, 6] { s.apply_move_in_place_no_undo(action); }
        assert_eq!(s.legal_moves(), [8]);
        let gpu = BatchedGpuEval::new_cpu_only("tictactoe", 167);
        let mut times = Vec::new();
        for _ in 0..100 {
            let start = Instant::now();
            let stats = run_coevol_search(&s, 8, 8000, ControllerMode166::EventDrivenBlock,
                &model, &mut state, &gpu, 1, 2, false);
            times.push(start.elapsed().as_nanos());
            assert_eq!((stats.chosen_idx, stats.observer_ns, stats.gpu_blocks, stats.blocks), (8, 0, 0, 0));
        }
        times.sort_unstable();
        assert!(times[50] < 5000, "median {} ns", times[50]);
    }
}

#[cfg(test)]
mod cache_tests169 {
    use super::*;
    #[test]
    fn full_identity() {
        let x = input_bytes169(&[0.1], 1, 2, &[0, 1]);
        assert_ne!(x, input_bytes169(&[0.2], 1, 2, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 2, 2, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 1, 3, &[0, 1]));
        assert_ne!(x, input_bytes169(&[0.1], 1, 2, &[1, 0]));
    }

    fn check<G: GameState>(lane: &str, mut s: G, n: usize) {
        for ply in 0..n {
            assert_eq!(s.model_ply169(), Some(ply as u16), "{}", lane);
            if s.is_terminal() { break; }
            let m = s.legal_moves();
            let before = s.current_player();
            s = s.apply_move(m[(ply * 17 + 1) % m.len()]);
            assert_eq!(s.current_player(), -before);
        }
    }

    #[test]
    fn ply_and_perspective() {
        for lane in ["tictactoe", "othello6", "othello8", "gravity_connect4", "hex5",
                     "chess", "gomoku7", "gomoku15_omok", "go9_cn"] {
            dispatch_lane!(lane, check, 96);
        }
        let g = Go::new_with_rules(9, 7.5, GoRuleset::Chinese);
        let pass = g.idx_to_move(81).unwrap();
        assert_eq!(g.apply_move(pass).model_ply169(), Some(1));
    }
}

#[cfg(test)]
mod pipe_tests169 {
    use super::*;

    #[derive(Default)]
    struct Sink(Vec<u8>, usize);
    impl Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.extend_from_slice(b);
            self.1 += 1;
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    #[test]
    fn same_bytes_one_write() {
        let item = json!({"planes": vec![0.125; 3825], "legal": (0..225).collect::<Vec<i32>>()});
        let req = json!({"cmd":"eval_batch", "items": vec![item;12]});
        let (mut a,mut b) = (Sink::default(),Sink::default());
        writeln!(a, "{}", req).unwrap();
        write_request169(&mut b, &req).unwrap();
        println!("169 writer calls {} -> {}, bytes {}", a.1, b.1, b.0.len());
        assert_eq!(a.0,b.0);
        assert_eq!(b.1,1);
        assert!(a.1>b.1);
    }
}

#[cfg(test)]
mod origin170_tests {
    use super::*;

    #[test]
    fn binary_request_and_response_frame_roundtrip_and_length_reject() {
        let planes = vec![0.125f32, -0.5, f32::from_bits(0x3e80_0001), 1.0];
        let legal = vec![224usize, 0, 112, 5]; // deliberately unsorted legal order
        let mut req_buf = Vec::new();
        encode_bin_request170(
            &mut req_buf,
            8,
            0x1122_3344_5566_7788,
            &[BinReqItem170 { player: -1, ply: 17, n_actions: 225, legal: &legal, planes: &planes }],
        );
        assert_eq!(&req_buf[0..8], BIN_REQ_MAGIC170);
        assert_eq!(u32::from_le_bytes(req_buf[8..12].try_into().unwrap()) as usize, req_buf.len());
        assert_eq!(req_buf[12], 1);
        assert_eq!(req_buf[13], 8);
        assert_eq!(u16::from_le_bytes(req_buf[14..16].try_into().unwrap()), 1);
        // Verify preserved legal order and IEEE-754 float bits
        let mut off = 40;
        for &expected_a in &legal {
            assert_eq!(u32::from_le_bytes(req_buf[off..off + 4].try_into().unwrap()) as usize, expected_a);
            off += 4;
        }
        for &expected_f in &planes {
            assert_eq!(u32::from_le_bytes(req_buf[off..off + 4].try_into().unwrap()), expected_f.to_bits());
            off += 4;
        }
        assert_eq!(off, req_buf.len());

        // Construct valid packed binary response with 20-byte timing trailer
        let probs = [0.4f32, 0.3, 0.2, 0.1];
        let total = 24 + 8 + 4 * probs.len() + 20;
        let mut resp_buf = Vec::with_capacity(total);
        resp_buf.extend_from_slice(BIN_RESP_MAGIC170);
        resp_buf.extend_from_slice(&(total as u32).to_le_bytes());
        resp_buf.extend_from_slice(&1u16.to_le_bytes()); // status & 1 => timing trailer
        resp_buf.extend_from_slice(&1u16.to_le_bytes());
        resp_buf.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        resp_buf.extend_from_slice(&(probs.len() as u32).to_le_bytes());
        resp_buf.extend_from_slice(&0.375f32.to_bits().to_le_bytes());
        for p in probs { resp_buf.extend_from_slice(&p.to_bits().to_le_bytes()); }
        for t in [10u32, 20, 30, 40, 50] { resp_buf.extend_from_slice(&t.to_le_bytes()); }
        let parsed = read_bin_response170(&mut &resp_buf[..]).expect("valid response");
        assert_eq!(parsed.weights_digest, 0x1122_3344_5566_7788);
        assert_eq!(parsed.items.len(), 1);
        assert_eq!(parsed.items[0].0, 0.375f32);
        assert_eq!(parsed.items[0].1, probs);
        assert_eq!(parsed.worker_timings_ns, [10, 20, 30, 40, 50]);

        // Truncated response must fail strictly
        assert!(read_bin_response170(&mut &resp_buf[..resp_buf.len() - 4]).is_err());
        // Bad magic must fail strictly
        let mut bad = resp_buf.clone();
        bad[0] = b'X';
        assert!(read_bin_response170(&mut &bad[..]).is_err());
    }

    #[test]
    fn hard_budget_search_respects_deadline_on_tictactoe() {
        let s = TicTacToe::initial();
        let model = ObserverModel166::stat();
        let mut st = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("tictactoe", 170);
        // 1. Tight 50us budget must run mandatory block 0 and report overrun honestly without hiding it.
        let tight = run_coevol_search_ex(&s, 0, 50, ControllerMode166::FixedV5Eb, &model, &mut st, &gpu, 1, 170, false, true);
        assert_eq!(tight.blocks, 1);
        assert_eq!(tight.deadline_miss, tight.total_wall_ns > 50_000);
        // 2. Reasonable 20ms hard budget (immune to parallel cargo-test CPU preemption) stops cleanly within deadline.
        let r = run_coevol_search_ex(&s, 0, 20_000, ControllerMode166::FixedV5Eb, &model, &mut st, &gpu, 2, 171, false, true);
        assert!(r.blocks >= 1);
        assert!(!r.mandatory_block0_overrun, "block0 took {} ns", r.block0_ns);
        assert!(!r.deadline_miss, "expected <= 20ms, got {} ns", r.total_wall_ns);
    }

    #[test]
    fn budget_alloc_hard_budget_never_early_stops_on_connect4() {
        let s = Gravity::initial();
        let model = ObserverModel166::synthetic(ObserverKind::PlasticCtm);
        let mut st = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("gravity_connect4", 171);
        let r = run_coevol_search_ex(&s, 0, 20_000, ControllerMode166::BudgetAlloc, &model, &mut st, &gpu, 1, 171, false, true);
        assert!(!r.early_stopped, "BudgetAlloc must never early-stop under HardBudget");
        assert!(r.blocks >= 4, "expected mature multi-block search, got {}", r.blocks);
        assert!(r.focus_blocks * 3 <= r.blocks + 1);
        assert!(!r.deadline_miss, "expected <= 20ms, got {} ns", r.total_wall_ns);
    }

    #[test]
    fn budget_alloc_gpu_hard_budget_never_early_stops_on_connect4() {
        let s = Gravity::initial();
        let model = ObserverModel166::synthetic(ObserverKind::PlasticCtm);
        let mut st = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("gravity_connect4", 172);
        let r = run_coevol_search_ex(&s, 0, 20_000, ControllerMode166::BudgetAllocGpu, &model, &mut st, &gpu, 1, 172, false, true);
        assert!(!r.early_stopped, "BudgetAllocGpu must never early-stop under HardBudget");
        assert!(r.blocks >= 4, "expected mature multi-block search, got {}", r.blocks);
        assert!(r.focus_blocks * 3 <= r.blocks + 1);
        assert!(!r.deadline_miss, "expected <= 20ms, got {} ns", r.total_wall_ns);
    }

    #[test]
    fn proof_scope_and_absolute_work_deadline() {
        let g = Gomoku15::from_opening_moves(GomokuVariant::Freestyle, &[109, 110, 0, 111, 2, 112, 4, 113]).unwrap();
        let expired = TacticalClock {
            work_deadline_mono_ns: Some(0),
            ..TacticalClock::wall(Instant::now(), u64::MAX, true)
        };
        assert!(expired.global_stop(0));
        assert!(certified_defense(&g, expired).is_none());
        let virtual_clock = TacticalClock { virtual_mode: true, ..expired };
        assert_eq!(certified_defense(&g, virtual_clock).unwrap().chosen_idx, 114);
        let model = ObserverModel166::stat();
        let mut state = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("gomoku15", 173);
        let vc = VirtualClock174 { step_ns: 500_000, max_blocks: 2 };
        let legacy = run_coevol_search_ex_vclock(
            &g, 8, 8_000, ControllerMode166::QuartzProd, &model,
            &mut state, &gpu, 1, 173, false, true, Some(vc));
        assert!(legacy.root_value.is_some() && legacy.blocks > 0);
        assert_eq!(legacy.chosen_idx, 114);
        let only = run_coevol_search_ex_vclock_deadline(
            &g, 8, 8_000, ControllerMode166::QuartzProd, &model,
            &mut state, &gpu, 2, 173, false, true, Some(vc), None, false, true).unwrap();
        assert!(only.root_value.is_none() && only.blocks == 0);
        assert_eq!(only.chosen_idx, 114);
        let timed_out = run_coevol_search_ex_vclock_deadline(
            &g, 8, 8_000, ControllerMode166::QuartzProd, &model,
            &mut state, &gpu, 3, 173, false, true, None, Some(0), false, true).unwrap();
        assert!(timed_out.root_value.is_some() && timed_out.blocks > 0);
    }

    #[test]
    fn tactical_virtual_clock_is_independent_of_both_wall_limits() {
        let stale = Instant::now() - std::time::Duration::from_millis(20);
        let wall = TacticalClock::wall(stale, 8_000_000, true);
        assert_eq!(wall.reason(stale, SIEVE_GUARD_NS), Some("request_guard"));
        assert_eq!(TacticalClock::wall(stale, 8_000_000, false).reason(stale, 0), Some("local_cap"));
        let virtual_clock = TacticalClock { virtual_mode: true, ..wall };
        assert_eq!(virtual_clock.reason(stale, SIEVE_GUARD_NS), None);
        let mut g = Gomoku15::new(GomokuVariant::Freestyle);
        for mv in [109, 110, 0, 111, 2, 112, 4, 113] { g.apply_move_in_place_no_undo(mv); }
        let ev: Arc<dyn Evaluator<Gomoku15>> = Arc::new(ShortRollout { max_depth: 4, draw_value: 0., seed: Some(173) });
        let engine = MctsEngine::new(g.clone(), ev.clone(), MctsConfig::evaluation(1.4));
        run_block(&engine, &g, ev.as_ref(), 4, None);
        let mut reason = "";
        assert_eq!(sieve_scan173(&engine, &g, wall, stale, &mut reason), None);
        assert_eq!(reason, "request_guard");
        let safe = sieve_scan173(&engine, &g, virtual_clock, stale, &mut reason).unwrap();
        assert_eq!(safe.len(), 1);
        assert_eq!(engine.root.read_edges()[safe[0]].mv, 114);
    }

    #[test]
    fn quartz_prod_hard_budget_and_game_agnostic_tactical_shield() {
        // 1. Connect4 HardBudget: never early-stops on non-forced root and respects deadline
        let s = Gravity::initial();
        let model = ObserverModel166::synthetic(ObserverKind::PlasticCtm);
        let mut st = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("gravity_connect4", 173);
        let r = run_coevol_search_ex(&s, 0, 20_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu, 1, 173, false, true);
        assert!(!r.early_stopped, "QuartzProd must never early-stop on non-forced root under HardBudget");
        assert!(r.blocks >= 4, "expected mature multi-block search, got {}", r.blocks);
        assert!(r.focus_blocks * 3 <= r.blocks + 1);
        assert!(!r.deadline_miss, "expected <= 20ms, got {} ns", r.total_wall_ns);

        // 2. Immediate 1-ply win shield on TicTacToe (X has (0,0) and (0,1); winning move is 2)
        let mut t = TicTacToe::initial();
        t.apply_move_in_place_no_undo(0);
        t.apply_move_in_place_no_undo(3);
        t.apply_move_in_place_no_undo(1);
        t.apply_move_in_place_no_undo(4);
        let gpu_t = BatchedGpuEval::new_cpu_only("tictactoe", 173);
        let rw = run_coevol_search_ex(&t, 4, 8_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu_t, 2, 173, false, true);
        assert_eq!(rw.chosen_idx, 2, "QuartzProd must take proved 1-ply immediate win");
        assert!(!rw.deadline_miss);

        // 3. Immediate 1-ply win shield on Gomoku15 (Black has 4 in a row at row 7 cols 5..8 -> wins at col 9)
        let mut g = Gomoku15::new(GomokuVariant::Freestyle);
        for k in 0..4u16 {
            g.apply_move_in_place_no_undo(7 * 15 + 5 + k);
            g.apply_move_in_place_no_undo(k);
        }
        let gpu_g = BatchedGpuEval::new_cpu_only("gomoku15_omok", 173);
        let rg = run_coevol_search_ex(&g, 8, 8_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu_g, 3, 173, false, true);
        assert!(g.is_winning_move(rg.chosen_idx as u16), "QuartzProd must take 5-in-a-row win on Gomoku15");
        assert!(!rg.deadline_miss);

        // 4. Unique 2-ply forced block on Gomoku15 (White has 4-in-a-row at row 7 cols 5..8 capped at col 4;
        //    ONLY (7, 9) blocks White's immediate 5-in-a-row out of 217 legal moves!)
        let mut gb = Gomoku15::new(GomokuVariant::Freestyle);
        gb.apply_move_in_place_no_undo(7 * 15 + 4); // Black caps left end (7, 4)
        gb.apply_move_in_place_no_undo(7 * 15 + 5); // White (7, 5)
        gb.apply_move_in_place_no_undo(0);          // Black (0, 0)
        gb.apply_move_in_place_no_undo(7 * 15 + 6); // White (7, 6)
        gb.apply_move_in_place_no_undo(2);          // Black (0, 2)
        gb.apply_move_in_place_no_undo(7 * 15 + 7); // White (7, 7)
        gb.apply_move_in_place_no_undo(4);          // Black (0, 4)
        gb.apply_move_in_place_no_undo(7 * 15 + 8); // White (7, 8) -> threatens (7, 9)!
        let rg_block = run_coevol_search_ex(&gb, 8, 8_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu_g, 4, 173, false, true);
        assert_eq!(
            rg_block.chosen_idx,
            (7 * 15 + 9) as usize,
            "QuartzProd killer-refutation sieve/veto must find unique safe block (7, 9) out of 217 legal moves under HardBudget(8ms)"
        );
        assert!(!rg_block.deadline_miss, "expected <= 8ms, got {} ns", rg_block.total_wall_ns);

        // 5. Origin173 C09 Fix R-3: Root 1-ply loss sieve tests
        // (a) Quiet Connect4 root -> sieve returns None (zero false pruning)
        let eval_c4: Arc<dyn Evaluator<Gravity>> = Arc::new(ShortRollout { max_depth: 6, draw_value: 0.0, seed: Some(173) });
        let eng_q = MctsEngine::new(Gravity::initial(), eval_c4.clone(), MctsConfig::evaluation(1.4));
        let _ = run_block(&eng_q, &Gravity::initial(), eval_c4.as_ref(), 8, None);
        assert!(sieve_root_1ply_losses173(&eng_q, &Gravity::initial(), TacticalClock::wall(Instant::now(), 8_000_000, true), false).is_none());

        // (b) Unique forced block on Gomoku15 -> sieve isolates exactly 1 safe edge (7, 9)
        let eval_g15: Arc<dyn Evaluator<Gomoku15>> = Arc::new(ShortRollout { max_depth: 4, draw_value: 0.0, seed: Some(173) });
        let eng_b = MctsEngine::new(gb.clone(), eval_g15.clone(), MctsConfig::evaluation(1.4));
        let _ = run_block(&eng_b, &gb, eval_g15.as_ref(), 4, None);
        let s_one = sieve_root_1ply_losses173(&eng_b, &gb, TacticalClock::wall(Instant::now(), 8_000_000, true), false)
            .expect("unique forced defense must be detected by root threat sieve");
        assert_eq!(s_one.len(), 1);
        assert_eq!(gb.move_to_idx(eng_b.root.read_edges()[s_one[0]].mv), (7 * 15 + 9) as usize);

        // (c) Multi-defense Connect4 threat (O threatens col 3 to complete 4-in-a-row on row 0,
        //     OR playing col 3 blocks, wait: build a 2-defense Gomoku15 open-4 threat? No: open-4 has 0 blocks;
        //     build a Connect4/Gomoku15 state where opponent has a 4-in-a-row threat at (7,9) AND current player
        //     doesn't win immediately -> actually a 3-in-a-row with 1-ply win doesn't have 2 blocks on a single line,
        //     whereas on Chess or Connect4 a check / 2-way block does! Test Connect4: O has (0,0),(0,1),(0,2)
        //     threatening (0,3) -> only col 3 blocks; test a Gomoku15 where X has no immediate win and O has 4-in-a-row
        //     only blocked by (7,9) + verify pick_puct_among_safe173 concentrates 100% of sims onto safe_indices!)
        let mut s_two = vec![s_one[0]];
        let edges_b = eng_b.root.read_edges();
        let alt_idx = (0..edges_b.len()).find(|&i| i != s_one[0]).unwrap();
        s_two.push(alt_idx);
        let n_before: u32 = s_two.iter().map(|&i| edges_b[i].n.load(Ordering::Relaxed)).sum();
        let (_, done_safe) = run_block_safe173(&eng_b, &gb, eval_g15.as_ref(), 10, &s_two, 1.4, Instant::now(), 8_000_000, 100_000, false);
        assert_eq!(done_safe, 10);
        let n_after: u32 = s_two.iter().map(|&i| edges_b[i].n.load(Ordering::Relaxed)).sum();
        assert_eq!(n_after - n_before, 10, "100% of safe-block simulations must concentrate on safe_indices");

        // 6. Action-cardinality-scaled FPU reduction invariants (game-agnostic K <= 12 -> 0.0, K >= 48 -> 0.25)
        assert_eq!(fpu_for_cardinality173(7), 0.0);
        assert_eq!(fpu_for_cardinality173(12), 0.0);
        assert!((fpu_for_cardinality173(30) - 0.125).abs() < 1e-6);
        assert!((fpu_for_cardinality173(48) - 0.25).abs() < 1e-6);
        assert!((fpu_for_cardinality173(225) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_origin174_stage0_and_slack_gpu_dispatch_under_contention() {
        // Under background host contention (est_t12 = 1.35ms, rem_ns = 7.35ms -> 6*1.35 = 8.10ms > 7.35ms),
        // medium-frontier fast-cap regimes (12 <= leg_len <= 24, e.g. midgame Othello8) MUST NOT be starved
        // of Stage-0 Tier-12 child evaluation, while wide slow regimes (leg_len = 82, e.g. Go9/Omok15) stay guarded.
        assert!(
            should_allow_stage0_tier12_174(16, 7_350_000, 1_350_000, true),
            "medium-frontier (L=16) must allow Stage-0 Tier-12 when 3*est_t12 <= rem_ns and >=1.8ms margin"
        );
        assert!(
            !should_allow_stage0_tier12_174(82, 7_350_000, 1_350_000, true),
            "wide-frontier (L=82) must preserve 6*est_t12 <= rem_ns opportunity-cost guard"
        );
        assert!(
            !should_allow_stage0_tier12_174(16, 3_000_000, 1_350_000, true),
            "tight remaining budget (< 1.8ms + est_t12) must refuse Stage-0 Tier-12"
        );

        // At Block 2+ on fast CPU-cap lanes with incomplete Stage-0 frontier (L > 11, e.g. midgame Othello8 L=16),
        // zero-opportunity-cost CPU-ceiling slack MUST permit mid-search PV Tier-12 GpuEval;
        // Stage-0-saturated small-frontier lanes (L <= 11, e.g. Othello6 L=10, Connect4 L=7, TicTacToe L<=9),
        // slow budget-bound lanes (30,000ns/sim), and VirtualClock174 MUST NOT fire mid-search PV Tier-12.
        assert!(
            !has_cpu_ceiling_gpu_slack174(10, 2, 16, 3_000, 6_500_000, 2_040_000, false),
            "Stage-0-saturated small frontier (L=10 <= 11) must block mid-search depth-2/3 PV GPU pollution"
        );
        assert!(
            has_cpu_ceiling_gpu_slack174(16, 2, 16, 3_000, 6_500_000, 2_040_000, false),
            "fast CPU-cap medium frontier (L=16 > 11) with unused slack must enable PV Tier-12 GpuEval"
        );
        assert!(
            !has_cpu_ceiling_gpu_slack174(82, 2, 16, 30_000, 6_500_000, 2_040_000, false),
            "budget-bound wide lane (30us/sim) has no CPU-cap slack and must keep 7*est_t12 guard"
        );
        assert!(!has_cpu_ceiling_gpu_slack174(16, 2, 16, 3_000, 6_500_000, 2_040_000, true),
            "VirtualClock174 deterministic mode must keep cpu-cap slack disabled for exact parity"
        );
    }

    #[test]
    fn test_v13_qz173_codec_and_atomic_validation() {
        let legal = vec![0usize, 3, 5];
        let planes = vec![0.0f32, 1.0, -0.5, 0.25];
        let req_items = vec![BinReqItem170 {
            player: 1,
            ply: 4,
            n_actions: 9,
            legal: &legal,
            planes: &planes,
        }];
        let mut buf = Vec::new();
        encode_bin_request173(&mut buf, 1, 0x1234, 7, 42, 999_999, &req_items);
        assert_eq!(&buf[0..8], BIN_REQ_MAGIC173);
        let total = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, buf.len());
        assert_eq!(u64::from_le_bytes(buf[24..32].try_into().unwrap()), 7);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 999_999);
        let oh = compute_input_order_hash173(&req_items);
        assert_ne!(oh, 0);

        // Build valid QZ173R01 response frame with 5x u64 timing trailer
        let mut body = Vec::new();
        body.extend_from_slice(&3u32.to_le_bytes());
        body.extend_from_slice(&0.25f32.to_le_bytes());
        for p in [0.5f32, 0.25, 0.25] {
            body.extend_from_slice(&p.to_le_bytes());
        }
        for t in [10u64, 20, 30, 40, 50] {
            body.extend_from_slice(&t.to_le_bytes());
        }
        let resp_total = BIN_HDR_SIZE173 + body.len();
        let mut rframe = Vec::with_capacity(resp_total);
        rframe.extend_from_slice(BIN_RESP_MAGIC173);
        rframe.extend_from_slice(&(resp_total as u32).to_le_bytes());
        rframe.extend_from_slice(&1u16.to_le_bytes()); // has_timing
        rframe.extend_from_slice(&1u16.to_le_bytes()); // n_items
        rframe.extend_from_slice(&0x1234u64.to_le_bytes());
        rframe.extend_from_slice(&7u64.to_le_bytes());
        rframe.extend_from_slice(&42u64.to_le_bytes());
        rframe.extend_from_slice(&oh.to_le_bytes());
        rframe.extend_from_slice(&body);
        let parsed = parse_bin_response173(&rframe).expect("valid QZ173R01 must parse");
        assert!(!parsed.expired_skipped);
        assert_eq!(parsed.conn_epoch, 7);
        assert_eq!(parsed.call_seq, 42);
        assert_eq!(parsed.input_order_hash, oh);
        assert_eq!(parsed.worker_timings_ns, [10, 20, 30, 40, 50]);
        assert!(validate_batch_items_atomic173(&parsed.items, &[legal.clone()]).is_ok());

        // Atomic validation rejects short policy, NaN value, negative prob, bad sum, and count mismatch
        assert!(validate_batch_items_atomic173(&[(0.0, vec![0.5, 0.5])], &[legal.clone()]).is_err());
        assert!(validate_batch_items_atomic173(&[(f32::NAN, vec![0.5, 0.25, 0.25])], &[legal.clone()]).is_err());
        assert!(validate_batch_items_atomic173(&[(0.0, vec![-0.1, 0.6, 0.5])], &[legal.clone()]).is_err());
        assert!(validate_batch_items_atomic173(&[(0.0, vec![0.5, 0.5, 0.5])], &[legal.clone()]).is_err());
        assert!(validate_batch_items_atomic173(&[], &[legal.clone()]).is_err());
        assert!(validate_batch_items_atomic173(&[(0.0, vec![1.0, 0.0, 0.0])], &[legal]).is_ok());
        assert!(mono_now_ns173() > 0);
    }

    #[test]
    fn test_v13_zero_salvage_wall_clock_block_cap() {
        let s = TicTacToe::initial();
        let model = ObserverModel166::stat();
        let mut st = ObserverState166::new(0, 0, 0, &model);
        let gpu = BatchedGpuEval::new_cpu_only("tictactoe", 20261226);

        let r_prod = run_coevol_search_ex_vclock_deadline(
            &s, 0, 25_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu,
            1, 173, false, true, None, None, false, false,
        ).expect("QuartzProd wall-clock search must succeed");
        assert!(
            r_prod.blocks > 64 && r_prod.blocks <= 256,
            "QuartzProd under wall-clock HardBudget(25ms) must lift legacy 64-block cap up to 256, got {}",
            r_prod.blocks
        );
        assert!(
            r_prod.total_wall_ns <= 25_000_000,
            "QuartzProd wall-clock search must respect 25ms budget, got {}ns",
            r_prod.total_wall_ns
        );

        let r_fixed = run_coevol_search_ex_vclock_deadline(
            &s, 0, 25_000, ControllerMode166::FixedV5Eb, &model, &mut st, &gpu,
            2, 173, false, true, None, None, false, false,
        ).expect("FixedV5Eb wall-clock search must succeed");
        assert!(
            r_fixed.blocks <= 64,
            "FixedV5Eb must retain legacy 64-block cap, got {}",
            r_fixed.blocks
        );

        let vc = VirtualClock174 { step_ns: 500_000, max_blocks: 6 };
        let r_vc = run_coevol_search_ex_vclock_deadline(
            &s, 0, 8_000, ControllerMode166::QuartzProd, &model, &mut st, &gpu,
            3, 173, false, true, Some(vc), None, false, false,
        ).expect("QuartzProd virtual-clock search must succeed");
        assert_eq!(r_vc.blocks, 6);
        assert_eq!(r_vc.sims_total, 96);
    }
}
