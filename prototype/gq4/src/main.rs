use std::io::{self, BufRead, Read, Write};
use std::time::Instant;
fn request(line: &str) -> Result<quartz_gq4::Report, &'static str> {
    let mut words = line.split_ascii_whitespace();
    let game = words.next().ok_or("empty request")?;
    let moves = words
        .map(|s| s.parse::<usize>().map_err(|_| "invalid index"))
        .collect::<Result<Vec<_>, _>>()?;
    quartz_gq4::solve(game, &moves)
}
fn main() -> io::Result<()> {
    let mut reader = io::stdin().lock();
    let mut out = io::stdout().lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = std::io::Read::by_ref(&mut reader)
            .take(2049)
            .read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        if n > 2048 {
            writeln!(out, "{{\"error\":\"line too long\"}}")?;
            break;
        }
        let start = Instant::now();
        match std::str::from_utf8(&buf)
            .map_err(|_| "invalid encoding")
            .and_then(request)
        {
            Ok((player, n, values)) => writeln!(
                out,
                "[{player},{n},{},{values:?}]",
                start.elapsed().as_nanos()
            )?,
            Err(err) => writeln!(out, "{{\"error\":\"{err}\"}}")?,
        }
        out.flush()?;
    }
    Ok(())
}
