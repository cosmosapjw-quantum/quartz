//! Fixed requests, same pipe and receiver. No GPU or search in this measurement.
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

fn main() -> io::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--sink") {
        let mut input = io::stdin().lock();
        let mut data = Vec::new();
        loop {
            data.clear();
            if input.read_until(b'\n', &mut data)? == 0 { break; }
            writeln!(io::stdout(), "{}", data.len())?;
            io::stdout().flush()?;
        }
        return Ok(());
    }
    let mut proc = Command::new(std::env::current_exe()?).arg("--sink")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let mut out = proc.stdin.take().unwrap();
    let mut input = BufReader::new(proc.stdout.take().unwrap());
    for line in io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line?)?;
        let lane = &v["items"][0]["lane"];
        let mut old = Vec::new();
        writeln!(old, "{}", v)?;
        let mut new = serde_json::to_vec(&v)?;
        new.push(b'\n');
        assert_eq!(old, new);
        let mut times = [Vec::new(), Vec::new()];
        for i in 0..14 {
            for idx in [i%2, 1-i%2] {
                let now = Instant::now();
                if idx == 0 {
                    writeln!(out, "{}", v)?;
                } else {
                    let mut payload = serde_json::to_vec(&v)?;
                    payload.push(b'\n');
                    out.write_all(&payload)?;
                }
                out.flush()?;
                let mut ack = String::new();
                input.read_line(&mut ack)?;
                assert_eq!(ack.trim().parse::<usize>().unwrap(), old.len());
                if i >= 2 { times[idx].push(now.elapsed().as_secs_f64()*1000.); }
            }
        }
        println!("{}", json!({"lane":lane,"bytes":old.len(),"fragmented_ms":times[0],"packed_ms":times[1]}));
    }
    drop(out);
    assert!(proc.wait()?.success());
    Ok(())
}
