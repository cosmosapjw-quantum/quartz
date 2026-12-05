//! Origin157 persistent transport for the unchanged allocation157 kernel.
//! Each input frame is one newline-terminated whitespace-token request.
//! Each valid frame emits the original JSON object, followed by newline.
//! Invalid/truncated/oversized frames terminate with a nonzero exit code.
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::time::Instant;

// BEGIN EXACT ALLOCATION157 HELPERS
fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut correction) = (0.0, 0.0);
    for v in values {
        let y = v - correction;
        let t = s + y;
        correction = (t - s) - y;
        s = t;
    }
    s
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.hypot(x))
}

fn parse_num(tokens: &mut std::str::SplitWhitespace<'_>, name: &str) -> Result<f64, String> {
    let x: f64 = tokens.next().ok_or_else(|| format!("missing {name}"))?
        .parse().map_err(|_| format!("invalid {name}"))?;
    if !x.is_finite() { return Err(format!("nonfinite {name}")); }
    Ok(x)
}

fn parse_size(tokens: &mut std::str::SplitWhitespace<'_>, name: &str) -> Result<usize, String> {
    let x: usize = tokens.next().ok_or_else(|| format!("missing {name}"))?
        .parse().map_err(|_| format!("invalid {name}"))?;
    if x == 0 { return Err(format!("{name} must be positive")); }
    Ok(x)
}

fn numbers(xs: &[f64]) -> String {
    format!("[{}]", xs.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>().join(","))
}

fn nullable(x: Option<f64>) -> String {
    match x { Some(v) => format!("{v:.17e}"), None => "null".to_owned() }
}

fn unscale(x: f64, log_scale: f64) -> (Option<f64>, Option<f64>) {
    if x == 0.0 { return (Some(0.0), None); }
    let log = x.ln() + log_scale;
    let y = log.exp();
    ((y.is_finite() && y > 0.0).then_some(y), Some(log))
}

struct Metrics { cost: f64, second: f64, variance: f64, objective: f64 }

fn metrics(p: &[f64], c: &[f64], vectors: &[f64], mu: &[f64], norms: &[f64], d: usize)
    -> Result<Metrics, String>
{
    let cost = sum(p.iter().zip(c).map(|(&pi, &ci)| pi * ci));
    let mut terms = Vec::with_capacity(p.len());
    let mut seconds = Vec::with_capacity(p.len());
    for i in 0..p.len() {
        if p[i] == 0.0 {
            if norms[i] != 0.0 { return Err("positive gradient assigned zero probability".to_owned()); }
            continue;
        }
        // Direct centered variance avoids subtracting nearly equal moments.
        let dist = vectors[i*d..(i+1)*d].iter().zip(mu)
            .fold(0.0_f64, |v, (&u, &m)| v.hypot(u / p[i] - m));
        terms.push((p[i].sqrt() * dist).powi(2));
        seconds.push(norms[i] * (norms[i] / p[i]));
    }
    let variance = sum(terms);
    let second = sum(seconds);
    let objective = cost * variance;
    if ![cost, second, variance, objective].iter().all(|x| x.is_finite() && *x >= 0.0) {
        return Err("scaled objective exceeds supported numerical range".to_owned());
    }
    Ok(Metrics { cost, second, variance, objective })
}

fn solve(norms: &[f64], c: &[f64], b: f64) -> Result<(Vec<f64>, f64, &'static str), String> {
    let total = sum(norms.iter().copied());
    if total == 0.0 {
        return Ok((vec![1.0 / norms.len() as f64; norms.len()], 0.0, "all_zero"));
    }
    let make = |k: f64| -> Vec<f64> {
        norms.iter().zip(c).map(|(&v, &cost)| {
            if v == 0.0 { 0.0 } else { v / (k * cost + b).sqrt() }
        }).collect()
    };
    let (mut p, kappa, branch) = if b == 0.0 {
        let scores: Vec<_> = norms.iter().zip(c).map(|(&x, &cost)| x / cost.sqrt()).collect();
        let z = sum(scores.iter().copied());
        (scores.iter().map(|x| x / z).collect(), z*z, "zero_mean_closed_form")
    } else if (total - b.sqrt()).abs() <= 16.0 * f64::EPSILON * total {
        (norms.iter().map(|x| x / total).collect(), 0.0, "collinear_roundoff_boundary")
    } else {
        let (mut lo, mut hi) = (0.0, 1.0);
        while sum(make(hi)) > 1.0 {
            hi *= 2.0;
            if !hi.is_finite() { return Err("kappa bracket overflow".to_owned()); }
        }
        for _ in 0..180 {
            let mid = lo + 0.5 * (hi - lo);
            if mid == lo || mid == hi { break; }
            if sum(make(mid)) > 1.0 { lo = mid; } else { hi = mid; }
        }
        let k = lo + 0.5 * (hi - lo);
        (make(k), k, "positive_mean_scalar_solve")
    };
    let mass = sum(p.iter().copied());
    if !mass.is_finite() || mass <= 0.0 || (mass - 1.0).abs() > 1e-10 {
        return Err(format!("probability solve normalization failed: {mass}"));
    }
    for x in &mut p { *x /= mass; }
    if p.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err("invalid solved probability".to_owned());
    }
    Ok((p, kappa, branch))
}

// END EXACT ALLOCATION157 HELPERS

fn request(input: &str) -> Result<String, String> {
    let start = Instant::now();
// BEGIN EXACT ALLOCATION157 COMPUTATION
    let mut tokens = input.split_whitespace();
    let n = parse_size(&mut tokens, "n")?;
    let d = parse_size(&mut tokens, "d")?;
    if n.checked_mul(d).filter(|&x| x <= 16_000_000).is_none() {
        return Err("n*d exceeds 16,000,000".to_owned());
    }
    let epsilon = parse_num(&mut tokens, "epsilon")?;
    if !(0.0..=1.0).contains(&epsilon) { return Err("epsilon must be in [0,1]".to_owned()); }
    let (mut weights, mut costs, mut gradients) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n*d));
    for _ in 0..n {
        let w = parse_num(&mut tokens, "weight")?;
        let c = parse_num(&mut tokens, "cost")?;
        if w < 0.0 || c <= 0.0 { return Err("weights must be nonnegative and costs positive".to_owned()); }
        weights.push(w); costs.push(c);
        for _ in 0..d { gradients.push(parse_num(&mut tokens, "gradient")?); }
    }
    if tokens.next().is_some() { return Err("unexpected trailing input".to_owned()); }
    let weight_sum = sum(weights.iter().copied());
    if !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-10 {
        return Err(format!("objective weights must sum to 1, observed {weight_sum}"));
    }
    for w in &mut weights { *w /= weight_sum; }
    let cost_scale = costs.iter().copied().fold(0.0_f64, f64::max);
    let c: Vec<_> = costs.iter().map(|x| x/cost_scale).collect();
    if c.iter().any(|x| *x < 1e-200) {
        return Err("cost dynamic range exceeds supported scaled-f64 contract (1e200)".to_owned());
    }
    let mut gmax = 0.0_f64;
    for i in 0..n {
        if weights[i] > 0.0 {
            for x in &gradients[i*d..(i+1)*d] { gmax = gmax.max(x.abs()); }
        }
    }
    let mut vectors = vec![0.0; n*d];
    if gmax > 0.0 {
        for i in 0..n {
            for j in 0..d {
                let g = gradients[i*d+j];
                let v = weights[i] * (g / gmax);
                if g != 0.0 && weights[i] != 0.0 && v == 0.0 {
                    return Err("weighted gradient dynamic range underflows scaled-f64 contract".to_owned());
                }
                vectors[i*d+j] = v;
            }
        }
    }
    let mut norms: Vec<_> = vectors.chunks_exact(d).map(norm).collect();
    let norm_sum = sum(norms.iter().copied());
    if norm_sum > 0.0 {
        for v in &mut vectors { *v /= norm_sum; }
        norms = vectors.chunks_exact(d).map(norm).collect();
        if norms.iter().any(|&x| x > 0.0 && x < 1e-150) {
            return Err("active weighted norm dynamic range exceeds supported scaled-f64 contract".to_owned());
        }
    }
    let mu: Vec<_> = (0..d).map(|j| sum((0..n).map(|i| vectors[i*d+j]))).collect();
    let raw_b = norm(&mu).powi(2);
    let triangle = sum(norms.iter().copied()).powi(2);
    if raw_b > triangle + 128.0*f64::EPSILON*triangle.max(1.0) {
        return Err("mean norm violates triangle bound beyond roundoff allowance".to_owned());
    }
    let b = raw_b.min(triangle);
    let (p_star, kappa, branch) = solve(&norms, &c, b)?;
    let p: Vec<_> = p_star.iter().map(|x| (1.0-epsilon)*x + epsilon/n as f64).collect();
    let uniform = vec![1.0/n as f64; n];
    let star = metrics(&p_star,&c,&vectors,&mu,&norms,d)?;
    let mixed = metrics(&p,&c,&vectors,&mu,&norms,d)?;
    let reference = metrics(&uniform,&c,&vectors,&mu,&norms,d)?;
    let log_gradient_scale = if gmax > 0.0 { gmax.ln() + norm_sum.ln() } else { 0.0 };
    let log_scale = cost_scale.ln() + 2.0*log_gradient_scale;
    let (j_star, log_j_star) = unscale(star.objective,log_scale);
    let (j, log_j) = unscale(mixed.objective,log_scale);
    let (j_uniform, log_j_uniform) = unscale(reference.objective,log_scale);
    let j_scale_status = if j.is_some() && j_star.is_some() && j_uniform.is_some() { "representable" } else { "use_scaled_and_log_objectives" };
// END EXACT ALLOCATION157 COMPUTATION
    let output = format!(concat!(
        "{{\"schema\":\"quartz_allocation157/v1\",\"status\":\"ok\",",
        "\"n\":{},\"d\":{},\"epsilon\":{:.17e},\"branch\":\"{}\",",
        "\"weights\":{},\"input_weight_sum\":{:.17e},\"p_star\":{},\"p\":{},",
        "\"p_is_exact_optimum\":false,\"p_star_contract\":\"scaled_f64_conditional_fixed_gradient_solution\",",
        "\"kappa_scaled\":{:.17e},\"mean_norm2_scaled\":{:.17e},",
        "\"cost_scale\":{:.17e},\"log_gradient_scale\":{:.17e},",
        "\"cost_mean_scaled\":{:.17e},\"variance_scaled\":{:.17e},\"second_moment_scaled\":{:.17e},",
        "\"j_star_scaled\":{:.17e},\"j_scaled\":{:.17e},\"j_uniform_scaled\":{:.17e},",
        "\"j_star\":{},\"j\":{},\"j_uniform\":{},",
        "\"log_j_star\":{},\"log_j\":{},\"log_j_uniform\":{},",
        "\"physical_objective_status\":\"{}\",\"elapsed_ns\":{}}}"),
        n,d,epsilon,branch,numbers(&weights),weight_sum,numbers(&p_star),numbers(&p),
        kappa,b,cost_scale,log_gradient_scale,mixed.cost,mixed.variance,mixed.second,
        star.objective,mixed.objective,reference.objective,
        nullable(j_star),nullable(j),nullable(j_uniform),nullable(log_j_star),nullable(log_j),nullable(log_j_uniform),
        j_scale_status,start.elapsed().as_nanos());
    Ok(output)
}

fn serve() -> Result<(), String> {
    let mut reader = BufReader::new(io::stdin());
    let mut writer = BufWriter::new(io::stdout());
    const MAX_FRAME: usize = 128 * 1024 * 1024;
    loop {
        let mut line = String::new();
        let count = reader.by_ref().take((MAX_FRAME + 1) as u64).read_line(&mut line)
            .map_err(|e| format!("frame read: {e}"))?;
        if count == 0 { break; }
        if count > MAX_FRAME { return Err("frame exceeds 128 MiB".to_owned()); }
        if !line.ends_with('\n') { return Err("truncated frame without newline".to_owned()); }
        let output = request(&line)?;
        writeln!(writer, "{output}").map_err(|e| format!("frame write: {e}"))?;
        writer.flush().map_err(|e| format!("frame flush: {e}"))?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = serve() {
        eprintln!("allocation_stream157 error: {error}");
        std::process::exit(2);
    }
}
