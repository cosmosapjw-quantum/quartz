//! Whole fixed-feature masked-CE training, with paid snapshot reuse.
//! No learning-framework dependency and no population scorer on reuse steps.
use std::{env, fs, io::{BufWriter, Write}, path::Path, time::Instant};

const CELLS: u64 = 1u64 << 53;
const AGE: usize = 32;
const VAR_FRAC: f64 = 0.25;
type Result<T> = std::result::Result<T, String>;

#[repr(C)]
struct Timespec { sec: i64, nsec: i64 }
extern "C" { fn clock_gettime(clock: i32, value: *mut Timespec) -> i32; }
fn cpu() -> f64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    assert_eq!(unsafe { clock_gettime(2, &mut t) }, 0);
    t.sec as f64 + t.nsec as f64 * 1e-9
}
fn norm2(x: &[f64]) -> f64 { x.iter().map(|v| v*v).sum() }
fn hex(x: &[u8]) -> String { x.iter().map(|v| format!("{v:02x}")).collect() }
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn raw_draw(seed: u64, step: usize, slot: usize) -> u64 {
    splitmix(seed.wrapping_add((step as u64).wrapping_mul(0xd1b54a32d192ed03))
        .wrapping_add((slot as u64).wrapping_mul(0x94d049bb133111eb))) >> 11
}

#[derive(Clone)]
struct Row { h: Vec<f64>, y: Vec<f64>, legal: Vec<usize>, mass: f64, h2: f64, lip: f64 }
struct Data { rows: Vec<Row>, d: usize, a: usize, initial: Vec<f64>, seed: u64, id: [u8;32] }
fn get_u64(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let end = pos.checked_add(8).ok_or("input offset overflow")?;
    let s = bytes.get(*pos..end).ok_or("truncated input")?;
    *pos = end;
    Ok(u64::from_le_bytes(s.try_into().unwrap()))
}
fn get_f64(bytes: &[u8], pos: &mut usize) -> Result<f64> {
    let value = f64::from_bits(get_u64(bytes, pos)?);
    if !value.is_finite() { return Err("nonfinite input".into()); }
    Ok(value)
}
fn load(path: &str) -> Result<Data> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.get(..8) != Some(b"QHEAD158") { return Err("input magic".into()); }
    let mut pos = 8;
    let n = get_u64(&bytes,&mut pos)? as usize;
    let d = get_u64(&bytes,&mut pos)? as usize;
    let a = get_u64(&bytes,&mut pos)? as usize;
    let seed = get_u64(&bytes,&mut pos)?;
    if n == 0 || n > 100_000 || d == 0 || d > 4096 || a == 0 || a > 65_536 {
        return Err("invalid dimensions".into());
    }
    let id: [u8;32] = bytes.get(pos..pos+32).ok_or("missing identity")?.try_into().unwrap(); pos += 32;
    let expected = pos.checked_add((n*d+n*a+a*d)*8+n*a).ok_or("input size overflow")?;
    if expected != bytes.len() { return Err("input length mismatch".into()); }
    let mut hh = Vec::with_capacity(n*d);
    for _ in 0..n*d { hh.push(get_f64(&bytes,&mut pos)?); }
    let mut yy = Vec::with_capacity(n*a);
    for _ in 0..n*a {
        let y = get_f64(&bytes,&mut pos)?;
        if y < 0.0 { return Err("negative target".into()); }
        yy.push(y);
    }
    let mask = &bytes[pos..pos+n*a]; pos += n*a;
    if mask.iter().any(|x| *x > 1) { return Err("nonboolean mask".into()); }
    let mut initial = Vec::with_capacity(a*d);
    for _ in 0..a*d { initial.push(get_f64(&bytes,&mut pos)?); }
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let legal: Vec<usize> = (0..a).filter(|j| mask[i*a+j] == 1).collect();
        if legal.is_empty() { return Err("empty legal set".into()); }
        if (0..a).any(|j| mask[i*a+j] == 0 && yy[i*a+j] != 0.0) { return Err("illegal target support".into()); }
        let h = hh[i*d..(i+1)*d].to_vec();
        let y: Vec<f64> = legal.iter().map(|j| yy[i*a+j]).collect();
        let mass = y.iter().sum::<f64>();
        let h2 = norm2(&h);
        if !mass.is_finite() || !h2.is_finite() { return Err("target/feature overflow".into()); }
        let lip = if legal.len()==1 { 0.0 } else { mass*h2*0.5 };
        rows.push(Row { h,y,legal,mass,h2,lip });
    }
    Ok(Data {rows,d,a,initial,seed,id})
}
fn probs(row: &Row, w: &[f64], d: usize) -> Vec<f64> {
    let mut p: Vec<f64> = row.legal.iter().map(|a| {
        row.h.iter().zip(&w[a*d..(a+1)*d]).map(|(h,v)|h*v).sum()
    }).collect();
    let mx = p.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    for z in &mut p { *z = (*z-mx).exp(); }
    let sum: f64 = p.iter().sum();
    for z in &mut p { *z /= sum; }
    p
}
fn coefficients(row: &Row, p: &[f64]) -> Vec<f64> {
    p.iter().zip(&row.y).map(|(p,y)| row.mass*p-y).collect()
}
fn add_outer(g: &mut [f64], row: &Row, c: &[f64], factor: f64, d: usize) {
    for (k,a) in row.legal.iter().enumerate() {
        let coeff = factor*c[k];
        for j in 0..d { g[a*d+j] += coeff*row.h[j]; }
    }
}
fn population(data: &Data, w: &[f64]) -> Vec<Vec<f64>> {
    data.rows.iter().map(|r| probs(r,w,data.d)).collect()
}
fn mean(data: &Data, p: &[Vec<f64>]) -> Vec<f64> {
    let mut g = vec![0.0;data.a*data.d];
    for (r,pi) in data.rows.iter().zip(p) {
        add_outer(&mut g,r,&coefficients(r,pi),1.0/data.rows.len() as f64,data.d);
    }
    g
}
fn norm_scores(data: &Data, p: &[Vec<f64>]) -> Vec<f64> {
    data.rows.iter().zip(p).map(|(r,pi)| (norm2(&coefficients(r,pi))*r.h2).sqrt()).collect()
}

/// Continuous KKT water filling with floor epsilon/n, epsilon=1/5.
fn waterfill(b: &[f64]) -> Vec<f64> {
    let n=b.len(); let floor=0.2/n as f64;
    if b.iter().all(|v| *v==0.0) { return vec![1.0/n as f64;n]; }
    let mut active=vec![true;n]; let mut q=vec![floor;n]; let mut remaining=1.0;
    loop {
        let total: f64=(0..n).filter(|i|active[*i]).map(|i|b[i]).sum();
        assert!(total>0.0 && total.is_finite());
        let bad: Vec<usize>=(0..n).filter(|i|active[*i] && remaining*b[*i]/total<floor).collect();
        if bad.is_empty() {
            for i in 0..n { if active[i] {q[i]=remaining*b[i]/total;} }
            break;
        }
        for i in bad {active[i]=false;remaining-=floor;}
    }
    q
}
#[derive(Clone)]
struct Proposal { counts: Vec<u64>, q: Vec<f64>, cdf: Vec<u64>, max_deviation: f64 }
fn digital(q: &[f64], cells: u64) -> Proposal {
    let n=q.len(); assert!(n>0);
    let denom=5*n as u64;
    let minimum=cells.div_ceil(denom);
    assert!(minimum*n as u64<=cells);
    let mut k: Vec<u64>=q.iter().map(|v| ((*v*cells as f64).floor() as u64).max(minimum)).collect();
    let mut total: u64=k.iter().sum();
    let mut order: Vec<usize>=(0..n).collect();
    order.sort_by(|i,j| {
        let fi=q[*i]*cells as f64-k[*i] as f64;
        let fj=q[*j]*cells as f64-k[*j] as f64;
        fj.total_cmp(&fi).then(i.cmp(j))
    });
    let mut at=0;
    while total<cells {k[order[at%n]]+=1;total+=1;at+=1;}
    if total>cells {
        order.sort_by(|i,j|k[*j].cmp(&k[*i]).then(i.cmp(j)));
        for i in order {
            let remove=(total-cells).min(k[i]-minimum);k[i]-=remove;total-=remove;
            if total==cells {break;}
        }
    }
    assert_eq!(total,cells);
    let actual: Vec<f64>=k.iter().map(|x| *x as f64/cells as f64).collect();
    let max_deviation=actual.iter().zip(q).map(|(a,b)|(a-b).abs()).fold(0.0,f64::max);
    let mut end=0;let cdf=k.iter().map(|x|{end+=x;end}).collect();
    Proposal { counts:k,q:actual,cdf,max_deviation }
}
impl Proposal {
    fn select(&self, raw: u64) -> usize {
        self.cdf.iter().position(|c|raw<*c).expect("random cell outside CDF")
    }
}
#[derive(Default)]
struct Counts { forwards:usize, scored:usize, snapshot_rows:usize, selected:usize,
    rank_one:usize, refreshes:usize, fused:usize }
fn raw_variance(data: &Data, ps: &[Vec<f64>], mu: &[f64], proposal: &Proposal) -> (f64,f64) {
    let n=data.rows.len() as f64;
    let second: f64=data.rows.iter().zip(ps).enumerate().map(|(i,(r,p))|
        norm2(&coefficients(r,p))*r.h2/(n*n*proposal.q[i])).sum();
    let raw=second-norm2(mu);
    let tolerance=64.0*f64::EPSILON*(second+norm2(mu)).max(1e-300)*data.rows.len() as f64;
    assert!(raw>=-tolerance,"negative snapshot variance beyond numeric allowance");
    (raw.max(0.0),tolerance)
}
fn run() -> Result<()> {
    let wall=Instant::now();let entry=cpu();
    let args: Vec<String>=env::args().collect();
    if args.len()!=6 {return Err("usage: head158 INPUT ARM UPDATE_CAP CPU_BUDGET OUTPUT_PREFIX".into());}
    let arm=&args[2];
    if !["uniform1","uniform4","fullbatch","fresh4","stale4","cv_fixed1","cv_adaptive1","cv_damped1"].contains(&arm.as_str()) {
        return Err("unknown arm".into());
    }
    let cap:usize=args[3].parse().map_err(|_|"invalid update cap")?;
    let budget:f64=args[4].parse().map_err(|_|"invalid budget")?;
    if cap>1_000_000 || !budget.is_finite() || budget<0.0 {return Err("invalid resource boundary".into());}
    let data=load(&args[1])?;let n=data.rows.len();let dim=data.a*data.d;
    let prefix=&args[5];if let Some(parent)=Path::new(prefix).parent(){fs::create_dir_all(parent).map_err(|e|e.to_string())?;}
    let mut trace=BufWriter::new(fs::File::create(format!("{prefix}.trace.jsonl")).map_err(|e|e.to_string())?);
    let lipmean=data.rows.iter().map(|r|r.lip).sum::<f64>()/n as f64;
    let eta=if lipmean>0.0 {0.08f64.min(1.0/lipmean)} else {0.08};
    let is_cv=arm.starts_with("cv_");
    let m=if ["uniform4","fresh4","stale4"].contains(&arm.as_str()){4}else{1};
    let mut q=digital(&vec![1.0/n as f64;n],CELLS);
    if is_cv {q=digital(&waterfill(&data.rows.iter().map(|r|r.lip).collect::<Vec<_>>()),CELLS);}
    let mut curvature=0.0;
    if is_cv {curvature=data.rows.iter().enumerate().map(|(i,r)|r.lip*r.lip/(n*n) as f64/q.q[i]).sum();}
    let mut w=data.initial.clone();let mut g=vec![0.0;dim];let mut snapshot_w=Vec::new();
    let mut snapshot_p: Vec<Vec<f64>>=Vec::new();let mut mu=vec![0.0;dim];
    let mut vs=0.0;let mut vs_tolerance=0.0;let mut snapshot_step=0;let mut count=Counts::default();
    let mut updates=0;let mut stopped_budget=false;let mut max_q_deviation=q.max_deviation;
    let mut max_reuse_population_forwards=0;let mut max_fused_selected=0;
    writeln!(trace,"{{\"type\":\"input\",\"schema\":\"origin158_native_trace/v1\",\"id\":\"{}\",\"n\":{},\"d\":{},\"a\":{},\"seed\":{},\"arm\":\"{}\",\"eta\":{:e},\"initial_q_counts\":{:?}}}",hex(&data.id),n,data.d,data.a,data.seed,arm,eta,q.counts).map_err(|e|e.to_string())?;
    let setup=cpu();
    for t in 0..cap {
        if budget>0.0 && cpu()>=budget {stopped_budget=true;break;}
        let before_forward=count.forwards;let before_selected=count.selected;
        let mut cause="none";let mut beta=0.0;let mut u=0.0;let mut distance2=0.0;
        let age=if snapshot_p.is_empty(){0}else{t-snapshot_step};
        let mut ps_now: Option<Vec<Vec<f64>>>=None;
        if is_cv && !snapshot_w.is_empty() {
            distance2=w.iter().zip(&snapshot_w).map(|(x,y)|(x-y)*(x-y)).sum();
            u=distance2*curvature;
        }
        let refresh=if is_cv {
            if snapshot_p.is_empty(){cause="initial";true}
            else if age>=AGE {cause="age";true}
            else if arm=="cv_adaptive1" && u>VAR_FRAC*vs {cause="variance";true}
            else {false}
        } else if arm=="stale4" && (snapshot_p.is_empty() || age>=AGE) {
            cause=if snapshot_p.is_empty(){"initial"}else{"age"};true
        } else {false};
        if refresh {
            snapshot_p=population(&data,&w);count.forwards+=n;count.refreshes+=1;snapshot_step=t;
            if is_cv {
                snapshot_w=w.clone();mu=mean(&data,&snapshot_p);count.snapshot_rows+=n;count.rank_one+=n;
                (vs,vs_tolerance)=raw_variance(&data,&snapshot_p,&mu,&q);u=0.0;distance2=0.0;
            } else {
                q=digital(&waterfill(&norm_scores(&data,&snapshot_p)),CELLS);count.scored+=n;
            }
        }
        if arm=="fresh4" || arm=="fullbatch" {
            let p=population(&data,&w);count.forwards+=n;
            if arm=="fresh4" {q=digital(&waterfill(&norm_scores(&data,&p)),CELLS);count.scored+=n;}
            ps_now=Some(p);
        }
        max_q_deviation=max_q_deviation.max(q.max_deviation);
        let mut selected=Vec::new();let mut raw_cells=Vec::new();
        if arm=="fullbatch" {
            g=mean(&data,ps_now.as_ref().unwrap());count.rank_one+=n;
        } else if is_cv && refresh {
            g.copy_from_slice(&mu);beta=1.0;count.fused+=1;
        } else {
            beta=if is_cv {
                if arm=="cv_damped1" {if vs>0.0 {(1.0-(u/vs).sqrt()).max(0.0)}else{0.0}}
                else {1.0}
            } else {0.0};
            if is_cv {for j in 0..dim {g[j]=beta*mu[j];}}else{g.fill(0.0);}
            for slot in 0..m {
                let raw=raw_draw(data.seed,t,slot);let i=q.select(raw);let row=&data.rows[i];
                raw_cells.push(raw);selected.push(i);count.selected+=1;
                let p=if let Some(ref now)=ps_now {now[i].clone()}
                    else if refresh && !is_cv {snapshot_p[i].clone()}
                    else {count.forwards+=1;probs(row,&w,data.d)};
                let c:Vec<f64>=if is_cv {
                    p.iter().zip(&snapshot_p[i]).zip(&row.y).map(|((pt,ps),y)|
                        row.mass*(pt-beta*ps)-(1.0-beta)*y).collect()
                } else {coefficients(row,&p)};
                add_outer(&mut g,row,&c,1.0/(m*n) as f64/q.q[i],data.d);count.rank_one+=1;
            }
        }
        let gradient2=norm2(&g);
        for j in 0..dim {w[j]-=eta*g[j];}
        if w.iter().any(|x|!x.is_finite()) || !gradient2.is_finite() {return Err("nonfinite update".into());}
        let forward_this=count.forwards-before_forward;let selected_this=count.selected-before_selected;
        if is_cv && !refresh {max_reuse_population_forwards=max_reuse_population_forwards.max(forward_this.saturating_sub(selected_this));}
        if is_cv && refresh {max_fused_selected=max_fused_selected.max(selected_this);}
        let q_out: &[u64]=if refresh || arm=="fresh4" {&q.counts}else{&[]};
        writeln!(trace,"{{\"type\":\"step\",\"t\":{},\"refresh\":\"{}\",\"age_before\":{},\"snapshot_step\":{},\"indices\":{:?},\"raw_cells\":{:?},\"q_counts\":{:?},\"beta\":{:e},\"U\":{:e},\"snapshot_variance\":{:e},\"variance_numeric_allowance\":{:e},\"distance2\":{:e},\"gradient2\":{:e},\"forwards\":{},\"selected_rows\":{}}}",
            t,cause,age,snapshot_step,selected,raw_cells,q_out,beta,u,vs,vs_tolerance,distance2,gradient2,forward_this,selected_this).map_err(|e|e.to_string())?;
        updates+=1;
    }
    let trained=cpu();
    let mut output=BufWriter::new(fs::File::create(format!("{prefix}.weights.bin")).map_err(|e|e.to_string())?);
    for x in &w {output.write_all(&x.to_le_bytes()).map_err(|e|e.to_string())?;}
    output.flush().map_err(|e|e.to_string())?;trace.flush().map_err(|e|e.to_string())?;
    let observed=cpu();let stop=if stopped_budget{"cpu_budget"}else if budget>0.0{"update_cap"}else{"fixed_count"};
    let result=format!("{{\"schema\":\"origin158_native_head/v1\",\"input_id\":\"{}\",\"arm\":\"{}\",\"seed\":{},\"n\":{},\"d\":{},\"a\":{},\"updates\":{},\"requested_cpu_seconds\":{:e},\"stop_reason\":\"{}\",\"eta\":{:e},\"Lmean\":{:e},\"cpu_at_entry\":{:e},\"cpu_after_setup\":{:e},\"cpu_after_training\":{:e},\"cpu_before_summary_tail\":{:e},\"wall_before_summary_tail\":{:e},\"forwards\":{},\"scored_rows\":{},\"snapshot_rows\":{},\"selected_rows\":{},\"rank_one_terms\":{},\"refreshes\":{},\"fused_updates\":{},\"max_q_realization_difference\":{:e},\"max_reuse_unselected_forward_calls\":{},\"max_fused_selected_calls\":{}}}\n",
        hex(&data.id),arm,data.seed,n,data.d,data.a,updates,budget,stop,eta,lipmean,entry,setup,trained,observed,wall.elapsed().as_secs_f64(),count.forwards,count.scored,count.snapshot_rows,count.selected,count.rank_one,count.refreshes,count.fused,max_q_deviation,max_reuse_population_forwards,max_fused_selected);
    fs::write(format!("{prefix}.summary.json"),result).map_err(|e|e.to_string())?;
    Ok(())
}
fn main() {if let Err(e)=run(){eprintln!("head158: {e}");std::process::exit(2);}}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_small_grid_law_and_support() {
        for n in 1..=17 {
            let score:Vec<f64>=(0..n).map(|i|if i%3==0{0.0}else{(i+1) as f64}).collect();
            let real=waterfill(&score);let q=digital(&real,256);let mut count=vec![0;n];
            for cell in 0..256 {count[q.select(cell)]+=1;}
            assert_eq!(count,q.counts);assert!(q.counts.iter().all(|k|*k>=256u64.div_ceil(5*n as u64)));
            let desired:f64=(0..n).map(|i|(i*i+1) as f64/n as f64).sum();
            let observed:f64=(0..256).map(|cell|{let i=q.select(cell);(i*i+1) as f64/(n as f64*q.q[i])/256.0}).sum();
            assert!((desired-observed).abs()<1e-10);
        }
    }
    #[test] fn floor_optimum_and_zero_case() {
        let q=waterfill(&[2.0,1.0,0.0]);
        assert!((q[0]-0.6222222222222222).abs()<1e-14);
        assert!((q[1]-0.3111111111111111).abs()<1e-14);
        assert!((q[2]-0.06666666666666667).abs()<1e-14);
        assert_eq!(waterfill(&[0.0,0.0]),vec![0.5,0.5]);
    }
    #[test] fn actual_mass_and_common_logit_shift() {
        let r=Row{h:vec![1.0,-0.5],y:vec![0.2,0.3],legal:vec![0,2],mass:0.5,h2:1.25,lip:0.3125};
        let w=vec![0.1,0.2,4.0,5.0,-0.3,0.4];let mut shifted=w.clone();
        for a in 0..3 {shifted[a*2]+=4.0;shifted[a*2+1]-=2.0;}
        let p=probs(&r,&w,2);let pp=probs(&r,&shifted,2);
        assert!((p[0]-pp[0]).abs()<1e-14);
        let c=coefficients(&r,&p);assert!(c.iter().sum::<f64>().abs()<1e-14);
        let delta:Vec<f64>=p.iter().zip(&pp).map(|(a,b)|r.mass*(a-b)).collect();
        assert!(norm2(&delta)<1e-26);
    }
    #[test] fn rng_is_global_step_addressed() {
        let all:Vec<u64>=(0..80).map(|t|raw_draw(1585101,t,0)).collect();
        let skip:Vec<u64>=(0..80).filter(|t|t%32!=0).map(|t|raw_draw(1585101,t,0)).collect();
        let expected:Vec<u64>=all.iter().enumerate().filter(|(t,_)|t%32!=0).map(|(_,x)|*x).collect();
        assert_eq!(skip,expected);assert!(all.iter().all(|x|*x<CELLS));
    }
}
