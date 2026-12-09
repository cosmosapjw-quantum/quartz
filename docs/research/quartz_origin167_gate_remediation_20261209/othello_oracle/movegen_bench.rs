// Compile alongside game.rs and othello.rs from each revision.
mod game;
mod othello;
use game::GameState;
use std::hint::black_box;
use std::time::Instant;

fn bench<const N: usize>() {
    let mut states = Vec::new();
    let mut rng = 167u64;
    for _ in 0..32 {
        let mut s = othello::Othello::<N>::new();
        while !s.is_terminal() {
            states.push(s.clone());
            let moves = s.legal_moves();
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            s = s.apply_move(moves[(rng >> 32) as usize % moves.len()]);
        }
    }
    let mut times = Vec::new();
    let mut digest = 0u64;
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..100 {
            for s in &states {
                let mask = black_box(s).placement_mask(s.current_player());
                digest = digest.rotate_left(1) ^ black_box(mask);
            }
        }
        times.push(start.elapsed().as_nanos());
    }
    times.sort_unstable();
    println!("{N} {} {digest} {}", states.len(), times[times.len()/2]);
}
fn main() { bench::<6>(); bench::<8>(); }
