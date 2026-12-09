// A narrow binary bridge to the production encoder. One line of legal action
// indices per game, one 4x64 little-endian f32 record per pre-move state.
#[path = "../../../../src/game.rs"]
mod game;
#[path = "../../../../src/games/othello.rs"]
mod othello;

use game::GameState;
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut planes = Vec::new();
    for line in io::stdin().lock().lines() {
        let mut state = othello::Othello8::new();
        for word in line?.split_whitespace() {
            let action = word.parse::<usize>().expect("expected an Othello action");
            state.encode_planes_into(&mut planes);
            for value in &planes {
                output.write_all(&value.to_le_bytes())?;
            }
            state.apply_move_in_place_no_undo(action);
        }
        assert!(state.is_terminal(), "truncated input game");
    }
    output.flush()
}
