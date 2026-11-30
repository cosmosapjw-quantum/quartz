// Scoped reuse of the exact existing Gomoku interval implementation.
// The module name in the standalone binary is mcts_server, matching visibility.
#[path="mcts_server/k47_proof.rs"]
mod k47_proof;
pub fn combined(board: &[u8]) -> serde_json::Value {
    k47_proof::combined(board, 7).expect("valid 7x7 proof input")
}
pub fn replace(m:u16,v:&[(u16,u32)],b:&serde_json::Value)->u16{
    k47_proof::replace(m,v,b,7)
}
