// Appended to the pinned alpha.1 kernel in the *staged* build only.
// No persistent cache. State never outlives the request.
pub(super) struct Position(State);

impl Position {
    pub(super) fn replay(game: &str, moves: &[usize]) -> Result<Self, &'static str> {
        if moves.len() > 120 {
            return Err("history too long");
        }
        let mut s = State::initial(game)?;
        for &a in moves {
            let legal = s.legal();
            let can_play = if legal != 0 {
                a < 64 && legal & (1u64 << a) != 0
            } else {
                matches!(s.g, Game::Discs(n) if a == n*n && placements(s.them, s.me, n) != 0)
            };
            if !can_play || s.won() {
                return Err("illegal move");
            }
            s = s.child(a);
        }
        Ok(Self(s))
    }

    pub(super) fn table(&self) -> Result<(usize, Vec<[i32; 3]>), &'static str> {
        let actions = self.0.actions();
        if actions.is_empty() {
            return Err("terminal");
        }
        Ok(self.0.table(&actions))
    }

    /// Caller has verified membership in the root action table.
    pub(super) fn after(&self, action: usize) -> Self {
        Self(self.0.child(action))
    }
}
