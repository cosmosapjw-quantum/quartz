//! Exact depth-three intervals. All values are relative to the side to move.
use std::sync::LazyLock;

pub type Report = (i8, usize, Vec<[i32; 3]>);
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Game {
    Four,
    Hex,
    Gravity,
    Discs(usize),
}
#[derive(Clone, Copy)]
struct State {
    g: Game,
    me: u64,
    them: u64,
}

fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        Some(i)
    })
}
fn windows(w: usize, h: usize) -> Vec<u64> {
    let mut v = Vec::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            for (dx, dy) in [(1, 0), (0, 1), (1, 1), (-1, 1)] {
                if (0..w as isize).contains(&(x + 3 * dx)) && y + 3 * dy < h as isize {
                    v.push(
                        (0..4).fold(0, |m, i| m | 1 << ((y + i * dy) * w as isize + x + i * dx)),
                    );
                }
            }
        }
    }
    v
}
static FOUR: LazyLock<Vec<u64>> = LazyLock::new(|| windows(7, 7));
static GRAVITY: LazyLock<Vec<u64>> = LazyLock::new(|| windows(7, 6));
const LEFT: u64 = 0x108421;
fn connected(stones: u64, black: bool) -> bool {
    let (edge, target) = if black {
        (31, 31 << 20)
    } else {
        (LEFT, LEFT << 4)
    };
    let mut found = stones & edge;
    loop {
        if found & target != 0 {
            return true;
        }
        let right = found & !(LEFT << 4);
        let left = found & !LEFT;
        let next = found
            | stones
                & ((found << 5)
                    | (found >> 5)
                    | (right << 1)
                    | (left >> 1)
                    | (right >> 4)
                    | (left << 4));
        if next == found {
            return false;
        }
        found = next;
    }
}
fn shift(m: u64, n: usize, d: usize) -> u64 {
    let (left, mask) = if n == 8 {
        (0x0101010101010101, u64::MAX)
    } else {
        (0x41041041, (1u64 << 36) - 1)
    };
    let l = m & !left;
    let r = m & !(left << (n - 1));
    (match d {
        0 => l >> 1,
        1 => r << 1,
        2 => m >> n,
        3 => m << n,
        4 => l >> (n + 1),
        5 => r >> (n - 1),
        6 => l << (n - 1),
        _ => r << (n + 1),
    }) & mask
}
fn placements(me: u64, them: u64, n: usize) -> u64 {
    let mut out = 0;
    for d in 0..8 {
        let mut run = shift(me, n, d) & them;
        while run != 0 {
            let step = shift(run, n, d);
            out |= step;
            run = step & them
        }
    }
    out & !(me | them)
}
impl State {
    fn initial(name: &str) -> Result<Self, &'static str> {
        let g = match name {
            "gomoku7" => Game::Four,
            "hex5" => Game::Hex,
            "gravity_connect4" => Game::Gravity,
            "othello6" => Game::Discs(6),
            "othello8" => Game::Discs(8),
            _ => return Err("unsupported game"),
        };
        let (mut me, mut them) = (0, 0);
        if let Game::Discs(n) = g {
            let a = (n / 2 - 1) * (n + 1);
            me = 1 << (a + 1) | 1 << (a + n);
            them = 1 << a | 1 << (a + n + 1);
        }
        Ok(Self { g, me, them })
    }
    fn won(&self) -> bool {
        match self.g {
            Game::Four => FOUR.iter().any(|m| self.them & m == *m),
            Game::Hex => connected(self.them, (self.me | self.them).count_ones() % 2 == 1),
            Game::Gravity => GRAVITY.iter().any(|m| self.them & m == *m),
            Game::Discs(_) => false,
        }
    }
    fn legal(&self) -> u64 {
        let free = !(self.me | self.them);
        match self.g {
            Game::Four => free & ((1 << 49) - 1),
            Game::Hex => free & ((1 << 25) - 1),
            Game::Gravity => (free >> 35) & 127,
            Game::Discs(n) => placements(self.me, self.them, n),
        }
    }
    fn actions(&self) -> Vec<usize> {
        if self.won() {
            return vec![];
        }
        let mask = self.legal();
        if let Game::Discs(n) = self.g {
            if mask == 0 && placements(self.them, self.me, n) != 0 {
                return vec![n * n];
            }
        }
        bits(mask).collect()
    }
    fn child(&self, a: usize) -> Self {
        let (mut take, mut flip) = (0, 0);
        match self.g {
            Game::Gravity => {
                take = 1 << a;
                while (self.me | self.them) & take != 0 {
                    take <<= 7
                }
            }
            Game::Discs(n) if a == n * n => {}
            Game::Discs(n) => {
                take = 1 << a;
                for d in 0..8 {
                    let mut x = shift(take, n, d);
                    let mut ray = 0;
                    while x & self.them != 0 {
                        ray |= x;
                        x = shift(x, n, d)
                    }
                    if x & self.me != 0 {
                        flip |= ray
                    }
                }
            }
            _ => take = 1 << a,
        }
        Self {
            g: self.g,
            me: self.them & !flip,
            them: self.me | take | flip,
        }
    }
    fn bound(&self, depth: u8, nodes: &mut usize) -> (i8, i8) {
        *nodes += 1;
        let actions = self.actions();
        if actions.is_empty() {
            let v = if matches!(self.g, Game::Discs(_)) {
                (self.me.count_ones() as i8 - self.them.count_ones() as i8).signum()
            } else if self.won() {
                -1
            } else {
                0
            };
            return (v, v);
        }
        if depth == 0 {
            return (-1, 1);
        }
        let (mut lo, mut hi) = (-1, -1);
        for a in actions {
            let (l, h) = self.child(a).bound(depth - 1, nodes);
            lo = lo.max(-h);
            hi = hi.max(-l);
            if lo == 1 {
                break;
            }
        }
        (lo, hi)
    }
    fn table(&self, actions: &[usize]) -> (usize, Vec<[i32; 3]>) {
        let mut nodes = 1;
        if actions.len() > 3 && matches!(self.g, Game::Four | Game::Hex) {
            let empty = self.legal();
            let (mut own, mut opp) = (0u64, 0u64);
            let mut pair = [0u64; 49];
            if self.g == Game::Four {
                for &line in FOUR.iter() {
                    let miss = line & empty;
                    match miss.count_ones() {
                        1 => {
                            if line & self.them == 0 {
                                own |= miss
                            }
                            if line & self.me == 0 {
                                opp |= miss
                            }
                        }
                        2 if line & self.them == 0 => {
                            for i in bits(miss) {
                                pair[i] |= miss & !(1 << i)
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                let black = empty.count_ones() % 2 == 1;
                for &i in actions {
                    let b = 1 << i;
                    if connected(self.me | b, black) {
                        own |= b
                    }
                    if connected(self.them | b, !black) {
                        opp |= b
                    }
                    for &j in actions.iter().take_while(|&&j| j < i) {
                        if connected(self.me | b | 1 << j, black) {
                            pair[i] |= 1 << j;
                            pair[j] |= b
                        }
                    }
                }
            }
            let table = actions
                .iter()
                .map(|&i| {
                    let b = 1 << i;
                    let (l, h) = if own & b != 0 {
                        (1, 1)
                    } else if opp & !b != 0 {
                        (-1, -1)
                    } else if ((own | pair[i]) & !b).count_ones() >= 2 {
                        (1, 1)
                    } else {
                        (-1, 1)
                    };
                    [i as i32, l, h]
                })
                .collect();
            return (1 + actions.len(), table);
        }
        let values = actions
            .iter()
            .map(|&a| {
                let (l, h) = self.child(a).bound(2, &mut nodes);
                [a as i32, -i32::from(h), -i32::from(l)]
            })
            .collect();
        (nodes, values)
    }
}
/// Replay a legal nonterminal history. Actions use the original QUARTZ indices.
pub fn solve(name: &str, history: &[usize]) -> Result<Report, &'static str> {
    let mut s = State::initial(name)?;
    if history.len() > 120 {
        return Err("history too long");
    }
    for &a in history {
        if !s.actions().contains(&a) {
            return Err("illegal move");
        }
        s = s.child(a)
    }
    let actions = s.actions();
    if actions.is_empty() {
        return Err("terminal");
    }
    let (n, b) = s.table(&actions);
    Ok((if history.len() % 2 == 0 { 1 } else { -1 }, n, b))
}
