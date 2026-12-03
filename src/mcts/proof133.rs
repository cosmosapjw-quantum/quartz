//! Rule-state containment; exact facts only.
pub(crate) fn contains(root: [u64; 3], candidate: [u64; 3]) -> bool {
    root[0] & candidate[0] == root[0] && root[1] & candidate[1] == root[1]
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proof133_prune_containment() {
        assert!(contains([1, 2, 0], [5, 10, 1]));
        assert!(!contains([1, 2, 0], [2, 1, 1]));
        assert!(!contains([1, 2, 0], [1, 0, 0]));
        assert!(contains([0, 0, 1], [1, 2, 0]));
    }
}
