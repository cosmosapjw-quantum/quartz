fn legacy_count(_row:&serde_json::Value)->usize{0}
#[cfg(test)]mod tests{use super::*;
#[test]fn hetero149_legacy_count(){let q=serde_json::json!({"rows":[{"a":1},{"a":2}],"examined":3});assert_eq!(legacy_count(&q),2);assert_eq!(legacy_count(&serde_json::json!({"rows":[]})),0);}}
