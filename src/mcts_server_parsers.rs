//! RFC 8259 JSON parsing boundary for `mcts_server` (Origin174 C02).
//!
//! Replaces the legacy literal `"key":` string scanner (which failed on valid RFC 8259
//! pre-colon whitespace such as `"board" : [...]`, Origin174 P0-01) with:
//! 1. `parse_json_object_strict`: single-pass `serde_json` parser with recursive
//!    duplicate-key rejection returning `Result<serde_json::Map<String, Value>, String>`.
//! 2. RFC 8259 compliant compatibility helpers (`jstr`, `jint`, `jarr`, `jfloat`, `jbool`)
//!    that honor arbitrary `ws %x3A ws` whitespace and never match keys inside nested
//!    objects/strings.

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use std::fmt;

/// Wrapper around `serde_json::Value` whose `Deserialize` implementation rejects
/// duplicate object keys anywhere in the JSON tree (RFC 8259 §4 uniqueness hygiene).
struct StrictJsonValue(Value);

impl<'de> Deserialize<'de> for StrictJsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrictVisitor;
        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictJsonValue;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Bool(v)))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(Number::from(v))))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(Number::from(v))))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Number::from_f64(v)
                    .map(|n| StrictJsonValue(Value::Number(n)))
                    .ok_or_else(|| de::Error::custom("non-finite JSON number"))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v)))
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut vec = Vec::new();
                while let Some(elem) = seq.next_element::<StrictJsonValue>()? {
                    vec.push(elem.0);
                }
                Ok(StrictJsonValue(Value::Array(vec)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Map::new();
                while let Some((k, v)) = map.next_entry::<String, StrictJsonValue>()? {
                    if out.contains_key(&k) {
                        return Err(de::Error::custom(format!("duplicate JSON key: {}", k)));
                    }
                    out.insert(k, v.0);
                }
                Ok(StrictJsonValue(Value::Object(out)))
            }
        }
        deserializer.deserialize_any(StrictVisitor)
    }
}

/// Strictly parse a single JSON object line per RFC 8259, rejecting duplicate keys,
/// trailing garbage, and non-object top-level values.
pub(crate) fn parse_json_object_strict(line: &str) -> Result<Map<String, Value>, String> {
    let parsed: StrictJsonValue =
        serde_json::from_str(line).map_err(|e| format!("invalid JSON: {}", e))?;
    match parsed.0 {
        Value::Object(map) => Ok(map),
        _ => Err("JSON request must be an object".to_string()),
    }
}

/// Skip RFC 8259 whitespace (` `, `\t`, `\r`, `\n`).
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

/// Parse a JSON string token starting at `bytes[i] == b'"'`, returning `(raw_inner_slice, next_index)`.
fn scan_json_string(s: &str, i: usize) -> Option<(&str, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    let start = i + 1;
    let mut j = start;
    while j < bytes.len() {
        match bytes[j] {
            b'\\' => {
                j += 2;
            }
            b'"' => {
                return Some((&s[start..j], j + 1));
            }
            _ => j += 1,
        }
    }
    None
}

/// Skip any complete JSON value starting at `i` (used by top-level `jstr` scanner).
fn skip_json_value(s: &str, i: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let i = skip_ws(bytes, i);
    let &b = bytes.get(i)?;
    match b {
        b'"' => scan_json_string(s, i).map(|(_, next)| next),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut j = i;
            while j < bytes.len() {
                match bytes[j] {
                    b'"' => {
                        let (_, next) = scan_json_string(s, j)?;
                        j = next;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        j += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        j += 1;
                        if depth == 0 {
                            return Some(j);
                        }
                    }
                    _ => j += 1,
                }
            }
            None
        }
        _ => {
            let mut j = i;
            while j < bytes.len() && !matches!(bytes[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            Some(j)
        }
    }
}

/// Extract the top-level unescaped string slice for `"key" : "..."` obeying RFC 8259 `ws %x3A ws`.
pub(crate) fn jstr<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let bytes = s.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(bytes, i + 1);
    while i < bytes.len() && bytes[i] != b'}' {
        let (k, next) = scan_json_string(s, i)?;
        i = skip_ws(bytes, next);
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        if k == key {
            if bytes.get(i) == Some(&b'"') {
                let (val, _) = scan_json_string(s, i)?;
                return Some(val);
            }
            return None;
        }
        i = skip_json_value(s, i)?;
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b',') {
            i = skip_ws(bytes, i + 1);
        } else {
            break;
        }
    }
    None
}

/// Extract top-level signed i64 value via `serde_json` (handles arbitrary RFC 8259 whitespace).
pub(crate) fn jint(s: &str, key: &str) -> Option<i64> {
    let v: Value = serde_json::from_str(s).ok()?;
    v.as_object()?.get(key)?.as_i64()
}

/// Extract top-level flat `Vec<i64>` array via `serde_json`.
/// Note: `cmd="move"` uses `parse_json_object_strict` directly to distinguish omitted vs malformed.
pub(crate) fn jarr(s: &str, key: &str) -> Vec<i64> {
    let Ok(v) = serde_json::from_str::<Value>(s) else {
        return vec![];
    };
    let Some(arr) = v.as_object().and_then(|o| o.get(key)).and_then(|x| x.as_array()) else {
        return vec![];
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(n) = item.as_i64() {
            out.push(n);
        } else {
            return vec![];
        }
    }
    out
}

/// Extract top-level finite `f64` value via `serde_json`.
pub(crate) fn jfloat(s: &str, key: &str) -> Option<f64> {
    let v: Value = serde_json::from_str(s).ok()?;
    v.as_object()?.get(key)?.as_f64().filter(|x| x.is_finite())
}

/// Extract top-level strict JSON boolean via `serde_json`.
pub(crate) fn jbool(s: &str, key: &str) -> Option<bool> {
    let v: Value = serde_json::from_str(s).ok()?;
    v.as_object()?.get(key)?.as_bool()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q10_jstr_round_trips_simple_string_value() {
        assert_eq!(jstr(r#"{"k": "v"}"#, "k"), Some("v"));
        assert_eq!(jstr(r#"{"k":"v"}"#, "k"), Some("v"));
        assert_eq!(jstr(r#"{"k" : "v"}"#, "k"), Some("v"));
        assert_eq!(jstr(r#"{"a":1,"k" : "v"}"#, "k"), Some("v"));
        assert_eq!(jstr(r#"{"a":"b"}"#, "k"), None);
        assert_eq!(jstr(r#"{"k":42}"#, "k"), None);
    }

    #[test]
    fn test_q10_jint_signed_and_missing() {
        assert_eq!(jint(r#"{"k": 42}"#, "k"), Some(42));
        assert_eq!(jint(r#"{"k" : -7}"#, "k"), Some(-7));
        assert_eq!(jint(r#"{"k": 0,"a":"b"}"#, "k"), Some(0));
        assert_eq!(jint(r#"{"a":1}"#, "k"), None);
    }

    #[test]
    fn test_q10_jfloat_with_decimal_and_negative() {
        let parsed = jfloat(r#"{"k" : 3.14}"#, "k").unwrap();
        assert!((parsed - 3.14).abs() < 1e-9);
        let parsed = jfloat(r#"{"k": -0.5}"#, "k").unwrap();
        assert!((parsed - (-0.5)).abs() < 1e-9);
        assert_eq!(jfloat(r#"{}"#, "k"), None);
    }

    #[test]
    fn test_q10_jbool_strict_literal_match() {
        assert_eq!(jbool(r#"{"k" : true}"#, "k"), Some(true));
        assert_eq!(jbool(r#"{"k": false}"#, "k"), Some(false));
        assert_eq!(jbool(r#"{"k": 1}"#, "k"), None);
        assert_eq!(jbool(r#"{}"#, "k"), None);
    }

    #[test]
    fn test_q10_jarr_returns_empty_for_missing_or_malformed() {
        assert_eq!(jarr(r#"{"k":[1,2,3]}"#, "k"), vec![1, 2, 3]);
        assert_eq!(jarr(r#"{"k": [1, 2, 3]}"#, "k"), vec![1, 2, 3]);
        assert_eq!(jarr(r#"{"k" : [ 7 , -1 ]}"#, "k"), vec![7, -1]);
        assert_eq!(jarr(r#"{"k": 42}"#, "k"), Vec::<i64>::new());
        assert_eq!(jarr(r#"{"a":[1]}"#, "k"), Vec::<i64>::new());
        assert_eq!(jarr(r#"{"k": [1,2"#, "k"), Vec::<i64>::new());
    }

    #[test]
    fn test_origin174_strict_parser_rfc8259_whitespace_and_duplicate_rejection() {
        let a = r#"{"cmd":"move","game":"tictactoe","board":[1,1,0,-1,-1,0,0,0,0],"player":1}"#;
        let b = r#"{"player" : 1 , "board" : [1, 1, 0, -1, -1, 0, 0, 0, 0] , "game" : "tictactoe" , "cmd" : "move"}"#;
        let ma = parse_json_object_strict(a).expect("parse compact");
        let mb = parse_json_object_strict(b).expect("parse pre-colon whitespace + reordered");
        assert_eq!(ma, mb);
        // Duplicate keys must be rejected
        let dup = r#"{"cmd":"move","game":"tictactoe","player":1,"player":-1}"#;
        let err = parse_json_object_strict(dup).unwrap_err();
        assert!(err.contains("duplicate JSON key"), "unexpected error: {}", err);
        // Non-object must be rejected
        assert!(parse_json_object_strict("[1, 2, 3]").is_err());
        // Integer overflow must be rejected by serde_json i64 parsing
        let ovf = parse_json_object_strict(r#"{"iters": 99999999999999999999999999999}"#);
        assert!(ovf.is_err() || ovf.unwrap().get("iters").and_then(|v| v.as_i64()).is_none());
    }
}
