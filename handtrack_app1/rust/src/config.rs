//! Dependency-free JSON merging and path resolution for Python configuration.
//!
//! Python remains responsible for YAML and for Python-specific values. The
//! native path accepts JSON-compatible dictionaries, preserves object order,
//! and treats arrays and scalar values as replacements just like `_deep_merge`.

use std::path::{Path, PathBuf};

#[derive(Debug)]
enum Value {
    Null,
    Bool(bool),
    // Number lexemes are retained so JSON integers do not become floats.
    Number(String),
    String(String),
    // Arrays are replacement values during a deep merge, so their original
    // valid JSON representation can be retained without another value tree.
    Array(String),
    Object(Vec<(String, Value)>),
}

struct Parser<'a> {
    input: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self { input: input.as_bytes(), pos: 0 }
    }

    fn parse(mut self) -> Result<Value, String> {
        self.skip_ws();
        let value = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.input.len() {
            return Err("trailing characters in JSON".into());
        }
        Ok(value)
    }

    fn peek(&self) -> Option<u8> {
        self.input.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 128 {
            return Err("JSON nesting is too deep".into());
        }
        match self.peek() {
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Value::Null)
            }
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Value::Bool(false))
            }
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'{') => self.parse_object(depth),
            Some(b'[') => self.parse_array(depth),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(format!("expected a JSON value at byte {}", self.pos)),
        }
    }

    fn literal(&mut self, expected: &[u8]) -> Result<(), String> {
        let end = self.pos + expected.len();
        if end > self.input.len() || &self.input[self.pos..end] != expected {
            return Err(format!("invalid JSON literal at byte {}", self.pos));
        }
        self.pos = end;
        Ok(())
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("leading zero in JSON number".into());
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid JSON number".into()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("missing digits after decimal point".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("missing digits in JSON exponent".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let number = std::str::from_utf8(&self.input[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?
            .to_string();
        Ok(Value::Number(number))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.input.len() {
            return Err("truncated Unicode escape".into());
        }
        let mut value = 0u16;
        for _ in 0..4 {
            let digit = self.input[self.pos];
            self.pos += 1;
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return Err("invalid Unicode escape".into()),
            };
            value = (value << 4) | nibble as u16;
        }
        Ok(value)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected JSON string".into());
        }
        self.pos += 1;
        let mut output = Vec::new();
        loop {
            let byte = self.peek().ok_or_else(|| "unterminated JSON string".to_string())?;
            self.pos += 1;
            match byte {
                b'"' => {
                    return String::from_utf8(output)
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string());
                }
                b'\\' => {
                    let escape = self.peek().ok_or_else(|| "truncated JSON escape".to_string())?;
                    self.pos += 1;
                    match escape {
                        b'"' => output.push(b'"'),
                        b'\\' => output.push(b'\\'),
                        b'/' => output.push(b'/'),
                        b'b' => output.push(0x08),
                        b'f' => output.push(0x0c),
                        b'n' => output.push(b'\n'),
                        b'r' => output.push(b'\r'),
                        b't' => output.push(b'\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let code = if (0xd800..=0xdbff).contains(&first) {
                                if self.pos + 2 > self.input.len()
                                    || self.input[self.pos] != b'\\'
                                    || self.input[self.pos + 1] != b'u'
                                {
                                    return Err("missing low surrogate".into());
                                }
                                self.pos += 2;
                                let second = self.parse_hex4()?;
                                if !(0xdc00..=0xdfff).contains(&second) {
                                    return Err("invalid low surrogate".into());
                                }
                                0x10000 + (((first as u32 - 0xd800) << 10)
                                    | (second as u32 - 0xdc00))
                            } else if (0xdc00..=0xdfff).contains(&first) {
                                return Err("unexpected low surrogate".into());
                            } else {
                                first as u32
                            };
                            let character = char::from_u32(code)
                                .ok_or_else(|| "invalid Unicode code point".to_string())?;
                            let mut buffer = [0u8; 4];
                            output.extend_from_slice(character.encode_utf8(&mut buffer).as_bytes());
                        }
                        _ => return Err("invalid JSON escape".into()),
                    }
                }
                0x00..=0x1f => return Err("control character in JSON string".into()),
                _ => output.push(byte),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
        let start = self.pos;
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
        } else {
            loop {
                self.parse_value(depth + 1)?;
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                        self.skip_ws();
                    }
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err("expected ',' or ']' in JSON array".into()),
                }
            }
        }
        let raw = std::str::from_utf8(&self.input[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON array".to_string())?
            .to_string();
        Ok(Value::Array(raw))
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
        self.pos += 1; // '{'
        let mut entries: Vec<(String, Value)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' in JSON object".into());
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.parse_value(depth + 1)?;
            // Match json.loads: the last duplicate value wins without moving
            // the key's original insertion position.
            if let Some((_, old)) = entries.iter_mut().find(|(name, _)| name == &key) {
                *old = value;
            } else {
                entries.push((key, value));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err("expected ',' or '}' in JSON object".into()),
            }
        }
        Ok(Value::Object(entries))
    }
}

fn merge(base: Value, override_value: Value) -> Value {
    match (base, override_value) {
        (Value::Object(mut base_entries), Value::Object(override_entries)) => {
            for (key, value) in override_entries {
                if let Some((_, old)) = base_entries.iter_mut().find(|(name, _)| name == &key) {
                    let old_value = std::mem::replace(old, Value::Null);
                    *old = merge(old_value, value);
                } else {
                    base_entries.push((key, value));
                }
            }
            Value::Object(base_entries)
        }
        (_, override_value) => override_value,
    }
}

fn write_string(value: &str, output: &mut String) {
    use std::fmt::Write as _;
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(output, "\\u{:04x}", c as u32);
            }
            c => output.push(c),
        }
    }
    output.push('"');
}

fn write_json(value: &Value, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        Value::Number(raw) | Value::Array(raw) => output.push_str(raw),
        Value::String(value) => write_string(value, output),
        Value::Object(entries) => {
            output.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_string(key, output);
                output.push(':');
                write_json(value, output);
            }
            output.push('}');
        }
    }
}

pub fn deep_merge_json(base: &str, override_json: &str) -> Result<String, String> {
    let base = Parser::new(base).parse()?;
    let override_value = Parser::new(override_json).parse()?;
    let merged = merge(base, override_value);
    let mut output = String::new();
    write_json(&merged, &mut output);
    Ok(output)
}

pub fn resolve_path(root: &str, raw: &str) -> Result<String, String> {
    let raw_path = Path::new(raw);
    let path: PathBuf = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        Path::new(root).join(raw_path)
    };
    Ok(path.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::{deep_merge_json, resolve_path};

    #[test]
    fn merge_preserves_defaults_and_replaces_arrays() {
        let merged = deep_merge_json(
            r#"{"a":{"x":1,"y":2},"list":[1,2],"keep":true}"#,
            r#"{"a":{"x":3},"list":[4],"new":"значение"}"#,
        ).unwrap();
        assert_eq!(merged, r#"{"a":{"x":3,"y":2},"list":[4],"keep":true,"new":"значение"}"#);
    }

    #[test]
    fn unicode_and_numbers_round_trip() {
        let merged = deep_merge_json(
            r#"{"number":9007199254740993,"text":"a\\n\\u0431"}"#,
            r#"{"other":"😀"}"#,
        ).unwrap();
        assert!(merged.contains("9007199254740993"));
        assert!(merged.contains("😀"));
        assert!(merged.contains("\\n"));
    }

    #[test]
    fn absolute_and_relative_paths_are_resolved() {
        assert_eq!(resolve_path("/tmp/root", "models/a.task").unwrap(), "/tmp/root/models/a.task");
        assert_eq!(resolve_path("/tmp/root", "/tmp/a.task").unwrap(), "/tmp/a.task");
    }
}
