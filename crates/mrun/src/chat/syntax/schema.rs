//! What the XML syntax needs to know of a tool's JSON Schema: a parameter's types, through
//! local references.

use serde_json::Value;

/// References followed, and alternatives nested, at most this deep (a schema may be recursive).
const MAX_HOPS: u32 = 8;

/// `schema` after its local `$ref`s (`#/$defs/Name`) in `root`.
pub fn resolve<'a>(root: &'a Value, mut schema: &'a Value) -> &'a Value {
    for _ in 0..MAX_HOPS {
        let target = schema["$ref"]
            .as_str()
            .and_then(|r| root.pointer(r.strip_prefix('#')?));
        match target {
            Some(target) => schema = target,
            None => break,
        }
    }
    schema
}

/// The declared types of `schema`, lowercase: its own and those of its
/// `anyOf`/`oneOf`/`allOf` alternatives. Empty when nothing is declared.
pub fn types(root: &Value, schema: &Value) -> Vec<String> {
    let mut out = Vec::new();
    add_types(root, schema, MAX_HOPS, &mut out);
    out
}

fn add_types(root: &Value, schema: &Value, hops: u32, out: &mut Vec<String>) {
    let schema = resolve(root, schema);
    match &schema["type"] {
        Value::String(t) => out.push(t.to_ascii_lowercase()),
        Value::Array(list) => out.extend(
            list.iter()
                .filter_map(Value::as_str)
                .map(str::to_ascii_lowercase),
        ),
        _ => {}
    }
    if hops == 0 {
        return;
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        for alternative in schema[key].as_array().into_iter().flatten() {
            add_types(root, alternative, hops - 1, out);
        }
    }
}

/// How deeply arrays and objects nest in `value`.
pub fn depth(value: &Value) -> usize {
    match value {
        Value::Array(items) => 1 + items.iter().map(depth).max().unwrap_or(0),
        Value::Object(object) => 1 + object.values().map(depth).max().unwrap_or(0),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn types_follow_references_and_alternatives() {
        let root = json!({"$defs": {"Path": {"type": "String"},
            "Maybe": {"anyOf": [{"$ref": "#/$defs/Path"}, {"type": "null"}]},
            "Loop": {"allOf": [{"$ref": "#/$defs/Loop"}, {"$ref": "#/$defs/Loop"}]}}});
        let of = |schema: Value| types(&root, &schema);
        assert_eq!(of(json!({"$ref": "#/$defs/Maybe"})), ["string", "null"]);
        assert_eq!(
            of(json!({"type": ["integer", "null"]})),
            ["integer", "null"]
        );
        assert!(of(json!({"$ref": "#/$defs/Loop"})).is_empty());
        assert!(of(json!({"$ref": "https://example.com/x"})).is_empty());
        assert!(of(json!(true)).is_empty());
    }
}
