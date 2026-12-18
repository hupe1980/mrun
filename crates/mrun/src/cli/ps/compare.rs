//! A comparison is a projection of one status response, never a session lookup.
use super::{Duration, Value, server};
use serde_json::json;

const SAFE: u64 = (1 << 53) - 1;
const MEASURES: [&str; 6] = [
    "total_us",
    "queue_us",
    "prefill_us",
    "worker_first_us",
    "processed",
    "generated",
];

pub(super) fn ids(text: &str) -> Result<[u64; 2], &'static str> {
    let err = "use two distinct positive request numbers, e.g. 41,42";
    let (a, b) = text.split_once(',').ok_or(err)?;
    let parse = |s: &str| {
        s.parse::<u64>()
            .ok()
            .filter(|n| (1..=SAFE).contains(n) && s.bytes().all(|c| c.is_ascii_digit()))
            .ok_or(err)
    };
    let pair = [parse(a)?, parse(b)?];
    (pair[0] != pair[1]).then_some(pair).ok_or(err)
}
fn number(v: &Value) -> Option<u64> {
    v.as_u64().filter(|n| *n <= SAFE)
}

fn row(v: &Value) -> Option<Value> {
    let timing = v["timing"].as_object()?;
    let prompt = number(&v["prompt_tokens"])?;
    let cached = number(&v["cached"])?;
    let processed = number(&v["processed"])?;
    if cached + processed != prompt {
        return None;
    }
    let label = |key: &str, allowed: &[&str]| {
        v[key]
            .as_str()
            .filter(|s| allowed.contains(s))
            .unwrap_or("unknown")
    };
    let mut out = json!({"id":number(&v["id"])?, "protocol":label("api",&["chat","messages","responses"]),
        "terminal":label("stop",&["end","stopped","error"]), "prompt":prompt,"cached":cached,"processed":processed,
        "generated":number(&v["generated"])?});
    for field in &MEASURES[..4] {
        let key = if *field == "worker_first_us" {
            "worker_ttft_us"
        } else {
            *field
        };
        if let Some(n) = timing.get(key).filter(|n| !n.is_null()) {
            out[*field] = number(n)?.into();
        } else {
            out[*field] = Value::Null;
        }
    }
    Some(out)
}
fn comparison(status: &Value, pair: [u64; 2]) -> Option<Value> {
    let generation = status["generation"].as_str()?;
    if !matches!(generation.as_bytes().first(), Some(b'1'..=b'9'))
        || status["schema_version"] != 1
        || status["turn_diagnostics"] != true
        || generation.parse::<u64>().ok()? == 0
        || status["model"]["id"].as_str()?.is_empty()
        || !status["pool"].is_null()
        || !status["pod"].is_null()
        || status["remote"] == true
    {
        return None;
    }
    let records = status["finished"].as_array()?;
    if !(2..=20).contains(&records.len()) {
        return None;
    }
    let mut seen = std::collections::HashSet::new();
    for r in records {
        let id = number(&r["id"])?;
        if id == 0 || !seen.insert(id) {
            return None;
        }
    }
    let find = |id: u64| row(records.iter().find(|r| r["id"] == id)?);
    let (a, b) = (find(pair[0])?, find(pair[1])?);
    let complete = [&a, &b]
        .iter()
        .all(|r| r["terminal"] == "end" && r["protocol"] != "unknown" && r["total_us"].is_number());
    let mut delta = Value::Null;
    if complete {
        for key in MEASURES {
            delta[key] = json!(a[key].as_i64().zip(b[key].as_i64()).map(|(x, y)| y - x));
        }
    }
    Some(json!({"schema_version":1,"rows":[a,b],"complete":complete,"delta":delta}))
}

pub(super) fn run(port: u16, pair: [u64; 2], as_json: bool) -> u8 {
    let Some(result) = server::bounded_get(
        port,
        "/mrun/status",
        2 * 1024 * 1024,
        std::time::Instant::now() + Duration::from_secs(2),
    )
    .ok()
    .flatten()
    .and_then(|v| comparison(&v, pair)) else {
        eprintln!("Comparison unavailable. Check local timings and recent IDs with mrun ps.");
        return 1;
    };
    if as_json {
        println!("{result}");
        return 0;
    }
    for r in result["rows"].as_array().unwrap() {
        println!(
            "#{} · {} · {} · {} of {} prompt tokens cached",
            r["id"],
            r["protocol"].as_str().unwrap(),
            r["terminal"].as_str().unwrap(),
            r["cached"],
            r["prompt"]
        );
    }
    println!("{:<18} {:>12} {:>12} {:>12}", "Measure", "A", "B", "B − A");
    for key in MEASURES {
        let cell = |i: usize| {
            result["rows"][i][key]
                .as_i64()
                .map_or_else(|| "—".into(), |n| n.to_string())
        };
        let delta = result["delta"][key]
            .as_i64()
            .map_or_else(|| "—".into(), |n| format!("{n:+}"));
        println!("{:<18} {:>12} {:>12} {:>12}", key, cell(0), cell(1), delta);
    }
    println!("Descriptive only. Worker first includes prefill. Times in µs. — unavailable.");
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    fn status() -> Value {
        let row = |id, q, p, w| json!({"id":id,"api":"chat","stop":"end","prompt_tokens":1000,"cached":200,"processed":800,"generated":70,"excerpt":"SECRET","timing":{"queue_us":q,"prefill_us":p,"worker_ttft_us":w,"total_us":3200000}});
        json!({"schema_version":1,"model":{"id":"SECRET"},"turn_diagnostics":true,"generation":"18446744073709551615","finished":[row(41,100000,1200000,1300000),row(42,900000,400000,500000)]})
    }
    #[test]
    fn compare_sign_and_null() {
        let mut v = status();
        let cmp = |s: &Value| comparison(s, [41, 42]).unwrap();
        assert_eq!(
            cmp(&v)["delta"],
            json!({"processed":0,"generated":0,"queue_us":800000,"prefill_us":-800000,"worker_first_us":-800000,"total_us":0})
        );
        let fixtures: Value =
            serde_json::from_str(include_str!("../../../ui/tests/fixtures/comparison.json"))
                .unwrap();
        for case in fixtures.as_array().unwrap() {
            let mut s = status();
            let b = &mut s["finished"][1];
            for key in ["stop", "generated"] {
                if let Some(value) = case.get(key) {
                    b[key] = value.clone()
                }
            }
            if let Some(values) = case["timing"].as_object() {
                for (field, n) in values {
                    b["timing"][field] = n.clone()
                }
            }
            let pair = if case["swap"] == true {
                [42, 41]
            } else {
                [41, 42]
            };
            let result = comparison(&s, pair).unwrap();
            assert_eq!(
                result["delta"][case["field"].as_str().unwrap()],
                case["expected"],
                "{case}"
            );
            assert_eq!(result["complete"], case["stop"] != "stopped");
            assert!(!result.to_string().contains("SECRET"));
        }
        v["finished"][1]["timing"]["worker_ttft_us"] = Value::Null;
        for stop in ["stopped", "error", "\x1b[31mSECRET"] {
            v["finished"][1]["stop"] = stop.into();
            assert!(cmp(&v)["delta"].is_null());
            assert!(!cmp(&v).to_string().contains("SECRET"));
        }
        v["finished"][1]["generated"] = (SAFE + 1).into();
        assert!(comparison(&v, [41, 42]).is_none());
    }
    #[test]
    fn frozen_ring() {
        for bad in ["0,1", "1,1", "1,2,3", "a,b", "1,9007199254740992"] {
            assert!(ids(bad).is_err());
        }
        for (key, value) in [
            ("remote", json!(true)),
            ("pool", json!({})),
            ("turn_diagnostics", json!(false)),
            ("generation", Value::Null),
            ("finished", json!([])),
        ] {
            let mut s = status();
            s[key] = value;
            assert!(comparison(&s, [41, 42]).is_none());
        }
        let mut s = status();
        for n in 43..=61 {
            let mut r = s["finished"][0].clone();
            r["id"] = n.into();
            s["finished"].as_array_mut().unwrap().push(r);
            assert_eq!(comparison(&s, [41, 42]).is_some(), n <= 60);
        }
        let mut s = status();
        s["finished"][1]["id"] = 41.into();
        assert!(comparison(&s, [41, 42]).is_none());
    }
}
