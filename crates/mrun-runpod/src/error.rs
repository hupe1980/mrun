//! Typed errors. No variant ever carries the API key: messages come from response bodies, which
//! RunPod does not echo keys into, and transport errors are rendered without URLs' query strings
//! (mrun never puts the key in a URL).

/// What went wrong talking to RunPod.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// 401 or 403: the key is wrong, revoked, or not allowed this call.
    #[error("RunPod refused the API key (HTTP {status})")]
    Unauthorized { status: u16 },
    /// 404: no such pod or volume.
    #[error("not found")]
    NotFound,
    /// RunPod has no machine for the request right now: the GPU type is sold out (often despite
    /// a stock label), or no host of it meets the pod's minimums. Nothing was created.
    #[error("sold out: {message}")]
    SoldOut { message: String },
    /// Another non-2xx answer, with the message from the body.
    #[error("RunPod answered HTTP {status}: {message}")]
    Api { status: u16, message: String },
    /// Cloudflare in front of RunPod blocked the request (error 1010: the user agent).
    #[error("Cloudflare blocked the request (error 1010, user agent)")]
    Blocked,
    /// The request did not complete (DNS, TLS, connection, timeout).
    #[error("cannot reach RunPod: {0}")]
    Transport(String),
    /// The answer was not the expected JSON.
    #[error("unexpected answer from RunPod: {0}")]
    Decode(String),
}

impl Error {
    /// Maps a non-2xx status and its body.
    pub(crate) fn from_status(status: u16, body: &str) -> Self {
        if body.contains("error code: 1010") || body.contains("Error 1010") {
            return Self::Blocked;
        }
        match status {
            401 | 403 => Self::Unauthorized { status },
            404 => Self::NotFound,
            _ => {
                let message = message_of(body);
                if is_sold_out(&message) {
                    Self::SoldOut { message }
                } else {
                    Self::Api { status, message }
                }
            }
        }
    }

    /// Whether a create that ended with this error may still have created something: the answer
    /// got lost, was unreadable, or came from a gateway in front of RunPod.
    pub fn is_unconfirmed(&self) -> bool {
        matches!(
            self,
            Self::Transport(_) | Self::Decode(_) | Self::Api { status: 500.., .. }
        )
    }

    pub(crate) fn transport(error: &reqwest::Error) -> Self {
        // `without_url`: the URL never carries the key, but keep error text short and stable.
        let mut text = error.to_string();
        if let Some(url) = error.url() {
            text = text.replace(url.as_str(), url.path());
        }
        Self::Transport(text)
    }
}

/// RunPod reports a sold-out GPU only in the message.
fn is_sold_out(message: &str) -> bool {
    let message = message.to_ascii_lowercase();
    [
        "no instances currently available",
        "no longer any instances available",
        "does not have the resources",
    ]
    .iter()
    .any(|text| message.contains(text))
}

/// The `detail` (REST v2, RFC 9457, with its `errors`), `error` or `message` field of a JSON
/// body, else the first 240 characters of the text.
fn message_of(body: &str) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(detail) = value["detail"].as_str() {
            let errors: Vec<&str> = value["errors"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|e| e.as_str())
                .collect();
            return if errors.is_empty() {
                detail.to_string()
            } else {
                format!("{detail} ({})", errors.join("; "))
            };
        }
        for key in ["error", "message"] {
            match &value[key] {
                serde_json::Value::String(text) => return text.clone(),
                serde_json::Value::Object(map) => {
                    if let Some(serde_json::Value::String(text)) = map.get("message") {
                        return text.clone();
                    }
                }
                _ => {}
            }
        }
        if let Some(text) = value["errors"][0]["message"].as_str() {
            return text.to_string();
        }
    }
    body.chars()
        .take(240)
        .collect::<String>()
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_map_to_variants() {
        assert!(matches!(
            Error::from_status(403, ""),
            Error::Unauthorized { status: 403 }
        ));
        assert!(matches!(Error::from_status(404, "{}"), Error::NotFound));
        assert!(matches!(
            Error::from_status(403, "<html>error code: 1010</html>"),
            Error::Blocked
        ));
        let Error::Api { status, message } =
            Error::from_status(400, r#"{"error":"no GPU of that type is available"}"#)
        else {
            panic!()
        };
        assert_eq!(
            (status, message.as_str()),
            (400, "no GPU of that type is available")
        );
        let Error::Api { message, .. } =
            Error::from_status(500, r#"{"errors":[{"message":"boom"}]}"#)
        else {
            panic!()
        };
        assert_eq!(message, "boom");
        let body = r#"{"title":"Unprocessable Entity","status":422,"detail":"Validation failed",
            "errors":["additional properties 'x' not allowed"]}"#;
        assert_eq!(
            Error::from_status(422, body).to_string(),
            "RunPod answered HTTP 422: Validation failed (additional properties 'x' not allowed)"
        );
    }

    #[test]
    fn sold_out_is_told_apart_from_other_errors() {
        for text in [
            "create pod: There are no instances currently available",
            "There are no longer any instances available with the requested specifications.",
            "This machine does not have the resources to deploy your pod.",
        ] {
            let error = Error::from_status(500, &format!(r#"{{"error":"{text}"}}"#));
            assert!(matches!(error, Error::SoldOut { .. }), "{text}");
            assert!(!error.is_unconfirmed(), "nothing was created");
        }
        assert!(matches!(
            Error::from_status(500, r#"{"error":"boom"}"#),
            Error::Api { status: 500, .. }
        ));
    }

    #[test]
    fn a_lost_answer_may_have_created_a_pod_a_refusal_did_not() {
        assert!(Error::Transport("timed out".into()).is_unconfirmed());
        assert!(Error::Decode("eof".into()).is_unconfirmed());
        assert!(Error::from_status(504, "gateway timeout").is_unconfirmed());
        assert!(!Error::from_status(400, "bad input").is_unconfirmed());
        assert!(!Error::from_status(401, "").is_unconfirmed());
    }
}
