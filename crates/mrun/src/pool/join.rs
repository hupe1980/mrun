//! Joining a pool: numeric comparison with a commitment, as Bluetooth pairing. All
//! messages go over TLS, where each side sees the certificate the other proved it holds.
//!
//! 1. The member sends [`Hello`] with a commitment: a hash of its certificate and a fresh nonce.
//! 2. The host answers with its own fresh nonce ([`Welcome`]).
//! 3. The member reveals its nonce; the host checks it against the commitment.
//! 4. Both show [`code`]: six digits of a hash of both certificates and both nonces. The host
//!    admits, the member confirms, and each pins the other's certificate.
//!
//! A Mac in the middle has another certificate, so the two codes differ, and it cannot search
//! for one that matches: the member's nonce is fixed before the host's is known, and the host's
//! is sent before the member's is known. Each try is one guess in a million. A try dropped before
//! step 3 shows nothing to anyone, so the host counts hellos, not codes: at most [`MAX_ASKED`] in
//! [`JOIN_WINDOW`], and one reveal for each. A join not decided within the window expires;
//! nothing is stored until both said yes.

use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

/// How long a join may wait for both answers.
pub const JOIN_WINDOW: Duration = Duration::from_secs(120);

/// How many joins a host lets ask within [`JOIN_WINDOW`].
pub const MAX_ASKED: usize = 10;

/// SHA-256 of `parts`, each with its length, for one `purpose`.
fn digest(purpose: &str, parts: &[&[u8]]) -> [u8; 32] {
    let mut hash = Sha256::new().chain_update(purpose);
    for part in parts {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    hash.finalize().into()
}

/// What the member sends before it learns the host's nonce (hex).
pub fn commitment(member_cert: &[u8], member_nonce: &str) -> String {
    digest(
        "mrun pool commitment",
        &[member_cert, member_nonce.as_bytes()],
    )
    .iter()
    .map(|b| format!("{b:02x}"))
    .collect()
}

/// The six digits both Macs show.
pub fn code(host_cert: &[u8], member_cert: &[u8], host_nonce: &str, member_nonce: &str) -> String {
    let digest = digest(
        "mrun pool code",
        &[
            host_cert,
            member_cert,
            host_nonce.as_bytes(),
            member_nonce.as_bytes(),
        ],
    );
    let n = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) % 1_000_000;
    format!("{n:06}")
}

/// `482 913`: the code as both Macs print it.
pub fn spaced(code: &str) -> String {
    match code.len() {
        6 => format!("{} {}", &code[..3], &code[3..]),
        _ => code.to_string(),
    }
}

/// What a Mac says about itself to join, or (without a commitment) to rejoin.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Hello {
    pub name: String,
    pub chip: String,
    pub memory_bytes: u64,
    /// `adapter` or `battery`.
    pub power: String,
    pub protocol: u32,
    /// [`commitment`] to the nonce revealed next.
    #[serde(default)]
    pub commitment: String,
    /// The joining Mac's pool port, where the host reaches it.
    pub port: u16,
}

impl Hello {
    /// Its name and chip stand next to the code the host's owner compares: short, and nothing
    /// that could move or hide text in a terminal.
    pub fn printable(&self) -> bool {
        [&self.name, &self.chip, &self.power]
            .iter()
            .all(|t| t.chars().count() <= 64 && printable(t))
    }
}

/// Text another Mac chose, fit to stand next to a code or an id: no control characters and none
/// that reorder what follows them.
pub fn printable(text: &str) -> bool {
    !text.chars().any(|c| {
        c.is_control()
            || matches!(c, '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
    })
}

/// The host's answer to a hello.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Welcome {
    pub pool: String,
    pub host: String,
    pub nonce: String,
    /// The pool's model traffic is not encrypted (its host's choice; constitution IV).
    #[serde(default)]
    pub unencrypted: bool,
}

/// How a join ended without a membership.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Refused {
    Declined,
    Expired,
}

/// A Mac that said hello: it may reveal its nonce once.
#[derive(Debug)]
pub struct Asked {
    pub certificate: Vec<u8>,
    /// Taken by its reveal; the entry stays for the count until its window ends.
    pub hello: Option<Hello>,
    pub nonce: String,
    pub since: Instant,
}

/// Records a hello and returns the host's nonce for it, unless too many Macs asked lately.
pub fn ask(
    asked: &mut Vec<Asked>,
    certificate: &[u8],
    hello: Hello,
    now: Instant,
) -> std::io::Result<Option<String>> {
    asked.retain(|a| now.duration_since(a.since) <= JOIN_WINDOW);
    if asked.len() >= MAX_ASKED {
        return Ok(None);
    }
    let nonce = nonce()?;
    asked.push(Asked {
        certificate: certificate.to_vec(),
        hello: Some(hello),
        nonce: nonce.clone(),
        since: now,
    });
    Ok(Some(nonce))
}

/// The member's reveal: its last hello and the code to show. `None` when it said no hello, has
/// revealed already, or the nonce is not the one it committed to; every reveal ends the try.
pub fn reveal(
    asked: &mut [Asked],
    host_cert: &[u8],
    member_cert: &[u8],
    member_nonce: &str,
    now: Instant,
) -> Option<(Hello, String)> {
    let last = asked
        .iter_mut()
        .rev()
        .find(|a| a.certificate == member_cert)
        .filter(|a| now.duration_since(a.since) <= JOIN_WINDOW)?;
    let hello = last.hello.take()?;
    (commitment(member_cert, member_nonce) == hello.commitment).then(|| {
        let code = code(host_cert, member_cert, &last.nonce, member_nonce);
        (hello, code)
    })
}

/// A join the host has not decided yet.
#[derive(Debug)]
pub struct Waiting {
    pub mac_id: String,
    pub certificate: Vec<u8>,
    pub hello: Hello,
    pub code: String,
    pub since: Instant,
    /// `Some(true)` admitted, `Some(false)` declined.
    pub decision: tokio::sync::watch::Sender<Option<bool>>,
}

impl Waiting {
    pub fn expired(&self, now: Instant) -> bool {
        now.duration_since(self.since) > JOIN_WINDOW
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "mac_id": self.mac_id,
            "name": self.hello.name,
            "chip": self.hello.chip,
            "memory_bytes": self.hello.memory_bytes,
            "power": self.hello.power,
            "code": self.code,
            "waiting_s": self.since.elapsed().as_secs(),
        })
    }
}

/// Waits until the host decides `waiting`'s join, or its window ends.
pub async fn decided(
    mut decision: tokio::sync::watch::Receiver<Option<bool>>,
    since: Instant,
) -> Result<(), Refused> {
    let left = JOIN_WINDOW.saturating_sub(since.elapsed());
    let wait = decision.wait_for(Option::is_some);
    match tokio::time::timeout(left, wait).await {
        Ok(Ok(answer)) if *answer == Some(true) => Ok(()),
        Ok(Ok(_)) | Ok(Err(_)) => Err(Refused::Declined),
        Err(_) => Err(Refused::Expired),
    }
}

/// 16 random bytes, hex.
pub fn nonce() -> std::io::Result<String> {
    crate::remote::random_hex(16)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOST: &[u8] = b"host cert";
    const MEMBER: &[u8] = b"member cert";
    const MALLORY: &[u8] = b"mallory cert";

    fn hello(certificate: &[u8], nonce: &str) -> Hello {
        Hello {
            name: "Anna's MacBook Pro".into(),
            chip: "Apple M4 Pro".into(),
            memory_bytes: 48 << 30,
            power: "adapter".into(),
            protocol: 2,
            commitment: commitment(certificate, nonce),
            port: 8486,
        }
    }

    #[test]
    fn both_sides_compute_the_same_code_and_a_substitute_changes_it() {
        let c = code(HOST, MEMBER, "n1", "n2");
        assert_eq!(c.len(), 6);
        assert!(c.chars().all(|d| d.is_ascii_digit()));
        assert_eq!(code(HOST, MEMBER, "n1", "n2"), c);
        assert_ne!(
            code(MALLORY, MEMBER, "n1", "n2"),
            c,
            "a Mac in the middle shows another code"
        );
        assert_ne!(code(HOST, MALLORY, "n1", "n2"), c);
        assert_ne!(
            code(HOST, MEMBER, "n1", "n3"),
            c,
            "fresh nonces, fresh code"
        );
        // Length prefixes: moving bytes between the parts changes the code.
        assert_ne!(code(b"ab", b"c", "", ""), code(b"a", b"bc", "", ""));
        assert_ne!(code(HOST, MEMBER, "ab", "c"), code(HOST, MEMBER, "a", "bc"));
        assert_eq!(spaced("482913"), "482 913");
    }

    /// Mallory relays between Anna and Ben with her own certificate on each side: whatever she
    /// passes on, the codes differ, and she can neither copy a commitment nor change her nonce.
    #[test]
    fn a_relay_with_its_own_keys_shows_other_codes() {
        let now = Instant::now();
        let mut asked = Vec::new();
        let hers = hello(MALLORY, "mallory's nonce");
        let host_nonce = ask(&mut asked, MALLORY, hers, now).unwrap().unwrap();
        // Towards Anna she passes on Ben's nonce; Anna then reveals hers.
        let anna = code(MALLORY, MEMBER, &host_nonce, "anna's nonce");
        let (_, ben) = reveal(&mut asked, HOST, MALLORY, "mallory's nonce", now).unwrap();
        assert_ne!(anna, ben);

        // Anna's own commitment, passed on, does not open for Mallory's certificate.
        ask(&mut asked, MALLORY, hello(MEMBER, "anna's nonce"), now).unwrap();
        assert!(reveal(&mut asked, HOST, MALLORY, "anna's nonce", now).is_none());
    }

    #[test]
    fn a_changed_reveal_is_refused_and_ends_the_try() {
        let now = Instant::now();
        let mut asked = Vec::new();
        assert!(
            reveal(&mut asked, HOST, MEMBER, "n", now).is_none(),
            "no hello, no code"
        );
        ask(&mut asked, MEMBER, hello(MEMBER, "n"), now).unwrap();
        assert!(reveal(&mut asked, HOST, MEMBER, "another", now).is_none());
        assert!(
            reveal(&mut asked, HOST, MEMBER, "n", now).is_none(),
            "one reveal for each hello"
        );
        let nonce = ask(&mut asked, MEMBER, hello(MEMBER, "n"), now)
            .unwrap()
            .unwrap();
        let (_, shown) = reveal(&mut asked, HOST, MEMBER, "n", now).unwrap();
        assert_eq!(shown, code(HOST, MEMBER, &nonce, "n"));
    }

    /// Hellos dropped before the reveal would otherwise be free guesses at the code Anna shows.
    #[test]
    fn a_host_answers_a_few_hellos_in_a_window() {
        let now = Instant::now();
        let mut asked = Vec::new();
        for i in 0..MAX_ASKED {
            let certificate = format!("certificate {i}");
            let hello = hello(certificate.as_bytes(), "n");
            assert!(
                ask(&mut asked, certificate.as_bytes(), hello, now)
                    .unwrap()
                    .is_some()
            );
        }
        assert_eq!(
            ask(&mut asked, MEMBER, hello(MEMBER, "n"), now).unwrap(),
            None
        );
        let later = now + JOIN_WINDOW + Duration::from_secs(1);
        assert!(reveal(&mut asked, HOST, b"certificate 0", "n", later).is_none());
        assert!(
            ask(&mut asked, MEMBER, hello(MEMBER, "n"), later)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn names_that_could_cover_the_code_are_refused() {
        let mut h = hello(MEMBER, "n");
        assert!(h.printable());
        h.name = "Anna\u{1b}[8m".into();
        assert!(!h.printable());
        h.name = "Anna\u{202e}cba".into();
        assert!(!h.printable());
        h.name = "A".repeat(65);
        assert!(!h.printable());
    }

    #[tokio::test]
    async fn a_join_is_admitted_declined_or_expires() {
        let (tx, rx) = tokio::sync::watch::channel(None);
        tx.send_replace(Some(true));
        assert_eq!(decided(rx, Instant::now()).await, Ok(()));
        let (tx, rx) = tokio::sync::watch::channel(None);
        tx.send_replace(Some(false));
        assert_eq!(decided(rx, Instant::now()).await, Err(Refused::Declined));
        let (_tx, rx) = tokio::sync::watch::channel(None);
        let long_ago = Instant::now() - JOIN_WINDOW - Duration::from_secs(1);
        assert_eq!(decided(rx, long_ago).await, Err(Refused::Expired));
    }
}
