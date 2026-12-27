//! `mrun cache clear`: drops the running server's prefix cache.

use crate::cli::server;
use crate::errors::{CliError, Code};

#[derive(Debug, clap::Subcommand)]
pub enum CacheCommand {
    /// Drop all cached state of the running server (after the running request, if any).
    Clear {
        /// Port of the server.
        #[arg(long, env = "MRUN_PORT", default_value_t = server::default_port())]
        port: u16,
    },
}

pub fn run(command: CacheCommand) -> u8 {
    let CacheCommand::Clear { port } = command;
    super::exit(clear(port))
}

fn clear(port: u16) -> Result<(), CliError> {
    let (status, body) = server::request(port, "POST", "/mrun/cache/clear")?;
    if status != 200 {
        let message = body["error"]["message"].as_str().map(str::to_string);
        return Err(CliError::new(
            Code::ServerUnreachable,
            format!(
                "the cache was not cleared: {}",
                message.unwrap_or_else(|| format!("the server answered {status}"))
            ),
        )
        .hint("'mrun ps' shows whether the model is still loading"));
    }
    super::info(&format!(
        "cleared {} branches ({} MiB) and the live conversation",
        body["branches_dropped"],
        body["bytes_freed"].as_u64().unwrap_or(0) >> 20
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn a_refused_clear_is_an_error() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0; 1024]);
            let body = r#"{"error":{"message":"the model is loading"}}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        });
        let error = clear(port).unwrap_err();
        assert!(error.message.contains("the model is loading"), "{error}");
    }
}
