// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-web open`: the Computer page as an app. One command that serves
//! blut-web if it is not running and opens the page, with its launch token,
//! in the desktop's browser (docs/GUI.md, "Use it as an app").
//!
//! 1. It asks `http://BIND/healthz` (loopback only). blut-web answering is
//!    used as it is; nothing answering, it starts `blut-web --computer
//!    --bind BIND --cli CLI` detached, its output in `web-gui/open.log`
//!    beside the audit log; anything else answering is an error.
//! 2. It reads the launch URL the server wrote ([`announce`]) to
//!    `web-gui/computer-PORT.url` (mode 0600), or the editor's
//!    (`gui-PORT.url`) for a server started with `--workspace`, takes it
//!    only in the one form the server writes, and asks
//!    `GET /api/host/session` with its token.
//!    A token the server does not take (a file an earlier server left) is
//!    not used: the page opens without it and says how to get one.
//! 3. It writes a private page, `web-gui/open.html` (mode 0600, in the 0700
//!    directory), that sends the browser on to the URL, and opens that file
//!    with `xdg-open`; or it prints the URL (`--print-url`).
//!
//! The token is on no command line: not `xdg-open`'s, not the browser's,
//! not the server's (every local account can read those from `/proc`). It
//! travels in the URL's fragment, which a browser never sends to a server.
//! A browser confined away from `~/.local/state` (a snap or a flatpak)
//! cannot read the page: `--print-url`, and paste.

use std::io::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use crate::gui::security::Access;

/// The launch URL's file for a server on `port`, in `state_dir`.
pub fn url_file(state_dir: &Path, port: u16) -> PathBuf {
    state_dir.join(format!("computer-{port}.url"))
}

/// Tell the operator how to open the Computer page of a server on `port`
/// with the access rules `access`: write the launch URL to
/// [`url_file`] (mode 0600), and print the URL only when stderr is a
/// terminal (never into a service's journal). Returns the file's path.
pub fn announce(state_dir: &Path, access: &Access, port: u16) -> std::io::Result<PathBuf> {
    use std::io::IsTerminal as _;
    let path = url_file(state_dir, port);
    let url = access.url_for("/host");
    let tmp = state_dir.join(format!(".computer-{port}.url.{}", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    {
        let mut file = options.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        writeln!(file, "{url}")?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, &path)?;
    if std::io::stderr().is_terminal() {
        eprintln!("blut-web: the Computer page is at {url}");
    } else {
        eprintln!(
            "blut-web: the Computer page's URL (with its launch token) is in {}",
            path.display()
        );
    }
    Ok(path)
}

/// The Computer page's launch URL in `state_dir` for a server bound to
/// `bind`, and its token: the file [`announce`] writes for `--computer`, or
/// the editor's (`gui-PORT.url`, the same token) for `--workspace`. Taken
/// only in exactly the form the server writes: `http://BIND/host#token=`
/// (or `/plan#token=`) and 64 hex digits.
pub fn read_url(state_dir: &Path, bind: SocketAddr) -> Option<(String, String)> {
    let token =
        read_token(&url_file(state_dir, bind.port()), state_dir, bind, "/host").or_else(|| {
            let gui = state_dir.join(format!("gui-{}.url", bind.port()));
            read_token(&gui, state_dir, bind, "/plan")
        })?;
    Some((format!("http://{bind}/host#token={token}"), token))
}

/// The token of the launch URL in `path`, for `page` on `bind`.
fn read_token(path: &Path, state_dir: &Path, bind: SocketAddr, page: &str) -> Option<String> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 4096 {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        // Private, and owned by whoever owns the private directory it is in:
        // a file anyone else could write is not trusted.
        let dir = std::fs::metadata(state_dir).ok()?;
        if meta.uid() != dir.uid() || meta.mode() & 0o077 != 0 || dir.mode() & 0o077 != 0 {
            return None;
        }
    }
    let text = std::fs::read_to_string(path).ok()?;
    let token = text
        .trim()
        .strip_prefix(&format!("http://{bind}{page}#token="))?;
    (token.len() == 64 && token.chars().all(|c| c.is_ascii_hexdigit())).then(|| token.to_string())
}

/// `blut-web open`.
#[derive(clap::Args, Debug, Clone)]
pub struct OpenArgs {
    /// The address blut-web serves on. Loopback only.
    #[arg(long, default_value = "127.0.0.1:7838")]
    pub bind: SocketAddr,
    /// The CLI a blut-web this starts shells out to (its `--cli`).
    #[arg(long, default_value = "blut")]
    pub cli: PathBuf,
    /// The audit log of the blut-web to open (its `--audit`): the launch URL
    /// is in `web-gui/` beside it. Default: `$XDG_STATE_HOME/blut/audit.jsonl`.
    #[arg(long)]
    pub audit: Option<PathBuf>,
    /// Print the page's URL, with its token, instead of opening a browser.
    #[arg(long)]
    pub print_url: bool,
    /// How long to wait, in seconds, for a blut-web this starts.
    #[arg(long, default_value_t = 20)]
    pub wait: u64,
}

/// What answers on the address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Up {
    BlutWeb,
    Nothing,
    Other,
}

/// A GET of `path` on this machine's `bind`, with `bearer` when given: the
/// status, and the first 64 KiB of the answer.
async fn get(bind: SocketAddr, path: &str, bearer: Option<&str>) -> std::io::Result<(u16, String)> {
    let limit = Duration::from_secs(3);
    let mut stream = tokio::time::timeout(limit, tokio::net::TcpStream::connect(bind))
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "connect"))??;
    let auth = bearer
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let request = format!("GET {path} HTTP/1.1\r\nHost: {bind}\r\n{auth}Connection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await?;
    let mut answer = Vec::new();
    tokio::time::timeout(
        limit,
        (&mut stream).take(64 * 1024).read_to_end(&mut answer),
    )
    .await
    .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "read"))??;
    let text = String::from_utf8_lossy(&answer).into_owned();
    let status = text
        .strip_prefix("HTTP/1.1 ")
        .and_then(|rest| rest.get(..3))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    Ok((status, text))
}

async fn up(bind: SocketAddr) -> Up {
    match get(bind, "/healthz", None).await {
        Ok((200, text)) if text.contains("\"service\":\"blut-web\"") => Up::BlutWeb,
        Ok(_) => Up::Other,
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => Up::Nothing,
        Err(_) => Up::Other,
    }
}

/// Start `blut-web --computer` detached, its output appended to `log`.
fn start(args: &OpenArgs, log: &Path) -> anyhow::Result<u32> {
    let exe = std::env::current_exe().context("find the blut-web binary")?;
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let out = options
        .open(log)
        .with_context(|| format!("open {}", log.display()))?;
    let err = out.try_clone()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--computer")
        .arg("--bind")
        .arg(args.bind.to_string())
        .arg("--cli")
        .arg(&args.cli);
    if let Some(audit) = &args.audit {
        cmd.arg("--audit").arg(audit);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(out)
        .stderr(err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    let child = cmd.spawn().context("start blut-web")?;
    Ok(child.id())
}

/// The page's URL, after starting blut-web if nothing serves `args.bind`.
/// `None` for the token when the server's controls are off or its token
/// could not be had; the second value says why, for the person.
async fn page_url(args: &OpenArgs, state_dir: &Path) -> anyhow::Result<(String, Option<String>)> {
    let bind = args.bind;
    let plain = format!("http://{bind}/host");
    let started = match up(bind).await {
        Up::BlutWeb => None,
        Up::Nothing => {
            let log = state_dir.join("open.log");
            let pid = start(args, &log)?;
            eprintln!(
                "blut-web open: started blut-web (pid {pid}) on {bind}; its log is {}",
                log.display()
            );
            Some(log)
        }
        Up::Other => bail!("something other than blut-web answers on {bind}: give another --bind"),
    };
    let deadline = Instant::now() + Duration::from_secs(args.wait);
    loop {
        if up(bind).await == Up::BlutWeb {
            match read_url(state_dir, bind) {
                Some((url, token)) => match get(bind, "/api/host/session", Some(&token)).await {
                    Ok((200, _)) => return Ok((url, None)),
                    Ok((404, _)) if started.is_none() => {
                        return Ok((plain, Some(off_note())));
                    }
                    _ if started.is_none() => {
                        return Ok((plain, Some(stale_note(state_dir, bind))));
                    }
                    _ => {}
                },
                None if started.is_none() => {
                    let note = match get(bind, "/api/host/session", None).await {
                        Ok((404, _)) => off_note(),
                        _ => stale_note(state_dir, bind),
                    };
                    return Ok((plain, Some(note)));
                }
                None => {}
            }
        }
        if Instant::now() >= deadline {
            match started {
                Some(log) => bail!(
                    "blut-web did not come up on {bind} within {} s; see {}",
                    args.wait,
                    log.display()
                ),
                None => bail!("blut-web on {bind} stopped answering"),
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

fn off_note() -> String {
    "the blut-web on this address has the Computer page's controls off: restart it with \
     --computer, or stop it and run `blut-web open` again"
        .to_string()
}

fn stale_note(state_dir: &Path, bind: SocketAddr) -> String {
    format!(
        "no launch token the blut-web on {bind} takes is in {}: paste its token into the \
         page, or restart it",
        url_file(state_dir, bind.port()).display()
    )
}

/// `blut-web open` (see the module documentation). `audit` is the audit log
/// when `--audit` is not given.
pub async fn run(args: OpenArgs, default_audit: PathBuf) -> anyhow::Result<()> {
    if !args.bind.ip().is_loopback() {
        bail!(
            "blut-web open serves and opens this machine's own page: give a loopback --bind \
             (the default is 127.0.0.1:7838)"
        );
    }
    let audit = args.audit.clone().unwrap_or(default_audit);
    let dir = audit
        .parent()
        .map(|d| d.join("web-gui"))
        .unwrap_or_else(|| PathBuf::from("web-gui"));
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    }
    let (url, note) = page_url(&args, &dir).await?;
    if let Some(note) = note {
        eprintln!("blut-web open: {note}");
    }
    if args.print_url {
        println!("{url}");
        return Ok(());
    }
    let page = launch_page(&dir, &url).context("write the page that opens the Computer page")?;
    let mut opener = std::process::Command::new("xdg-open");
    opener
        .arg(&page)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // xdg-open usually hands the URL to a running browser and exits; one
    // that stays (a browser it started in the foreground) is left running.
    let opened = match tokio::process::Command::from(opener).spawn() {
        Ok(mut child) => match tokio::time::timeout(Duration::from_secs(10), child.wait()).await {
            Ok(Ok(status)) => status.success(),
            Ok(Err(_)) => false,
            Err(_) => true,
        },
        Err(_) => false,
    };
    if !opened {
        use std::io::IsTerminal as _;
        eprintln!(
            "blut-web open: could not open a browser; open {} in one",
            page.display()
        );
        // The URL itself only to a terminal, never to a log.
        if std::io::stdout().is_terminal() {
            println!("{url}");
        }
    }
    Ok(())
}

/// The page `xdg-open` is given: `state_dir/open.html` (mode 0600), which
/// sends the browser on to `url`. `url` is one this module built (an
/// address, a path and hex), so it needs no escaping; anything else is
/// refused.
fn launch_page(state_dir: &Path, url: &str) -> std::io::Result<PathBuf> {
    let plain = |c: char| c.is_ascii_alphanumeric() || ":/.#=[]".contains(c);
    if !url.chars().all(plain) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a URL blut-web open builds",
        ));
    }
    let path = state_dir.join("open.html");
    let tmp = state_dir.join(format!(".open.html.{}", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    {
        let mut file = options.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        write!(
            file,
            "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n\
             <meta name=\"referrer\" content=\"no-referrer\">\n\
             <meta http-equiv=\"refresh\" content=\"0; url={url}\">\n\
             <title>BLUT</title></head>\n\
             <body><p><a href=\"{url}\">Open the Computer page</a></p></body></html>\n"
        )?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}
