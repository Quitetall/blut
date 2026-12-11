// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How blut reaches another host (#144, P144-ssh): one `ssh` process per
//! call, and nothing that outlives it.
//!
//! [`ProcessTransport`] runs
//!
//! ```text
//! ssh -o BatchMode=yes -o ControlMaster=no -o ControlPersist=no \
//!     [-p PORT] [-i IDENTITY] [USER@]HOST -- '<argv word>' '<argv word>' ...
//! ```
//!
//! `BatchMode=yes` means ssh never prompts; `ControlMaster=no` and
//! `ControlPersist=no` mean no call starts or reuses a resident master
//! connection (orchestrator decision 4, docs/GENERAL_RUNNER.md, SSH). The
//! program is `$BLUT_SSH_PROGRAM` when set, else `ssh`.
//!
//! The remote command is one string, because sshd hands it to the remote
//! user's shell. Every word is POSIX single-quoted ([`quote`]), so the remote
//! shell sees exactly the words given here and expands nothing.
//!
//! Only the identity file's path ever appears in an argv or a log line; no
//! key material, password or environment value does.
//!
//! [`ProcessTransport::sync_up`] copies local paths to a remote directory with
//! `rsync -a` when `rsync` is on `PATH` (or `$BLUT_RSYNC_PROGRAM` names one),
//! else with `scp -rp`, over the same ssh options.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite};

/// The environment variable naming the `ssh` program.
pub(crate) const SSH_PROGRAM_ENV: &str = "BLUT_SSH_PROGRAM";
/// The environment variable naming the `rsync` program for [`ProcessTransport::sync_up`].
pub(crate) const RSYNC_PROGRAM_ENV: &str = "BLUT_RSYNC_PROGRAM";

/// The options every ssh call carries: never prompt, and never start or reuse
/// a resident master connection.
pub(crate) const SSH_OPTIONS: [&str; 6] = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ControlMaster=no",
    "-o",
    "ControlPersist=no",
];

/// The write end a [`RemoteChild`] gives for its standard input.
pub(crate) type ChildStdin = Box<dyn AsyncWrite + Send + Unpin>;
/// The read end a [`RemoteChild`] gives for its standard output or error.
pub(crate) type ChildOutput = Box<dyn AsyncRead + Send + Unpin>;

/// One SSH host blut can run nodes on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SshTarget {
    /// Host name or address (also the name holds and events report).
    pub host: String,
    /// Login user; `None` leaves it to ssh's own configuration.
    pub user: Option<String>,
    /// Port; `None` leaves it to ssh's own configuration.
    pub port: Option<u16>,
    /// Private key file passed with `-i`. Only its path is ever logged.
    pub identity: Option<PathBuf>,
    /// The blut program on the remote host. A non-interactive ssh session
    /// often lacks `~/.cargo/bin` on `PATH`, so an absolute path is safest.
    pub blut_bin: String,
}

impl SshTarget {
    /// `host` with ssh's default user, port and key, running `blut`.
    pub(crate) fn new(host: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            user: None,
            port: None,
            identity: None,
            blut_bin: "blut".to_string(),
        }
    }

    /// Log in as `user`.
    pub(crate) fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    /// Connect to `port`.
    pub(crate) fn with_port(mut self, port: u16) -> Self {
        self.port = Some(port);
        self
    }

    /// Authenticate with the key in `identity`.
    pub(crate) fn with_identity(mut self, identity: impl Into<PathBuf>) -> Self {
        self.identity = Some(identity.into());
        self
    }

    /// Run `blut_bin` on the remote host.
    pub(crate) fn with_blut_bin(mut self, blut_bin: impl Into<String>) -> Self {
        self.blut_bin = blut_bin.into();
        self
    }

    /// `[user@]host`, refusing anything ssh could read as an option or that
    /// is not one plain word.
    pub(crate) fn destination(&self) -> Result<String> {
        check_word("host", &self.host)?;
        match &self.user {
            Some(user) => {
                check_word("user", user)?;
                if user.contains('@') {
                    bail!("ssh user '{user}' contains '@'");
                }
                Ok(format!("{user}@{}", self.host))
            }
            None => Ok(self.host.clone()),
        }
    }
}

fn check_word(what: &str, word: &str) -> Result<()> {
    if word.is_empty() {
        bail!("ssh {what} is empty");
    }
    if word.starts_with('-') {
        bail!("ssh {what} '{word}' starts with '-', which ssh reads as an option");
    }
    if word.chars().any(|c| c.is_whitespace() || c.is_control()) {
        bail!(
            "ssh {what} '{}' contains whitespace or a control character",
            word.escape_debug()
        );
    }
    Ok(())
}

/// A word quoted for a POSIX shell: wrapped in single quotes, each `'`
/// written as `'\''`. The shell expands nothing inside single quotes.
pub(crate) fn quote(word: &str) -> String {
    let mut out = String::with_capacity(word.len() + 2);
    out.push('\'');
    for c in word.chars() {
        if c == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(c);
        }
    }
    out.push('\'');
    out
}

/// `argv` as one POSIX shell command line: every word [`quote`]d, joined by
/// spaces.
pub(crate) fn quote_argv(argv: &[String]) -> String {
    argv.iter()
        .map(|word| quote(word))
        .collect::<Vec<_>>()
        .join(" ")
}

/// A process running on another host (or, in tests, in another thread).
#[async_trait]
pub(crate) trait RemoteChild: Send {
    /// The child's standard input; `None` once taken.
    fn stdin(&mut self) -> Option<ChildStdin>;
    /// The child's standard output; `None` once taken.
    fn stdout(&mut self) -> Option<ChildOutput>;
    /// The child's standard error; `None` once taken.
    fn stderr(&mut self) -> Option<ChildOutput>;
    /// Start killing the child. Killing a child that has exited is not an
    /// error.
    fn kill(&mut self) -> std::io::Result<()>;
    /// Wait for the child to exit: its exit code, `None` when a signal ended
    /// it.
    async fn wait(&mut self) -> std::io::Result<Option<i32>>;
}

/// Starts remote processes.
pub(crate) trait Transport: Send + Sync + std::fmt::Debug {
    /// Run `argv` on `target`, with all three standard streams piped.
    fn spawn(&self, target: &SshTarget, argv: &[String]) -> Result<Box<dyn RemoteChild>>;
}

/// The real transport: one `ssh` process per call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProcessTransport {
    program: PathBuf,
}

/// How [`ProcessTransport::sync_up`] copies files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SyncTool {
    /// `rsync -a`, this program.
    Rsync(PathBuf),
    /// `scp -rp`, this program.
    Scp(PathBuf),
}

impl ProcessTransport {
    /// `$BLUT_SSH_PROGRAM` when set and not empty, else `ssh`.
    pub(crate) fn from_env() -> Self {
        let program = std::env::var_os(SSH_PROGRAM_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("ssh"));
        Self { program }
    }

    /// Run `program` as ssh.
    #[cfg(test)]
    pub(crate) fn with_program(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
        }
    }

    /// The ssh program.
    #[cfg(test)]
    pub(crate) fn program(&self) -> &std::path::Path {
        &self.program
    }

    /// The arguments after the program for running `argv` on `target`.
    pub(crate) fn ssh_args(&self, target: &SshTarget, argv: &[String]) -> Result<Vec<String>> {
        if argv.is_empty() {
            bail!("no remote command for ssh host {}", target.host);
        }
        if argv.iter().any(|word| word.contains('\0')) {
            bail!("a remote command word contains a NUL byte");
        }
        let destination = target.destination()?;
        let mut args: Vec<String> = SSH_OPTIONS.iter().map(|s| s.to_string()).collect();
        args.extend(connection_args(target, "-p")?);
        args.push(destination);
        args.push("--".to_string());
        args.push(quote_argv(argv));
        Ok(args)
    }

    /// Which tool [`sync_up`](Self::sync_up) uses here: `$BLUT_RSYNC_PROGRAM`
    /// when set, else `rsync` when it is on `PATH`, else `scp`.
    pub(crate) fn sync_tool() -> SyncTool {
        if let Some(program) = std::env::var_os(RSYNC_PROGRAM_ENV).filter(|v| !v.is_empty()) {
            return SyncTool::Rsync(PathBuf::from(program));
        }
        match which::which("rsync") {
            Ok(_) => SyncTool::Rsync(PathBuf::from("rsync")),
            Err(_) => SyncTool::Scp(PathBuf::from("scp")),
        }
    }

    /// The program and arguments that copy `paths` into `remote_dir` on
    /// `target` with `tool`. `remote_dir` is limited to characters no shell
    /// treats specially, so neither rsync nor scp needs to quote it.
    pub(crate) fn sync_up_command(
        &self,
        tool: &SyncTool,
        target: &SshTarget,
        paths: &[PathBuf],
        remote_dir: &str,
    ) -> Result<(PathBuf, Vec<String>)> {
        if paths.is_empty() {
            bail!("nothing to copy to {}", target.host);
        }
        check_remote_dir(remote_dir)?;
        let destination = format!(
            "{}:{}/",
            target.destination()?,
            remote_dir.trim_end_matches('/')
        );
        let local: Vec<String> = paths
            .iter()
            .map(|path| {
                path.to_str()
                    .map(str::to_string)
                    .with_context(|| format!("local path {} is not valid UTF-8", path.display()))
            })
            .collect::<Result<_>>()?;
        let ssh = self
            .program
            .to_str()
            .with_context(|| format!("ssh program {} is not UTF-8", self.program.display()))?;
        match tool {
            SyncTool::Rsync(program) => {
                // rsync splits `-e` on whitespace and honours single quotes.
                let mut shell = vec![quote(ssh)];
                shell.extend(SSH_OPTIONS.iter().map(|s| s.to_string()));
                shell.extend(
                    connection_args(target, "-p")?
                        .iter()
                        .map(|word| quote(word)),
                );
                let mut args = vec!["-a".to_string(), "-e".to_string(), shell.join(" ")];
                args.push("--".to_string());
                args.extend(local);
                args.push(destination);
                Ok((program.clone(), args))
            }
            SyncTool::Scp(program) => {
                let mut args: Vec<String> = SSH_OPTIONS.iter().map(|s| s.to_string()).collect();
                args.extend(connection_args(target, "-P")?);
                args.extend(["-r", "-p", "-S", ssh, "--"].map(str::to_string));
                args.extend(local);
                args.push(destination);
                Ok((program.clone(), args))
            }
        }
    }

    /// Copy `paths` (files or directories) into `remote_dir` on `target`.
    /// Nothing calls it yet: placement leaves files where they are.
    #[allow(dead_code)]
    pub(crate) async fn sync_up(
        &self,
        target: &SshTarget,
        paths: &[PathBuf],
        remote_dir: &str,
    ) -> Result<()> {
        let (program, args) =
            self.sync_up_command(&Self::sync_tool(), target, paths, remote_dir)?;
        tracing::debug!(program = %program.display(), host = %target.host, remote_dir, "ssh sync_up");
        let output = tokio::process::Command::new(&program)
            .args(&args)
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
            .with_context(|| format!("start {}", program.display()))?;
        if !output.status.success() {
            bail!(
                "{} to {}:{remote_dir} failed ({}): {}",
                program.display(),
                target.host,
                output.status,
                tail(&String::from_utf8_lossy(&output.stderr), 2048)
            );
        }
        Ok(())
    }
}

/// `[<port_flag> PORT] [-i IDENTITY]`.
fn connection_args(target: &SshTarget, port_flag: &str) -> Result<Vec<String>> {
    let mut args = Vec::new();
    if let Some(port) = target.port {
        args.push(port_flag.to_string());
        args.push(port.to_string());
    }
    if let Some(identity) = &target.identity {
        let path = identity
            .to_str()
            .with_context(|| format!("identity file {} is not UTF-8", identity.display()))?;
        args.push("-i".to_string());
        args.push(path.to_string());
    }
    Ok(args)
}

fn check_remote_dir(dir: &str) -> Result<()> {
    let plain = |c: char| c.is_ascii_alphanumeric() || "._-/~+@=,".contains(c);
    if dir.is_empty() || dir.starts_with('-') || !dir.chars().all(plain) {
        bail!(
            "remote directory '{}' must be a plain path (letters, digits and ._-/~+@=,)",
            dir.escape_debug()
        );
    }
    Ok(())
}

/// The last `max` bytes of `text` (on a character boundary), trimmed.
pub(crate) fn tail(text: &str, max: usize) -> &str {
    let text = text.trim();
    if text.len() <= max {
        return text;
    }
    let mut start = text.len() - max;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

impl Transport for ProcessTransport {
    fn spawn(&self, target: &SshTarget, argv: &[String]) -> Result<Box<dyn RemoteChild>> {
        let args = self.ssh_args(target, argv)?;
        tracing::debug!(
            program = %self.program.display(),
            host = %target.host,
            command = %quote_argv(argv),
            "ssh spawn"
        );
        let child = tokio::process::Command::new(&self.program)
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "start {} for ssh host {}",
                    self.program.display(),
                    target.host
                )
            })?;
        Ok(Box::new(ProcessChild { child }))
    }
}

struct ProcessChild {
    child: tokio::process::Child,
}

#[async_trait]
impl RemoteChild for ProcessChild {
    fn stdin(&mut self) -> Option<ChildStdin> {
        self.child
            .stdin
            .take()
            .map(|stdin| Box::new(stdin) as ChildStdin)
    }

    fn stdout(&mut self) -> Option<ChildOutput> {
        self.child
            .stdout
            .take()
            .map(|stdout| Box::new(stdout) as ChildOutput)
    }

    fn stderr(&mut self) -> Option<ChildOutput> {
        self.child
            .stderr
            .take()
            .map(|stderr| Box::new(stderr) as ChildOutput)
    }

    fn kill(&mut self) -> std::io::Result<()> {
        match self.child.start_kill() {
            // Already exited and reaped: nothing to kill.
            Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => Ok(()),
            other => other,
        }
    }

    async fn wait(&mut self) -> std::io::Result<Option<i32>> {
        Ok(self.child.wait().await?.code())
    }
}

/// Read `stream` to its end, keeping the last `max` bytes (lossy UTF-8).
pub(crate) async fn read_tail(mut stream: ChildOutput, max: usize) -> String {
    let mut kept: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                kept.extend_from_slice(&chunk[..n]);
                if kept.len() > 2 * max {
                    kept.drain(..kept.len() - max);
                }
            }
        }
    }
    let text = String::from_utf8_lossy(&kept);
    tail(&text, max).to_string()
}

/// The in-memory transport for in-crate tests: every spawn runs `blut
/// node-exec` ([`crate::ssh::run_node_exec`]) in its own thread and runtime,
/// over in-memory pipes. Nothing outside `#[cfg(test)]` code sees it.
#[cfg(test)]
pub(crate) mod loopback {
    use std::sync::{Arc, Mutex};

    use anyhow::{Result, bail};
    use async_trait::async_trait;
    use tokio_util::sync::CancellationToken;

    use super::{ChildOutput, ChildStdin, RemoteChild, SshTarget, Transport};
    use crate::framework::cookbook::Registry;
    use crate::ssh::ServeConfig;

    /// Every `(host, argv)` a loopback transport spawned.
    type Spawned = Arc<Mutex<Vec<(String, Vec<String>)>>>;

    /// What a loopback child exits with when [`RemoteChild::kill`] stopped it.
    pub(crate) const KILLED: i32 = 137;

    /// Serves every spawned command with one registry and one host config.
    #[derive(Clone)]
    pub(crate) struct LoopbackTransport {
        reg: Arc<Registry>,
        cfg: ServeConfig,
        spawned: Spawned,
    }

    impl std::fmt::Debug for LoopbackTransport {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LoopbackTransport")
                .field("host", &self.cfg.host)
                .finish_non_exhaustive()
        }
    }

    impl LoopbackTransport {
        /// A host serving `reg`'s stages under `cfg`.
        pub(crate) fn new(reg: Registry, cfg: ServeConfig) -> Self {
            Self {
                reg: Arc::new(reg),
                cfg,
                spawned: Arc::new(Mutex::new(Vec::new())),
            }
        }

        /// Every `(host, argv)` spawned so far.
        pub(crate) fn spawned(&self) -> Vec<(String, Vec<String>)> {
            self.spawned.lock().unwrap().clone()
        }
    }

    impl Transport for LoopbackTransport {
        fn spawn(&self, target: &SshTarget, argv: &[String]) -> Result<Box<dyn RemoteChild>> {
            self.spawned
                .lock()
                .unwrap()
                .push((target.host.clone(), argv.to_vec()));
            let probe = match argv.get(1..).unwrap_or_default() {
                [cmd] if cmd == "node-exec" => false,
                [cmd, flag] if cmd == "node-exec" && flag == "--probe" => true,
                other => bail!("loopback serves only node-exec, not {other:?}"),
            };
            let (client_in, server_in) = tokio::io::duplex(1 << 16);
            let (server_out, client_out) = tokio::io::duplex(1 << 16);
            let (server_err, client_err) = tokio::io::duplex(1 << 10);
            let kill = CancellationToken::new();
            let (exit_tx, exit_rx) = tokio::sync::oneshot::channel();
            let reg = self.reg.clone();
            let cfg = self.cfg.clone();
            let stop = kill.clone();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .expect("loopback runtime");
                let code = rt.block_on(async move {
                    let reader = tokio::io::BufReader::new(server_in);
                    let serve = crate::ssh::run_node_exec(probe, reader, server_out, &reg, &cfg);
                    tokio::select! {
                        result = serve => i32::from(result.is_err()),
                        _ = stop.cancelled() => KILLED,
                    }
                });
                drop(server_err);
                // The runtime goes before the exit is reported, so every
                // stream end the server held is closed by then.
                drop(rt);
                let _ = exit_tx.send(code);
            });
            Ok(Box::new(LoopbackChild {
                stdin: Some(Box::new(client_in)),
                stdout: Some(Box::new(client_out)),
                stderr: Some(Box::new(client_err)),
                kill,
                exit: Some(exit_rx),
                code: None,
            }))
        }
    }

    struct LoopbackChild {
        stdin: Option<ChildStdin>,
        stdout: Option<ChildOutput>,
        stderr: Option<ChildOutput>,
        kill: CancellationToken,
        exit: Option<tokio::sync::oneshot::Receiver<i32>>,
        code: Option<i32>,
    }

    #[async_trait]
    impl RemoteChild for LoopbackChild {
        fn stdin(&mut self) -> Option<ChildStdin> {
            self.stdin.take()
        }
        fn stdout(&mut self) -> Option<ChildOutput> {
            self.stdout.take()
        }
        fn stderr(&mut self) -> Option<ChildOutput> {
            self.stderr.take()
        }
        fn kill(&mut self) -> std::io::Result<()> {
            self.kill.cancel();
            Ok(())
        }
        async fn wait(&mut self) -> std::io::Result<Option<i32>> {
            if let Some(exit) = self.exit.take() {
                self.code = Some(exit.await.unwrap_or(KILLED));
            }
            Ok(self.code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn argv(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| w.to_string()).collect()
    }

    #[test]
    fn ssh_argv_golden() {
        let target = SshTarget::new("gpu-box")
            .with_user("me")
            .with_port(2222)
            .with_identity("/home/me/.ssh/id_blut")
            .with_blut_bin("/opt/blut/bin/blut");
        let transport = ProcessTransport::with_program("ssh");
        let args = transport
            .ssh_args(&target, &argv(&["/opt/blut/bin/blut", "node-exec"]))
            .unwrap();
        assert_eq!(
            args,
            argv(&[
                "-o",
                "BatchMode=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPersist=no",
                "-p",
                "2222",
                "-i",
                "/home/me/.ssh/id_blut",
                "me@gpu-box",
                "--",
                "'/opt/blut/bin/blut' 'node-exec'",
            ])
        );
        // Defaults leave port, key and user to ssh's own configuration.
        let args = transport
            .ssh_args(
                &SshTarget::new("h"),
                &argv(&["blut", "node-exec", "--probe"]),
            )
            .unwrap();
        assert_eq!(
            args,
            argv(&[
                "-o",
                "BatchMode=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPersist=no",
                "h",
                "--",
                "'blut' 'node-exec' '--probe'",
            ])
        );
    }

    #[test]
    fn hosts_and_users_that_ssh_would_read_as_options_are_refused() {
        let transport = ProcessTransport::with_program("ssh");
        let cmd = argv(&["blut", "node-exec"]);
        for target in [
            SshTarget::new("-oProxyCommand=evil"),
            SshTarget::new(""),
            SshTarget::new("two words"),
            SshTarget::new("h").with_user("-l"),
            SshTarget::new("h").with_user("a@b"),
        ] {
            assert!(
                transport.ssh_args(&target, &cmd).is_err(),
                "{target:?} should be refused"
            );
        }
        assert!(transport.ssh_args(&SshTarget::new("h"), &[]).is_err());
        assert!(
            transport
                .ssh_args(&SshTarget::new("h"), &argv(&["a\0b"]))
                .is_err()
        );
    }

    #[test]
    fn program_comes_from_the_environment() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var_os(SSH_PROGRAM_ENV);
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var(SSH_PROGRAM_ENV, "/fake/ssh") };
        let set = ProcessTransport::from_env();
        unsafe { std::env::set_var(SSH_PROGRAM_ENV, "") };
        let empty = ProcessTransport::from_env();
        unsafe {
            match prev {
                Some(v) => std::env::set_var(SSH_PROGRAM_ENV, v),
                None => std::env::remove_var(SSH_PROGRAM_ENV),
            }
        }
        assert_eq!(set.program(), Path::new("/fake/ssh"));
        assert_eq!(empty.program(), Path::new("ssh"));
    }

    #[test]
    fn quote_wraps_and_escapes_single_quotes() {
        assert_eq!(quote(""), "''");
        assert_eq!(quote("plain"), "'plain'");
        assert_eq!(quote("it's"), "'it'\\''s'");
        assert_eq!(quote("$HOME `x` \"y\" *"), "'$HOME `x` \"y\" *'");
        assert_eq!(quote_argv(&argv(&["a b", "c"])), "'a b' 'c'");
    }

    #[test]
    fn sync_up_command_golden() {
        let target = SshTarget::new("gpu-box")
            .with_user("me")
            .with_port(2222)
            .with_identity("/k/id key");
        let transport = ProcessTransport::with_program("/usr/bin/ssh");
        let paths = vec![PathBuf::from("/tmp/a"), PathBuf::from("/tmp/b dir")];
        let (program, args) = transport
            .sync_up_command(
                &SyncTool::Rsync(PathBuf::from("rsync")),
                &target,
                &paths,
                "work/in",
            )
            .unwrap();
        assert_eq!(program, PathBuf::from("rsync"));
        assert_eq!(
            args,
            argv(&[
                "-a",
                "-e",
                "'/usr/bin/ssh' -o BatchMode=yes -o ControlMaster=no -o ControlPersist=no '-p' '2222' '-i' '/k/id key'",
                "--",
                "/tmp/a",
                "/tmp/b dir",
                "me@gpu-box:work/in/",
            ])
        );
        let (program, args) = transport
            .sync_up_command(
                &SyncTool::Scp(PathBuf::from("scp")),
                &target,
                &paths,
                "work/in/",
            )
            .unwrap();
        assert_eq!(program, PathBuf::from("scp"));
        assert_eq!(
            args,
            argv(&[
                "-o",
                "BatchMode=yes",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPersist=no",
                "-P",
                "2222",
                "-i",
                "/k/id key",
                "-r",
                "-p",
                "-S",
                "/usr/bin/ssh",
                "--",
                "/tmp/a",
                "/tmp/b dir",
                "me@gpu-box:work/in/",
            ])
        );
        for bad in ["", "-x", "a b", "a;b", "$(x)", "a'b"] {
            assert!(
                transport
                    .sync_up_command(&SyncTool::Scp(PathBuf::from("scp")), &target, &paths, bad)
                    .is_err(),
                "{bad:?} should be refused"
            );
        }
    }

    #[test]
    fn sync_tool_prefers_the_override() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var_os(RSYNC_PROGRAM_ENV);
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var(RSYNC_PROGRAM_ENV, "/fake/rsync") };
        let tool = ProcessTransport::sync_tool();
        unsafe {
            match prev {
                Some(v) => std::env::set_var(RSYNC_PROGRAM_ENV, v),
                None => std::env::remove_var(RSYNC_PROGRAM_ENV),
            }
        }
        assert_eq!(tool, SyncTool::Rsync(PathBuf::from("/fake/rsync")));
    }

    #[test]
    fn tail_keeps_the_end_on_a_char_boundary() {
        assert_eq!(tail("  short \n", 100), "short");
        assert_eq!(tail("abcdef", 3), "def");
        assert_eq!(tail("ééé", 3), "é");
    }

    /// The fake ssh drops options up to `--` and runs the rest through `sh`,
    /// as sshd runs a command through the login shell.
    #[cfg(unix)]
    fn fake_ssh() -> ProcessTransport {
        ProcessTransport::with_program(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ssh/fake-ssh.sh"),
        )
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn process_transport_pipes_all_three_streams() {
        use tokio::io::AsyncWriteExt;
        let mut child = fake_ssh()
            .spawn(
                &SshTarget::new("fake").with_port(22),
                &argv(&["sh", "-c", "cat; echo 'to stderr' >&2"]),
            )
            .unwrap();
        let mut stdin = child.stdin().unwrap();
        let stdout = child.stdout().unwrap();
        let stderr = child.stderr().unwrap();
        stdin.write_all(b"it's piped\n").await.unwrap();
        drop(stdin);
        assert_eq!(read_tail(stdout, 1024).await, "it's piped");
        assert_eq!(read_tail(stderr, 1024).await, "to stderr");
        assert_eq!(child.wait().await.unwrap(), Some(0));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_stops_a_remote_command() {
        let mut child = fake_ssh()
            .spawn(&SshTarget::new("fake"), &argv(&["sleep", "30"]))
            .unwrap();
        child.kill().unwrap();
        let code = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
            .await
            .expect("killed child exits")
            .unwrap();
        assert_ne!(code, Some(0));
        child.kill().unwrap();
    }

    #[cfg(unix)]
    mod quoting {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(48))]
            /// Whatever the words, the remote shell sees exactly them.
            #[test]
            fn the_shell_sees_exactly_the_quoted_words(
                words in proptest::collection::vec("[^\\x00]{0,24}", 1..5)
            ) {
                let mut script = vec!["printf".to_string(), "%s\\0".to_string()];
                script.extend(words.iter().cloned());
                let out = std::process::Command::new("/bin/sh")
                    .arg("-c")
                    .arg(quote_argv(&script))
                    .output()
                    .unwrap();
                prop_assert!(out.status.success());
                let got: Vec<String> = out
                    .stdout
                    .split(|b| *b == 0)
                    .map(|w| String::from_utf8(w.to_vec()).unwrap())
                    .collect();
                // printf ends every word with NUL, so the split leaves one
                // empty tail.
                prop_assert_eq!(&got[..got.len() - 1], &words[..]);
            }
        }
    }
}
