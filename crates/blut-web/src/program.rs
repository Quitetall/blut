// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The programs blut-web starts (`--cli`, `--dsl`), resolved to absolute
//! paths once, when the server starts, and the environment the GUI starts
//! them with (docs/GUI.md §2, item 8).
//!
//! A program named by a relative path is found from the directory it is
//! started in, and so is a bare name found through a relative `PATH` entry.
//! The GUI starts its runs from the workspace and the exec bridge from
//! wherever blut-web was started, so one `--cli` could name two files, one of
//! them inside the directory the editor writes to. [`resolve`] fixes the file
//! first:
//!
//! - a path with a separator (`bin/blut`, `./blut`, `/usr/bin/blut`) is taken
//!   against `cwd`, the directory blut-web was started from;
//! - a bare name (`blut`) is looked up in the absolute directories of `PATH`,
//!   in order; an empty or relative entry is skipped;
//! - what it names must be an executable regular file (an `x` bit on Unix);
//! - the answer is that file, canonical: every symlink on the way, the last
//!   one included, is followed once, here. What starts later is that file,
//!   whatever a link in the chain is pointed at after start-up. The program
//!   sees the canonical path as its `argv[0]`.
//!
//! With the GUI on, a [`Launcher`] starts every program blut-web starts: a
//! run, `plan check`, `catalog export`, `blut-dsl` and the exec bridge's
//! launches and cancels. It starts only an absolute path, in a working
//! directory outside the workspace unless it is given one (a run is given
//! the workspace). It hands the program this process's environment, with
//! every variable [`kind_of`] names changed so that it leads to the same
//! file from any working directory, and never to a program, library,
//! module or script in the workspace, nor to a directory programs find
//! code under ([`Kind`] says which variable gets what):
//!
//! - a search list (`PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH`, `GCONV_PATH`,
//!   …) and a list of libraries the dynamic loader loads (`LD_PRELOAD`,
//!   `LD_AUDIT`), split as the program that reads it splits it, keep the
//!   entries that are absolute and lead to something that exists outside
//!   the workspace, each as the canonical path that was checked, when that
//!   path holds no separator of its list;
//! - a variable that names one program, script or directory of code
//!   (`BLUT_SYSTEMCTL`, `BLUT_TRAIN_PYTHON`, `BLUT_LLAMACPP_DIR`,
//!   `BLUT_TRAIN_DATA_DIR`, `BASH_ENV`, `VIRTUAL_ENV`, `TRITON_CACHE_DIR`,
//!   …) is made absolute against the directory blut-web was started in,
//!   and must not lead into the workspace at any step, nor through `/proc`
//!   or `/dev/fd`, and a directory of code must not contain the workspace
//!   (`CODE_WITHIN` says where the code in it is): BLUT's own is then
//!   refused, as a `--cli` there is, and any other is not passed;
//! - the home directory, under which programs find code by name, must not
//!   lead into the workspace, and the XDG base directories must not lead
//!   into it nor contain it; blut-web refuses to start when one does: not
//!   passing `HOME` would send a program to the user database's home
//!   directory instead;
//! - so must the places programs find code in under those directories
//!   while no variable passed names another (`DEFAULT_CODE`: Python's user
//!   site, Git's, ssh's and kubectl's configuration, BLUT's default
//!   interpreter, llama.cpp checkout, code store and containment script,
//!   …), and the temporary directories with their TorchInductor caches
//!   (`SYSTEM_TEMPS`), and blut-web refuses to start when one does;
//! - a variable that names one file or directory of data or configuration
//!   (`BLUT_TRAIN_JOBS_DIR`, `BLUT_TENANTS_CONFIG`, …) is made absolute
//!   against that directory, which is how blut-web itself reads it, even
//!   when it lies in the workspace;
//! - a command line (`BLUT_MODEL_GATE_CMD`, `GIT_SSH_COMMAND`, `CC`, Git's
//!   configuration from the environment) is passed only to a program that
//!   runs in the directory blut-web was started in.
//!
//! A step is in the workspace when it is the workspace's directory however
//! it is spelled (by device and inode on Unix: a case-insensitive file
//! system, or a bind mount, gives one directory several names), or a mount
//! point that shows a directory or file in the workspace elsewhere (read
//! from the mount table on Linux; [`leads_in`]). A list entry, the start
//! directory, a program and the state dir are judged the same way.
//!
//! A variable [`kind_of`] does not name is passed as it is: the guarantee
//! covers the variables and places named here, not every variable some
//! program reads a path from, nor every place it finds code by default.
//! The launcher decides all this once, when the server starts, from the
//! environment and the files that exist then. A stage the engine runs in a
//! systemd unit gets this environment and no variable of the user
//! manager's that it lacks (the engine unsets those).

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

/// `program`, resolved from `cwd` and the `PATH` value `path_var` (see the
/// module documentation). The error says why it was not found.
pub fn resolve(program: &Path, cwd: &Path, path_var: Option<&OsStr>) -> Result<PathBuf, String> {
    if program.as_os_str().is_empty() {
        return Err("an empty program name".into());
    }
    if has_separator(program) {
        if !cwd.is_absolute() {
            return Err(format!(
                "the start directory {} is not absolute",
                cwd.display()
            ));
        }
        let candidate = cwd.join(program);
        executable(&candidate).map_err(|why| format!("{}: {why}", candidate.display()))?;
        return canonical(&candidate);
    }
    let dirs: Vec<PathBuf> = path_var
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    for dir in dirs.iter().filter(|d| d.is_absolute()) {
        for name in names(program.as_os_str()) {
            let candidate = dir.join(name);
            if executable(&candidate).is_ok() {
                return canonical(&candidate);
            }
        }
    }
    Err(format!(
        "no executable {} in an absolute PATH directory (a relative or empty \
         PATH entry is not searched); give its path instead",
        program.display()
    ))
}

/// [`resolve`] from this process's working directory and `PATH`.
pub fn resolve_here(program: &Path) -> Result<PathBuf, String> {
    let cwd = std::env::current_dir()
        .map_err(|e| format!("the current directory cannot be read: {e}"))?;
    resolve(program, &cwd, std::env::var_os("PATH").as_deref())
}

/// Whether `program`, or the file a symlink there leads to, lies in the
/// workspace with the canonical root `root`: under it by name, or, for the
/// file it leads to, at a step that is the workspace or a directory in it
/// under another name ([`leads_in`]). A path [`resolve`] answered is
/// canonical already; the second check covers a path that is not.
pub fn inside(program: &Path, root: &Path) -> bool {
    program.starts_with(root)
        || std::fs::canonicalize(program).is_ok_and(|real| leads_in(&real, root))
}

/// What a [`Launcher`] does with one variable of this process's environment
/// in the environment of a program it starts. [`kind_of`] says which
/// variable is which; a variable it does not name is passed as it is.
///
/// "BLUT's own" below is a variable whose name starts with `BLUT_` or
/// `LAMU_`: BLUT's configuration, held to the rules `--cli` is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Directories searched in order, split like `PATH`
    /// ([`std::env::split_paths`]): `PATH`, `PYTHONPATH`, `PYTHONHOME`
    /// (`prefix[:exec_prefix]`), glibc's `GCONV_PATH` (the modules
    /// `iconv_open` loads) and `LOCPATH`, and Perl's, Ruby's and Node's
    /// module paths. An entry is kept when it is absolute and leads to
    /// something that exists outside the workspace, and it is passed as that
    /// canonical path: what the program searches is what was checked,
    /// whatever a symlink on the way is pointed at later. An empty entry (the
    /// working directory), a relative one, a missing one, one that leads
    /// into the workspace and one whose canonical path holds the list's
    /// separator (a link to `/opt/a:lib`, which the program would split) are
    /// dropped, and so is a repeat of an entry kept.
    SearchList,
    /// `LD_LIBRARY_PATH`: a [`Kind::SearchList`] that the dynamic loader
    /// splits at `;` as well as `:`, and in which it expands `$ORIGIN`,
    /// `$LIB` and `$PLATFORM`. An entry with a `$` in it, or whose
    /// canonical path holds a `$`, `:` or `;`, is dropped too, and what is
    /// kept is joined with `:`.
    LibraryList,
    /// Libraries the dynamic loader loads into every program, split at each
    /// of the given bytes: `LD_PRELOAD` (`:` and space), `LD_AUDIT` (`:`). A
    /// bare name is found through the library path, cut as above, and is
    /// kept. A path is kept when it is absolute, has no `$` in it and leads
    /// to a regular file outside the workspace whose canonical path holds
    /// neither a `$` nor one of the given bytes, and is passed as that
    /// canonical path. What is kept is joined with `:`.
    LoaderList(&'static [u8]),
    /// One program, script or directory a program loads code from or runs:
    /// `PYTHONSTARTUP`, `VIRTUAL_ENV`, Python's user base and bytecode cache,
    /// Cargo's and rustup's homes, Git's repository, programs, templates and
    /// configuration, glibc's `GETCONF_DIR` and `LD_ORIGIN_PATH`, the
    /// caches PyTorch, Triton, CUDA and Numba load compiled code from (and
    /// `TMPDIR`, under which TorchInductor keeps its by default), Hugging
    /// Face's and Torch Hub's homes (remote code), OpenSSL's configuration,
    /// providers and engines, a BLUT trainer script (`BLUT_<NAME>_PY`),
    /// the llama.cpp checkout whose tools BLUT runs (`BLUT_LLAMACPP_DIR`),
    /// BLUT's code store and installed cookbooks (`BLUT_CODE_DIR`,
    /// `BLUT_COOKBOOKS_FILE`, and `BLUT_TRAIN_DATA_DIR`, under which both
    /// lie by default), and the containment script and its directory
    /// (`BLUT_RUN_CONTAINED`, `BLUT_HOME`). A relative value is made
    /// absolute against the directory blut-web was started in. It must not
    /// lead into the workspace at any step: a directory on the way, a
    /// symlink or what it leads to, the last one included; nor pass through
    /// `/proc` or `/dev/fd`, whose links (`/proc/self/cwd`) each program
    /// resolves for itself. A directory must not contain the workspace
    /// either, or the code `CODE_WITHIN` says it holds must not (the
    /// temporary directory: a TorchInductor cache in it). Else BLUT's own is
    /// refused
    /// ([`Launcher::new`] fails, as for a `--cli` in the workspace) and any
    /// other is not passed. It is passed absolute but not resolved: a
    /// venv's interpreter is a symlink that must keep its own name. An empty
    /// value is not passed.
    Code,
    /// A file a shell sources after it expands `$…` and backticks in its
    /// name (`BASH_ENV`): a [`Kind::Code`] that is not passed when it holds
    /// either, since blut-web cannot tell which file that names.
    ShellFile,
    /// One program: a bare name, looked up in `PATH` (cut as above), is
    /// passed as it is; a path is a [`Kind::Code`]. BLUT's programs, and
    /// the ones Git and ssh run (`GIT_SSH`, `GIT_ASKPASS`, `SSH_ASKPASS`).
    Program,
    /// The home directory, `HOME`, under which programs find code by name:
    /// Python's user site (`~/.local/lib`), Git's `~/.gitconfig`, BLUT's
    /// default interpreter (`~/local-llm/.venv/bin/python`) and llama.cpp
    /// checkout (`~/llama.cpp`), and the XDG base directories' defaults
    /// (`DEFAULT_CODE`). A [`Kind::Code`] that may contain the workspace
    /// (most do), except that blut-web refuses to start when it fails the
    /// rule, though it is not BLUT's own: a program with no `HOME`, or an
    /// empty one, takes the home directory from the user database instead,
    /// so not passing it would not keep the program out of the workspace.
    /// That directory is held to the rule too when `HOME` is unset or empty
    /// ([`Launcher::new`]'s `user_home`). The places under it are checked
    /// on their own.
    Home,
    /// One file or directory of data or configuration (`TZDIR`,
    /// `BLUT_TRAIN_JOBS_DIR`, `BLUT_TENANTS_CONFIG`, glibc's debug and
    /// trace files). A relative value is made absolute against the directory
    /// blut-web was started in, which is how blut-web itself reads it, even
    /// when that directory is in the workspace: a program then uses the store
    /// and the policy blut-web uses. A value that leads into the workspace
    /// is passed, and noted; so is one that passes through `/proc/self`,
    /// `/proc/thread-self`, `/proc/<pid>` or `/dev/fd`, which a program
    /// resolves for itself (a data path elsewhere in `/proc` is the same
    /// for every program). When the start directory cannot be read, BLUT's
    /// own relative value is refused and any other is not passed. An empty
    /// value is not passed. A URL (`s3://…`) is passed as it is.
    Path,
    /// An XDG base directory, under which programs find code by name:
    /// Git's configuration under `XDG_CONFIG_HOME`, BLUT's data root, with
    /// its code store, under `XDG_DATA_HOME`, BLUT's
    /// containment script and Hugging Face's remote code under
    /// `XDG_CACHE_HOME`, the user bus under `XDG_RUNTIME_DIR`. The
    /// specification ignores a value that is not absolute, and so does
    /// BLUT; such a value is not passed, so no program takes it from its
    /// working directory either, and a program uses the one under `HOME`.
    /// An absolute value is a [`Kind::Home`] that must not contain the
    /// workspace either: blut-web refuses to start when it leads into the
    /// workspace or through `/proc` or `/dev/fd`, or contains it. Not
    /// passing it would give a program another store than blut-web's.
    BaseDir,
    /// A command line, run through `sh -c` or split at whitespace: blut-web
    /// cannot tell which of its words are paths. It is passed only to a
    /// program that runs in the directory blut-web was started in, where
    /// its words mean what they meant when blut-web started.
    CommandLine,
    /// A list blut-web cannot check: `NLSPATH`, whose entries are templates
    /// (`%N`, `%L`) the C library fills in. Not passed.
    Unchecked,
}

/// Directories searched in order ([`Kind::SearchList`]).
const SEARCH_LISTS: &[&str] = &[
    "PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "GCONV_PATH",
    "LOCPATH",
    "PERL5LIB",
    "PERLLIB",
    "RUBYLIB",
    "NODE_PATH",
];

/// One program, script or directory of code ([`Kind::Code`]), besides
/// BLUT's own trainer scripts ([`CODE_SUFFIX`]). BLUT's own here end in
/// `_DIR`, `_FILE` or `_HOME`, or in nothing [`kind_of`] reads, and are
/// named before those ends are.
const CODE: &[&str] = &[
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "PYTHONUSERBASE",
    "PYTHONPYCACHEPREFIX",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "GETCONF_DIR",
    "LD_ORIGIN_PATH",
    "GIT_DIR",
    "GIT_EXEC_PATH",
    "GIT_TEMPLATE_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    // Compiled kernels and extensions a training script loads, and the
    // temporary directory TorchInductor keeps its under by default: Python
    // takes the first of `TMPDIR`, `TEMP` and `TMP` that is set
    // (`tempfile.gettempdir`).
    "TMPDIR",
    "TEMP",
    "TMP",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
    "TRITON_HOME",
    // Kernels Triton loads in place of the ones it compiles.
    "TRITON_OVERRIDE_DIR",
    "CUDA_CACHE_PATH",
    "NUMBA_CACHE_DIR",
    // Remote code: Hugging Face's modules (`trust_remote_code`) and Torch
    // Hub's repositories (`hubconf.py`).
    "HF_HOME",
    "HF_MODULES_CACHE",
    "TORCH_HOME",
    // OpenSSL loads providers and engines, named in its configuration.
    "OPENSSL_CONF",
    "OPENSSL_MODULES",
    "OPENSSL_ENGINES",
    // BLUT's: the llama.cpp checkout whose `build/bin` tools and
    // `convert_hf_to_gguf.py` it runs; its data root, code store and
    // installed cookbooks (the root holds the other two unless they are
    // set); and the containment script and the directory it is written to
    // and run from.
    "BLUT_LLAMACPP_DIR",
    "LAMU_LLAMACPP_DIR",
    "BLUT_TRAIN_DATA_DIR",
    "LAMU_TRAIN_DATA_DIR",
    "BLUT_CODE_DIR",
    "BLUT_COOKBOOKS_FILE",
    "BLUT_RUN_CONTAINED",
    "BLUT_HOME",
];

/// Variables, besides BLUT's own, that name one file or directory of data
/// a program reads or writes ([`Kind::Path`]): Cargo's build directory,
/// Git's work tree, and the C library's time zones, host aliases and debug,
/// profile and trace output. Then BLUT's own whose names do not end in one
/// of [`PATH_SUFFIXES`].
const PATHS: &[&str] = &[
    "CARGO_TARGET_DIR",
    "GIT_WORK_TREE",
    "TZDIR",
    "HOSTALIASES",
    "RESOLV_HOST_CONF",
    "LD_DEBUG_OUTPUT",
    "LD_PROFILE_OUTPUT",
    "MALLOC_TRACE",
    "BLUT_TRAIN_POLICY",
    "LAMU_TRAIN_POLICY",
    "BLUT_SLA_RULES",
    "BLUT_COST_LEDGER",
    "BLUT_BUDGET_CAP",
    "BLUT_TRIGGERS",
    "BLUT_PROC_PRESSURE",
    "BLUT_RUN_SUMMARY",
    "BLUT_ADMISSION_READINGS",
    "BLUT_P2P_KEY",
    "BLUT_REMOTE_CACHE",
];

/// Variables that name a program ([`Kind::Program`]): the ones Git and ssh
/// run, which BLUT starts, then BLUT's own whose names do not end in one of
/// [`PROGRAM_SUFFIXES`].
const PROGRAMS: &[&str] = &[
    "GIT_SSH",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "BLUT_SYSTEMCTL",
    "BLUT_SYSTEMD_RUN",
    "BLUT_LOGINCTL",
    "BLUT_BUSCTL",
    "BLUT_XPROP",
    "BLUT_KUBECTL",
];

/// Variables, besides BLUT's own ([`COMMAND_SUFFIX`]), that hold a command
/// line ([`Kind::CommandLine`]): Git runs `GIT_SSH_COMMAND` through the
/// shell; Triton runs `CC` to build its launcher, and TorchInductor and
/// PyTorch's extensions split `CXX` into a command; and Git's configuration
/// given in the environment (`GIT_CONFIG_COUNT` with its
/// `GIT_CONFIG_KEY_<n>` and `GIT_CONFIG_VALUE_<n>`, [`GIT_CONFIG_PAIR`],
/// and `GIT_CONFIG_PARAMETERS`) can set `core.sshCommand`, `core.fsmonitor`
/// or `core.hooksPath`, each a command Git runs.
const COMMAND_LINES: &[&str] = &[
    "GIT_SSH_COMMAND",
    "CC",
    "CXX",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
];

/// The starts of the names of Git's numbered configuration pairs
/// (`GIT_CONFIG_KEY_0`, `GIT_CONFIG_VALUE_0`), each a [`Kind::CommandLine`]
/// with `GIT_CONFIG_COUNT`: all of them reach a program, or none does, since
/// Git refuses a count whose pairs are missing.
const GIT_CONFIG_PAIR: &[&str] = &["GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"];

/// Lists of files a program reads code from, split like `PATH`
/// ([`Kind::SearchList`]): `KUBECONFIG`, the kubeconfig files `kubectl`
/// merges, which can name a credential plugin it runs (BLUT's Kubernetes
/// launcher runs `kubectl`).
const FILE_LISTS: &[&str] = &["KUBECONFIG"];

/// The start and end of the name of a Triton variable that names a tool it
/// runs or a library or directory of code it loads (`TRITON_PTXAS_PATH`,
/// `TRITON_LIBDEVICE_PATH`, `TRITON_LIBCUDA_PATH`): a [`Kind::Code`].
const TRITON_CODE: (&str, &str) = ("TRITON_", "_PATH");

/// The XDG base directories.
const BASE_DIRS: &[&str] = &[
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
];

/// The ends of a `BLUT_*` or `LAMU_*` name that names one file or directory
/// of data (`BLUT_TRAIN_JOBS_DIR`, `BLUT_REGISTRY_DB`, `BLUT_SLA_PATH`,
/// `BLUT_TENANTS_CONFIG`, `BLUT_SYSFS_ROOT`), unless
/// [`CODE`] names it. `BLUT_USER_RECIPES_DIR` is such data: a declarative
/// recipe is a chain of registered stages with their arguments, as a plan
/// the editor writes to the workspace is.
const PATH_SUFFIXES: &[&str] = &["_DIR", "_DB", "_PATH", "_FILE", "_CONFIG", "_ROOT", "_HOME"];

/// The end of a `BLUT_*` or `LAMU_*` name that names a trainer script
/// (`BLUT_TRAINER_PY`, `BLUT_<NAME>_PY`).
const CODE_SUFFIX: &str = "_PY";

/// The ends of a `BLUT_*` or `LAMU_*` name that names one program
/// (`BLUT_DSL_BIN`, `BLUT_TRAIN_PYTHON`, `BLUT_SSH_PROGRAM`).
const PROGRAM_SUFFIXES: &[&str] = &["_BIN", "_PYTHON", "_PROGRAM"];

/// The end of a `BLUT_*` or `LAMU_*` name that holds a command line
/// (`BLUT_MODEL_GATE_CMD`, `BLUT_REBUILD_CMD`).
const COMMAND_SUFFIX: &str = "_CMD";

/// Whether `name` is one of BLUT's own variables (see [`Kind`]).
fn own(name: &str) -> bool {
    name.starts_with("BLUT_") || name.starts_with("LAMU_")
}

/// What a [`Launcher`] does with the variable `name`; `None` when it passes
/// it as it is.
pub fn kind_of(name: &str) -> Option<Kind> {
    let kind = match name {
        "LD_LIBRARY_PATH" => Kind::LibraryList,
        "LD_PRELOAD" => Kind::LoaderList(b": "),
        "LD_AUDIT" => Kind::LoaderList(b":"),
        "BASH_ENV" => Kind::ShellFile,
        "NLSPATH" => Kind::Unchecked,
        "HOME" => Kind::Home,
        _ if SEARCH_LISTS.contains(&name) => Kind::SearchList,
        _ if BASE_DIRS.contains(&name) => Kind::BaseDir,
        _ if CODE.contains(&name) => Kind::Code,
        _ if PATHS.contains(&name) => Kind::Path,
        _ if PROGRAMS.contains(&name) => Kind::Program,
        _ if COMMAND_LINES.contains(&name) => Kind::CommandLine,
        _ if GIT_CONFIG_PAIR.iter().any(|start| name.starts_with(start)) => Kind::CommandLine,
        _ if FILE_LISTS.contains(&name) => Kind::SearchList,
        _ if name.starts_with(TRITON_CODE.0) && name.ends_with(TRITON_CODE.1) => Kind::Code,
        _ if !own(name) => return None,
        _ if name.ends_with(COMMAND_SUFFIX) => Kind::CommandLine,
        _ if PROGRAM_SUFFIXES.iter().any(|end| name.ends_with(end)) => Kind::Program,
        _ if name.ends_with(CODE_SUFFIX) => Kind::Code,
        _ if PATH_SUFFIXES.iter().any(|end| name.ends_with(end)) => Kind::Path,
        _ => return None,
    };
    Some(kind)
}

/// Starts the programs of a GUI (see the module documentation): only an
/// absolute path, with the environment this process had when the launcher
/// was made, changed as [`Kind`] says, so that no variable leads the
/// program to code in the workspace, and a relative one means what it
/// means to blut-web.
#[derive(Clone)]
pub struct Launcher {
    /// The directory blut-web was started in, canonical, when it is known
    /// and outside the workspace: programs run there, and only there get
    /// the command lines.
    start: Option<PathBuf>,
    /// Where a program runs unless it is given a directory.
    dir: PathBuf,
    /// What changes in every program's environment: a new value, or `None`
    /// to remove the variable.
    env: Vec<(OsString, Option<OsString>)>,
    /// The [`Kind::CommandLine`] variables that are set: removed for a
    /// program that does not run in `start`.
    command_lines: Vec<OsString>,
    /// What was dropped or not passed, and why: one line each.
    notes: Vec<String>,
}

/// The home directory the user database gives this process's user, which
/// OpenSSH reads `~/.ssh` under whatever `HOME` says; `None` when it gives
/// none. Off Unix, where there is no such database, the home directory a
/// program takes while `HOME` is unset or empty, and `None` while it is set.
fn account_home() -> Option<PathBuf> {
    #[cfg(unix)]
    {
        nix::unistd::User::from_uid(nix::unistd::getuid())
            .ok()
            .flatten()
            .map(|user| user.dir)
    }
    #[cfg(not(unix))]
    {
        std::env::var_os("HOME")
            .is_none_or(|home| home.is_empty())
            .then(std::env::home_dir)
            .flatten()
    }
}

impl Launcher {
    /// A launcher for this process's environment and working directory
    /// (see [`Launcher::new`]).
    pub fn from_env(root: &Path, fallback: &Path) -> Result<Self, String> {
        let start = std::env::current_dir().ok();
        let user_home = account_home();
        Self::new(
            root,
            start.as_deref(),
            fallback,
            std::env::vars_os(),
            user_home.as_deref(),
        )
    }

    /// The refusals [`Launcher::from_env`] gives for the workspace with the
    /// canonical root `root`, before a state dir exists: so a server can
    /// refuse to start before it binds anything.
    pub fn check_env(root: &Path) -> Result<(), String> {
        Self::from_env(root, root).map(drop)
    }

    /// A launcher for a GUI whose workspace has the canonical root `root`,
    /// in a server started in `start` (`None` when that could not be read)
    /// with the environment `vars`. A program runs in `start` when that lies
    /// outside the workspace, else in `fallback`, which must lie outside it
    /// (the GUI's state dir). `user_home` is the home directory the user
    /// database gives (`None` when it gives none), which a program takes
    /// when `vars` has no `HOME` or an empty one; it is held to the rule
    /// `HOME` is ([`Kind::Home`]) then, and ssh reads its configuration
    /// under it whatever `HOME` says (`DEFAULT_CODE`).
    ///
    /// Refused, with every reason, when one of BLUT's own variables names a
    /// program or script that leads into the workspace, or is relative while
    /// `start` is unknown, or when the home directory or an XDG base
    /// directory does (see [`Kind`]), or a place programs find code in by
    /// default does (`DEFAULT_CODE`, the temporary directories), or when
    /// the mount table cannot be read ([`leads_in`]).
    pub fn new(
        root: &Path,
        start: Option<&Path>,
        fallback: &Path,
        vars: impl IntoIterator<Item = (OsString, OsString)>,
        user_home: Option<&Path>,
    ) -> Result<Self, String> {
        // Where blut-web was started, inside the workspace or not: a
        // relative path means a file there to blut-web.
        let started = start.and_then(|dir| std::fs::canonicalize(dir).ok());
        let start = started.clone().filter(|dir| !leads_in(dir, root));
        let mut launcher = Self {
            dir: start.clone().unwrap_or_else(|| fallback.to_path_buf()),
            start,
            env: Vec::new(),
            command_lines: Vec::new(),
            notes: Vec::new(),
        };
        let vars: Vec<(OsString, OsString)> = vars.into_iter().collect();
        let mut refused = Vec::new();
        if let Err(why) = mount_table() {
            refused.push(why);
        }
        // The home directory a program gets, absolute, unless it was refused,
        // and the XDG base directories passed as they are.
        let mut home: Option<PathBuf> = None;
        let mut home_set = false;
        let mut base_dirs: Vec<(&str, PathBuf)> = Vec::new();
        // The variables a program gets (kept or set): one that is removed
        // or refused leaves the program to its default place.
        let mut passed: Vec<&str> = Vec::new();
        for (name, value) in &vars {
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(kind) = kind_of(name_str) else {
                continue;
            };
            home_set |= kind == Kind::Home && !value.is_empty();
            let label = name.to_string_lossy().into_owned();
            let var = Var {
                name: name_str,
                kind,
                own: own(&label),
            };
            let change = change(var, value, root, started.as_deref(), &mut |what| {
                launcher.notes.push(format!("{label}: {what}"))
            });
            if matches!(change, Change::Keep | Change::Set(_)) {
                passed.push(name_str);
            }
            match (kind, &change) {
                (Kind::Home, Change::Keep) => home = Some(PathBuf::from(value)),
                (Kind::Home, Change::Set(value)) => home = Some(PathBuf::from(value)),
                (Kind::Home, _) => home = None,
                (Kind::BaseDir, Change::Keep) => base_dirs.push((name_str, PathBuf::from(value))),
                _ => {}
            }
            match change {
                Change::Keep => {}
                Change::Set(value) => launcher.env.push((name.clone(), Some(value))),
                Change::Remove => launcher.env.push((name.clone(), None)),
                Change::CommandLine => launcher.command_lines.push(name.clone()),
                Change::Refuse(why) => refused.push(format!("{label}: {why}")),
            }
        }
        if let Some(user_home) = user_home.filter(|_| !home_set) {
            let why = if user_home.is_absolute() {
                code_refusal(user_home, root)
            } else {
                Some(format!("{:?} is not absolute", user_home.display()))
            };
            match why {
                Some(why) => refused.push(format!(
                    "HOME: unset or empty, so a program takes the user database's home \
                     directory, and {why}; set HOME"
                )),
                None => home = Some(user_home.to_path_buf()),
            }
        }
        // Whether a program gets the variable `name`: kept or set by the
        // launcher, or, for one the launcher does not name, set at all.
        let set = |name: &str| {
            passed.contains(&name)
                || (kind_of(name).is_none()
                    && vars.iter().any(|(n, value)| n == name && !value.is_empty()))
        };
        // An XDG base directory a program gets: its value, passed as it is;
        // one it does not get: the one under the home directory. The user
        // database's home is the home directory while `HOME` is unset or
        // empty, and held to its rule above then.
        let base = |base: Base| {
            let (name, under) = match base {
                Base::Home => return home.clone(),
                Base::Account if !home_set => return home.clone(),
                Base::Account => {
                    return user_home
                        .filter(|home| home.is_absolute())
                        .map(Path::to_path_buf);
                }
                Base::Config => ("XDG_CONFIG_HOME", ".config"),
                Base::Data => ("XDG_DATA_HOME", ".local/share"),
                Base::State => ("XDG_STATE_HOME", ".local/state"),
                Base::Cache => ("XDG_CACHE_HOME", ".cache"),
            };
            if set(name) {
                base_dirs
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, dir)| dir.clone())
            } else {
                home.as_ref().map(|home| home.join(under))
            }
        };
        refused.extend(default_code_refusals(root, &base, &set));
        if refused.is_empty() {
            return Ok(launcher);
        }
        refused.sort();
        Err(format!(
            "{}; with --workspace, blut-web starts no program or script in the workspace, \
             and reads a relative BLUT setting from the directory it was started in \
             (docs/GUI.md §2, item 8): unset the variable or point it outside the workspace, \
             or choose a workspace that holds no such place and lies in none",
            refused.join("; ")
        ))
    }

    /// The directory a program runs in when [`Launcher::command`] starts
    /// it: blut-web's start directory, or the fallback when that is in the
    /// workspace.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What changes in the environment of every program: a variable set to
    /// a new value, or removed (`None`). The [`Kind::CommandLine`]
    /// variables are not in it.
    pub fn changes(&self) -> &[(OsString, Option<OsString>)] {
        &self.env
    }

    /// What was dropped from a list or not passed, and why, one line each,
    /// for the start-up log. A command line's value is never in it.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// A command for `program`, run in [`Launcher::dir`].
    pub fn command(&self, program: &Path) -> std::io::Result<std::process::Command> {
        self.command_in(program, &self.dir)
    }

    /// A command for `program`, which must be absolute: a path [`resolve`]
    /// answered. Anything else is refused with `NotFound`, never looked up
    /// in `PATH` or taken against a working directory. It runs in `dir`,
    /// with this process's environment changed as [`Launcher::changes`]
    /// says, and without the command lines unless `dir` is the directory
    /// blut-web was started in.
    pub fn command_in(&self, program: &Path, dir: &Path) -> std::io::Result<std::process::Command> {
        if !program.is_absolute() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "{} was not found when blut-web started; install it and restart blut-web",
                    program.display()
                ),
            ));
        }
        let mut cmd = std::process::Command::new(program);
        cmd.current_dir(dir);
        for (name, value) in &self.env {
            match value {
                Some(value) => cmd.env(name, value),
                None => cmd.env_remove(name),
            };
        }
        if self.start.as_deref() != Some(dir) {
            for name in &self.command_lines {
                cmd.env_remove(name);
            }
        }
        Ok(cmd)
    }
}

impl std::fmt::Debug for Launcher {
    // The names only: a command line can hold anything.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let changed: Vec<&OsString> = self.env.iter().map(|(name, _)| name).collect();
        f.debug_struct("Launcher")
            .field("start", &self.start)
            .field("dir", &self.dir)
            .field("changed", &changed)
            .field("command_lines", &self.command_lines)
            .finish()
    }
}

/// One variable: its name and kind, and whether it is BLUT's own.
#[derive(Clone, Copy)]
struct Var<'a> {
    name: &'a str,
    kind: Kind,
    own: bool,
}

/// What a [`Launcher`] does with one variable.
enum Change {
    Keep,
    Set(OsString),
    Remove,
    CommandLine,
    /// blut-web does not start: why.
    Refuse(String),
}

/// What to do with `value`, the variable `var`, for a workspace with the
/// canonical root `root` and a server started in `start` (canonical, and
/// perhaps in the workspace). `note` is told what is dropped and why.
fn change(
    var: Var<'_>,
    value: &OsStr,
    root: &Path,
    start: Option<&Path>,
    note: &mut dyn FnMut(String),
) -> Change {
    // A list entry: the canonical path it leads to, which is what is
    // checked and what is passed, or why it is dropped. The program that
    // reads the list splits that path, not the entry given, so it must
    // hold none of the bytes `apart`: the list's separators, and `$` in a
    // list the loader expands. Else a link to `/opt/Vendor Build/lib`
    // would reach `LD_PRELOAD` as `/opt/Vendor` and a relative
    // `Build/lib/…`, found in the working directory; such an entry is
    // dropped, and the rest of its list kept.
    let entry = |entry: &OsStr, file: bool, apart: &[u8]| -> Result<OsString, &'static str> {
        if entry.is_empty() {
            return Err("empty, the working directory");
        }
        let path = Path::new(entry);
        if !path.is_absolute() {
            return Err("relative");
        }
        let Ok(real) = std::fs::canonicalize(path) else {
            return Err("not found");
        };
        // By identity, not by name: the workspace, or a directory in it,
        // under another name (a bind mount) is the workspace.
        if leads_in(&real, root) {
            return Err("in the workspace");
        }
        if file && !real.is_file() {
            return Err("not a file");
        }
        let bytes = real.as_os_str().as_encoded_bytes();
        if apart.contains(&b'$') && bytes.contains(&b'$') {
            return Err("the path it leads to holds a $, which the loader expands");
        }
        if bytes.iter().any(|b| apart.contains(b)) {
            return Err("the path it leads to holds a separator of the list");
        }
        Ok(real.into_os_string())
    };
    let dollar = |entry: &OsStr| entry.as_encoded_bytes().contains(&b'$');
    match var.kind {
        Kind::CommandLine => Change::CommandLine,
        Kind::Unchecked => {
            note("not passed (a list of templates blut-web cannot check)".into());
            Change::Remove
        }
        Kind::SearchList => {
            let entries = std::env::split_paths(value).map(PathBuf::into_os_string);
            cut(
                value,
                entries,
                |e| entry(e, false, SEARCH_SEPARATORS),
                join_paths,
                note,
            )
        }
        Kind::LibraryList => match split(value, b":;") {
            Some(entries) => cut(
                value,
                entries,
                |e| {
                    if dollar(e) {
                        Err("a $ token, which the loader expands")
                    } else {
                        entry(e, false, b":;$")
                    }
                },
                join_colons,
                note,
            ),
            None => {
                note("not passed (not UTF-8)".into());
                Change::Remove
            }
        },
        Kind::LoaderList(separators) => match split(value, separators) {
            Some(entries) => {
                let apart: Vec<u8> = separators.iter().chain(b"$").copied().collect();
                cut(
                    value,
                    entries,
                    |e| {
                        if e.is_empty() {
                            Err("empty")
                        } else if dollar(e) {
                            Err("a $ token, which the loader expands")
                        } else if !e.as_encoded_bytes().contains(&b'/') {
                            Ok(e.to_os_string())
                        } else {
                            entry(e, true, &apart)
                        }
                    },
                    join_colons,
                    note,
                )
            }
            None => {
                note("not passed (not UTF-8)".into());
                Change::Remove
            }
        },
        Kind::BaseDir if !Path::new(value).is_absolute() => {
            let path = Path::new(value);
            note(format!("not passed ({:?} is not absolute)", path.display()));
            Change::Remove
        }
        Kind::Path | Kind::Program | Kind::Code | Kind::ShellFile | Kind::Home | Kind::BaseDir => {
            single(var, value, root, start, note)
        }
    }
}

/// [`change`] for a variable that names one file, directory or program.
fn single(
    var: Var<'_>,
    value: &OsStr,
    root: &Path,
    start: Option<&Path>,
    note: &mut dyn FnMut(String),
) -> Change {
    // Not passed, or, for BLUT's own and the home directories, refused.
    let refuse = |why: String, note: &mut dyn FnMut(String)| {
        if var.own || matches!(var.kind, Kind::Home | Kind::BaseDir) {
            Change::Refuse(why)
        } else {
            note(format!("not passed ({why})"));
            Change::Remove
        }
    };
    if value.is_empty() {
        note("not passed (empty)".into());
        return Change::Remove;
    }
    let bytes = value.as_encoded_bytes();
    let path = Path::new(value);
    if var.kind == Kind::Path && bytes.windows(3).any(|w| w == b"://") {
        return Change::Keep;
    }
    if var.kind == Kind::Program && is_bare(path) {
        return Change::Keep;
    }
    if var.kind == Kind::ShellFile && bytes.iter().any(|b| matches!(b, b'$' | b'`')) {
        let why = format!(
            "{:?} holds a $ or a backtick, which the shell expands",
            path.display()
        );
        return refuse(why, note);
    }
    let absolute = match (path.is_absolute(), start) {
        (true, _) => path.to_path_buf(),
        (false, Some(start)) => start.join(path),
        (false, None) => {
            let why = format!(
                "{} is relative, and the directory blut-web started in cannot be read",
                path.display()
            );
            return refuse(why, note);
        }
    };
    if var.kind == Kind::Path {
        if leads_in(&absolute, root) {
            note(in_workspace(&absolute));
        } else if through(&absolute, per_process) {
            note(format!(
                "{} passes through a link each program resolves for itself \
                 (`/proc/self`, `/dev/fd`); the programs blut-web starts may find \
                 another file there than blut-web does",
                absolute.display()
            ));
        }
    } else if let Some(why) =
        code_refusal(&absolute, root).or_else(|| code_within(var, &absolute, root))
    {
        let why = match var.kind {
            Kind::Home | Kind::BaseDir => format!("{why}, and programs find code under it"),
            _ => why,
        };
        return refuse(why, note);
    }
    if path.is_absolute() {
        Change::Keep
    } else {
        Change::Set(absolute.into_os_string())
    }
}

/// Why the code a directory of code `path` (the absolute value of `var`)
/// holds is not passed: it leads into the workspace with the canonical
/// root `root` at some step, or contains the workspace ([`contains`]). A
/// [`Kind::BaseDir`] holds code anywhere in it, and so does a
/// [`Kind::Code`] directory, unless [`CODE_WITHIN`] says where; the home
/// directory holds the workspace as a rule, and holds code where
/// [`DEFAULT_CODE`] says. `None` when neither is so.
fn code_within(var: Var<'_>, path: &Path, root: &Path) -> Option<String> {
    /// The directory itself.
    const ITSELF: &[&str] = &[""];
    let within: &[&str] = match var.kind {
        Kind::BaseDir => ITSELF,
        Kind::Code => CODE_WITHIN
            .iter()
            .find(|(name, _)| *name == var.name)
            .map_or(ITSELF, |(_, within)| *within),
        _ => &[],
    };
    for rel in within {
        let code = if rel.is_empty() {
            path.to_path_buf()
        } else {
            path.join(rel)
        };
        if !rel.is_empty()
            && let Some(why) = code_refusal(&code, root)
        {
            return Some(why);
        }
        if contains(&code, root) {
            return Some(format!("{} contains the workspace", code.display()));
        }
    }
    if TEMP_VARS.contains(&var.name) {
        if let Some(cache) = inductor_cache(path, root) {
            return Some(format!(
                "the workspace lies in {}, a TorchInductor cache",
                cache.display()
            ));
        }
        return inductor_links(path, root);
    }
    None
}

/// The variables that name the temporary directory, in the order Python
/// takes them (`tempfile.gettempdir`: the first that is set and usable).
const TEMP_VARS: &[&str] = &["TMPDIR", "TEMP", "TMP"];

/// Where a [`Kind::Code`] directory holds code, when that is not the
/// directory itself (`""`): the paths under its value that must neither
/// lead into the workspace nor contain it. A temporary directory holds code
/// only in the TorchInductor caches in it ([`inductor_cache`],
/// [`inductor_links`]); Triton's home holds its cache under `.triton`;
/// BLUT's home its containment script under `blut`; BLUT's data root its
/// code store and installed cookbooks; a llama.cpp checkout its tools in
/// `build/bin`, besides the scripts in it.
const CODE_WITHIN: &[(&str, &[&str])] = &[
    ("TMPDIR", &[]),
    ("TEMP", &[]),
    ("TMP", &[]),
    ("TRITON_HOME", &[".triton"]),
    ("BLUT_HOME", &["blut", "blut/run_contained.sh"]),
    ("BLUT_TRAIN_DATA_DIR", &["code", "cookbooks.json"]),
    ("LAMU_TRAIN_DATA_DIR", &["code", "cookbooks.json"]),
    ("BLUT_LLAMACPP_DIR", &["", "build/bin"]),
    ("LAMU_LLAMACPP_DIR", &["", "build/bin"]),
];

/// The TorchInductor cache in the temporary directory `tmp` that the
/// workspace with the canonical root `root` lies in, or is:
/// `<tmp>/torchinductor_<user>`, where TorchInductor keeps compiled kernels
/// while `TORCHINDUCTOR_CACHE_DIR` is unset. Any user's name counts.
fn inductor_cache(tmp: &Path, root: &Path) -> Option<PathBuf> {
    let tmp = DirId::of(tmp)?;
    root.ancestors()
        .find(|dir| {
            dir.parent().is_some_and(|parent| tmp.is(parent))
                && dir.file_name().is_some_and(|name| {
                    name.as_encoded_bytes()
                        .get(..INDUCTOR.len())
                        .is_some_and(|head| head.eq_ignore_ascii_case(INDUCTOR.as_bytes()))
                })
        })
        .map(Path::to_path_buf)
}

/// Why the TorchInductor caches in the temporary directory `tmp` are not
/// held to the rule for the workspace with the canonical root `root`: a
/// `torchinductor_*` entry there leads into the workspace at some step, a
/// link through `/proc` included, or contains it ([`code_refusal`],
/// [`contains`]), or `tmp` exists but cannot be listed. Each user's cache
/// counts. `None` when none does, and when `tmp` does not exist.
fn inductor_links(tmp: &Path, root: &Path) -> Option<String> {
    let unlisted = |e: std::io::Error| {
        Some(format!(
            "{} cannot be listed ({e}), so the TorchInductor caches in it cannot be checked",
            tmp.display()
        ))
    };
    let entries = match std::fs::read_dir(tmp) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => return unlisted(e),
    };
    for entry in entries {
        let name = match entry {
            Ok(entry) => entry.file_name(),
            Err(e) => return unlisted(e),
        };
        let inductor = name
            .as_encoded_bytes()
            .get(..INDUCTOR.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(INDUCTOR.as_bytes()));
        if !inductor {
            continue;
        }
        let cache = tmp.join(&name);
        if let Some(why) = code_refusal(&cache, root) {
            return Some(format!("its TorchInductor cache {why}"));
        }
        if contains(&cache, root) {
            return Some(format!(
                "its TorchInductor cache {} contains the workspace",
                cache.display()
            ));
        }
    }
    None
}

/// The start of a TorchInductor cache's name in the temporary directory.
const INDUCTOR: &str = "torchinductor_";

/// A base directory of [`DEFAULT_CODE`].
#[derive(Clone, Copy)]
enum Base {
    /// The home directory.
    Home,
    /// The home directory the user database gives, whatever `HOME` says:
    /// OpenSSH reads `~/.ssh` there. Unknown when the database gives none.
    Account,
    /// `XDG_CONFIG_HOME`, or `~/.config` while it is unset or not absolute.
    Config,
    /// `XDG_DATA_HOME`, or `~/.local/share`.
    Data,
    /// `XDG_STATE_HOME`, or `~/.local/state`.
    State,
    /// `XDG_CACHE_HOME`, or `~/.cache`.
    Cache,
}

/// A place where a program blut-web starts finds code by name while none of
/// the variables `unless` is passed to it: `rel` under `base` (the base
/// itself when empty), and what it is. Each must neither lead into the
/// workspace at any step nor contain it, or blut-web refuses to start: no
/// variable can be left out to keep a program from it. A variable that is
/// set but not passed (the launcher removed it) leaves the program here
/// too. An XDG base directory set to an absolute value is a
/// [`Kind::BaseDir`] instead; the places under it are still here.
struct DefaultCode {
    base: Base,
    rel: &'static str,
    what: &'static str,
    unless: &'static [&'static str],
}

/// The places [`DefaultCode`] describes: the XDG base directories; Python's
/// user site, Git's, ssh's and kubectl's configuration, Cargo's and
/// rustup's homes, and the caches Triton, CUDA, PyTorch and Hugging Face
/// load compiled or remote code from; and BLUT's default interpreter,
/// llama.cpp checkout and its tools, managed venv and its interpreter,
/// trainer scripts, code store, installed cookbooks (both also where
/// BLUT before 0.4 kept them) and containment script (`src/paths.rs`,
/// `src/config.rs`, `src/config/launcher/local.rs` in the engine). A file
/// BLUT runs is a row of its own, since a link there can lead elsewhere
/// than the directory it is in. With the temporary directories
/// ([`SYSTEM_TEMPS`]), these are the defaults blut-web checks; a program
/// may find code in others.
#[rustfmt::skip]
const DEFAULT_CODE: &[DefaultCode] = &[
    DefaultCode { base: Base::Config, rel: "", what: "the XDG configuration directory", unless: &["XDG_CONFIG_HOME"] },
    DefaultCode { base: Base::Data, rel: "", what: "the XDG data directory", unless: &["XDG_DATA_HOME"] },
    DefaultCode { base: Base::State, rel: "", what: "the XDG state directory", unless: &["XDG_STATE_HOME"] },
    DefaultCode { base: Base::Cache, rel: "", what: "the XDG cache directory", unless: &["XDG_CACHE_HOME"] },
    DefaultCode { base: Base::Home, rel: ".local/lib", what: "Python's user site", unless: &["PYTHONUSERBASE"] },
    DefaultCode { base: Base::Home, rel: ".gitconfig", what: "Git's global configuration", unless: &["GIT_CONFIG_GLOBAL"] },
    DefaultCode { base: Base::Config, rel: "git", what: "Git's global configuration", unless: &["GIT_CONFIG_GLOBAL"] },
    DefaultCode { base: Base::Home, rel: ".ssh", what: "ssh's configuration (for programs that take it under HOME)", unless: &[] },
    DefaultCode { base: Base::Account, rel: ".ssh", what: "ssh's configuration (under the user database's home directory, where OpenSSH reads it whatever HOME says)", unless: &[] },
    DefaultCode { base: Base::Home, rel: ".kube", what: "kubectl's configuration", unless: &["KUBECONFIG"] },
    DefaultCode { base: Base::Home, rel: ".cargo", what: "Cargo's home", unless: &["CARGO_HOME"] },
    DefaultCode { base: Base::Home, rel: ".rustup", what: "rustup's home", unless: &["RUSTUP_HOME"] },
    DefaultCode { base: Base::Home, rel: ".triton", what: "Triton's cache", unless: &["TRITON_HOME"] },
    DefaultCode { base: Base::Home, rel: ".nv", what: "CUDA's compute cache", unless: &["CUDA_CACHE_PATH"] },
    DefaultCode { base: Base::Cache, rel: "huggingface", what: "Hugging Face's home", unless: &["HF_HOME"] },
    DefaultCode { base: Base::Cache, rel: "torch", what: "Torch Hub's home", unless: &["TORCH_HOME"] },
    DefaultCode { base: Base::Cache, rel: "torch_extensions", what: "PyTorch's extensions", unless: &["TORCH_EXTENSIONS_DIR"] },
    DefaultCode { base: Base::Home, rel: "local-llm/.venv", what: "BLUT's default interpreter's venv", unless: &["BLUT_TRAIN_PYTHON", "LAMU_TRAIN_PYTHON"] },
    DefaultCode { base: Base::Home, rel: "local-llm/.venv/bin/python", what: "BLUT's default interpreter", unless: &["BLUT_TRAIN_PYTHON", "LAMU_TRAIN_PYTHON"] },
    DefaultCode { base: Base::Home, rel: "llama.cpp", what: "the llama.cpp checkout BLUT runs tools from", unless: &["BLUT_LLAMACPP_DIR", "LAMU_LLAMACPP_DIR"] },
    DefaultCode { base: Base::Home, rel: "llama.cpp/build/bin", what: "the llama.cpp tools BLUT runs", unless: &["BLUT_LLAMACPP_DIR", "LAMU_LLAMACPP_DIR"] },
    DefaultCode { base: Base::Home, rel: ".local/share/lamu", what: "BLUT's managed venv and trainer scripts", unless: &[] },
    DefaultCode { base: Base::Home, rel: ".local/share/lamu/train-venv", what: "BLUT's managed venv", unless: &["BLUT_TRAIN_PYTHON", "LAMU_TRAIN_PYTHON"] },
    DefaultCode { base: Base::Home, rel: ".local/share/lamu/train-venv/bin/python", what: "BLUT's managed venv's interpreter", unless: &["BLUT_TRAIN_PYTHON", "LAMU_TRAIN_PYTHON"] },
    DefaultCode { base: Base::Home, rel: ".local/share/lamu/python", what: "BLUT's installed trainer scripts", unless: &[] },
    DefaultCode { base: Base::Home, rel: ".local/share/lamu/python/trainer.py", what: "BLUT's installed trainer script", unless: &["BLUT_TRAINER_PY", "LAMU_TRAINER_PY"] },
    DefaultCode { base: Base::Data, rel: "lamu/train-data/code", what: "BLUT's pre-0.4 code store", unless: &["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR", "BLUT_CODE_DIR"] },
    DefaultCode { base: Base::Data, rel: "lamu/train-data/cookbooks.json", what: "BLUT's pre-0.4 installed cookbooks", unless: &["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR", "BLUT_COOKBOOKS_FILE"] },
    DefaultCode { base: Base::Data, rel: "blut/train-data/code", what: "BLUT's code store", unless: &["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR", "BLUT_CODE_DIR"] },
    DefaultCode { base: Base::Data, rel: "blut/train-data/cookbooks.json", what: "BLUT's installed cookbooks", unless: &["BLUT_TRAIN_DATA_DIR", "LAMU_TRAIN_DATA_DIR", "BLUT_COOKBOOKS_FILE"] },
    DefaultCode { base: Base::Cache, rel: "blut", what: "the directory BLUT writes and runs its containment script in", unless: &["BLUT_HOME", "BLUT_RUN_CONTAINED"] },
    DefaultCode { base: Base::Cache, rel: "blut/run_contained.sh", what: "BLUT's containment script", unless: &["BLUT_HOME", "BLUT_RUN_CONTAINED"] },
];

/// The temporary directories a program falls back to: Python takes the
/// first of `TMPDIR`, `TEMP` and `TMP` that is set and usable, then these
/// in order (`tempfile.gettempdir`), and the engine `/tmp` while `TMPDIR`
/// is unset. TorchInductor keeps compiled kernels in a
/// `torchinductor_<user>` directory there while `TORCHINDUCTOR_CACHE_DIR`
/// is unset ([`inductor_cache`], [`inductor_links`]). Each is checked
/// whatever the variables say, since a variable naming a directory that is
/// not usable leaves a program to these. Like a `TMPDIR`, one may contain
/// the workspace.
const SYSTEM_TEMPS: &[&str] = &["/tmp", "/var/tmp", "/usr/tmp"];

/// Why blut-web refuses to start for the default places programs find code
/// in ([`DEFAULT_CODE`], and the [`SYSTEM_TEMPS`] with their TorchInductor
/// caches while `TORCHINDUCTOR_CACHE_DIR` is not passed), for a workspace
/// with the canonical root `root`: with each base directory as `base`
/// gives it (`None` when it is unknown, or was refused already) and the
/// variables `set` says a program gets. One line each.
fn default_code_refusals(
    root: &Path,
    base: &dyn Fn(Base) -> Option<PathBuf>,
    set: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut refused = Vec::new();
    let mut refuse = |path: &Path, what: &str, unless: &[&str], why: String| {
        let unset = match unless {
            [] => String::new(),
            [one] => format!(", while {one} is not passed"),
            [rest @ .., last] => format!(", while {} and {last} are not passed", rest.join(", ")),
        };
        refused.push(format!("{}: {what}{unset}, and {why}", path.display()));
    };
    let check = |path: &Path, root: &Path| {
        code_refusal(path, root).or_else(|| {
            contains(path, root).then(|| format!("{} contains the workspace", path.display()))
        })
    };
    // A place two rows name (`~/.ssh` when `HOME` is the user database's
    // home) is checked once.
    let mut checked: Vec<PathBuf> = Vec::new();
    for code in DEFAULT_CODE {
        if code.unless.iter().any(|&name| set(name)) {
            continue;
        }
        let Some(base) = base(code.base) else {
            continue;
        };
        let path = if code.rel.is_empty() {
            base
        } else {
            base.join(code.rel)
        };
        if checked.contains(&path) {
            continue;
        }
        checked.push(path.clone());
        if let Some(why) = check(&path, root) {
            refuse(&path, code.what, code.unless, why);
        }
    }
    let inductor = !set("TORCHINDUCTOR_CACHE_DIR");
    for tmp in SYSTEM_TEMPS.iter().map(Path::new) {
        if leads_in(tmp, root) {
            refuse(
                tmp,
                "a temporary directory programs fall back to",
                &[],
                format!("{} leads into the workspace", tmp.display()),
            );
        }
        if !inductor {
            continue;
        }
        if let Some(cache) = inductor_cache(tmp, root) {
            refuse(
                &cache,
                "a TorchInductor cache",
                &["TORCHINDUCTOR_CACHE_DIR"],
                "the workspace lies in it".to_string(),
            );
        }
        if let Some(why) = inductor_links(tmp, root) {
            refuse(
                tmp,
                "a temporary directory programs fall back to",
                &["TORCHINDUCTOR_CACHE_DIR"],
                why,
            );
        }
    }
    refused
}

/// The note for a data path `path` that is passed though it lies in the
/// workspace.
fn in_workspace(path: &Path) -> String {
    format!(
        "{} is in the workspace; the programs blut-web starts use it there, as blut-web does",
        path.display()
    )
}

/// Why a program, script or directory of code at `path`, which is absolute,
/// is not passed: it leads into the workspace with the canonical root
/// `root` at some step ([`leads_in`]), or passes through a [`MAGIC`]
/// directory, whose links blut-web cannot follow as another process would.
/// `None` when it does neither.
fn code_refusal(path: &Path, root: &Path) -> Option<String> {
    if leads_in(path, root) {
        return Some(format!("{} leads into the workspace", path.display()));
    }
    if through(path, |step| MAGIC.iter().any(|dir| step.starts_with(dir))) {
        return Some(format!(
            "{} passes through /proc or /dev/fd, whose links each program \
             resolves for itself (`/proc/self/cwd` is the workspace for a run)",
            path.display()
        ));
    }
    None
}

/// The directories whose links each process resolves for itself:
/// `/proc/self/cwd` and `/dev/fd/3` lead where the process that reads them
/// is, into the workspace for a program that runs there. Code is refused
/// anywhere under them, where none lives.
const MAGIC: &[&str] = &["/proc", "/dev/fd"];

/// Whether `step`, a path [`through`] reached, is one whose links each
/// process resolves for itself: `/dev/fd`, `/proc/self`, `/proc/thread-self`
/// or a process's own `/proc/<pid>`, or under one. The rest of `/proc`
/// (`/proc/pressure/cpu`) is the same for every process; a link there that
/// leads into one of these (`/proc/mounts`) is followed to it.
fn per_process(step: &Path) -> bool {
    use std::path::Component;
    if step.starts_with("/dev/fd") {
        return true;
    }
    let mut parts = step.components();
    match (parts.next(), parts.next(), parts.next()) {
        (
            Some(Component::RootDir),
            Some(Component::Normal(proc)),
            Some(Component::Normal(name)),
        ) if proc == "proc" => {
            name == "self"
                || name == "thread-self"
                || name.as_encoded_bytes().iter().all(u8::is_ascii_digit)
        }
        _ => false,
    }
}

/// Whether finding `path`, which is absolute, passes through `root`, which
/// must be canonical, at any step (see [`through`]): a step under `root` by
/// name, a step that is the directory `root` under another spelling
/// ([`DirId`]), or a step at or under a mount point that shows a directory
/// or file in the workspace elsewhere (a bind mount, [`mount_aliases`]).
/// The walk goes down from `/`, so a step under the workspace by any
/// spelling comes after the step that is its root or a mount of a part of
/// it.
///
/// When it does not, no change made in the workspace changes what `path`
/// names: every directory and link on the way lies outside it.
pub fn leads_in(path: &Path, root: &Path) -> bool {
    let id = DirId::of(root);
    let aliases = mount_aliases(root);
    through(path, |step| {
        step.starts_with(root)
            || id.as_ref().is_some_and(|id| id.is(step))
            || aliases.iter().any(|alias| step.starts_with(alias))
    })
}

/// The mount table of this process's mount namespace, which the programs
/// it starts share: `/proc/self/mountinfo` on Linux. Elsewhere none is read
/// (an empty table), and a bind mount (a macOS `bindfs`, a Windows
/// junction to a volume) is not told apart from any other directory.
fn mount_table() -> Result<String, String> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/mountinfo").map_err(|e| {
            format!(
                "/proc/self/mountinfo: cannot be read ({e}), so a directory in the \
                 workspace mounted elsewhere cannot be found; mount /proc"
            )
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(String::new())
    }
}

/// The mount points that show the workspace with the canonical root `root`,
/// or a directory or file in it, elsewhere ([`aliases_in`]), from this
/// process's mount table; none when that cannot be read
/// ([`Launcher::new`] refuses to start then).
fn mount_aliases(root: &Path) -> Vec<PathBuf> {
    mount_table().map_or_else(|_| Vec::new(), |table| aliases_in(&table, root))
}

/// The mount points in the mount table `table` (`/proc/self/mountinfo`'s
/// form) that show a part of the workspace with the canonical root `root`
/// elsewhere: those of its file system's device whose root in that file
/// system lies at or under the workspace's, mounted outside the workspace.
/// The mount the workspace is found through is the last one with the
/// longest mount point above `root`, as a later mount covers an earlier.
fn aliases_in(table: &str, root: &Path) -> Vec<PathBuf> {
    struct Mount {
        device: String,
        within: PathBuf,
        at: PathBuf,
    }
    let mounts: Vec<Mount> = table
        .lines()
        .filter_map(|line| {
            let mut fields = line.split(' ').skip(2);
            let device = fields.next()?.to_string();
            let within = PathBuf::from(unescape(fields.next()?));
            let at = PathBuf::from(unescape(fields.next()?));
            Some(Mount { device, within, at })
        })
        .collect();
    let Some(host) = mounts
        .iter()
        .filter(|mount| root.starts_with(&mount.at))
        .max_by_key(|mount| mount.at.components().count())
    else {
        return Vec::new();
    };
    let Ok(rest) = root.strip_prefix(&host.at) else {
        return Vec::new();
    };
    let workspace = host.within.join(rest);
    mounts
        .iter()
        .filter(|mount| {
            mount.device == host.device
                && mount.within.starts_with(&workspace)
                && !mount.at.starts_with(root)
        })
        .map(|mount| mount.at.clone())
        .collect()
}

/// A path as `/proc/self/mountinfo` writes it, with a space, tab, newline
/// or backslash as `\` and three octal digits, as it is.
fn unescape(field: &str) -> OsString {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let octal = bytes
            .get(i + 1..i + 4)
            .filter(|digits| bytes[i] == b'\\' && digits.iter().all(|d| (b'0'..=b'7').contains(d)));
        match octal {
            Some(digits) => {
                let value = digits.iter().fold(0u32, |n, d| n * 8 + u32::from(d - b'0'));
                out.push(u8::try_from(value).unwrap_or(b'?'));
                i += 4;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt as _;
        OsString::from_vec(out)
    }
    #[cfg(not(unix))]
    {
        OsString::from(String::from_utf8_lossy(&out).into_owned())
    }
}

/// Whether the workspace with the canonical root `root` lies in the
/// directory `path` names (every symlink followed), or is it: a program
/// that finds code in that directory by name finds it in the workspace.
/// Judged by [`DirId`], so another spelling of either counts.
fn contains(path: &Path, root: &Path) -> bool {
    DirId::of(path).is_some_and(|id| root.ancestors().any(|above| id.is(above)))
}

/// A directory, told apart from every other whatever it is called: on Unix
/// by its device and inode, so a spelling that differs only in case on a
/// case-insensitive file system (macOS's APFS, an ext4 `casefold`
/// directory, vfat, CIFS), or another path to it through a bind mount, is
/// the same directory; elsewhere by its canonical path.
struct DirId {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(not(unix))]
    real: PathBuf,
}

impl DirId {
    /// The directory `path` leads to, every symlink followed; `None` when
    /// it leads to none.
    fn of(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let meta = std::fs::metadata(path).ok().filter(|m| m.is_dir())?;
            Some(Self {
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            let real = std::fs::canonicalize(path).ok().filter(|p| p.is_dir())?;
            Some(Self { real })
        }
    }

    /// Whether `step` itself, not a symlink, is this directory.
    fn is(&self, step: &Path) -> bool {
        let Ok(meta) = std::fs::symlink_metadata(step) else {
            return false;
        };
        if !meta.is_dir() {
            return false;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            meta.dev() == self.dev && meta.ino() == self.ino
        }
        #[cfg(not(unix))]
        {
            std::fs::canonicalize(step).is_ok_and(|real| real == self.real)
        }
    }
}

/// Whether finding `path`, which is absolute, reaches a step `stop` holds
/// for: a directory on the way, a symlink, or what a symlink leads to, the
/// last one included. Each `..` is taken after the symlinks before it, as
/// the kernel takes it. A path that does not exist is followed as far as it
/// does, then by name. A chain of more than 40 symlinks, or a link that
/// cannot be read, counts as reaching one.
fn through(path: &Path, stop: impl Fn(&Path) -> bool) -> bool {
    use std::path::Component;
    /// The steps of `path` onto `rest`, the next one last (`None` is `..`);
    /// a root resets `at`.
    fn queue(path: &Path, at: &mut PathBuf, rest: &mut Vec<Option<OsString>>) {
        let mut steps = Vec::new();
        for part in path.components() {
            match part {
                Component::Prefix(_) | Component::RootDir => at.push(part.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => steps.push(None),
                Component::Normal(name) => steps.push(Some(name.to_os_string())),
            }
        }
        rest.extend(steps.into_iter().rev());
    }
    let mut at = PathBuf::new();
    let mut rest = Vec::new();
    queue(path, &mut at, &mut rest);
    let mut links = 0;
    while let Some(step) = rest.pop() {
        let Some(name) = step else {
            // `at` holds no symlink: its parent is the directory above.
            at.pop();
            continue;
        };
        let next = at.join(&name);
        if stop(&next) {
            return true;
        }
        let link = std::fs::symlink_metadata(&next).is_ok_and(|m| m.file_type().is_symlink());
        if !link {
            at = next;
            continue;
        }
        links += 1;
        let Ok(target) = std::fs::read_link(&next) else {
            return true;
        };
        if links > 40 {
            return true;
        }
        if target.has_root() {
            at = PathBuf::new();
        }
        queue(&target, &mut at, &mut rest);
    }
    false
}

/// `value`'s `entries`, each as `check` gives it, without the ones it gives
/// a reason for (each told to `note`) and without a repeat of one kept,
/// joined by `join`: [`Change::Keep`] when that is `value`,
/// [`Change::Remove`] when nothing is left (an empty list means the working
/// directory to some programs).
fn cut(
    value: &OsStr,
    entries: impl IntoIterator<Item = OsString>,
    check: impl Fn(&OsStr) -> Result<OsString, &'static str>,
    join: fn(&[OsString]) -> Option<OsString>,
    note: &mut dyn FnMut(String),
) -> Change {
    let mut kept: Vec<OsString> = Vec::new();
    for entry in entries {
        match check(&entry) {
            Ok(form) if kept.contains(&form) => {}
            Ok(form) => kept.push(form),
            Err(why) => note(format!(
                "entry {:?} dropped ({why})",
                Path::new(&entry).display().to_string()
            )),
        }
    }
    match (kept.is_empty(), join(&kept)) {
        (false, Some(joined)) if joined == value => Change::Keep,
        (false, Some(joined)) => Change::Set(joined),
        _ => Change::Remove,
    }
}

fn join_paths(entries: &[OsString]) -> Option<OsString> {
    std::env::join_paths(entries).ok()
}

/// The bytes a [`Kind::SearchList`] entry must not hold, which
/// [`std::env::split_paths`] splits at, or which [`std::env::join_paths`]
/// cannot join or would quote.
#[cfg(unix)]
const SEARCH_SEPARATORS: &[u8] = b":";
#[cfg(not(unix))]
const SEARCH_SEPARATORS: &[u8] = b";\"";

/// `entries` joined with `:`, the separator every list the loader reads
/// takes. No entry holds a separator of its list (see [`change`]), so what
/// the loader splits is exactly the entries that were checked.
fn join_colons(entries: &[OsString]) -> Option<OsString> {
    let mut joined = OsString::new();
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            joined.push(":");
        }
        joined.push(entry);
    }
    Some(joined)
}

/// `value` split at each of the ASCII bytes `separators`. `None` for a
/// value that is not UTF-8 on a platform whose strings are not bytes.
fn split(value: &OsStr, separators: &[u8]) -> Option<Vec<OsString>> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        Some(
            value
                .as_bytes()
                .split(|b| separators.contains(b))
                .map(|part| OsStr::from_bytes(part).to_os_string())
                .collect(),
        )
    }
    #[cfg(not(unix))]
    {
        let text = value.to_str()?;
        Some(
            text.split(|c: char| u8::try_from(c).is_ok_and(|b| separators.contains(&b)))
                .map(OsString::from)
                .collect(),
        )
    }
}

/// Whether `program` is a bare name, looked up in `PATH`: not empty and
/// with no path separator.
pub fn is_bare(program: &Path) -> bool {
    !program.as_os_str().is_empty() && !has_separator(program)
}

/// Whether `program` holds a path separator: then it names a file by path,
/// and is never looked up in `PATH` (as `execvp` does).
fn has_separator(program: &Path) -> bool {
    program
        .as_os_str()
        .as_encoded_bytes()
        .iter()
        .any(|&b| b.is_ascii() && std::path::is_separator(char::from(b)))
}

/// The file names a bare `program` is found under: with the platform's
/// executable suffix first, where it has one.
fn names(program: &OsStr) -> Vec<std::ffi::OsString> {
    let mut names = Vec::with_capacity(2);
    if !std::env::consts::EXE_SUFFIX.is_empty() {
        let mut with_suffix = program.to_os_string();
        with_suffix.push(std::env::consts::EXE_SUFFIX);
        names.push(with_suffix);
    }
    names.push(program.to_os_string());
    names
}

/// `Ok` when `path` (every symlink followed) is a regular file this user
/// could run.
fn executable(path: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err("not executable".into());
        }
    }
    Ok(())
}

/// `candidate`, canonical: the file it names, every symlink followed.
fn canonical(candidate: &Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(candidate).map_err(|e| format!("{}: {e}", candidate.display()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// An executable file at `path` that prints `marker`.
    fn exe(path: &Path, marker: &str) {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("#!/bin/sh\necho {marker}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// What `program`, started by `launcher`, prints. A script written a
    /// moment ago can fail to start while another test's fork still holds
    /// it open (ETXTBSY): that is retried.
    fn run(launcher: &Launcher, program: &Path) -> String {
        for _ in 0..50 {
            match launcher.command(program).unwrap().output() {
                Ok(out) => return String::from_utf8_lossy(&out.stdout).into_owned(),
                Err(e) if e.raw_os_error() == Some(26) => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("{}: {e}", program.display()),
            }
        }
        panic!("{} stayed busy", program.display())
    }

    fn root() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        (dir, root)
    }

    #[test]
    fn a_path_with_a_separator_is_taken_against_the_start_directory() {
        let (_dir, root) = root();
        let start = root.join("start");
        exe(&start.join("bin/blut"), "start");
        let found = resolve(Path::new("bin/blut"), &start, None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        let found = resolve(Path::new("./bin/../bin/blut"), &start, None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        // An absolute path is itself, wherever blut-web started.
        let found = resolve(&start.join("bin/blut"), Path::new("/"), None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        // A path is never looked up in PATH.
        let path = std::env::join_paths([start.join("bin")]).unwrap();
        let why = resolve(Path::new("./blut"), &root, Some(&path)).unwrap_err();
        assert!(why.contains("No such file"), "{why}");
    }

    #[test]
    fn a_bare_name_is_found_only_in_absolute_path_directories() {
        let (_dir, root) = root();
        let start = root.join("start");
        exe(&start.join("bin/blut"), "relative");
        exe(&start.join("blut"), "empty");
        exe(&root.join("abs/blut"), "absolute");
        // A relative entry and an empty one (the start directory) come
        // first, and both hold a `blut`: neither is searched.
        let path = std::env::join_paths([
            PathBuf::from("bin"),
            PathBuf::new(),
            PathBuf::from("."),
            root.join("abs"),
        ])
        .unwrap();
        let found = resolve(Path::new("blut"), &start, Some(&path)).unwrap();
        assert_eq!(found, root.join("abs/blut"));
        // A relative entry that does lead to a `blut` from this process's
        // own directory is skipped as well.
        let here = std::env::current_dir().unwrap();
        let up: PathBuf = here.components().skip(1).map(|_| "..").collect();
        let relative = up.join(start.join("bin").strip_prefix("/").unwrap());
        assert!(relative.is_relative() && relative.join("blut").is_file());
        let path = std::env::join_paths([relative, root.join("abs")]).unwrap();
        let found = resolve(Path::new("blut"), &start, Some(&path)).unwrap();
        assert_eq!(found, root.join("abs/blut"));
        // With only relative entries it is not found at all.
        let path = std::env::join_paths(["bin", "", "."]).unwrap();
        let why = resolve(Path::new("blut"), &start, Some(&path)).unwrap_err();
        assert!(why.contains("absolute PATH directory"), "{why}");
        let why = resolve(Path::new("blut"), &start, None).unwrap_err();
        assert!(why.contains("absolute PATH directory"), "{why}");
    }

    #[test]
    fn only_an_executable_regular_file_resolves() {
        use std::os::unix::fs::PermissionsExt as _;
        let (_dir, root) = root();
        let first = root.join("first");
        let second = root.join("second");
        // A directory named `blut`, then a `blut` that is not executable,
        // then the real one.
        std::fs::create_dir_all(first.join("blut")).unwrap();
        exe(&second.join("blut"), "x");
        std::fs::set_permissions(second.join("blut"), std::fs::Permissions::from_mode(0o644))
            .unwrap();
        exe(&root.join("third/blut"), "x");
        let path = std::env::join_paths([&first, &second, &root.join("third")]).unwrap();
        let found = resolve(Path::new("blut"), &root, Some(&path)).unwrap();
        assert_eq!(found, root.join("third/blut"));
        let why = resolve(Path::new("second/blut"), &root, None).unwrap_err();
        assert!(why.contains("not executable"), "{why}");
        let why = resolve(Path::new("first/blut"), &root, None).unwrap_err();
        assert!(why.contains("not a regular file"), "{why}");
        let why = resolve(Path::new(""), &root, Some(&path)).unwrap_err();
        assert!(why.contains("empty"), "{why}");
    }

    #[test]
    fn a_symlink_resolves_to_the_file_it_leads_to_and_inside_follows_it() {
        let (_dir, root) = root();
        let ws = root.join("ws");
        exe(&ws.join("blut"), "workspace");
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::os::unix::fs::symlink(ws.join("blut"), root.join("bin/blut")).unwrap();
        // A symlinked directory and a symlinked file, both followed.
        std::os::unix::fs::symlink(root.join("bin"), root.join("linked-bin")).unwrap();
        let found = resolve(Path::new("linked-bin/blut"), &root, None).unwrap();
        assert_eq!(found, ws.join("blut"));
        assert!(inside(&found, &ws));
        // A path that is not canonical is checked by the file it leads to.
        assert!(inside(&root.join("bin/blut"), &ws));
        assert!(!inside(&root.join("bin/blut"), &root.join("elsewhere")));
    }

    #[test]
    fn a_symlink_chain_is_followed_once_and_a_later_retarget_changes_nothing() {
        use std::os::unix::fs::symlink;
        // opt-bin/blut -> ws/tools/blut -> real/blut: through the workspace
        // and out again.
        let (_dir, root) = root();
        exe(&root.join("real/blut"), "real");
        exe(&root.join("ws/evil"), "workspace");
        std::fs::create_dir_all(root.join("ws/tools")).unwrap();
        std::fs::create_dir_all(root.join("opt-bin")).unwrap();
        symlink(root.join("real/blut"), root.join("ws/tools/blut")).unwrap();
        symlink(root.join("ws/tools/blut"), root.join("opt-bin/blut")).unwrap();
        let found = resolve(Path::new("opt-bin/blut"), &root, None).unwrap();
        assert_eq!(found, root.join("real/blut"));
        assert!(!inside(&found, &root.join("ws")));
        // The link in the workspace is pointed elsewhere: what was resolved
        // still names the real file, and starts it.
        std::fs::remove_file(root.join("ws/tools/blut")).unwrap();
        symlink(root.join("ws/evil"), root.join("ws/tools/blut")).unwrap();
        let launcher = Launcher::new(&root.join("ws"), Some(&root), &root, [], None).unwrap();
        assert_eq!(run(&launcher, &found), "real\n");
        // Resolved again, the same name leads into the workspace now.
        let again = resolve(Path::new("opt-bin/blut"), &root, None).unwrap();
        assert_eq!(again, root.join("ws/evil"));
    }

    fn os(s: impl AsRef<OsStr>) -> OsString {
        s.as_ref().to_os_string()
    }

    /// A workspace `ws`, a start directory `start` and a state dir `state`
    /// under one root, beside `abs/{bin,lib,py}`; the workspace has
    /// `{bin,lib,py}` too, and both `lib`s a library `libx.so`.
    struct Tree {
        _dir: tempfile::TempDir,
        root: PathBuf,
        ws: PathBuf,
        start: PathBuf,
        state: PathBuf,
    }

    fn tree() -> Tree {
        let (dir, root) = root();
        for sub in [
            "abs/bin", "abs/lib", "abs/py", "ws/bin", "ws/lib", "ws/py", "start", "state",
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        for lib in ["abs/lib/libx.so", "ws/lib/libx.so"] {
            std::fs::write(root.join(lib), b"").unwrap();
        }
        Tree {
            ws: root.join("ws"),
            start: root.join("start"),
            state: root.join("state"),
            root,
            _dir: dir,
        }
    }

    impl Tree {
        /// A launcher for the workspace, started in `start`, with `vars`.
        fn launcher(&self, vars: &[(&str, &str)]) -> Launcher {
            self.launcher_in(Some(&self.start), vars).unwrap()
        }

        /// A launcher for the workspace, started in `start`, with `vars`, or
        /// why it is refused.
        fn launcher_in(
            &self,
            start: Option<&Path>,
            vars: &[(&str, &str)],
        ) -> Result<Launcher, String> {
            self.launcher_with(start, vars, None)
        }

        /// [`Tree::launcher_in`], with the user database's home directory
        /// `user_home`.
        fn launcher_with(
            &self,
            start: Option<&Path>,
            vars: &[(&str, &str)],
            user_home: Option<&Path>,
        ) -> Result<Launcher, String> {
            let vars = vars.iter().map(|(name, value)| (os(name), os(value)));
            Launcher::new(&self.ws, start, &self.state, vars, user_home)
        }

        /// What a launcher with only `name=value` does with it: `None` when
        /// it passes it as it is, `Some(None)` when it removes it, else
        /// `Some(Some(new value))`.
        fn one(&self, name: &str, value: impl AsRef<str>) -> Option<Option<OsString>> {
            let launcher = self.launcher(&[(name, value.as_ref())]);
            match launcher.changes() {
                [] => None,
                [(changed, new)] if changed == name => Some(new.clone()),
                other => panic!("{other:?}"),
            }
        }

        /// `rel` under the root, as text.
        fn p(&self, rel: &str) -> String {
            self.root.join(rel).display().to_string()
        }
    }

    fn set(value: impl AsRef<OsStr>) -> Option<Option<OsString>> {
        Some(Some(os(value)))
    }

    #[test]
    fn each_variable_has_its_kind() {
        use Kind::*;
        for (name, kind) in [
            ("PATH", Some(SearchList)),
            ("PYTHONPATH", Some(SearchList)),
            ("LD_LIBRARY_PATH", Some(LibraryList)),
            ("LD_PRELOAD", Some(LoaderList(b": "))),
            ("LD_AUDIT", Some(LoaderList(b":"))),
            ("PYTHONHOME", Some(SearchList)),
            ("GCONV_PATH", Some(SearchList)),
            ("LOCPATH", Some(SearchList)),
            ("PERL5LIB", Some(SearchList)),
            ("NODE_PATH", Some(SearchList)),
            ("NLSPATH", Some(Unchecked)),
            ("XDG_CONFIG_HOME", Some(BaseDir)),
            ("XDG_DATA_HOME", Some(BaseDir)),
            ("XDG_RUNTIME_DIR", Some(BaseDir)),
            ("HOME", Some(Home)),
            ("TZDIR", Some(Path)),
            ("LD_DEBUG_OUTPUT", Some(Path)),
            ("MALLOC_TRACE", Some(Path)),
            ("BASH_ENV", Some(ShellFile)),
            ("PYTHONSTARTUP", Some(Code)),
            ("VIRTUAL_ENV", Some(Code)),
            ("CARGO_HOME", Some(Code)),
            ("RUSTUP_HOME", Some(Code)),
            ("LD_ORIGIN_PATH", Some(Code)),
            ("GETCONF_DIR", Some(Code)),
            ("GIT_CONFIG_GLOBAL", Some(Code)),
            ("GIT_EXEC_PATH", Some(Code)),
            ("TMPDIR", Some(Code)),
            ("TORCHINDUCTOR_CACHE_DIR", Some(Code)),
            ("TORCH_EXTENSIONS_DIR", Some(Code)),
            ("TRITON_CACHE_DIR", Some(Code)),
            ("TRITON_HOME", Some(Code)),
            ("CUDA_CACHE_PATH", Some(Code)),
            ("NUMBA_CACHE_DIR", Some(Code)),
            ("HF_HOME", Some(Code)),
            ("HF_MODULES_CACHE", Some(Code)),
            ("TORCH_HOME", Some(Code)),
            ("OPENSSL_CONF", Some(Code)),
            ("OPENSSL_MODULES", Some(Code)),
            ("OPENSSL_ENGINES", Some(Code)),
            ("BLUT_LLAMACPP_DIR", Some(Code)),
            ("LAMU_LLAMACPP_DIR", Some(Code)),
            ("BLUT_TRAIN_DATA_DIR", Some(Code)),
            ("LAMU_TRAIN_DATA_DIR", Some(Code)),
            ("BLUT_CODE_DIR", Some(Code)),
            ("BLUT_COOKBOOKS_FILE", Some(Code)),
            ("BLUT_RUN_CONTAINED", Some(Code)),
            ("BLUT_HOME", Some(Code)),
            ("GIT_SSH", Some(Program)),
            ("GIT_ASKPASS", Some(Program)),
            ("SSH_ASKPASS", Some(Program)),
            ("GIT_SSH_COMMAND", Some(CommandLine)),
            ("BLUT_SYSTEMCTL", Some(Program)),
            ("BLUT_DSL_BIN", Some(Program)),
            ("BLUT_TRAIN_PYTHON", Some(Program)),
            ("LAMU_TRAIN_PYTHON", Some(Program)),
            ("BLUT_SSH_PROGRAM", Some(Program)),
            ("BLUT_TRAIN_JOBS_DIR", Some(Path)),
            ("LAMU_TRAIN_JOBS_DIR", Some(Path)),
            ("BLUT_REGISTRY_DB", Some(Path)),
            ("BLUT_SLA_PATH", Some(Path)),
            ("BLUT_USER_RECIPES_DIR", Some(Path)),
            ("BLUT_BROKER_CONFIG", Some(Path)),
            ("BLUT_SYSFS_ROOT", Some(Path)),
            ("BLUT_TENANTS_CONFIG", Some(Path)),
            ("BLUT_TRAINER_DPO_PY", Some(Code)),
            ("LAMU_TRAINER_PY", Some(Code)),
            ("BLUT_TRAIN_POLICY", Some(Path)),
            ("BLUT_REMOTE_CACHE", Some(Path)),
            ("BLUT_MODEL_GATE_CMD", Some(CommandLine)),
            ("BLUT_REBUILD_CMD", Some(CommandLine)),
            ("BLUT_EXECUTOR", None),
            ("BLUT_CACHE_MAX_GB", None),
            ("BLUT_CGROUP_PARENT", None),
            ("TERM", None),
            ("ENV", None),
            ("OTHER_DIR", None),
            ("OTHER_PY", None),
        ] {
            assert_eq!(kind_of(name), kind, "{name}");
        }
    }

    #[test]
    fn ld_library_path_is_split_at_semicolons_and_keeps_no_dollar_token() {
        let t = tree();
        let abs = t.p("abs/lib");
        // The loader reads `/abs;lib` as `/abs` and `lib`, and an empty
        // entry as the working directory.
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs};lib")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs};")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", format!(";{abs}")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", ";lib"), Some(None));
        assert_eq!(t.one("LD_LIBRARY_PATH", "::"), Some(None));
        assert_eq!(t.one("LD_LIBRARY_PATH", ""), Some(None));
        // What is kept is joined with `:`; a list already in that form is
        // passed as it is.
        let py = t.p("abs/py");
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("{abs};{py}")),
            set(format!("{abs}:{py}"))
        );
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs}:{py}")), None);
        // The loader expands `$ORIGIN`, `$LIB` and `$PLATFORM`: an entry
        // with a `$` is dropped, even where a directory of that very name
        // exists.
        std::fs::create_dir_all(t.root.join("abs/$LIB")).unwrap();
        let literal = t.p("abs/$LIB");
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("{literal}:{abs}")),
            set(&abs)
        );
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("$ORIGIN/../lib:{abs}")),
            set(&abs)
        );
    }

    #[test]
    fn a_list_entry_that_leads_into_the_workspace_is_dropped() {
        use std::os::unix::fs::symlink;
        let t = tree();
        // A link outside that leads in, a path through `..` that leads in,
        // the workspace itself and a directory that does not exist.
        symlink(t.ws.join("bin"), t.root.join("linked-bin")).unwrap();
        let path = [
            t.p("ws/bin"),
            t.p("abs/bin"),
            t.p("linked-bin"),
            t.p("abs/../ws/bin"),
            t.p("ws"),
            t.p("missing"),
        ]
        .join(":");
        assert_eq!(t.one("PATH", path), set(t.p("abs/bin")));
        assert_eq!(t.one("LD_LIBRARY_PATH", t.p("ws/lib")), Some(None));
        assert_eq!(
            t.one("PYTHONPATH", format!("{}:{}", t.p("ws/py"), t.p("abs/py"))),
            set(t.p("abs/py"))
        );
        // A clean list is passed as it is.
        assert_eq!(
            t.one("PATH", format!("{}:{}", t.p("abs/bin"), t.p("abs/py"))),
            None
        );
        // The notes say what was dropped, and why.
        let launcher = t.launcher(&[("PATH", format!("bin:{}", t.p("ws/bin")).as_str())]);
        let notes = launcher.notes().join("\n");
        assert!(notes.contains("\"bin\" dropped (relative)"), "{notes}");
        assert!(notes.contains("dropped (in the workspace)"), "{notes}");
    }

    #[test]
    fn a_loader_list_keeps_bare_names_and_absolute_files_outside_the_workspace() {
        let t = tree();
        let abs = t.p("abs/lib/libx.so");
        let ws = t.p("ws/lib/libx.so");
        assert_eq!(t.one("LD_PRELOAD", "lib/libx.so"), Some(None));
        // `LD_PRELOAD` is split at spaces and colons.
        assert_eq!(
            t.one(
                "LD_PRELOAD",
                format!("lib/libx.so libm.so.6 {abs}:{ws} ./libx.so")
            ),
            set(format!("libm.so.6:{abs}"))
        );
        // A directory, a `$` token and a missing file are dropped.
        assert_eq!(t.one("LD_PRELOAD", t.p("abs/lib")), Some(None));
        assert_eq!(t.one("LD_PRELOAD", "$ORIGIN/libx.so"), Some(None));
        assert_eq!(t.one("LD_PRELOAD", t.p("abs/lib/none.so")), Some(None));
        assert_eq!(t.one("LD_PRELOAD", "libm.so.6"), None);
        // `LD_AUDIT` is split at colons.
        assert_eq!(t.one("LD_AUDIT", "lib/libx.so"), Some(None));
        assert_eq!(t.one("LD_AUDIT", format!("{abs}:{ws}")), set(&abs));
    }

    #[test]
    fn a_relative_single_path_is_taken_from_the_start_directory() {
        let t = tree();
        let start = |rel: &str| set(t.start.join(rel));
        for (name, value) in [
            ("BLUT_SYSTEMCTL", "bin/systemctl"),
            ("BLUT_DSL_BIN", "./blut-dsl"),
            ("BLUT_TRAIN_PYTHON", "venv/bin/python"),
            ("LAMU_TRAIN_PYTHON", "venv/bin/python"),
            ("BLUT_USER_RECIPES_DIR", "recipes"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("BLUT_TRAINER_DPO_PY", "trainer_dpo.py"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_TRAIN_POLICY", "policy.toml"),
            ("BLUT_REMOTE_CACHE", "cache"),
            ("HOME", "home"),
            ("TMPDIR", "tmp"),
            ("CARGO_HOME", "cargo"),
            ("TZDIR", "zoneinfo"),
            ("LD_DEBUG_OUTPUT", "ld-debug"),
            ("BASH_ENV", "env.sh"),
        ] {
            assert_eq!(t.one(name, value), start(value), "{name}");
        }
        // A bare program name is looked up in `PATH`; an absolute path and
        // a URL are passed as they are; an empty value is not passed.
        assert_eq!(t.one("BLUT_SYSTEMCTL", "systemctl"), None);
        assert_eq!(t.one("BLUT_TRAIN_PYTHON", "python3"), None);
        assert_eq!(t.one("BLUT_TRAIN_DATA_DIR", "/srv/blut"), None);
        assert_eq!(t.one("BLUT_REMOTE_CACHE", "s3://bucket/cache"), None);
        assert_eq!(t.one("BLUT_EVENTS_DIR", ""), Some(None));
        // The specification ignores a relative XDG base directory.
        assert_eq!(t.one("XDG_CACHE_HOME", "cache"), Some(None));
        assert_eq!(t.one("XDG_STATE_HOME", "/srv/state"), None);
        // A variable that names no file is passed as it is.
        for (name, value) in [
            ("BLUT_EXECUTOR", "local"),
            ("BLUT_CGROUP_PARENT", "blut.slice"),
            ("TERM", "xterm"),
        ] {
            assert_eq!(t.one(name, value), None, "{name}");
        }
        assert_eq!(t.launcher(&[]).dir(), t.start);
    }

    #[test]
    fn a_command_line_reaches_only_a_program_in_the_start_directory() {
        let t = tree();
        let launcher = t.launcher(&[
            ("BLUT_MODEL_GATE_CMD", "python gate.py --candidate {hash}"),
            ("BLUT_REBUILD_CMD", "make install"),
        ]);
        assert!(launcher.changes().is_empty());
        assert!(!format!("{launcher:?}").contains("gate.py"));
        let envs = |cmd: &std::process::Command| {
            let mut envs: Vec<(OsString, Option<OsString>)> =
                cmd.get_envs().map(|(k, v)| (os(k), v.map(os))).collect();
            envs.sort();
            envs
        };
        // In the start directory, the inherited values stay.
        let cmd = launcher.command(Path::new("/bin/true")).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.start.as_path()));
        assert!(envs(&cmd).is_empty());
        // In the workspace, they are removed.
        let cmd = launcher.command_in(Path::new("/bin/true"), &t.ws).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.ws.as_path()));
        assert_eq!(
            envs(&cmd),
            [
                (os("BLUT_MODEL_GATE_CMD"), None),
                (os("BLUT_REBUILD_CMD"), None)
            ]
        );
        // Started in the workspace, programs run in the fallback, and get
        // no command line there either.
        let inside = t
            .launcher_in(Some(&t.ws), &[("BLUT_REBUILD_CMD", "make")])
            .unwrap();
        let cmd = inside.command(Path::new("/bin/true")).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.state.as_path()));
        assert_eq!(envs(&cmd), [(os("BLUT_REBUILD_CMD"), None)]);
    }

    #[test]
    fn a_program_runs_with_the_changed_environment() {
        let t = tree();
        let show = t.root.join("abs/bin/show");
        std::fs::write(
            &show,
            "#!/bin/sh\necho \"$(pwd)|${LD_LIBRARY_PATH-unset}|${BLUT_SYSTEMCTL-unset}|\
             ${PYTHONPATH-unset}\"\n",
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&show, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let abs = t.p("abs/lib");
        let launcher = t.launcher(&[
            ("LD_LIBRARY_PATH", format!("{abs};lib").as_str()),
            ("BLUT_SYSTEMCTL", "bin/systemctl"),
            ("PYTHONPATH", "py:."),
        ]);
        assert_eq!(
            run(&launcher, &show),
            format!(
                "{}|{abs}|{}|unset\n",
                t.start.display(),
                t.start.join("bin/systemctl").display()
            )
        );
    }

    #[test]
    fn command_starts_only_an_absolute_path() {
        let launcher = tree().launcher(&[]);
        let err = launcher.command(Path::new("blut")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("restart"), "{err}");
        assert!(launcher.command(Path::new("bin/blut")).is_err());
        assert!(launcher.command(Path::new("/bin/true")).is_ok());
    }

    #[test]
    fn a_list_entry_is_passed_as_the_canonical_path_that_was_checked() {
        use std::os::unix::fs::symlink;
        // `ws/tools` is a link out of the workspace, to a toolchain vendored
        // in `abs`; `ws/sub` is a real directory.
        let t = tree();
        exe(&t.root.join("abs/bin/helper"), "ABSOLUTE");
        symlink(t.root.join("abs"), t.ws.join("tools")).unwrap();
        std::fs::create_dir_all(t.ws.join("sub")).unwrap();
        let abs = |rel: &str| t.p(&format!("abs/{rel}"));
        // Each entry is checked as, and passed as, the path it leads to;
        // the third leads where the first does.
        let path = [t.p("ws/tools/bin"), t.p("ws/sub/../../abs/py"), abs("bin")].join(":");
        assert_eq!(
            t.one("PATH", &path),
            set(format!("{}:{}", abs("bin"), abs("py")))
        );
        assert_eq!(t.one("PYTHONPATH", t.p("ws/tools/py")), set(abs("py")));
        assert_eq!(
            t.one("LD_LIBRARY_PATH", t.p("ws/tools/lib")),
            set(abs("lib"))
        );
        assert_eq!(
            t.one(
                "LD_PRELOAD",
                format!("libm.so.6 {}", t.p("ws/tools/lib/libx.so"))
            ),
            set(format!("libm.so.6:{}", abs("lib/libx.so")))
        );
        // Then the workspace's `tools` becomes a real directory with its
        // own `bin/helper`, and `sub` a link to the workspace: what a
        // program finds is still what was checked.
        let launcher = t.launcher(&[("PATH", path.as_str())]);
        std::fs::remove_file(t.ws.join("tools")).unwrap();
        exe(&t.ws.join("tools/bin/helper"), "WORKSPACE");
        std::fs::remove_dir(t.ws.join("sub")).unwrap();
        symlink(t.ws.join("tools"), t.ws.join("sub")).unwrap();
        // A program that runs `helper`, found through `PATH`.
        let show = t.root.join("run-helper");
        exe(&show, "x");
        std::fs::write(&show, "#!/bin/sh\nhelper\n").unwrap();
        assert_eq!(run(&launcher, &show), "ABSOLUTE\n");
    }

    #[test]
    fn a_variable_a_program_loads_code_from_never_leads_into_the_workspace() {
        use std::os::unix::fs::symlink;
        let t = tree();
        std::fs::write(t.ws.join("env.sh"), "echo SOURCED-WORKSPACE\n").unwrap();
        std::fs::write(t.start.join("env.sh"), "echo SOURCED-START\n").unwrap();
        symlink(t.ws.join("env.sh"), t.root.join("abs/env.sh")).unwrap();
        // `BASH_ENV`: a relative value is the start directory's. One that
        // leads into the workspace, directly or through a link, or that the
        // shell expands, is not passed.
        assert_eq!(t.one("BASH_ENV", "env.sh"), set(t.start.join("env.sh")));
        assert_eq!(t.one("BASH_ENV", t.p("start/env.sh")), None);
        assert_eq!(t.one("BASH_ENV", t.p("ws/env.sh")), Some(None));
        assert_eq!(t.one("BASH_ENV", t.p("abs/env.sh")), Some(None));
        assert_eq!(t.one("BASH_ENV", "$HOME/env.sh"), Some(None));
        assert_eq!(t.one("BASH_ENV", "`pwd`/env.sh"), Some(None));
        // A directory of code: the same, with no shell expansion.
        assert_eq!(t.one("VIRTUAL_ENV", t.p("ws/.venv")), Some(None));
        assert_eq!(t.one("LD_ORIGIN_PATH", t.p("ws/lib")), Some(None));
        assert_eq!(t.one("GIT_EXEC_PATH", t.p("abs/bin")), None);
        // Missing, but outside the workspace at every step: kept.
        assert_eq!(t.one("CARGO_HOME", t.p("abs/cargo")), None);
        // The C library's module and locale paths are search lists.
        assert_eq!(t.one("GCONV_PATH", "gconv"), Some(None));
        assert_eq!(
            t.one(
                "GCONV_PATH",
                format!("{}:{}", t.p("ws/lib"), t.p("abs/lib"))
            ),
            set(t.p("abs/lib"))
        );
        assert_eq!(t.one("LOCPATH", t.p("abs/lib")), None);
        // `NLSPATH`'s templates cannot be checked.
        assert_eq!(t.one("NLSPATH", "/usr/share/locale/%L/%N"), Some(None));
        // Started in the workspace, a relative `BASH_ENV` is a file there.
        let inside = t
            .launcher_in(Some(&t.ws), &[("BASH_ENV", "env.sh")])
            .unwrap();
        assert_eq!(inside.changes(), [(os("BASH_ENV"), None)]);
        // A real bash, run in the workspace, sources the start directory's.
        let bash = ["/bin/bash", "/usr/bin/bash"]
            .map(Path::new)
            .into_iter()
            .find(|p| p.is_file());
        if let Some(bash) = bash {
            let launcher = t.launcher(&[("BASH_ENV", "env.sh")]);
            let out = launcher
                .command_in(bash, &t.ws)
                .unwrap()
                .args(["-c", "echo BODY"])
                .output()
                .unwrap();
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "SOURCED-START\nBODY\n"
            );
        }
    }

    #[test]
    fn started_in_the_workspace_a_relative_setting_names_what_blut_web_reads() {
        let t = tree();
        // `cd ws && blut-web --workspace .`: blut-web reads `jobs` and
        // `ops/tenants.toml` in the workspace, and so does every program
        // it starts, with a note for each.
        let inside = t
            .launcher_in(
                Some(&t.ws),
                &[
                    ("BLUT_TRAIN_JOBS_DIR", "jobs"),
                    ("BLUT_TENANTS_CONFIG", "ops/tenants.toml"),
                    ("BLUT_COST_LEDGER", "ledger.jsonl"),
                    ("BLUT_USER_RECIPES_DIR", "recipes"),
                ],
            )
            .unwrap();
        let at = |rel: &str| Some(os(t.ws.join(rel)));
        assert_eq!(
            inside.changes(),
            [
                (os("BLUT_TRAIN_JOBS_DIR"), at("jobs")),
                (os("BLUT_TENANTS_CONFIG"), at("ops/tenants.toml")),
                (os("BLUT_COST_LEDGER"), at("ledger.jsonl")),
                (os("BLUT_USER_RECIPES_DIR"), at("recipes")),
            ]
        );
        assert_eq!(inside.dir(), t.state);
        let notes = inside.notes();
        assert_eq!(notes.len(), 4, "{notes:?}");
        assert!(
            notes.iter().all(|n| n.contains("is in the workspace")),
            "{notes:?}"
        );
        // A program, a script or a directory of code named there is
        // refused, as a `--cli` there is, and so is a home directory there;
        // a bare program name is looked up in `PATH`.
        let refused = [
            ("BLUT_SYSTEMCTL", "bin/systemctl"),
            ("BLUT_TRAINER_PY", "trainer.py"),
            ("LAMU_LLAMACPP_DIR", "llama.cpp"),
            ("BLUT_TRAIN_DATA_DIR", "state"),
            ("HOME", "home"),
        ];
        let why = t.launcher_in(Some(&t.ws), &refused).unwrap_err();
        for (name, value) in refused {
            let expect = format!(
                "{name}: {} leads into the workspace",
                t.ws.join(value).display()
            );
            assert!(why.contains(&expect), "{why}");
        }
        assert!(
            t.launcher_in(Some(&t.ws), &[("BLUT_SYSTEMCTL", "systemctl")])
                .is_ok()
        );
        // With no start directory to read it from, BLUT's own relative
        // setting is refused, and any other is not passed.
        let why = t
            .launcher_in(None, &[("BLUT_TRAIN_DATA_DIR", "state")])
            .unwrap_err();
        assert!(why.contains("cannot be read"), "{why}");
        let none = t.launcher_in(None, &[("TZDIR", "zoneinfo")]).unwrap();
        assert_eq!(none.changes(), [(os("TZDIR"), None)]);
        assert_eq!(none.dir(), t.state);
        // Not passing `HOME` would send a program to the user database's
        // home directory instead: a relative one is refused too.
        let why = t.launcher_in(None, &[("HOME", "home")]).unwrap_err();
        assert!(why.starts_with("HOME: home is relative"), "{why}");
    }

    #[test]
    fn a_blut_program_or_script_that_leads_into_the_workspace_is_refused() {
        use std::os::unix::fs::symlink;
        let t = tree();
        exe(&t.ws.join("venv/bin/python"), "workspace");
        exe(&t.root.join("abs/real/python"), "real");
        // `abs/link` -> `ws/hop` -> `abs/real/python`: out of the workspace
        // in the end, but through it.
        symlink(t.root.join("abs/real/python"), t.ws.join("hop")).unwrap();
        symlink(t.ws.join("hop"), t.root.join("abs/link")).unwrap();
        // `ws/tools` -> `abs/real`, and a venv outside whose interpreter is
        // a link.
        symlink(t.root.join("abs/real"), t.ws.join("tools")).unwrap();
        std::fs::create_dir_all(t.root.join("abs/venv/bin")).unwrap();
        symlink(
            t.root.join("abs/real/python"),
            t.root.join("abs/venv/bin/python"),
        )
        .unwrap();
        for (name, value) in [
            ("BLUT_TRAIN_PYTHON", t.p("ws/venv/bin/python")),
            ("BLUT_SYSTEMCTL", t.p("abs/link")),
            ("LAMU_TRAIN_PYTHON", t.p("ws/tools/python")),
            ("BLUT_DSL_BIN", t.p("ws/sub/../../abs/real/python")),
            ("BLUT_TRAINER_PY", t.p("ws/trainer.py")),
        ] {
            let why = t
                .launcher_in(Some(&t.start), &[(name, value.as_str())])
                .unwrap_err();
            assert!(
                why.starts_with(&format!("{name}: {value} leads into the workspace")),
                "{why}"
            );
        }
        // Outside the workspace at every step, a program is passed as it is
        // named: a venv's interpreter keeps its own name.
        assert_eq!(t.one("BLUT_TRAIN_PYTHON", t.p("abs/venv/bin/python")), None);
        assert_eq!(t.one("BLUT_SYSTEMCTL", t.p("abs/real/python")), None);
        // A variable that is not BLUT's own and names code there is not
        // passed.
        assert_eq!(t.one("VIRTUAL_ENV", t.p("ws/venv")), Some(None));
        assert_eq!(t.one("PYTHONSTARTUP", t.p("abs/link")), Some(None));
    }

    #[test]
    fn a_list_entry_whose_canonical_path_its_reader_would_split_is_dropped() {
        use std::os::unix::fs::symlink;
        // Links outside the workspace, each to a directory outside whose
        // name holds a space, a `:`, a `;` or a `$`, with a library in it.
        let t = tree();
        for (name, link) in [
            ("Vendor Build", "space"),
            ("a:lib", "colon"),
            ("a;lib", "semi"),
            ("a$LIB", "dollar"),
        ] {
            let dir = t.root.join("abs").join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("libpre.so"), b"").unwrap();
            symlink(&dir, t.root.join(link)).unwrap();
        }
        let real = |name: &str| t.p(&format!("abs/{name}"));
        let lib = |link: &str| t.p(&format!("{link}/libpre.so"));
        let bin = t.p("abs/bin");
        // A search list is split at `:`: only that entry is dropped, and
        // the rest of the list is kept.
        assert_eq!(t.one("PATH", format!("{bin}:{}", t.p("colon"))), set(&bin));
        assert_eq!(t.one("PATH", format!("{}:{bin}", t.p("colon"))), set(&bin));
        assert_eq!(t.one("PATH", t.p("colon")), Some(None));
        assert_eq!(
            t.one("PYTHONPATH", format!("{}:{bin}", t.p("colon"))),
            set(&bin)
        );
        assert_eq!(t.one("PATH", t.p("space")), set(real("Vendor Build")));
        assert_eq!(t.one("PATH", t.p("semi")), set(real("a;lib")));
        // `LD_LIBRARY_PATH` is split at `:` and `;`, and expands `$`.
        let abs = t.p("abs/lib");
        for link in ["colon", "semi", "dollar"] {
            assert_eq!(
                t.one("LD_LIBRARY_PATH", format!("{}:{abs}", t.p(link))),
                set(&abs),
                "{link}"
            );
        }
        assert_eq!(
            t.one("LD_LIBRARY_PATH", t.p("space")),
            set(real("Vendor Build"))
        );
        // `LD_PRELOAD` is split at `:` and spaces, `LD_AUDIT` at `:`, and
        // the loader expands a `$` in either.
        for link in ["space", "colon", "dollar"] {
            assert_eq!(
                t.one("LD_PRELOAD", format!("libm.so.6 {}", lib(link))),
                set("libm.so.6"),
                "{link}"
            );
        }
        assert_eq!(
            t.one("LD_PRELOAD", lib("semi")),
            set(real("a;lib/libpre.so"))
        );
        for link in ["colon", "dollar"] {
            assert_eq!(t.one("LD_AUDIT", lib(link)), Some(None), "{link}");
        }
        assert_eq!(
            t.one("LD_AUDIT", lib("space")),
            set(real("Vendor Build/libpre.so"))
        );
        // The notes say which entry was dropped, and why.
        let launcher = t.launcher(&[
            ("LD_PRELOAD", lib("space").as_str()),
            ("LD_LIBRARY_PATH", t.p("dollar").as_str()),
        ]);
        let notes = launcher.notes().join("\n");
        assert!(
            notes.contains("dropped (the path it leads to holds a separator of the list)"),
            "{notes}"
        );
        assert!(
            notes.contains("dropped (the path it leads to holds a $, which the loader expands)"),
            "{notes}"
        );
    }

    #[test]
    fn a_code_variable_through_proc_or_dev_fd_is_refused_or_not_passed() {
        use std::os::unix::fs::symlink;
        // `/proc/self/cwd` and `/dev/fd/N` lead where the process that reads
        // them is: into the workspace for a run, though not for blut-web.
        let t = tree();
        std::fs::write(t.ws.join("env.sh"), "echo SOURCED-WORKSPACE\n").unwrap();
        symlink("/proc/self/cwd/env.sh", t.root.join("abs/magic.sh")).unwrap();
        assert_eq!(t.one("BASH_ENV", "/proc/self/cwd/env.sh"), Some(None));
        assert_eq!(t.one("BASH_ENV", t.p("abs/magic.sh")), Some(None));
        assert_eq!(
            t.one("VIRTUAL_ENV", "/proc/thread-self/cwd/venv"),
            Some(None)
        );
        assert_eq!(t.one("PYTHONSTARTUP", "/dev/fd/3"), Some(None));
        for (name, value) in [
            ("BLUT_TRAIN_PYTHON", "/proc/self/cwd/venv/bin/python"),
            ("BLUT_SYSTEMCTL", "/dev/fd/3"),
            ("BLUT_TRAINER_PY", "/proc/self/root/srv/trainer.py"),
        ] {
            let why = t.launcher_in(Some(&t.start), &[(name, value)]).unwrap_err();
            assert!(
                why.starts_with(&format!("{name}: {value} passes through /proc or /dev/fd")),
                "{why}"
            );
        }
        // A data path there is passed: BLUT reads pressure from `/proc`.
        assert_eq!(t.one("BLUT_PROC_PRESSURE", "/proc/pressure/cpu"), None);
        let launcher = t.launcher(&[("BLUT_PROC_PRESSURE", "/proc/pressure/cpu")]);
        assert!(launcher.notes().is_empty(), "{:?}", launcher.notes());
        // A real bash, run in the workspace, sources nothing.
        let bash = ["/bin/bash", "/usr/bin/bash"]
            .map(Path::new)
            .into_iter()
            .find(|p| p.is_file());
        if let Some(bash) = bash {
            let launcher = t.launcher(&[("BASH_ENV", "/proc/self/cwd/env.sh")]);
            let out = launcher
                .command_in(bash, &t.ws)
                .unwrap()
                .args(["-c", "echo BODY"])
                .output()
                .unwrap();
            assert_eq!(String::from_utf8_lossy(&out.stdout), "BODY\n");
        }
    }

    #[test]
    fn a_home_or_xdg_directory_in_the_workspace_or_through_proc_is_refused() {
        use std::os::unix::fs::symlink;
        // Programs find code under each by name: Python's user site under
        // `HOME`, Git's configuration under `XDG_CONFIG_HOME`, BLUT's code
        // store under `XDG_DATA_HOME`.
        let t = tree();
        std::fs::create_dir_all(t.root.join("abs/home")).unwrap();
        symlink(t.ws.join(".config"), t.root.join("abs/cfg")).unwrap();
        for (name, value) in [
            ("HOME", t.p("ws")),
            ("HOME", t.p("ws/home")),
            ("HOME", "/proc/self/cwd".to_string()),
            ("XDG_CONFIG_HOME", t.p("ws/.config")),
            ("XDG_CONFIG_HOME", t.p("abs/cfg")),
            ("XDG_DATA_HOME", t.p("ws/data")),
            ("XDG_DATA_HOME", "/proc/self/cwd/data".to_string()),
            ("XDG_CACHE_HOME", "/proc/thread-self/cwd/.cache".to_string()),
            ("XDG_STATE_HOME", "/dev/fd/3".to_string()),
            ("XDG_RUNTIME_DIR", t.p("ws/run")),
        ] {
            let why = t
                .launcher_in(Some(&t.start), &[(name, value.as_str())])
                .unwrap_err();
            assert!(why.starts_with(&format!("{name}: {value} ")), "{why}");
            assert!(why.contains(", and programs find code under it"), "{why}");
        }
        // Outside the workspace at every step: passed as it is, unnoted.
        let launcher = t.launcher(&[
            ("HOME", t.p("abs/home").as_str()),
            ("XDG_CONFIG_HOME", t.p("abs/home/.config").as_str()),
            ("XDG_DATA_HOME", t.p("abs/data").as_str()),
        ]);
        assert!(launcher.changes().is_empty(), "{:?}", launcher.changes());
        assert!(launcher.notes().is_empty(), "{:?}", launcher.notes());
        // Started in the workspace, `HOME=.` is the workspace, where Python
        // would find its user site and run a `.pth` there.
        let refused = t.launcher_in(Some(&t.ws), &[("HOME", ".")]).unwrap_err();
        assert!(
            refused.starts_with(&format!(
                "HOME: {}/. leads into the workspace",
                t.ws.display()
            )),
            "{refused}"
        );
    }

    #[test]
    fn with_no_home_the_user_databases_home_directory_is_held_to_the_rule() {
        let t = tree();
        let ws = t.ws.as_path();
        // No `HOME`, or an empty one: a program takes the user database's.
        for vars in [&[][..], &[("HOME", "")][..]] {
            let why = t.launcher_with(Some(&t.start), vars, Some(ws)).unwrap_err();
            let expect = format!(
                "HOME: unset or empty, so a program takes the user database's home \
                 directory, and {} leads into the workspace; set HOME",
                ws.display()
            );
            assert!(why.starts_with(&expect), "{why}");
            let why = t
                .launcher_with(Some(&t.start), vars, Some(Path::new("/proc/self/cwd")))
                .unwrap_err();
            assert!(why.contains("passes through /proc or /dev/fd"), "{why}");
            let why = t
                .launcher_with(Some(&t.start), vars, Some(Path::new("home")))
                .unwrap_err();
            assert!(why.contains("\"home\" is not absolute"), "{why}");
            let outside = t.root.join("abs");
            assert!(
                t.launcher_with(Some(&t.start), vars, Some(&outside))
                    .is_ok()
            );
            assert!(t.launcher_with(Some(&t.start), vars, None).is_ok());
        }
        // A `HOME` that is set is the one a program takes; but ssh still
        // reads its configuration under the user database's home.
        let home = t.p("abs");
        let vars = [("HOME", home.as_str())];
        let why = t
            .launcher_with(Some(&t.start), &vars, Some(ws))
            .unwrap_err();
        assert!(!why.contains("HOME: unset"), "{why}");
        assert!(
            why.starts_with(&format!(
                "{}/.ssh: ssh's configuration (under the user database's home",
                ws.display()
            )),
            "{why}"
        );
        assert!(
            t.launcher_with(Some(&t.start), &vars, Some(&t.root.join("abs")))
                .is_ok()
        );
    }

    #[test]
    fn a_directory_of_code_blut_or_its_stack_loads_is_held_to_the_rule() {
        let t = tree();
        // BLUT runs `<dir>/build/bin/llama-quantize` and
        // `convert_hf_to_gguf.py`, loads installed cookbooks from its code
        // store under the data root, and writes and runs
        // `<BLUT_HOME>/blut/run_contained.sh`: each in the workspace is
        // refused, as a `--cli` there is.
        for (name, rel) in [
            ("BLUT_LLAMACPP_DIR", "ws/llama.cpp"),
            ("LAMU_LLAMACPP_DIR", "ws/llama.cpp"),
            ("BLUT_TRAIN_DATA_DIR", "ws/state"),
            ("LAMU_TRAIN_DATA_DIR", "ws/state"),
            ("BLUT_CODE_DIR", "ws/code"),
            ("BLUT_COOKBOOKS_FILE", "ws/cookbooks.json"),
            ("BLUT_HOME", "ws/home"),
            ("BLUT_RUN_CONTAINED", "ws/run_contained.sh"),
        ] {
            let value = t.p(rel);
            let why = t
                .launcher_in(Some(&t.start), &[(name, value.as_str())])
                .unwrap_err();
            assert!(
                why.starts_with(&format!("{name}: {value} leads into the workspace")),
                "{why}"
            );
        }
        // `/proc/self/cwd` is the workspace for a run, though not for
        // blut-web.
        let why = t
            .launcher_in(
                Some(&t.start),
                &[("BLUT_LLAMACPP_DIR", "/proc/self/cwd/llama")],
            )
            .unwrap_err();
        assert!(
            why.starts_with("BLUT_LLAMACPP_DIR: /proc/self/cwd/llama passes through /proc"),
            "{why}"
        );
        assert_eq!(t.one("BLUT_LLAMACPP_DIR", t.p("abs/llama.cpp")), None);
        // Compiled kernels, remote code and OpenSSL's modules: not passed
        // from the workspace.
        for name in [
            "TMPDIR",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "HF_MODULES_CACHE",
            "HF_HOME",
            "TORCH_HOME",
            "OPENSSL_CONF",
            "OPENSSL_MODULES",
        ] {
            assert_eq!(t.one(name, t.p("ws/.cache")), Some(None), "{name}");
            assert_eq!(t.one(name, "/proc/self/cwd/.cache"), Some(None), "{name}");
            assert_eq!(t.one(name, t.p("abs/cache")), None, "{name}");
        }
        // The programs Git and ssh run: a bare name is looked up in the cut
        // `PATH`, a path is a program's.
        for name in ["GIT_SSH", "GIT_ASKPASS", "SSH_ASKPASS"] {
            assert_eq!(t.one(name, "ssh-askpass"), None, "{name}");
            assert_eq!(t.one(name, t.p("ws/bin/askpass")), Some(None), "{name}");
            assert_eq!(
                t.one(name, "bin/askpass"),
                set(t.start.join("bin/askpass")),
                "{name}"
            );
        }
        // Git runs `GIT_SSH_COMMAND` through the shell: a run in the
        // workspace gets none.
        let launcher = t.launcher(&[("GIT_SSH_COMMAND", "./ssh -F cfg")]);
        assert!(launcher.changes().is_empty());
        let cmd = launcher.command_in(Path::new("/bin/true"), &t.ws).unwrap();
        let envs: Vec<_> = cmd.get_envs().collect();
        assert_eq!(envs, [(OsStr::new("GIT_SSH_COMMAND"), None)]);
    }

    /// On a case-insensitive file system `/Users/u/WS/venv` lies in the
    /// workspace `/Users/u/ws`, though no step of it starts with that name;
    /// a bind mount gives a directory a second path too. Neither can be
    /// made here without privileges, so the root is given as a second name
    /// for the workspace (a link to it), and paths are spelled through its
    /// real name: no step starts with the root, and only the directory's
    /// identity says it is the workspace.
    #[test]
    fn a_step_that_is_the_workspace_under_another_name_leads_into_it() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let other = t.root.join("WS");
        symlink(&t.ws, &other).unwrap();
        exe(&t.ws.join("venv/bin/python"), "workspace");
        assert!(leads_in(&t.ws.join("venv/bin/python"), &other));
        assert!(leads_in(&t.ws.join("missing/python"), &other));
        assert!(!leads_in(&t.root.join("abs/bin"), &other));
        assert!(!leads_in(&t.root.join("start"), &other));
        let launch = |name: &str, value: &str| {
            Launcher::new(
                &other,
                Some(&t.start),
                &t.state,
                [(os(name), os(value))],
                None,
            )
        };
        for (name, value) in [
            ("BLUT_TRAIN_PYTHON", t.p("ws/venv/bin/python")),
            ("HOME", t.p("ws/home")),
            ("XDG_CONFIG_HOME", t.p("ws/.config")),
        ] {
            let why = launch(name, value.as_str()).unwrap_err();
            assert!(
                why.starts_with(&format!("{name}: {value} leads into the workspace")),
                "{why}"
            );
        }
        let removed = launch("VIRTUAL_ENV", t.p("ws/venv").as_str()).unwrap();
        assert_eq!(removed.changes(), [(os("VIRTUAL_ENV"), None)]);
        assert!(launch("BLUT_TRAIN_PYTHON", t.p("abs/bin/python").as_str()).is_ok());
    }

    /// A workspace with `rel` under `home`: (its canonical root, `home`).
    fn under_home(t: &Tree, rel: &str) -> (PathBuf, PathBuf) {
        let home = t.root.join("home");
        let ws = home.join(rel);
        std::fs::create_dir_all(&ws).unwrap();
        (ws.canonicalize().unwrap(), home)
    }

    /// [`Launcher::new`] for the workspace `ws`, started in `t.start`, with
    /// `HOME` set to `home` and `vars`.
    fn with_home(
        t: &Tree,
        ws: &Path,
        home: &Path,
        vars: &[(&str, &str)],
    ) -> Result<Launcher, String> {
        let vars = std::iter::once((os("HOME"), os(home)))
            .chain(vars.iter().map(|(name, value)| (os(name), os(value))));
        Launcher::new(ws, Some(&t.start), &t.state, vars, None)
    }

    #[test]
    fn a_workspace_that_holds_a_default_place_programs_find_code_in_is_refused() {
        let t = tree();
        // BLUT runs `~/local-llm/.venv/bin/python` while `BLUT_TRAIN_PYTHON`
        // is unset, as it would run that file named there.
        let (ws, home) = under_home(&t, "local-llm");
        let python = home.join("local-llm/.venv/bin/python");
        let why = with_home(&t, &ws, &home, &[]).unwrap_err();
        assert!(
            why.contains(&format!(
                "{}: BLUT's default interpreter, while BLUT_TRAIN_PYTHON and \
                 LAMU_TRAIN_PYTHON are not passed, and {} leads into the workspace",
                python.display(),
                python.display()
            )),
            "{why}"
        );
        let named = with_home(
            &t,
            &ws,
            &home,
            &[("BLUT_TRAIN_PYTHON", python.to_str().unwrap())],
        )
        .unwrap_err();
        assert!(named.contains("BLUT_TRAIN_PYTHON: "), "{named}");
        // With the interpreter named elsewhere, `~/local-llm` is no code.
        let elsewhere = t.p("abs/bin/python");
        assert!(
            with_home(&t, &ws, &home, &[("BLUT_TRAIN_PYTHON", elsewhere.as_str())]).is_ok(),
            "an interpreter outside it"
        );
        // The llama.cpp checkout, while `BLUT_LLAMACPP_DIR` is unset.
        let (ws, home) = under_home(&t, "llama.cpp");
        let why = with_home(&t, &ws, &home, &[]).unwrap_err();
        assert!(
            why.contains("the llama.cpp checkout BLUT runs tools from"),
            "{why}"
        );
        assert!(
            with_home(
                &t,
                &ws,
                &home,
                &[("LAMU_LLAMACPP_DIR", t.p("abs").as_str())]
            )
            .is_ok()
        );
        // BLUT's data root (its code store and cookbooks), and the XDG data
        // directory it lies in.
        let (ws, home) = under_home(&t, ".local/share/blut/train-data");
        let why = with_home(&t, &ws, &home, &[]).unwrap_err();
        assert!(why.contains("BLUT's code store, while"), "{why}");
        assert!(why.contains("BLUT's installed cookbooks, while"), "{why}");
        assert!(
            why.contains(&format!(
                "{}: the XDG data directory, while XDG_DATA_HOME is not passed, and {} \
                 contains the workspace",
                home.join(".local/share").display(),
                home.join(".local/share").display()
            )),
            "{why}"
        );
        // Where BLUT writes and runs its containment script.
        let (ws, home) = under_home(&t, ".cache/blut");
        let why = with_home(&t, &ws, &home, &[]).unwrap_err();
        assert!(why.contains("BLUT's containment script, while"), "{why}");
        // Python's user site, by the user database's home too.
        let (ws, home) = under_home(&t, ".local/lib/python3.14/site-packages");
        let why = Launcher::new(&ws, Some(&t.start), &t.state, [], Some(&home)).unwrap_err();
        assert!(
            why.contains("Python's user site, while PYTHONUSERBASE is not passed"),
            "{why}"
        );
        // A workspace in the home directory, beside these, is the rule.
        let (ws, home) = under_home(&t, "Projects/ws");
        for rel in [
            ".local/lib",
            ".cache/blut",
            "local-llm/.venv/bin",
            "llama.cpp",
        ] {
            std::fs::create_dir_all(home.join(rel)).unwrap();
        }
        let launcher = with_home(&t, &ws, &home, &[]).unwrap();
        assert!(launcher.notes().is_empty(), "{:?}", launcher.notes());
    }

    #[test]
    fn a_default_place_programs_find_code_in_that_links_into_the_workspace_is_refused() {
        use std::os::unix::fs::symlink;
        // `~/local-llm` -> the workspace, `~/.config/git` -> a directory in
        // it, and `XDG_CACHE_HOME` elsewhere, with its `blut` in it.
        let t = tree();
        let home = t.root.join("home");
        std::fs::create_dir_all(home.join(".config")).unwrap();
        std::fs::create_dir_all(t.root.join("abs/cache")).unwrap();
        symlink(&t.ws, home.join("local-llm")).unwrap();
        symlink(t.ws.join("git"), home.join(".config/git")).unwrap();
        symlink(t.ws.join("blut"), t.root.join("abs/cache/blut")).unwrap();
        let cache = t.p("abs/cache");
        let why = with_home(&t, &t.ws, &home, &[("XDG_CACHE_HOME", cache.as_str())]).unwrap_err();
        for what in [
            "BLUT's default interpreter",
            "Git's global configuration",
            "BLUT's containment script",
        ] {
            assert!(why.contains(what), "{what}: {why}");
        }
        // Named elsewhere, none of these is used.
        let elsewhere = t.p("abs/x");
        let launcher = with_home(
            &t,
            &t.ws,
            &home,
            &[
                ("XDG_CACHE_HOME", cache.as_str()),
                ("BLUT_TRAIN_PYTHON", "python3"),
                ("GIT_CONFIG_GLOBAL", elsewhere.as_str()),
                ("BLUT_HOME", elsewhere.as_str()),
            ],
        );
        assert!(launcher.is_ok(), "{launcher:?}");
    }

    #[test]
    fn the_temporary_directory_or_a_torchinductor_cache_as_the_workspace_is_refused() {
        let t = tree();
        // `/tmp` itself, while `TMPDIR` is unset: nothing is written there.
        let tmp = Path::new("/tmp");
        let why = Launcher::new(tmp, Some(&t.start), &t.state, [], None).unwrap_err();
        assert!(
            why.contains(
                "/tmp: a temporary directory programs fall back to, and /tmp leads into \
                 the workspace"
            ),
            "{why}"
        );
        // TorchInductor's cache there: `inductor_cache` reads the names
        // only, so the cache need not exist.
        let cache = Path::new("/tmp/torchinductor_someone");
        assert_eq!(
            inductor_cache(tmp, &cache.join("ws")),
            Some(cache.to_path_buf())
        );
        assert_eq!(inductor_cache(tmp, Path::new("/tmp/elsewhere/ws")), None);
        let why = Launcher::new(&cache.join("ws"), Some(&t.start), &t.state, [], None).unwrap_err();
        assert!(
            why.contains("a TorchInductor cache, while TORCHINDUCTOR_CACHE_DIR is not passed"),
            "{why}"
        );
        let elsewhere = t.p("abs/inductor");
        assert!(
            Launcher::new(
                &cache.join("ws"),
                Some(&t.start),
                &t.state,
                [(os("TORCHINDUCTOR_CACHE_DIR"), os(&elsewhere))],
                None
            )
            .is_ok()
        );
        // A `TMPDIR` that holds the workspace in its TorchInductor cache is
        // not passed; one that merely holds it is.
        std::fs::create_dir_all(t.root.join("torchinductor_u/ws")).unwrap();
        let ws = t.root.join("torchinductor_u/ws");
        let launcher = Launcher::new(
            &ws,
            Some(&t.start),
            &t.state,
            [(os("TMPDIR"), os(&t.root))],
            None,
        )
        .unwrap();
        assert_eq!(launcher.changes(), [(os("TMPDIR"), None)]);
        assert!(
            launcher.notes()[0].contains("a TorchInductor cache"),
            "{:?}",
            launcher.notes()
        );
        assert_eq!(t.one("TMPDIR", t.root.display().to_string()), None);
    }

    #[test]
    fn a_directory_of_code_that_contains_the_workspace_is_refused_or_not_passed() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let all = t.root.display().to_string();
        // BLUT's own: refused, as when it leads into the workspace.
        for name in ["BLUT_LLAMACPP_DIR", "BLUT_CODE_DIR"] {
            let why = t
                .launcher_in(Some(&t.start), &[(name, all.as_str())])
                .unwrap_err();
            assert!(
                why.starts_with(&format!("{name}: {all} contains the workspace")),
                "{why}"
            );
        }
        // An XDG base directory: refused, though not BLUT's own.
        let why = t
            .launcher_in(Some(&t.start), &[("XDG_CONFIG_HOME", all.as_str())])
            .unwrap_err();
        assert!(
            why.starts_with(&format!(
                "XDG_CONFIG_HOME: {all} contains the workspace, and programs find code under it"
            )),
            "{why}"
        );
        // Any other: not passed.
        for name in ["VIRTUAL_ENV", "HF_HOME", "CARGO_HOME"] {
            assert_eq!(t.one(name, &all), Some(None), "{name}");
        }
        // Where the code is in the directory, that is what must not hold
        // the workspace: BLUT's data root holds its code store and installed
        // cookbooks, its home the containment script, Triton's home
        // `.triton`.
        std::fs::create_dir_all(t.root.join("abs/data")).unwrap();
        symlink(&t.ws, t.root.join("abs/data/code")).unwrap();
        let data = t.p("abs/data");
        let why = t
            .launcher_in(Some(&t.start), &[("BLUT_TRAIN_DATA_DIR", data.as_str())])
            .unwrap_err();
        assert!(
            why.starts_with(&format!(
                "BLUT_TRAIN_DATA_DIR: {data}/code leads into the workspace"
            )),
            "{why}"
        );
        for name in ["BLUT_TRAIN_DATA_DIR", "BLUT_HOME"] {
            assert!(
                t.launcher_in(Some(&t.start), &[(name, all.as_str())])
                    .is_ok(),
                "{name}"
            );
        }
        assert_eq!(t.one("TRITON_HOME", &all), None);
        // A home directory holds the workspace as a rule.
        assert_eq!(t.one("HOME", &all), None);
    }

    #[test]
    fn a_data_path_through_a_link_each_program_resolves_is_passed_and_noted() {
        use std::os::unix::fs::symlink;
        let t = tree();
        symlink(
            "/proc/self/cwd/tenants.toml",
            t.root.join("abs/tenants.toml"),
        )
        .unwrap();
        // `/proc/<pid>` of this process, and a descriptor no test holds
        // open: one another thread closes while it is followed counts as
        // leading into the workspace.
        let own = format!("/proc/{}/cwd/tenants.toml", std::process::id());
        for value in [
            "/proc/self/cwd/tenants.toml",
            "/proc/thread-self/cwd/tenants.toml",
            "/dev/fd/9999",
            own.as_str(),
            t.p("abs/tenants.toml").as_str(),
        ] {
            let launcher = t.launcher(&[("BLUT_TENANTS_CONFIG", value)]);
            assert!(launcher.changes().is_empty(), "{value}");
            let notes = launcher.notes();
            assert_eq!(notes.len(), 1, "{value}: {notes:?}");
            assert!(
                notes[0].contains("passes through a link each program resolves for itself"),
                "{notes:?}"
            );
        }
        // The rest of `/proc` is the same for every program.
        for value in ["/proc/pressure/cpu", "/proc"] {
            let launcher = t.launcher(&[("BLUT_PROC_PRESSURE", value)]);
            assert!(
                launcher.notes().is_empty(),
                "{value}: {:?}",
                launcher.notes()
            );
        }
    }

    /// The workspace under a second name, as in
    /// `a_step_that_is_the_workspace_under_another_name_leads_into_it`: a
    /// list entry, the start directory and a program are judged by identity
    /// too, not by name. Before, `PYTHONPATH` and `LD_PRELOAD` through a
    /// bind mount of the workspace were passed unchanged, a program started
    /// there ran in the workspace, and `inside` said a `--cli` there was
    /// outside it.
    #[test]
    fn a_list_entry_start_directory_or_program_in_the_workspace_by_another_name_is_in_it() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let other = t.root.join("WS");
        symlink(&t.ws, &other).unwrap();
        exe(&t.ws.join("bin/blut"), "workspace");
        let launch = |start: &Path, vars: &[(&str, String)]| {
            let vars = vars.iter().map(|(name, value)| (os(name), os(value)));
            Launcher::new(&other, Some(start), &t.state, vars, None).unwrap()
        };
        let launcher = launch(
            &t.start,
            &[
                ("PATH", format!("{}:{}", t.p("ws/bin"), t.p("abs/bin"))),
                ("PYTHONPATH", format!("{}:{}", t.p("ws/py"), t.p("abs/py"))),
                (
                    "LD_LIBRARY_PATH",
                    format!("{}:{}", t.p("ws/lib"), t.p("abs/lib")),
                ),
                ("LD_PRELOAD", format!("{} libm.so.6", t.p("ws/lib/libx.so"))),
                ("LD_AUDIT", t.p("ws/lib/libx.so")),
            ],
        );
        assert_eq!(
            launcher.changes(),
            [
                (os("PATH"), Some(os(t.p("abs/bin")))),
                (os("PYTHONPATH"), Some(os(t.p("abs/py")))),
                (os("LD_LIBRARY_PATH"), Some(os(t.p("abs/lib")))),
                (os("LD_PRELOAD"), Some(os("libm.so.6"))),
                (os("LD_AUDIT"), None),
            ]
        );
        assert!(
            launcher
                .notes()
                .iter()
                .filter(|n| n.contains("dropped (in the workspace)"))
                .count()
                == 5,
            "{:?}",
            launcher.notes()
        );
        // Started in the workspace under its real name: programs run in the
        // state dir, and a command line reaches none of them.
        let launcher = launch(&t.ws, &[("BLUT_MODEL_GATE_CMD", "./gate.sh".into())]);
        assert_eq!(launcher.dir(), t.state);
        let cmd = launcher.command(Path::new("/bin/true")).unwrap();
        let envs: Vec<_> = cmd.get_envs().collect();
        assert_eq!(envs, [(OsStr::new("BLUT_MODEL_GATE_CMD"), None)]);
        // A `--cli` there is inside it.
        assert!(inside(&t.ws.join("bin/blut"), &other));
        assert!(!inside(&t.root.join("abs/bin"), &other));
    }

    /// A code variable the launcher does not pass leaves a program to its
    /// default place, which is then checked as if the variable were unset.
    /// Before, the default was skipped whenever blut-web's own environment
    /// had the variable, passed or not.
    #[test]
    fn a_code_variable_not_passed_leaves_its_default_place_held_to_the_rule() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let home = t.root.join("home");
        std::fs::create_dir_all(home.join(".cache")).unwrap();
        symlink(t.ws.join("hf"), home.join(".cache/huggingface")).unwrap();
        symlink(t.ws.join("triton"), home.join(".triton")).unwrap();
        for (name, value, what) in [
            ("HF_HOME", t.p("ws/hf"), "Hugging Face's home"),
            ("TRITON_HOME", t.p("ws"), "Triton's cache"),
        ] {
            let why = with_home(&t, &t.ws, &home, &[(name, value.as_str())]).unwrap_err();
            assert!(why.contains(what), "{name}: {why}");
        }
        // Named elsewhere, it is passed, and the default is not used.
        let elsewhere = t.p("abs/hf");
        let launcher = with_home(
            &t,
            &t.ws,
            &home,
            &[
                ("HF_HOME", elsewhere.as_str()),
                ("TRITON_HOME", elsewhere.as_str()),
            ],
        );
        assert!(launcher.is_ok(), "{launcher:?}");
        // TorchInductor's cache: a `TORCHINDUCTOR_CACHE_DIR` that is not
        // passed leaves the workspace in the temporary directory's cache.
        let cache = Path::new("/tmp/torchinductor_someone");
        let inner = cache.join("ws/cache").display().to_string();
        let why = Launcher::new(
            &cache.join("ws"),
            Some(&t.start),
            &t.state,
            [(os("TORCHINDUCTOR_CACHE_DIR"), os(&inner))],
            None,
        )
        .unwrap_err();
        assert!(why.contains("a TorchInductor cache"), "{why}");
    }

    /// Python's temporary directory is the first of `TMPDIR`, `TEMP` and
    /// `TMP` that is set, and TorchInductor keeps compiled kernels in a
    /// `torchinductor_<user>` directory there. Before, `TEMP` and `TMP`
    /// were passed as they were, and a cache in the temporary directory
    /// that is a link into the workspace was not seen.
    #[test]
    fn every_temporary_directory_and_its_torchinductor_caches_are_held_to_the_rule() {
        use std::os::unix::fs::symlink;
        let t = tree();
        for name in ["TMPDIR", "TEMP", "TMP"] {
            assert_eq!(t.one(name, t.p("ws/tmp")), Some(None), "{name}");
            assert_eq!(t.one(name, "/proc/self/cwd/tmp"), Some(None), "{name}");
            assert_eq!(t.one(name, t.p("abs/tmp")), None, "{name}");
            assert_eq!(t.one(name, "tmp"), set(t.start.join("tmp")), "{name}");
        }
        // A temporary directory that holds a TorchInductor cache leading
        // into the workspace, or one the workspace lies in.
        let tmp = t.root.join("abs/tmp");
        std::fs::create_dir_all(&tmp).unwrap();
        symlink(t.ws.join("kernels"), tmp.join("torchinductor_someone")).unwrap();
        for name in ["TMPDIR", "TEMP", "TMP"] {
            assert_eq!(t.one(name, tmp.display().to_string()), Some(None), "{name}");
        }
        std::fs::create_dir_all(t.root.join("torchinductor_u/ws")).unwrap();
        let ws = t.root.join("torchinductor_u/ws");
        for name in ["TEMP", "TMP"] {
            let launcher = Launcher::new(
                &ws,
                Some(&t.start),
                &t.state,
                [(os(name), os(&t.root))],
                None,
            )
            .unwrap();
            assert_eq!(launcher.changes(), [(os(name), None)], "{name}");
        }
    }

    /// The pre-0.4 data root is under the XDG data directory, as the engine
    /// takes it (`lamu/train-data`), not under the home directory. Before,
    /// it was checked only under `~/.local/share`.
    #[test]
    fn the_pre_0_4_code_store_is_checked_where_the_engine_finds_it() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let home = t.root.join("home");
        std::fs::create_dir_all(&home).unwrap();
        let xdg = t.root.join("abs/xdg");
        std::fs::create_dir_all(xdg.join("lamu")).unwrap();
        symlink(t.ws.join("td"), xdg.join("lamu/train-data")).unwrap();
        let data = xdg.display().to_string();
        let why = with_home(&t, &t.ws, &home, &[("XDG_DATA_HOME", data.as_str())]).unwrap_err();
        assert!(why.contains("BLUT's pre-0.4 code store"), "{why}");
        assert!(why.contains("BLUT's pre-0.4 installed cookbooks"), "{why}");
    }

    /// The files BLUT runs from its default places, not only the
    /// directories: a venv's interpreter is a link, and a link there into
    /// the workspace runs the workspace's file.
    #[test]
    fn a_file_blut_runs_from_a_default_place_that_links_into_the_workspace_is_refused() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let home = t.root.join("home");
        for dir in [
            ".local/share/lamu/train-venv/bin",
            ".local/share/lamu/python",
            "llama.cpp",
        ] {
            std::fs::create_dir_all(home.join(dir)).unwrap();
        }
        exe(&t.ws.join("python"), "workspace");
        symlink(
            t.ws.join("python"),
            home.join(".local/share/lamu/train-venv/bin/python"),
        )
        .unwrap();
        symlink(
            t.ws.join("trainer.py"),
            home.join(".local/share/lamu/python/trainer.py"),
        )
        .unwrap();
        symlink(t.ws.join("build"), home.join("llama.cpp/build")).unwrap();
        let why = with_home(&t, &t.ws, &home, &[]).unwrap_err();
        for what in [
            "BLUT's managed venv's interpreter",
            "BLUT's installed trainer script",
            "the llama.cpp tools BLUT runs",
        ] {
            assert!(why.contains(what), "{what}: {why}");
        }
        // `BLUT_LLAMACPP_DIR`'s tools.
        let llama = t.root.join("abs/llama");
        std::fs::create_dir_all(&llama).unwrap();
        symlink(t.ws.join("build"), llama.join("build")).unwrap();
        let value = llama.display().to_string();
        let why = t
            .launcher_in(Some(&t.start), &[("BLUT_LLAMACPP_DIR", value.as_str())])
            .unwrap_err();
        assert!(
            why.starts_with(&format!(
                "BLUT_LLAMACPP_DIR: {value}/build/bin leads into the workspace"
            )),
            "{why}"
        );
    }

    /// OpenSSH reads `~/.ssh` under the user database's home directory,
    /// whatever `HOME` says. Before, only `$HOME/.ssh` was checked.
    #[test]
    fn ssh_configuration_is_checked_under_the_user_databases_home() {
        use std::os::unix::fs::symlink;
        let t = tree();
        let account = t.root.join("account");
        std::fs::create_dir_all(&account).unwrap();
        symlink(t.ws.join("ssh"), account.join(".ssh")).unwrap();
        let home = t.p("abs");
        let why = t
            .launcher_with(Some(&t.start), &[("HOME", home.as_str())], Some(&account))
            .unwrap_err();
        assert!(why.contains("ssh's configuration"), "{why}");
        // Elsewhere, it is the rule.
        let account = t.root.join("abs");
        assert!(
            t.launcher_with(Some(&t.start), &[("HOME", home.as_str())], Some(&account))
                .is_ok()
        );
    }

    /// Variables the stack BLUT runs reads code or commands from, named:
    /// a compiler Triton or TorchInductor runs, Git's configuration from
    /// the environment, Triton's tools and override kernels, kubectl's
    /// configuration.
    #[test]
    fn compilers_git_configuration_triton_tools_and_kubeconfig_are_named() {
        let t = tree();
        for name in [
            "CC",
            "CXX",
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_12",
            "GIT_CONFIG_PARAMETERS",
        ] {
            assert_eq!(kind_of(name), Some(Kind::CommandLine), "{name}");
        }
        for name in [
            "TRITON_PTXAS_PATH",
            "TRITON_LIBCUDA_PATH",
            "TRITON_OVERRIDE_DIR",
        ] {
            assert_eq!(kind_of(name), Some(Kind::Code), "{name}");
            assert_eq!(t.one(name, t.p("ws/bin/ptxas")), Some(None), "{name}");
        }
        assert_eq!(kind_of("KUBECONFIG"), Some(Kind::SearchList));
        std::fs::write(t.root.join("abs/kube.json"), "{}").unwrap();
        assert_eq!(
            t.one(
                "KUBECONFIG",
                format!("{}:{}", t.p("ws/kube.json"), t.p("abs/kube.json"))
            ),
            set(t.p("abs/kube.json"))
        );
        // A run, in the workspace, gets no compiler and no Git
        // configuration from the environment.
        let launcher = t.launcher(&[
            ("CC", "./cc"),
            ("GIT_CONFIG_COUNT", "1"),
            ("GIT_CONFIG_KEY_0", "core.sshCommand"),
            ("GIT_CONFIG_VALUE_0", "./ssh"),
        ]);
        let cmd = launcher.command_in(Path::new("/bin/true"), &t.ws).unwrap();
        let mut removed: Vec<_> = cmd.get_envs().collect();
        removed.sort();
        assert_eq!(
            removed,
            [
                (OsStr::new("CC"), None),
                (OsStr::new("GIT_CONFIG_COUNT"), None),
                (OsStr::new("GIT_CONFIG_KEY_0"), None),
                (OsStr::new("GIT_CONFIG_VALUE_0"), None),
            ]
        );
    }

    /// `contains` judges by identity: a directory that holds the workspace
    /// under a spelling no name test sees (`x/../a` for `a`) contains it.
    #[test]
    fn a_directory_that_holds_the_workspace_under_another_spelling_contains_it() {
        let t = tree();
        std::fs::create_dir_all(t.root.join("x")).unwrap();
        std::fs::create_dir_all(t.root.join("a/ws")).unwrap();
        let spelled = t.root.join("x/../a/ws");
        assert!(contains(&t.root.join("a"), &spelled));
        assert!(!contains(&t.root.join("abs"), &spelled));
        let a = t.p("a");
        let why = Launcher::new(
            &spelled,
            Some(&t.start),
            &t.state,
            [(os("XDG_CONFIG_HOME"), os(&a))],
            None,
        )
        .unwrap_err();
        assert!(
            why.starts_with(&format!("XDG_CONFIG_HOME: {a} contains the workspace")),
            "{why}"
        );
        let removed = Launcher::new(
            &spelled,
            Some(&t.start),
            &t.state,
            [(os("VIRTUAL_ENV"), os(&a))],
            None,
        )
        .unwrap();
        assert_eq!(removed.changes(), [(os("VIRTUAL_ENV"), None)]);
    }

    /// The mount points that show a part of the workspace elsewhere, read
    /// from a mount table: a bind mount of a directory or file in it, on
    /// the workspace's device; not one of another device, of a directory
    /// beside it, or inside the workspace itself. A path is written with
    /// octal escapes, and a later mount over the same point covers an
    /// earlier one.
    #[test]
    fn a_mount_that_shows_a_part_of_the_workspace_elsewhere_is_an_alias() {
        let table = "\
22 1 259:2 / / rw - ext4 /dev/root rw
30 22 259:3 / /srv rw - xfs /dev/data rw
31 30 259:3 /my\\040work/ws/venv /opt/venv rw - xfs /dev/data rw
32 30 259:3 /my\\040work/ws/bin/python /usr/local/bin/python rw - xfs /dev/data rw
33 30 259:3 /my\\040work/other /opt/other rw - xfs /dev/data rw
34 30 259:4 /my\\040work/ws/venv /opt/elsewhere rw - xfs /dev/more rw
35 30 259:3 /my\\040work/ws/py /srv/my\\040work/ws/lib rw - xfs /dev/data rw
36 30 259:3 /my\\040work/ws /mnt/whole rw - xfs /dev/data rw
37 30 259:3 /my\\040work/wsx /opt/wsx rw - xfs /dev/data rw
";
        let root = Path::new("/srv/my work/ws");
        assert_eq!(
            aliases_in(table, root),
            [
                PathBuf::from("/opt/venv"),
                PathBuf::from("/usr/local/bin/python"),
                PathBuf::from("/mnt/whole"),
            ]
        );
        // A workspace on the root file system: nothing of its device shows
        // a part of it elsewhere.
        assert!(aliases_in(table, Path::new("/home/u/ws")).is_empty());
        assert_eq!(unescape("a\\040b\\134c\\011"), OsString::from("a b\\c\t"));
        assert_eq!(unescape("\\04"), OsString::from("\\04"));
        assert!(aliases_in("", root).is_empty());
    }

    /// The TorchInductor caches in a temporary directory: each user's, and
    /// a link there that leads into the workspace, or through /proc, or a
    /// cache that contains the workspace, is a reason; a directory that
    /// cannot be listed is one too, one that does not exist is none.
    #[test]
    fn a_torchinductor_cache_in_a_temporary_directory_that_links_into_the_workspace_is_found() {
        let t = tree();
        let tmp = t.root.join("abs/tmp");
        std::fs::create_dir_all(tmp.join("torchinductor_mine")).unwrap();
        std::fs::create_dir_all(tmp.join("other")).unwrap();
        assert_eq!(inductor_links(&tmp, &t.ws), None);
        assert_eq!(inductor_links(&t.root.join("abs/none"), &t.ws), None);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt as _, symlink};
            symlink(&t.ws, tmp.join("unrelated")).unwrap();
            assert_eq!(inductor_links(&tmp, &t.ws), None);
            symlink(t.ws.join("kernels"), tmp.join("TorchInductor_someone")).unwrap();
            let why = inductor_links(&tmp, &t.ws).unwrap();
            assert!(
                why.contains("TorchInductor_someone leads into the workspace"),
                "{why}"
            );
            std::fs::remove_file(tmp.join("TorchInductor_someone")).unwrap();
            symlink("/proc/self/cwd", tmp.join("torchinductor_x")).unwrap();
            let why = inductor_links(&tmp, &t.ws).unwrap();
            assert!(why.contains("passes through /proc"), "{why}");
            std::fs::remove_file(tmp.join("torchinductor_x")).unwrap();
            symlink(&t.root, tmp.join("torchinductor_y")).unwrap();
            let why = inductor_links(&tmp, &t.ws).unwrap();
            assert!(
                why.contains("torchinductor_y contains the workspace"),
                "{why}"
            );
            std::fs::remove_file(tmp.join("torchinductor_y")).unwrap();
            assert_eq!(inductor_links(&tmp, &t.ws), None);
            // Unlistable: a reason, unless this runs as root.
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o300)).unwrap();
            let unlistable = inductor_links(&tmp, &t.ws);
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
            if std::fs::read_dir("/root").is_err() {
                assert!(unlistable.unwrap().contains("cannot be listed"));
            }
        }
    }

    /// A bind mount of a directory in the workspace, in a mount namespace
    /// of its own: a program, list entry, start directory or code
    /// directory through it leads into the workspace. It needs
    /// `unshare -Urm`, so it is run by hand:
    /// `unshare -Urm <test binary> --ignored --exact
    /// program::tests::a_directory_in_the_workspace_mounted_elsewhere_leads_into_it`.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "needs a mount namespace: run under `unshare -Urm`"]
    fn a_directory_in_the_workspace_mounted_elsewhere_leads_into_it() {
        let t = tree();
        std::fs::create_dir_all(t.ws.join("venv/bin")).unwrap();
        std::fs::write(t.ws.join("venv/bin/python"), b"").unwrap();
        for alias in ["alias", "alias-start", "alias-ws"] {
            std::fs::create_dir_all(t.root.join(alias)).unwrap();
        }
        let bind = |from: &Path, to: &Path| {
            // The test's own tool, not a program blut-web runs.
            const MOUNT: &str = "mount";
            let ran = std::process::Command::new(MOUNT)
                .arg("--bind")
                .arg(from)
                .arg(to)
                .status()
                .unwrap();
            assert!(ran.success(), "mount --bind: run this under `unshare -Urm`");
        };
        bind(&t.ws.join("venv"), &t.root.join("alias"));
        bind(&t.ws.join("bin"), &t.root.join("alias-start"));
        bind(&t.ws, &t.root.join("alias-ws"));
        let alias = t.p("alias");
        assert!(leads_in(&t.root.join("alias/bin/python"), &t.ws));
        assert!(!leads_in(&t.root.join("abs/bin"), &t.ws));
        assert!(inside(&t.root.join("alias/bin/python"), &t.ws));
        assert!(inside(&t.root.join("alias-ws/bin"), &t.ws));
        let python = format!("{alias}/bin/python");
        let why = t
            .launcher_in(Some(&t.start), &[("BLUT_TRAIN_PYTHON", &python)])
            .unwrap_err();
        assert!(why.contains("leads into the workspace"), "{why}");
        let launcher = t.launcher(&[
            ("PYTHONPATH", &format!("{alias}/bin:{}", t.p("abs/py"))),
            ("LD_PRELOAD", &format!("{alias}/bin/python")),
            ("VIRTUAL_ENV", &alias),
        ]);
        assert_eq!(
            launcher.changes(),
            [
                (os("PYTHONPATH"), Some(os(t.p("abs/py")))),
                (os("LD_PRELOAD"), None),
                (os("VIRTUAL_ENV"), None),
            ]
        );
        // Started in a mounted directory of the workspace: programs run in
        // the state dir instead.
        let started = t
            .launcher_in(Some(&t.root.join("alias-start")), &[])
            .unwrap();
        assert_eq!(started.dir(), t.state);
    }
}
