<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The GUI (0.5)

A visual plan editor in the `blut-web` sidecar. It opens, checks, saves and
runs the same PlanSpec `.json` files as `blut plan check` and `blut plan run`,
and it imports, exports and delegates ComfyUI workflows. It is built on the
pages 0.4 added (`/queue`, `/exp`; docs/EXPERIMENTS.md, EX-web). The engine
gets no HTTP server, no HTTP client and no new dependency.

This document is the design. §6 splits the work into three packages, and the
code they share is already in `crates/blut-web/src/gui/`.

## 1. Architecture

| Lives in | What |
|---|---|
| the engine (`src/`) | Everything a plan means: the PlanSpec IR, `plan check`, `plan run`, the queue, admission, containment, the run ledger, rbac. One addition: `rbac::Action::PlanEdit` (operator), so an editor write is audited as `plan_edit` and not as `run`. |
| `blut-web` (`crates/blut-web`) | The GUI routes, the `/plan` page, the workspace file access, the launch token, the ComfyUI conversions and the ComfyUI HTTP client (`blut-web comfy run`). |
| the `comfy` manifest cookbook (`crates/blut-web/cookbooks/comfy`) | The stage `comfy.prompt`, whose program is `blut-web comfy run`. |

**The sidecar shells out to the CLI to check and to run, and links the engine
library only to read and write PlanSpec data.** The reasons:

- **The checker must be the one that will run the plan.** `plan check`
  resolves stage names against the cookbooks compiled into the binary that runs
  it. `blut-web` links the bare engine library, which has no cookbooks, so an
  in-process check would refuse every cookbook stage. The CLI given by `--cli`
  (the same option the 0.4 exec bridge uses, e.g. `--cli lqt`) is that binary.
  The editor therefore calls `<cli> plan check FILE --json` and shows its
  `blut.plan-check/v1` verdict as it is.
- **One path for a person and for the page.** A run started from the page is
  `<cli> plan run SNAPSHOT --json`. It goes through the same typecheck, tenant
  quota, queue, admission, containment and run ledger as a run typed at a shell
  (ADR 0083 §4). The sidecar never touches executor internals.
- **A run outlives the page and the server.** The CLI process is started
  detached in its own process group, as the 0.4 `POST /api/jobs` is.
- **What is linked is pure data.** `blut::framework::plan_spec::PlanSpec` is
  used to parse a file, apply graph edits, lay the graph out and write the
  canonical text. That is the same serde contract the CLI reads, with no I/O
  and no cookbooks.
- **`.star` is never linked.** `blut-dsl` stays out of process. Starlark turns on
  `serde_json/arbitrary_precision`, which would break the engine's tagged enums
  in any process that also links the engine; see crates/blut-dsl.

The charter holds: no HTTP server or client in `src/` (`scripts/scope_guard.sh`,
`tools/check_engine_deps.py`), no plugin loading (ComfyUI is reached by a
manifest cookbook whose program runs as a contained process), and no domain
code in the engine.

## 2. Security

The 0.4 pages only read. This page writes files and starts runs, so it gets
its own guard, `gui::security::guard`, on every GUI route. The 0.4 routes keep
their own rules, and on a loopback bind the guard's site checks too (item 9).

1. **Off unless asked for.** The GUI routes exist only when blut-web is
   started with `--workspace DIR`. Without it they answer 404 with how to turn
   them on.
2. **Loopback by default.** The default bind is `127.0.0.1:7838`. With the GUI
   on, a bind that is not loopback is refused at start-up unless the explicit
   opt-in (item 6) is given.
3. **A per-launch token.** At start-up blut-web takes 32 bytes from the
   operating system's random source. It writes the URL
   `http://127.0.0.1:PORT/plan#token=HEX` to `<audit dir>/web-gui/gui-PORT.url`
   (mode 0600, in a 0700 directory that is refused if it lies inside the
   workspace). It prints the URL only when stderr is a terminal, never into a
   service's journal. The token is in the URL's fragment, so it is in no
   request line, referrer or access log. The page moves it into the nav's
   token box (memory only) and clears the fragment (`TOKEN_JS` in `pages.rs`,
   on every page and again on `hashchange`). Only a 64-hex-digit launch token
   is taken from a fragment; any other `#token=` is cleared and dropped, so a
   link cannot plant a store token. Every GUI request carries
   it as `Authorization: Bearer`. It is never accepted from a query string or a
   cookie, is compared in constant time, and acts as the principal
   `gui-launch` (role operator, tenant `default`). A token from the ADR-0095
   store is also accepted, and acts as its own principal.
4. **Host and Origin checks, against DNS rebinding and CSRF.** These run
   before the token is looked at:
   - The `Host` (or the HTTP/2 authority) must be a name of this server:
     `127.0.0.1:PORT` or `localhost:PORT` (`[::1]:PORT` on IPv6), plus the
     public origin when remote use is on. A rebinding page sends its own name
     and gets 403. A loopback name is accepted only from a loopback peer
     (the connection's address), so on a wildcard bind (`0.0.0.0`, `::`) a
     client on another machine that sends `Host: localhost:PORT` gets 403.
   - A browser's `Sec-Fetch-Site` must be `same-origin` or `none`.
     `same-site` is refused too, because another port on localhost is
     same-site.
   - When an `Origin` is sent, it must be one of this server's own origins.
     Without one (curl, a script) the token alone decides. Nothing is
     authorized by an ambient credential: there is no cookie, no basic auth
     and no CORS header. A request a browser makes for another site therefore
     carries nothing worth forging.
   - Each of `Host`, `Sec-Fetch-Site`, `Origin` and `Authorization` must come
     at most once; a second copy is refused, never resolved by picking one. A
     `Host` header must agree with an absolute-form or HTTP/2 authority when
     both are sent, and a `Host` that is not visible ASCII is refused.
   - Every GUI answer is `Cache-Control: no-store` and
     `X-Content-Type-Options: nosniff`, and none carries a CORS header.
5. **Files stay in the workspace.** Every file access goes through
   `gui::workspace::Workspace`:
   - **Path syntax.** A path is `/`-separated plain names, checked before any
     file system call. It may not have `.` or `..`, an empty or hidden
     component, a backslash or a control character, and it must end in
     `.json` or `.star`.
   - **Reads.** The root is canonicalized once. A file is read only if its
     canonical path, after every symlink is followed, is under the root.
   - **Writes.** A write goes only to `.json`, only into a directory that
     already exists, and never through a symlink. It is atomic: a temporary
     file is written and then renamed over the target.
   - **Versions.** A write names the SHA-256 version it replaces, or that it
     creates a new file. Otherwise it gets 409. The check and the write are
     one step: of two saves of one version (two tabs, or two servers on one
     workspace), one is written and the other gets 409. A new file is linked
     into place, so it never replaces one that appeared meanwhile.
   - **Limits.** A file is at most 2 MiB. An editor route reads a request
     body of up to twice that plus 64 KiB, because a file sent back as a
     JSON string grows by at most twice its length. `.star` is read-only.
     Answers are bounded as well as requests, because pretty JSON grows
     with nesting and a small plan can render to many times its size. A
     buffer over 2 MiB is refused (413) by `apply` as by `check`. A plan
     is rendered through a 2 MiB budget
     (`gui::types::canonical_text_within`), and its nodes' args through
     another. Past either, `apply` and `star` answer 413, and `open` and
     `save` show no graph; each lists the plan's structural diagnostics
     after one saying why. The text can still be edited. The structural
     check lists at most 1000 problems, then one saying there are more.
     It follows expansion templates 8 deep and names a template's path
     only in the diagnostic's field. A parse message (of a plan, a file,
     a request body or the CLI's verdict, in every GUI answer: the
     editor's, a run's and ComfyUI's) keeps at most its first and last
     512 bytes, with a note of how many were left out
     (`gui::types::bounded`): serde quotes a string it did not expect in
     full, escaped as Rust's `Debug` writes it, and the answer escapes it
     again, 7 times the text for U+007F. The CLI and
     `blut-dsl` are read only up to their limits, and either is killed
     past them: the CLI at 15 MiB on stdout (502; its refusal quotes the
     buffer back that way, up to 7 times its length, 14,679,612 bytes of
     verdict for 2 MiB of U+007F), `blut-dsl` at 2 MiB (413, the plan it
     prints is its canonical text), and both at 64 MiB on stderr (502;
     the CLI repeats its refusal there, up to 6 times the buffer). Stderr
     is only shown, so of it the first and last 32 KiB are kept, with a
     line saying how much was left out; a long refusal on stderr does not
     lose the verdict, and the verdict's `error` is cut as a parse
     message is. Both run with `RLIMIT_AS` at 1 GiB, set by the
     engine's rlimit containment rung, and with `MALLOC_ARENA_MAX=2` and
     `TOKIO_WORKER_THREADS=2`, because glibc and tokio reserve address
     space per core (the CLI reserved about 2 GiB on 32 cores, 14 MiB of
     it resident). An `apply` carries at most 64 edits, of at most 256 KiB
     of JSON together (an edit is one gesture; a larger node is edited in
     the raw view), and `star` at most 64 KiB of `args` (one argument
     of `blut-dsl`'s command line, which Linux caps at 128 KiB); more is
     a 413. At most 4 tools run at once, and at most 4 plans are parsed,
     checked, edited and rendered in process at once, on the blocking
     pool; a run's plan is parsed and judged in one of those 4 too, for
     the launch and for each status, and a ComfyUI import or export is
     parsed, converted and rendered in one (§5), its body read in an
     intake slot first. A request's body is read first, as
     bytes and at most the body limit, in one of 8 intake slots, at most
     4 of them one token's (the page's launch token is one), within 30 s
     and, after its first 5 s, at no less than 64 KiB a second (408
     otherwise). So slow clients hold at most 8 bodies and no other slot,
     one client at most 4 of them, and a body that stalls holds its slot
     5 s. It is parsed, and a script read, only once the
     request holds its slot, and a request that finds no free slot is
     refused (503) then, having cost about its body; a run's status the
     page asks for again. Parsing is what costs: a `serde_json` value of
     nested objects takes about 120 times their text (of nested arrays,
     about 60), so a slot's parse can take about 120 times what it
     parses: some 240 MiB for a 2 MiB buffer, 30 MiB for the edits, and
     the 4 slots about 1.1 GiB. An edit's node is moved into the plan,
     not copied. What is only passed on is never parsed: `apply` counts
     and measures its edits on the text sent, keeping none past the
     64th, and checks the buffer's size before it parses an edit, and
     `star` hands a script's `args` to `blut-dsl` as the text sent.
     Opening, checking and evaluating need no role, so these bound what
     any admitted token can make the editor do at once. They do not
     bound connections: an answer is held until its client reads it,
     and blut-web caps neither how many connections are open nor how
     long a write may take (§7).
6. **Runs and writes are authorized and audited like the exec bridge.** A
   write calls `rbac::enforce(PlanEdit)` and a run calls
   `rbac::enforce(Run)`. Both target tenant `default`, and the allow or deny
   row is written to `audit.jsonl` before anything happens. A store token with
   the viewer role can open and check plans but not save or run them. A run is
   the CLI's own `plan run`, so it takes the same queue and admission as a
   person.
7. **Explicit opt-in to leave loopback.** `--allow-remote-gui` needs both a
   token store (`--tokens`) and `--public-origin https://HOST[:PORT]`, the TLS
   proxy browsers use. Both flags need `--workspace`. A browser on another
   machine that opens the raw address over plain HTTP is refused, because the
   raw address is not an accepted host name, and so is any client that sends
   a loopback name from another machine. The `Host` check does not see the
   transport, though: a client that is not a browser can send the public name
   over plain HTTP to a bind that is not loopback, and then only its token
   decides. To refuse plain HTTP outright, keep the bind on loopback and run
   the TLS proxy on the same machine. blut-web warns at start-up when
   `--allow-remote-gui` is given with a bind that is not loopback. These
   start-up rules are checked against the requested address before anything
   listens, so a refused bind is never bound, and again against the bound one.
   With `--allow-remote-gui`, on any bind, the GUI counts as reached from
   other machines: behind a proxy on the same machine the bind is loopback,
   and every remote client arrives as a loopback peer. So the flag, not the
   bind, decides that every answer of a workspace route is judged before it
   leaves (docs/EXPORT_BOUNDARY.md §8, O9), and that `GET /api/gui/session`
   answers only the principal and its role, without the workspace's path or
   the principal's tenant.
8. **The programs it starts are fixed at start-up, outside the workspace.**
   `--cli` is resolved once, before anything listens
   (`blut_web::program::resolve`): a path with a separator from the
   directory blut-web was started in, a bare name in the absolute
   directories of `PATH` (an empty or relative entry is skipped). It must
   name an executable regular file. The answer is that file, canonical:
   every symlink on the way, the last one included, is followed once, at
   start-up, and the program sees that path as its `argv[0]`. Every run,
   and the 0.4 exec bridge's launches and cancels, start that path: the
   workspace a run starts in never decides which file runs, and neither
   does a symlink in the chain pointed elsewhere later. With the GUI on,
   blut-web refuses to start when `--cli` does not resolve, or when the
   file it leads to lies inside the workspace. `--dsl` is resolved the same
   way and refused inside the workspace. Every program blut-web starts
   with the GUI on (a run, `plan check`, `catalog export`, `blut-dsl`,
   and the exec bridge's launches and cancels) starts through one
   `blut_web::program::Launcher`, made at start-up. It runs the program
   in the directory blut-web was started in, or in the state dir when
   that directory is inside the workspace; a run is given the workspace.
   It hands the program blut-web's environment, changed so that no
   program, library, module or script is found in the workspace by way of
   a variable named below, nor in a place named below where programs find
   code by default, and a relative path in it means what it means to blut-web
   (`blut_web::program::Kind`; "BLUT's own" is a variable whose name starts
   with `BLUT_` or `LAMU_`):
   - **Search lists** (`PATH`, `PYTHONPATH`, `PYTHONHOME`, glibc's
     `GCONV_PATH` and `LOCPATH`, `PERL5LIB`, `PERLLIB`, `RUBYLIB`,
     `NODE_PATH`, kubectl's `KUBECONFIG`, a list of files, and
     `LD_LIBRARY_PATH`, which the dynamic loader splits at `;` as well as
     `:`) keep the entries that are absolute and lead to a
     directory that exists outside the workspace. Each is passed as the
     canonical path it led to at start-up, the one that was checked: a
     symlink on the way (`/srv/ws/tools`, a link to a vendored toolchain)
     that a checkout later turns into a directory in the workspace changes
     nothing. An empty entry (the working directory), a relative one, a
     missing one and one whose canonical path is in the workspace are
     dropped, and so is a repeat. So is one whose canonical path holds a
     separator of its list (a link to `/opt/a:lib`), which the program
     would split into other entries; the rest of the list is kept. An
     `LD_LIBRARY_PATH` entry with a `$` in it or in its canonical path
     (`$ORIGIN`, `$LIB`, `$PLATFORM`, which the loader expands) is
     dropped too. A list with nothing left is not set.
   - **Loader lists** (`LD_PRELOAD`, split at `:` and spaces, and
     `LD_AUDIT`, split at `:`) keep bare library names, which the loader
     finds through the library path cut as above, and absolute paths to a
     file outside the workspace with no `$` in them, as their canonical
     paths when those hold no `$` and no separator of the list: a link to
     `/opt/Vendor Build/lib/libpre.so` in `LD_PRELOAD` is dropped, since
     the loader would split it at the space.
   - **One program, script or directory of code**: BLUT's programs
     (`BLUT_SYSTEMCTL` and the others listed in `program.rs`, and names
     ending in `_BIN`, `_PYTHON` or `_PROGRAM`) and trainer scripts (`_PY`),
     the llama.cpp checkout BLUT runs tools from (`BLUT_LLAMACPP_DIR`),
     BLUT's data root, code store and installed cookbooks
     (`BLUT_TRAIN_DATA_DIR`, under which the other two lie unless set,
     `BLUT_CODE_DIR`, `BLUT_COOKBOOKS_FILE`), its containment script and
     the directory it writes that to (`BLUT_RUN_CONTAINED`, `BLUT_HOME`),
     `BASH_ENV`, `PYTHONSTARTUP`, `VIRTUAL_ENV`, `PYTHONUSERBASE`,
     `PYTHONPYCACHEPREFIX`, `CARGO_HOME`, `RUSTUP_HOME`, Git's `GIT_DIR`,
     `GIT_EXEC_PATH`, `GIT_TEMPLATE_DIR` and `GIT_CONFIG*`, the programs
     Git and ssh run (`GIT_SSH`, `GIT_ASKPASS`, `SSH_ASKPASS`), the caches
     PyTorch, Triton, CUDA and Numba load compiled code from
     (`TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`,
     `TRITON_CACHE_DIR`, `TRITON_HOME`, `CUDA_CACHE_PATH`,
     `NUMBA_CACHE_DIR`, `TRITON_OVERRIDE_DIR` and the tools Triton runs,
     `TRITON_<TOOL>_PATH`, and `TMPDIR`, `TEMP` and `TMP`, the
     temporary directory Python takes and TorchInductor keeps its cache
     under by default), Hugging Face's and Torch Hub's remote code (`HF_HOME`,
     `HF_MODULES_CACHE`, `TORCH_HOME`), OpenSSL's `OPENSSL_CONF`,
     `OPENSSL_MODULES` and `OPENSSL_ENGINES`, and glibc's `GETCONF_DIR`
     and `LD_ORIGIN_PATH`. A bare program name is looked up
     in the cut `PATH`. Any other value is made absolute against the
     directory blut-web was started in, and must not lead into the
     workspace at any step: a directory on the way, a symlink, or what a
     symlink leads to, the last one included, and `..` taken as the kernel
     takes it. Nor may it pass through `/proc` or `/dev/fd`, whose links
     (`/proc/self/cwd`, `/dev/fd/3`) each program resolves for itself, into
     the workspace for a run. A directory of code must not contain the
     workspace either, or, where the code in it is in one place, that
     place must neither contain the workspace nor lead into it: BLUT's
     data root its code store and installed cookbooks (`code/`,
     `cookbooks.json`), `BLUT_HOME` its `blut/` with the containment
     script, `TRITON_HOME` its `.triton`, a llama.cpp checkout its
     `build/bin`, and `TMPDIR`, `TEMP` and `TMP` a TorchInductor cache
     (`torchinductor_*`, any user's) in it, which must neither hold the
     workspace nor be a link into it, since a workspace in the temporary
     directory is common. A `BASH_ENV` with a `$` or a backtick,
     which bash expands first, cannot be checked. When BLUT's own fails this, blut-web refuses
     to start, before it binds, as it refuses a `--cli` in the workspace:
     `BLUT_TRAIN_PYTHON=/srv/ws/venv/bin/python`, say, or
     `BLUT_SYSTEMCTL=bin/systemctl` with blut-web started in the
     workspace. Any other such variable is not passed. The value is passed absolute but not
     resolved: a venv's interpreter is a symlink that must keep its name,
     and every step it takes lies outside the workspace.
   - **The home directory and the XDG base directories** (`HOME`,
     `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`,
     `XDG_STATE_HOME`, `XDG_RUNTIME_DIR`), under which programs find code
     by name: Python's user site (`~/.local/lib`, whose `.pth` files it
     runs), Git's configuration, BLUT's default interpreter
     (`~/local-llm/.venv/bin/python`), llama.cpp checkout, data root and
     code store, its containment script, and Hugging Face's remote code.
     Each is held to the rule above, an XDG base directory as a directory
     of code (it must not contain the workspace), the home directory not
     (a workspace in it is the rule; the places in it are checked on their
     own, below). blut-web refuses to
     start when one fails it, though none is BLUT's own: a program with no
     `HOME`, or an empty one, takes the home directory from the user
     database, and one with no XDG directory takes the one under `HOME`,
     which would give it another store than blut-web's. So `HOME=/srv/ws`
     or `XDG_CONFIG_HOME=/srv/ws/.config` stops blut-web before it binds.
     With `HOME` unset or empty, the home directory the user database
     gives is held to the rule too. An XDG base directory that is not
     absolute is not passed: the specification, and BLUT, ignore such a
     value.
   - **The places programs find code in by default**, while the variable
     that would name another is not passed (unset, or set but removed by
     the rules above, which leaves a program to its default): under the
     home directory, Python's user site (`~/.local/lib`, unless
     `PYTHONUSERBASE`), Git's `~/.gitconfig` and the XDG configuration's
     `git/` (unless `GIT_CONFIG_GLOBAL`), ssh's `~/.ssh`, kubectl's
     `~/.kube` (unless `KUBECONFIG`), `~/.cargo`, `~/.rustup`, Triton's
     `~/.triton`, CUDA's `~/.nv`, BLUT's default interpreter
     `~/local-llm/.venv/bin/python` and its venv (unless
     `BLUT_TRAIN_PYTHON`), BLUT's llama.cpp checkout `~/llama.cpp` and
     the tools it runs from its `build/bin` (unless `BLUT_LLAMACPP_DIR`)
     and `~/.local/share/lamu`, with the managed venv's interpreter
     `train-venv/bin/python` (unless `BLUT_TRAIN_PYTHON`) and the trainer
     script `python/trainer.py` (unless `BLUT_TRAINER_PY`) in it; the XDG
     base directories themselves, Hugging Face's, Torch Hub's and
     PyTorch's extensions' homes in the cache, BLUT's code store and
     installed cookbooks under the data directory's `blut/train-data/`,
     and before 0.4 its `lamu/train-data/` (unless `BLUT_TRAIN_DATA_DIR`,
     `BLUT_CODE_DIR` or `BLUT_COOKBOOKS_FILE`), and the cache's `blut/`
     where BLUT writes and runs its containment script (unless
     `BLUT_HOME` or `BLUT_RUN_CONTAINED`). A file BLUT runs is checked on
     its own, since a link there can lead elsewhere than its directory.
     Each is taken under the home directory a program gets (with `HOME`
     unset or empty, the user database's) and under the XDG base
     directories passed; ssh's `~/.ssh` under the user database's home
     directory too, where OpenSSH reads it whatever `HOME` says. The
     temporary directories programs fall back to (`/tmp`, `/var/tmp`,
     `/usr/tmp`: Python takes them when `TMPDIR`, `TEMP` and `TMP` name
     no usable directory) must not lead into the workspace whatever those
     say, and, unless `TORCHINDUCTOR_CACHE_DIR`, the workspace must not
     lie in a TorchInductor cache there, nor may any user's cache there be
     a link into it. None of these may lead into the workspace
     or contain it, and blut-web refuses to start when one does:
     `--workspace ~/local-llm` with `BLUT_TRAIN_PYTHON` unset, say, which
     names the same interpreter `BLUT_TRAIN_PYTHON` would, or
     `--workspace ~/.local/share/blut/train-data`, or a workspace that
     `~/llama.cpp` is a link into. These are the defaults blut-web
     checks; a program may find code in others (a cookbook's own default
     paths, `/etc`).
   - **One file or directory of data or configuration**
     (`CARGO_TARGET_DIR`, `GIT_WORK_TREE`, glibc's `TZDIR`, `HOSTALIASES`,
     `RESOLV_HOST_CONF` and debug, profile and trace output, and BLUT's
     variables whose names end in `_DIR`, `_DB`, `_PATH`, `_FILE`,
     `_CONFIG`, `_ROOT` or `_HOME` and are not named above,
     `BLUT_TRAIN_POLICY` and the others listed in `program.rs`;
     `BLUT_USER_RECIPES_DIR` is data, since a declarative recipe chains
     registered stages as a plan does): a relative value is made absolute against
     the directory blut-web was started in, which is where blut-web itself
     finds it, even when that directory is in the workspace. A run and a
     bridge launch then use the store, the queue, the admission policy and
     the tenant quotas blut-web uses, and a person's `blut plan run` from
     that directory uses. A value that is, or leads into, the workspace is
     passed too, and logged at start-up: blut-web reads the same file. So
     is one that passes through `/proc/self`, `/proc/thread-self`,
     `/proc/<pid>` or `/dev/fd`, which a program resolves for itself
     (`/proc/self/cwd` is the workspace for a run); the rest of `/proc`
     (`BLUT_PROC_PRESSURE=/proc/pressure/cpu`) is the same for every
     program. Keep
     stores and policies out of the workspace; the editor can write
     `.json` files there. When the start directory cannot be read, BLUT's
     own relative value is refused and any other is not passed. An empty
     value is not passed, and a URL is passed as it is.
   - **Command lines** (BLUT's variables ending in `_CMD`:
     `BLUT_MODEL_GATE_CMD`, `BLUT_REBUILD_CMD`, Git's `GIT_SSH_COMMAND`,
     which it runs through the shell, the compilers a build runs, `CC` and
     `CXX`, and Git's configuration from the environment,
     `GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_<n>`, `GIT_CONFIG_VALUE_<n>` and
     `GIT_CONFIG_PARAMETERS`, which can name a program Git runs) are passed only to
     a program that runs in the directory blut-web was started in. A run
     gets none: a governed promotion it reaches is refused as not
     configured.
   - **`NLSPATH`**, a list of templates (`%N`, `%L`) blut-web cannot
     check, is not passed.

   A variable not named above is passed as it is: blut-web cannot tell a
   path from any other value in a name it does not know. A step is in
   the workspace when it is the workspace's directory under any name: by
   device and inode on Unix, so a spelling that differs only in case on a
   case-insensitive file system (macOS's APFS, an ext4 `casefold`
   directory) or a path through a bind mount of the workspace counts. So
   does a mount point that shows a directory or file in the workspace
   elsewhere (a bind mount of `/srv/ws/venv` onto `/opt/venv`), read from
   `/proc/self/mountinfo` on Linux, without which blut-web refuses to
   start; elsewhere such a mount is not found. The same test judges a list
   entry, the directory blut-web was started in, `--cli` and `--dsl`, and
   the state dir. A stage BLUT runs in
   a systemd unit (the default containment on Linux) gets this environment
   too: the unit starts from the user manager's environment, so the engine
   unsets each variable there that the run does not have, and a variable
   not passed here does not come back with the value the manager imported
   from the login session (docs/GENERAL_RUNNER.md §15). A job that `blut
   queue recover` resumes after a reboot (`blut-recover-<job>`) starts
   from the user manager's environment instead, not from blut-web's.
   blut-web logs at start-up each entry it drops, each variable it does
   not pass and each value in the workspace it passes. An entry that does
   not exist at start-up stays dropped, and every entry stays the
   directory it led to then, until blut-web is restarted: an upgrade that
   points a profile link at a new version is taken at the next restart,
   as for `--cli`. Every path a program is handed is absolute: the state
   dir (`<audit dir>/web-gui`) is canonicalized at start-up, so a relative
   `--audit` still names the snapshot in it.
   `blut-dsl` is installed separately, so a bare `--dsl` name that is not
   found is only a warning: `.star` files are not evaluated until it is
   installed and blut-web restarted, and the launcher starts no path that
   is not absolute. Without the GUI there is no workspace to protect, and
   `--cli` is not resolved: the exec bridge starts it by the name given,
   looked up each time, in blut-web's own directory and environment, as
   in 0.4, so an upgrade that points a symlink at a new version is
   followed without a restart. One that does not resolve is a warning.
9. **On a loopback bind, every route checks where a request comes from.**
   The 0.4 routes (the read API `/api/*`, the static pages, `/healthz`) get
   the checks of item 4 too, without the token (`gui::security::Site`,
   applied by `routes::site_guard` from the address `blut_web::serve`
   bound): the `Host` must be a name of this server, `Sec-Fetch-Site` must
   be `same-origin` or `none`, and an `Origin` must be this server's. So a
   page on another site cannot make the browser post to
   `/api/jobs/{id}/cancel` (a simple request, no preflight), and a page that
   rebinds its name to 127.0.0.1 cannot read the exportable answers. Two
   exceptions: a top-level navigation (`GET`, `Sec-Fetch-Mode: navigate`) to
   a static page may come from a link on another site, its host checked all
   the same; and the webhook (`/events/{trigger}`, `/api/events/{trigger}`)
   is not checked, since its HMAC authenticates the sender, who is not a
   browser on this machine. On another bind a token store is required, and
   the token decides. With no token store a request is anonymous, a viewer:
   a launch or a cancel is refused before the export boundary is built or
   an audit row is written. The shipped `contrib/systemd/blut-web.service`
   (`--computer --bind 127.0.0.1:7838`) serves the owner's browser on this
   machine, `blut-web open` and the Computer page as before.

The threat is a web page or a network peer, not a local account. A local user
who can already write inside the workspace can race a path check. That is out
of scope and stated in `workspace.rs`.

## 3. Editor

**Page.** The page is `GET /plan`. Like `/queue` and `/exp` it is a static page
with no data in it: one hashed inline script and one style sheet under the
shared content security policy (`pages.rs`). It is not Leptos. `release.yml`
does not build the Leptos bundle (EX-web's reason), and an editor needs no
WASM. The graph is SVG built with DOM calls, with `textContent` only and never
`innerHTML`. Nodes and edges are also listed in tables, which serve as the
keyboard and screen-reader view and as the fallback for a large graph.

**Views of a file.**
- **Graph.** Nodes are boxes. Each shows its stage, an args summary, and a
  badge for every knob that is set (`retry`, `timeout`, `priority`, `pure`,
  `needs`, `launch`, `cache`). Edges are arrows numbered by their position,
  because edge order is the tuple order a merge node assembles. Expansions and
  condition gates are drawn, and edited in the raw view.
- **Node panel.** Pick the stage from the catalog
  (`<cli> catalog export --json`, which gives the input and output kinds), the
  args as JSON, and the knobs. The server sends each node's args as the exact
  text serde writes, and the page sends them back as typed: a browser's
  `JSON.parse` would round an integer past 2^53 (a seed) and turn `1.0` into
  `1`. Export to ComfyUI sends the buffer's own text for the same reason.
- **Raw JSON.** The file's text, as it is.

**Layout.** PlanSpec has `deny_unknown_fields`, so positions cannot be stored in
the file. The layout is computed, deterministically, on the server:
longest-path ranks left to right, and within a rank the barycenter of the
predecessors, ties broken by node index. The same plan is always drawn the
same way. A golden test pins it.

**Edits.** These are typed operations that the server applies to a PlanSpec
without writing anything (`POST /api/plan/apply`):
- `set_name`;
- `add_node`, `set_node`, `remove_node`;
- `add_edge`, `remove_edge`, `move_edge`.

Every index is a position in the plan as it stands when the operation runs,
so a list applies in order, and it is all or nothing: the first operation
refused stops it, with every problem of that operation. `add_edge` appends,
and `move_edge` moves one edge and keeps the others in their order.
`remove_node` drops the edges and condition gates that name the node (the
answer lists them as warnings) and renumbers every edge, gate and expansion
that names a later node. It is
refused, with a diagnostic, while an expansion's `parent` is that node. With
no operations, `apply` only parses and lays out the buffer: that is the
structural check the raw view runs as it is typed.

**Check.** Two kinds, at two speeds:
- Structural, on every edit: the in-process serde parse, which reports an
  unknown field, then a bad index, an empty stage name or a cycle among the
  data edges, in the plan and in each expansion's template.
- Authoritative, on demand and before a run: `POST /api/plan/check` writes the
  buffer to a private scratch file in the state dir (never the workspace) and
  returns `<cli> plan check FILE --json`, together with its exit code and
  stderr.

**Save** (`PUT /api/plan/file {path, text, base_sha256}`) writes JSON text over
the version the editor read. The text must parse as JSON. It need not be a
valid PlanSpec, so a plan that is still being written can be saved.
Byte-stability rules:
- Saving bytes the file already holds writes nothing.
- From the raw view, the bytes typed are the bytes written.
- From the graph view, the plan is written as `gui::types::canonical_text`:
  pretty JSON in field order with one trailing newline. That form is a
  fixpoint (parse, then render, gives the same bytes), so a plan the editor
  wrote round-trips byte for byte.
- A hand-written file in another layout keeps its bytes until its first
  graph-view save. The editor says beforehand that this save will reformat the
  file. JSON whitespace and key order are not preserved through a graph edit,
  and that is the only place "where the format allows" falls short.

**Other files.**
- `.star` scripts open read-only, evaluated by `blut-dsl` out of process
  (`POST /api/plan/star`). "Save as JSON" writes the PlanSpec it produced to a
  new `.json`.
- ComfyUI files open through §5's import.
- Command DAG `.toml` files (`blut run FILE.toml`) are not opened (§7, Q5).

## 4. Run

`POST /api/plan/run {path, sha256, dry_run}` (`application/json`):

1. Authorize `Run` (audited), before the body is even parsed
   (`security::enforce`; the editor's save can call it with `PlanEdit`).
2. Read the file through the workspace (a `.json` file only; `.star` is saved
   as JSON first) and refuse with 409 if it is no longer version `sha256`.
   Then judge the launch on the export boundary, as `POST /api/jobs` is
   judged (docs/EXPORT_BOUNDARY.md, Launch custody), with the workspace as
   its base: a PlanSpec that carries a restriction marker or names
   restricted data anywhere, in any form, an expansion template included,
   or that names what no store knows (a hash, a job, a `run://`,
   `dataset://` or `model://` handle no store holds, a remote URL: unknown
   is withheld), is refused with 403 ("this launch reads restricted data;
   run it on this host's CLI"), a file that is not JSON with 422, and
   stores the boundary cannot read with 503. Nothing is copied or started.
   The export matrix drives this route and `POST /api/jobs` with every read
   kind and form and an unknown reference
   (`every_launch_surface_refuses_every_form_and_an_unknown_reference`).
3. Copy the bytes that were compared to
   `<state dir>/runs/<launch_id>.planspec.json` (0600, in a 0700 dir). This is
   what runs, so the user can keep editing. A launch id is the start second
   and 64 random bits (`1766400000-0123456789abcdef`); the status route
   accepts nothing else.
4. Run the CLI (the canonical path resolved at start-up, §2 item 8) from
   the workspace root, with the environment of §2 item 8, stdin closed,
   stdout and stderr in `<launch_id>.log` (0600). `SNAPSHOT` is an
   absolute path:
   - **Dry run:** `<cli> plan run SNAPSHOT --dry-run --tenant default
     --require-open`, waited for (killed after 120 s, 504), and answered 200
     with the launch's status (state `exited` and its exit code), or 403
     with the refusal's fixed text when the CLI refused it (exit 77).
   - **Real run:** start `<cli> plan run SNAPSHOT --json --tenant default
     --require-open` detached, in its own process group, and answer once
     the CLI has given its verdict (its `custody: open` or `custody:
     restricted` line, or its exit; at most 45 s): 403 with the refusal's
     fixed text when it refused, else 202 with `{launch}`. A CLI that
     cannot be started is a 502, recorded as exit 127.

`GET /api/plan/runs/{launch}` reads that log, a bounded window of its start
and its end, and answers `{launch, state, job, exit_code}`. It reports the job id once the CLI has printed `job    <id>` (or
its `blut.run-result/v1` line names one), and the exit code once a waiter task
has recorded it in `<launch_id>.exit`. A launch from an earlier server, whose
waiter is gone, is `exited` with no code once its result line is there. The
page then follows the job over the 0.4 `/api/jobs/{id}/events` stream and
links to `/queue`.

The status, and a dry run's answer, is an export: a launch whose snapshot
the boundary would refuse now (or cannot read), or whose job it withholds,
is the 404 of a launch that does not exist; no job is shown until the CLI
names one the boundary admits; and no line of the log is ever shown. Where the boundary cannot read its stores the status is a
503, and the page asks again, less often each time (up to every 15 s),
rather than giving up on a run that goes on; any other refusal ends the
polling.

## 5. ComfyUI

**A ComfyUI prompt is one BLUT node, not one node per ComfyUI node.** ComfyUI's
intermediate values (`MODEL`, `LATENT`, `CONDITIONING`) live in the ComfyUI
process and cannot cross a process boundary, and BLUT cannot execute
`KSampler`. The unit BLUT can contain, cache and record is the whole prompt.
That unit is the stage `comfy.prompt`: node `prompt` of the manifest cookbook
`comfy`, with these arguments:
- `server`, default `http://127.0.0.1:8188`;
- `prompt`, of type `json`: the API-format prompt, inline, so it is part of
  the cache key;
- `timeout`, default 3600 seconds.

It has one output, `outputs` (kind `comfy.outputs`). Its program is
`blut-web comfy run {args} --out {out.outputs}`. That runs from a plain shell,
so it meets the cookbook standalone rule (docs/COOKBOOK_FORMAT.md). A
`comfy.prompt` node composes with other cookbook nodes through `in`, like any
cookbook node.

**Import** (`POST /api/comfy/import`, `blut-web comfy import FILE`) reads a
workspace file and returns a one-node PlanSpec and its canonical text. Nothing
is written: the editor saves the result.
- **API format** (`{id: {class_type, inputs, _meta?}}`) is taken as it is.
- **UI format** (`nodes`, `links`, version 0.4 array links or version 1
  object links) is converted to API format first:
  - **Widget names.** `widgets_values` are named from each input's
    `widget.name`, or else from a saved `/object_info`, skipping the
    `control_after_generate` pseudo-value.
  - **UI-only nodes.** `Reroute` is resolved through, a `PrimitiveNode` is
    folded into its targets, `Note` and `MarkdownNote` are dropped, and a
    muted node (mode 2) is dropped with a warning.
  - **Refused, naming the node:** a widget that cannot be named, a bypassed
    node (mode 4), and a subgraph or group node.
- **Size.** A prompt whose compact JSON exceeds 120 KiB is refused, because it
  travels as one argv element and Linux caps one at 128 KiB (§7, Q7). The
  limit holds while a UI-format workflow is converted: each value is measured
  before it is copied, so a primitive's value fed to thousands of inputs is
  refused at 120 KiB, not copied thousands of times first. A prompt over the
  limit is refused for its size alone, before its nodes are checked. The
  plan's canonical text is rendered through a 2 MiB budget, a file's limit
  (`gui::types::canonical_text_within`), and an import whose text would be
  longer is refused (422) with nothing more rendered: indentation grows with
  nesting, so a prompt under 120 KiB of nested arrays can be a hundred times
  that as pretty text, and no file could hold it. A name from the file (a
  class, a node id, an input's name) is quoted, escaped and cut to 80 bytes
  of escaped text in the messages that name it.
- **Problems** are counted in full and listed up to 100: a refusal (and the
  warnings of an import) keeps the first 100 and ends with one more that
  says how many were not listed, on stderr and in the 422 body alike. A file
  of many small faults makes a bounded list. The file is parsed once: its
  format is told from the parsed value.
- **Time** goes with the size of the files, however they are shaped: a link
  is followed through its reroutes once, whatever number of inputs it feeds,
  and the names of a saved `/object_info` are looked up by hash, never by a
  scan per input, per node or per name.
- **Problems** carry names from the file. `blut-web comfy import` and
  `export` print each control or text-direction character in them as
  `\u{..}`; the route returns them as JSON, and a page must show them as text.
  The JSON the two commands (and `object-info`) print on stdout writes the
  same characters as JSON escapes (`\u202e`), so it parses to the same value.

**Export** (`POST /api/comfy/export`, `blut-web comfy export FILE`) returns the
`prompt` argument of a plan's `comfy.prompt` node. Import then export gives the
same JSON value. A plan that cannot be expressed is refused with 422 and one
diagnostic per problem, all at once:
- any node that is not `comfy.prompt`, named by index and stage;
- more than one node, or any edge, expansion or condition gate;
- any BLUT knob set on the node (`retry`, `timeout`, `priority`, `pure`,
  `needs`, `launch`, `cache`), named by field, since ComfyUI has no equivalent
  and nothing is dropped silently;
- a prompt over 120 KiB, which could not run (it travels as one argv
  element), refused for its size before its nodes are checked;
- a prompt whose pretty text would pass 2 MiB, a file's limit (a prompt
  that nests deep), refused as it is rendered, never rendered whole
  (`gui::types::pretty_within`).

The plan's fields and the node's knobs are read from the typed plan, each by
name, never from a `serde_json::Value` copy of the plan, which for a body of
a file and more is many times its text; a field added to `PlanSpec` or
`SpecNode` does not compile until export refuses it by name.

So an export's answer is the prompt, at most 120 KiB as compact JSON, and
its text, at most 2 MiB with its newline, which the JSON answer escapes to
at most twice that: under 4.2 MiB in all. An import's answer is the plan,
whose compact JSON is shorter than its text, the text (at most 2 MiB,
escaped to at most twice that) and at most 101 warnings.

Both routes share the editor's slots (§2, item 5, Limits). A body is read as bytes
in an intake slot, at most 64 KiB for an import (three short strings) and
a file and 64 KiB for an export (the page sends the buffer it holds as the
`spec`, as it is), and is parsed, converted and rendered only in one of the
4 work slots, on the blocking pool; a request that finds no free slot is
refused (503).

**Delegate** (`blut-web comfy run`) is the program behind the node. It runs
under BLUT's containment like any command and needs no GPU of its own; the GPU
is ComfyUI's.

Inside a job the prompt is that job's data, so it goes to a server on
another machine only when the job's custody lets data leave this one
(docs/EXPORT_BOUNDARY.md §10). The engine sets `BLUT_MAY_LEAVE_BOX` on every
command and cookbook node it starts, after the node's own environment: `1`
when the job's tenant and effective custody allow bytes off the box as the
node starts, else `0`. Unless it is exactly `1`, `comfy run` takes only a
server on this machine: a loopback address (`127.0.0.0/8`, `::1`), or
`localhost`, which it connects to only at the loopback addresses it resolves
to. Any other server is refused with exit 77 (not Open) before a connection
opens. From a shell the variable is unset, so the operator's own ComfyUI on
this machine works as before, and one on another machine needs
`BLUT_MAY_LEAVE_BOX=1` set by hand.
1. `POST /prompt {prompt, client_id}`. A 400 prints ComfyUI's `node_errors`
   and exits 2 (a refusal).
2. Poll `GET /history/{prompt_id}` until `status.completed` is true, or until
   `status_str` is `error` (exit 1).
3. Fetch each output with `GET /view?filename&subfolder&type` into
   `<out>/<node_id>/`. The server is not trusted for file names: only a plain
   base name is accepted. It has no character that reorders text (the
   text-direction marks, overrides and isolates) and no invisible character
   that only hides (the zero-width space, the soft hyphen, the tag
   characters, the fillers, the byte-order mark and the rest of Unicode's
   default-ignorable characters). The joiners and selectors that ordinary
   text needs are accepted, because ComfyUI names an output after the
   prefix a person typed: the zero-width non-joiner and joiner (Persian and
   Indic spelling, emoji sequences), the variation selectors, the Mongolian
   selectors and vowel separator, and the combining grapheme joiner; but
   not first in a name, where they join or select nothing (`\u{200d}.png`
   shows as `.png`). The rules for a name's ends hold for what shows of it,
   the name without those joiners and selectors, so none of them can hide
   an end: what shows is not empty and has no leading `-`, no blank at
   either end (a space of any kind, the Braille blank U+2800 or the musical
   null notehead U+1D159: `a.png `, `a.png \u{fe0f}` and `a.png\u{2800}`
   would each sit beside `a.png` looking the same), no trailing `.`
   (Windows drops it, so `x.exe.` would be written as `x.exe`), and is no
   name Windows reads as a device (`CON`, `PRN`, `AUX`, `NUL`,
   `COM0`-`COM9`, `LPT0`-`LPT9`, `CONIN$`, `CONOUT$`, in any case and with
   any extension: `con.txt`). On Windows a `:` is refused too, since `C:x`
   is a path on drive C and `a.png:x` a hidden stream; elsewhere it is
   accepted, as ComfyUI names a group node's inner nodes with one (`12:3`),
   and a node id must be a plain name as well. Each path is also checked to
   be one entry in its folder after it is joined, on every system. (No CI
   job runs blut-web's tests on Windows: the tests of the Windows rules run
   their Windows form on Linux, and the one that needs Windows' own paths
   is compiled for Windows but runs only there.) Two outputs of one node
   whose names differ only in the joiners and selectors, or in which blank
   they use (`a b.png`, `a\u{a0}b.png`, `a\u{2800}b.png`), are refused,
   before the first file is fetched. A plain name can still look like
   another name: letters and punctuation of other scripts can look like
   Latin ones (a Cyrillic `\u{435}` for `e`, the one-dot leader `\u{2024}`
   for `.`, so `invoice\u{2024}pdf` seems to end in `.pdf` and has no
   extension), an accented letter can be written composed or decomposed,
   and a font may draw a character blank that is none of those named here.
   Nothing here compares names by Unicode's confusable skeleton (UTS #39). Nor is the server trusted for amounts: one run fetches at most
   10,000 files (more are refused before the first is fetched) and 16 GiB
   over all of them.
4. Write `comfy-result.json` with the server, the prompt id, and each file with
   its SHA-256.

A run that fails once fetching has begun (a limit, an error, the timeout, a
stop) removes the files and directories it made in `<out>`, so no output is
left without its record.

If the timeout passes, it stops the prompt and exits 1, saying it timed out:
it reads `GET /queue`, deletes the prompt from the queue if it is still
waiting (interrupting would stop whichever prompt runs), and sends
`POST /interrupt {prompt_id}` if it is running or the queue cannot be read.
SIGTERM stops it the same way, with exit code 130. A server that cannot be
reached exits 75 (try again later); one that answers outside the protocol
exits 1. Every exit code is one of BLUT's table (docs/CLI_STANDARD.md §5),
taken from `blut::cli`, never a number of its own. The client is plain
HTTP/1.1 over hyper, which axum already depends on (§7, Q6). The web routes
never call ComfyUI, so the page opens no server-side request to an address a
client chose.
`blut-web comfy object-info --server URL` saves the node definitions a UI-format
import may need. It sends no job's data, and asks a server on any machine. It prints them as it reads them, never parsed into a value
and never built as one string, after measuring them by writing nowhere:
pretty-printing multiplies an answer nested deep by its depth, so past
256 MiB of printed text it prints nothing and exits 1. What a server says is
cut short before it is escaped, and a 400 lists at most 50 node errors and
counts the rest.

**What an answer costs.** The client never parses an answer into a
`serde_json::Value`: one of many small values (`{"":0}`, 7 bytes of text, is
some 640 bytes as a `Value`) would take about a hundred times its bytes. Each
answer is read once, as it is parsed, for what the client uses: the prompt
id and the first 50 node errors of `POST /prompt` (8 MiB at most), the
prompt's status and output files of `/history/{id}` (16 MiB), whether the
prompt waits or runs in `/queue` (64 MiB, since it holds each waiting prompt
whole), and `/object_info` (64 MiB), written out as it is read. The answers
to `POST /interrupt` and to deleting from the queue are not read: only
their status is used. So a run holds an answer's bytes and what it keeps,
within the 256 MiB the `comfy.prompt` stage declares.

**Tests use a fake ComfyUI.** An axum server in the test implements `/prompt`,
`/history/{id}`, `/view` and `/interrupt`, with scripted outcomes. No real
ComfyUI and no GPU are used.

## 6. Packages

The seams are in place: `gui/mod.rs` registers every route,
`gui/types.rs` holds the shared wire types and `gui/workspace.rs` the file
access, and `gui/security.rs` holds the guard and launch token. `main.rs` has
every flag and the `comfy` subcommand. Each route answers 501 until its
package lands. `tests/gui_seams.rs` pins the route table, the guard on every
route, and the off state. A package edits only the files it owns. A change to a
seam file is a contract change: it is made in that package's PR with this
document, and the other packages rebase on it.

| Package | Owns | Implements |
|---|---|---|
| **gui-editor** | `src/gui/editor/**`, `src/gui/workspace.rs` (its public API is frozen: additions only), `tests/gui_editor.rs`, `tests/goldens/gui_*` | `GET /api/plan/files`, `GET`/`PUT /api/plan/file`, `POST /api/plan/apply`, `/check`, `/star`, `GET /api/plan/catalog`, the `/plan` page (graph, node panel, raw view, check, save, plus Run, Import and Export buttons that call the other packages' routes) |
| **gui-run** | `src/gui/run/**`, `src/gui/security.rs`, `TOKEN_JS` in `src/pages.rs` (picking the token up from `#token=` and clearing the fragment), `tests/gui_run.rs`, `tests/gui_security.rs` | `POST /api/plan/run`, `GET /api/plan/runs/{launch}`, the run waiter, and every security rule beyond the seam's |
| **gui-comfy** | `src/gui/comfy/**`, `cookbooks/comfy/**`, `tests/gui_comfy.rs`, `tests/fixtures/comfy/**`, and `Cargo.toml`/`Cargo.lock` if a dependency is added | `POST /api/comfy/import`, `POST /api/comfy/export`, `blut-web comfy run/import/export/object-info`, the cookbook manifest |

Shared by all three: each adds one CHANGELOG line, and updates its own row of
the ROADMAP's GUI status.

**Acceptance tests.** Each must fail before its change (a plant check):

- **gui-editor**
  - Open, then save unchanged, writes nothing and keeps the bytes. This is
    tested for a canonical file and for a hand-written one.
  - Fixture plans (every knob, expansions, gates) are a canonical fixpoint.
  - Edit operations:
    - `remove_node` renumbers edges and gates;
    - removing an expansion parent is refused;
    - `move_edge` keeps the tuple order.
  - A stale `base_sha256` gives 409 and the file is untouched.
  - Check runs a fake CLI (a script that records its argv and prints a
    recorded `blut.plan-check/v1` verdict). The test asserts
    `plan check <scratch> --json`, the verdict passed through, and the scratch
    file deleted afterwards.
  - Traversal, absolute and symlink-escape paths are refused over HTTP for
    open and save.
  - A viewer store token can open but gets 403 on save, and the denial is
    audited.
  - The layout golden.
  - `/plan` passes `pages_csp` and has no `innerHTML`.
- **gui-run**
  - Against a fake CLI that prints `job    <id>`: the run answers 202, and the
    status then reports the job id and the exit code.
  - A stale sha gives 409 and nothing is spawned.
  - The snapshot holds the bytes of the version that was checked.
  - Dry run calls `plan run --dry-run` synchronously.
  - A viewer token gets 403, and the denial is audited.
  - The attack matrix, on every route:
    - a rebinding `Host`, a foreign `Origin` or `same-site`/`cross-site`
      fetch metadata gives 403;
    - no token, or a wrong one, gives 401;
    - the token in a query string is ignored;
    - the token never appears in a response or in `audit.jsonl`.
  - The start-up refusals: non-loopback without the opt-in, an `http` public
    origin, and the opt-in without a token store.
  - The page picks up `#token=` and clears it.
- **gui-comfy**
  - Hand-written fixtures in UI 0.4, UI 1 and API format.
  - UI to API conversion equals the API fixture of the same workflow.
  - Import then export is value-equal.
  - Export refuses with every problem named.
  - Names from the file are escaped in what `comfy import` and `export`
    print, on stderr and stdout, and an import's memory stays bounded however
    often the file repeats a value or a name, or however many small faults
    it holds about a name that escapes long (`tests/gui_comfy_memory.rs`
    counts the allocations). A prompt over the limit is refused before its
    nodes are checked, and an import's time stays in proportion to its files
    through a loop of reroutes, many nodes of a class with many widgets, and
    a class with many inputs.
  - Fake ComfyUI:
    - success after two polls, with files and SHA-256s in
      `comfy-result.json`;
    - a 400 gives exit 2 with the node errors, the first 50 and a count of
      the rest;
    - an execution error gives exit 1;
    - a `../` file name from the server is refused, and so is one with a
      text-direction override, a zero-width space, a tag character, a soft
      hyphen or a leading `-`; one with the joiners Persian spelling or an
      emoji sequence needs is fetched;
    - more output files than one run fetches are refused before any is
      fetched, and a run over its byte limit, timed out or stopped while
      fetching (a file half written included) leaves nothing it made;
    - a path that cannot be written here is escaped in the message;
    - `object-info` refuses, printing nothing, an answer whose printed text
      would pass its limit;
    - answers of many small values, to `object-info`, to `POST /prompt`, in
      the history, in the queue and to `/interrupt`, are read holding about
      their bytes (`tests/gui_comfy_memory.rs` counts the allocations);
    - a timeout sends `/interrupt` and gives exit 1;
    - a server that cannot be reached gives exit 75.
  - The manifest loads with no findings (`blut::cookbooks::manifest`), and an
    imported plan compiles against a `Catalog` with it registered.
  - The argv the cookbook rules make from an imported node is the one
    `blut-web comfy run` parses.

## 7. Open questions for the owner

Each has a default, already built into the seams, so none blocks the
packages.

| # | Question | Default chosen |
|---|---|---|
| Q1 | Is the GUI on by default? | No. It needs `--workspace DIR`; there is no implicit current directory. |
| Q2 | Print the launch URL, or only write it? | Print it when stderr is a terminal. Always write the 0600 file. |
| Q3 | Which tenant do runs and saves act in? | Always `default`, as for the exec bridge. A restricted tenant is never reachable from the web. |
| Q4 | Should `.star` be editable in the GUI? | No. It is read-only through `blut-dsl`, with "save as JSON". |
| Q5 | Should the editor open command DAG `.toml` files? | No, not in 0.5. `blut run --dry-run FILE.toml` prints a PlanSpec, which opens as one. |
| Q6 | Should ComfyUI over https be supported? | No: plain HTTP only. ComfyUI is local or on a LAN; use a tunnel otherwise. Adding TLS adds a TLS stack to the sidecar. |
| Q7 | Should prompts larger than 120 KiB be supported (by file instead of inline)? | Refused for now. Inline keeps the prompt in the cache key. A file argument with its hash pinned is the later fix. |
| Q8 | Is a ComfyUI node mapped per node? | No. One prompt is one `comfy.prompt` node (§5). |
| Q9 | Who owns `Action::PlanEdit`? | It was added to the engine in this design package (operator, audited `plan_edit`). |
| Q10 | Should a remote GUI over plain HTTP be allowed on a trusted LAN? | No: https only. |
| Q11 | With a token store, should the launch token also open the 0.4 read routes (`/api/jobs/{id}/events`, `/queue`'s API)? | No. Those keep their own rule (store tokens only when a store exists; anonymous on loopback without one). A page opened with the launch token follows a run through `GET /api/plan/runs/{launch}` (its state, job id and exit code); a store token in the box also opens the event stream. |
| Q12 | Should blut-web cap how many connections are open, and how long writing an answer may take? | Not yet. Each answer is bounded (the largest, a plan's, is a few MiB) and the editor's slots bound the work, but an answer is held until its client reads it, so many clients that never read hold many answers. A cap applies to every route, and needs a listener of blut-web's own: axum 0.8 gives a peer address, which the GUI's guard reads, only for its own `TcpListener`. |

Status: design and seams landed; gui-editor, gui-run and gui-comfy
landed.

## 8. The Computer page

`/host` (the nav's "computer") says who has this machine's GPU and has the
buttons that take it from training or give it back. It is the GUI side of
the GPU handoff (`blut host presence`, docs/HOST_SCHEDULING.md); everything
it does, a person can type.

**What it shows.** Whether you count as present, away or unknown; the
profile in force and where it came from (the live readings, a trigger such
as a game, or an override and when it ends); the release mode in force and
where it came from; the caps applied; and each GPU job: its state
(training, stopping at its next checkpoint, stopping, paused waiting for the
GPU, resuming), its last checkpoint ("12 min ago"), its next one ("in ~6
min") and what stopping it now would lose; a job that got another release
than the one asked says so, and one whose release grows stronger by itself
says when. A job that cannot be stopped for you says so.

**On this machine, everything; elsewhere, the typed view.** Opened with
its launch token on a server no client on another machine can reach (a
loopback bind without `--allow-remote-gui`: `blut-web open`, `--computer`,
or `--workspace` on loopback), the page shows everything `blut host
presence show` prints: the free text (why you count as present or away, a
trigger's why, who set the override and their reason, a profile's summary,
a job's release fallback in the engine's words) and every GPU job, one that
read restricted data included; it says so at its foot. Everyone else gets
the typed view (below): no free text, and a job the export boundary
withholds left out. That is every client of a server other machines may
reach (any other bind, `--allow-remote-gui`), a store token on any server
(a principal you handed out, whatever its id or role), and a request a
proxy forwarded (one with a `Forwarded`, `X-Forwarded-For`,
`X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP` or `Via` header). The
server decides its reach once, at start-up, from its bind and the flag; a
request can only narrow what it gets, never widen it
(docs/EXPORT_BOUNDARY.md O18).

**No proxy in front of `--computer`.** The Computer page alone serves this
machine only: its guard takes loopback names only, which a proxy on this
machine would get round, and it shows its launch token everything. So
blut-web refuses `--allow-remote-gui` without `--workspace` (`--computer
--allow-remote-gui` included), saying why. To use the page from another
machine, start the editor with `--workspace DIR --allow-remote-gui --tokens
FILE --public-origin https://HOST` (§2, item 7) and put the TLS proxy in
front of that; its page is the typed view. A proxy that does not say so in
its headers cannot be told from this machine, so never put one in front of
`--computer`.

The page refreshes itself every 15 s, every 3 s while a job is
stopping or resuming, backs off to 2 min on errors, pauses in a hidden tab,
and stops after 30 minutes without a click or a key.

**The buttons**, each for the duration picked (1 hour, 3 hours, or until a
time; at most 24 hours):

| Button | Runs |
|---|---|
| Use the GPU at the next checkpoint | `<cli> host presence set present --for DUR --release next-checkpoint --reason "blut-web Computer page (TOKEN-ID)" --json` |
| Use the GPU now | the same with `--release now`, after a confirmation in the page that says what it loses |
| Stop now instead (on a job stopping at its next checkpoint) | `set present --for REST --release now`, REST being what is left of the override |
| Give it back to training | `<cli> host presence set away --for DUR --reason … --json` |
| Let BLUT decide (end the override) | `<cli> host presence clear --json` |

**Routes.** All under the GUI's guard (§2): the host and origin checks,
then the launch token or a store token.

| Route | Does |
|---|---|
| `GET /host` | the page; static, always served |
| `GET /api/host/session` | who the token is and whether it may change presence |
| `GET /api/host/presence` | `<cli> host presence show --json`, read into typed structs; served whole with `"local": true` on a server only this machine reaches, else as a cloud value on the export boundary's allowlist |
| `POST /api/host/presence` | one change, as JSON: `{"action":"take","release":"next-checkpoint"\|"now"\|"graceful","for_secs":N}`, `{"action":"give-back","for_secs":N}` or `{"action":"automatic"}`; its answer is local or a cloud value as the view's is |
| `GET /api/host/outside` | the slot wrappers' outside jobs (`blut queue outside list --json`'s list, docs/HOST_SCHEDULING.md "Outside jobs"), shown in their own section of the page: whole with `"local": true` to the launch token on a server only this machine reaches; to anyone else one fixed refusal (404), as they never leave the machine |

**Security.**

- The `/api/host` routes are off unless asked for: on with the editor
  (`--workspace`, its launch token), or alone with `--computer` (loopback
  only, a launch token of its own, no `--allow-remote-gui`, no proxy). Off,
  they answer 404 saying how to turn them on.
- A change is `rbac::Action::HostPresence` (operator), audited allowed or
  denied as `host_presence` before its body is read. A viewer's token sees
  the page with its buttons off.
- A change takes one of four intake slots before it reads at most 1 KiB of
  `application/json`, which must arrive within 5 s (408 after); only then
  does it take the one slot the CLI runs in, so a stalled body holds no
  change back. The request is typed (`deny_unknown_fields`), its duration
  60 s to 24 h, and becomes one fixed argv. Nothing goes through a shell.
  Reads take one of four slots. A request that finds none is refused (503),
  not queued.
- The CLI's answer is untrusted: read within 20 s and 1 MiB, parsed into
  typed, bounded structs (unknown fields dropped, strings at most 2 KiB, job
  ids checked). A CLI that fails, hangs or prints something else answers a
  fixed text (502); its stderr stays in blut-web's log.
- To the launch token, on a server only this machine reaches, the view
  and a change's answer are a local view (docs/EXPORT_BOUNDARY.md §11):
  served whole, every `<`, `>` and `&` escaped, without asking the stores.
  Only a server whose bind is loopback and that was started without
  `--allow-remote-gui` is one; the controls beside a GUI other machines may
  use are not. The guard marks a request the launch token admitted
  (`ByLaunchToken`); a store token is never marked, even one whose id is
  the launch token's `gui-launch`. A request with a proxy's header
  (`Forwarded`, `X-Forwarded-For`, `-Host`, `-Proto`, `X-Real-IP`, `Via`)
  gets the typed view even with the launch token. A refusal is fixed text
  either way.
- To anyone else the view is an export, on the allowlist
  (docs/EXPORT_BOUNDARY.md §8): `/api/host/presence` answers only through
  `CloudResponse`, every refusal included. A GPU job leaves only when the
  boundary admits its job (one
  that read restricted data, such as TUH, is left out, uncounted), its
  numbers drawn from its admitted row; the CLI's host-wide count of frozen
  nodes, which counts withheld jobs, never leaves. The host's own numbers
  leave from a row admitted for the `default` tenant the page acts in. A
  state, a release mode or a source leaves as a word of the code; a
  profile, trigger, class, node or cap name only as a name of the metric
  grammar (no space, path or id-shaped part); free text never. Where the
  stores refuse, the view and a change are refused (503) before anything
  else. The page says, in a fixed sentence, that `blut host presence show`
  on the machine lists every job. The buttons act on the whole machine
  either way.
- The page builds every element with `textContent`; it never parses data as
  HTML, and it asks for confirmation in the page, never with `confirm()`.

## 9. Use it as an app

**Install.** Put `blut-web` and `blut` on `PATH` (`cargo install --path
crates/blut-web`, and the engine's `blut` or a cookbook's binary). Then, as
your user:

```
install -Dm644 contrib/desktop/blut.desktop ~/.local/share/applications/blut.desktop
install -Dm644 contrib/desktop/blut.svg ~/.local/share/icons/hicolor/scalable/apps/blut.svg
```

"BLUT" is then in the desktop's application menu.

**Start.** `blut-web open` (what the menu entry runs) asks
`http://127.0.0.1:7838`. If nothing answers, it starts `blut-web --computer`
there in the background (its log is `web-gui/open.log` beside the audit log,
`~/.local/state/blut/` by default) and waits for it. Then it opens the
Computer page in the default browser: it writes a private page,
`web-gui/open.html` (mode 0600), that forwards the browser to the page's URL,
and hands `xdg-open` that file, so the token is on no command line. A
browser confined away from `~/.local/state` (a snap or a flatpak) cannot read
it; use `blut-web open --print-url` and paste the URL. Another blut-web
already there is used as it is. `--print-url` prints the URL instead,
`--bind` and `--cli` choose another address or CLI (`--cli lqt` for a
cookbook), and something other than blut-web on the address is an error.

**Autostart.** To have the server up from login, without the browser:

```
install -Dm644 contrib/systemd/blut-web.service ~/.config/systemd/user/blut-web.service
systemctl --user daemon-reload
systemctl --user enable --now blut-web.service
```

The unit runs `blut-web --computer --bind 127.0.0.1:7838`, loopback only.
`blut-web open` then finds it and only opens the page. To start the
browser at login as well, copy `blut.desktop` to `~/.config/autostart/`.

**The token.** A server makes a new launch token each time it starts. It
writes the page's URL, token included, to
`~/.local/state/blut/web-gui/computer-7838.url` (mode 0600; with
`--workspace`, the editor's `gui-7838.url` carries the same token), and
prints it only when stderr is a terminal, never into the journal.
`blut-web open` reads that file and checks that the server takes the token
before it opens the page. The token is in the URL's fragment, which the
browser never sends to a server; the page moves it into the nav's token box,
in memory only. A store token (`web-tokens.toml`) pasted in that box works
too: an operator's may change presence, a viewer's only look, and either
sees the typed view (§8), as anyone but the launch token does.
