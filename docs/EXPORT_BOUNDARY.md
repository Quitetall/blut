# The export boundary

Restricted (clinical) data never leaves this machine through an export or a
cloud-surfaced view (ADR 0061, ADR 0096). Since the owner decision of
2026-12-23 the boundary is an **allowlist**. A view that leaves the box emits
an identifier, a path, a hash, a job, a run, a dataset, a model, a tenant,
text or an aggregate only when that thing is positively known to be open.
Anything unknown, unresolvable or unjudgeable is withheld, exactly as anything
restricted is.

This page covers:

- the rule;
- where it is judged;
- the records it rests on;
- every surface it covers;
- what it does not judge.

The code is in two modules:

- `blut::custody`: the launch judgement and its records;
- `blut::export`: the predicate and the export views.

Local views for the box owner are unaffected (§11).

## 1. The rule

A thing is **open** when all three of these hold:

1. **Its tenant is open.** Every tenant source agrees on one label that
   parses, is canonical (`Tenant::parse(l).to_string() == l`) and is not
   restricted (`clinical`, `restricted`, any case). The empty label is the
   flat default and is open.
2. **Every read of every producer resolves to open data.** That means one of:
   - a registry record the predicate allows;
   - an owner-declared open root;
   - open lineage: the directory or output of a job whose custody is Open.

   In each case nothing restricted may lie at, inside or around the read.
3. **Its custody record was written at launch from the full argument set,**
   before the run started. That set covers:
   - every compiled node;
   - every map template;
   - every HPO trial, and every value of the search space;
   - every runtime sub-plan;
   - every overlay and launch option;
   - every environment value a stage is handed by name.

Two working rules follow from these.

- **Judge once, at launch, and record the result.** The launch judge resolves
  every argument against the filesystem and the registries, then writes an
  immutable custody record. Exports never parse an argument, a path or a line
  of text. They read the records and revalidate them against the stores as
  they are now.
- **Emit only typed values the boundary admitted.** Nothing is scrubbed or
  rewritten after the fact, and there is no redaction backstop. Text that is
  not a typed field of an admitted subject does not leave.

Unknown and withheld get one answer. A view answers `NotFound` (HTTP 404) for
both. It draws no placeholder, and it counts neither.

## 2. Terms

| Term | Meaning |
|---|---|
| Leaf | One string value or one object key of the launch's arguments |
| Read | What a leaf names that a stage may read: an existing path, a write target, a registry record, a pin, a model, another job, a hash, a remote URL |
| Grant | Why a read is open (§3.4) |
| Verdict | `open`, or `restricted` with reasons |
| Custody record | `<job>/custody.json` and the inputs it was judged on (§5) |
| Effective custody | The record's verdict after its append-only log has tightened it (§5.3) |
| Admitted | A value an export may carry. The boundary mints it, and only after the predicate allowed it (§7) |

## 3. The launch judge

`custody::judge_launch(base, inputs, tenant, stores) -> Judgement` judges one
launch: a `Judgement` is its `Verdict`, with the grants and reads behind it and
each leaf's class (§3.3), which `custody::record::record_launch` records. It runs after the plan's last launch-time change and before anything
runs (§4.1). Its inputs and its verdict are recorded (§5).

### 3.1 The full argument set

`LaunchInputs` is a list of `(Origin, serde_json::Value)`. `Origin` is matched
without a wildcard arm everywhere, so a new source of arguments does not
compile until it is judged.

| Origin | What it carries |
|---|---|
| `RecipeArgs` | The recipe args |
| `Node{id}` | Each compiled node's args, plus its admission recipe and scope args (`CompiledPlan::launch_args`) |
| `Template{expansion, node}` | Each node of each map template, walked recursively if templates nest |
| `Marker{part}` (`args`, `source-args`, `handles`) | The recipe marker's resolved args, source args and resolved handles |
| `PlanSpec` | The PlanSpec of a `plan run` or GUI launch: each node and template node, at any depth |
| `HpoTrial{n}` | Each initial trial, with its overlay applied |
| `HpoChoice{dim, i}` | For each value of each choice dimension, the base args with that one choice applied (`hpo::apply_overlay`). A continuous dimension gives numbers |
| `HpoSpace` | The raw search-space JSON |
| `Overlay{name}` | Each launch overlay that reaches stage args (default needs, PBT base) |
| `LaunchOptions` | `--after` jobs, project, class, deadline, control-policy args; a trial job's experiment, arm and trial, and the trial's other jobs started before it (`run_facts.trial_jobs`), since every job of a trial is handed one scratch directory (`BLUT_TRIAL_DIR`) that no argument names: each is judged as a job, so one not Open makes the launch Restricted and an Open one is a grant a later revocation reaches it through. A resume of a trial job is judged with the trial's jobs as they are then |
| `Cluster` | A k8s launch: either the named recipe compiled locally in judge mode, or the file's text, its parsed JSON and `--args`; and the words of the settings its manifest carries. A slurm or ray launch: its launcher's text settings and Ray runtime environment (§4.4) |
| `Env{name}` | The value of each `env_pass` name of each command node, and of each name in the owner's `judged_env` list |
| `Config{path}` | The leaves of a config file a read names (§3.3) |
| `Spawn{seq}`, `Delta{node}`, `Resume{seq}` | Runtime additions (§4.2, §4.3) |

### 3.2 Bases

Relative text is resolved against every base a stage might resolve it
against:

- the launch's working directory (canonical);
- the job's own directory;
- the GUI workspace, for a GUI launch (the working directory of the CLI
  child);
- each node's own working directory:
  - a command node's `cwd`;
  - a DAG-file node's `cwd`;
  - a containment `cwd`;
  - an experiment script target's root;
- each leaf of any origin of the launch, a config's included, that resolves
  to an existing directory (a `root` beside a `sub`, or a `DATA_ROOT` in the
  environment beside a `sub` in the args, which a stage may join). When a
  config names a directory no base was, the judge starts over with it as a
  base, at most three times: a config that names another such directory in
  the fourth reading makes the launch Restricted (`bound`);
- for the leaves of a config file, the folder that file is in.

A leading `~` resolves against the launch's home. The stage environment is
the launch environment plus the run-facts variables every process of the
run is handed (`BLUT_JOB_ID`, `BLUT_JOB_DIR`, `BLUT_RUN_UID`,
`BLUT_TRIAL_DIR` and the rest of `RunFacts::env`), which win, as they do
when a stage starts. The launch, each node-start gate and a resume judge
with it: `$NAME` expands from it, and an `env_pass` or `judged_env` value is
the value it holds. A command node starts with less, and every leaf
inside it is read with what it starts with
(`custody::env::StageEnv::command`, as `commands::stage` builds it). A
command node is, by its shape:

- an object with a `shell` or an `argv`;
- a `node` or `node_gpu` stage's args (`NodeArgs`): any object with a
  string `id` and a string `code`. Its program is a `run` list, which is its
  argv, or a Python function, `call` (`module:function`), handed its
  `args`; the stage runs either with a command node's environment, so every
  leaf of such an object is read as a command node's, whichever it names.

It is a command node whatever its environment holds: one handed every
variable of the launch is still read as one. It starts with the
base variables of the launching process (`PATH`, `HOME`, `USER`, `LANG`,
`TMPDIR`; on Windows `SYSTEMROOT`, `COMSPEC` and `PATHEXT` too), its
`env_pass` names, its literal `env`, then the run-facts variables. A
variable of the launching process that the node is not handed is unset in
it (`cat i${TERM}cu` reads `icu` there, not `i<TERM>cu`).

Some values are not known when the judge runs. A reference to one is
unjudgeable, in a command node and in any other leaf:

- a variable the engine sets on a process after its own `env` and
  `env_pass` (`commands::stage::ENGINE_ENV`): the checkpoint slot's
  (`BLUT_CHECKPOINT_DIR`, `BLUT_RESUME`, `BLUT_RUN_ID`,
  `BLUT_ATTEMPT_ID`), the drain handoff's (`BLUT_DRAIN_FILE`,
  `BLUT_CHECKPOINT_STATUS`), a nested launch's (`BLUT_PARENT_LEASE`,
  `BLUT_PARENT_JOB`, `BLUT_PARENT_NODE`) and `CUDA_VISIBLE_DEVICES`;
- in a node stage's args, a variable the stage sets on its program
  (`commands::node::stage::NODE_ENV`: `PATH`, `VIRTUAL_ENV`, `PYTHONPATH`,
  `PYTHONDONTWRITEBYTECODE`, `PYTHONUNBUFFERED`, `BLUT_OPENS`,
  `BLUT_OUT_DIR`, `BLUT_SEED`, `BLUT_SMOKE`, `CUDA_VISIBLE_DEVICES`);
- a variable of the launching process whose value is not UTF-8: a stage
  that inherits it gets bytes no text spells, and a command node is not
  handed it at all. An `env_pass` entry that names one is unjudgeable as
  well, since it hands a stage a value the judge cannot read.

A run-facts variable keeps its value: the engine sets it last. The record keeps
the names of these variables and a digest of their values, never the
values themselves, and the inputs keep an `Env` value only as its digest
(§5.2).

Under Open custody, the executor refuses to start a stage process in a working
directory that is not one of these bases.

### 3.3 Classifying a leaf

Numbers, booleans and null are inert. Every string value and every object key
is a leaf, and every form of a leaf must pass, but for the engine-owned
fields below. The forms are:

- the leaf as written;
- the leaf percent-decoded, when it holds `%XX`;
- the leaf JSON-unescaped, when it holds a backslash escape;
- the leaf with `\` read as `/`, when it holds `\`;
- the leaf shell-unquoted (POSIX quotes and backslashes), when it holds a
  quote or a backslash, and always for the `shell` and `argv` fields of a
  command node. An unbalanced quote in a shell script makes it unjudgeable;
  anywhere else the open quote runs to the end of the leaf (what a shell
  that reads line by line runs before it fails);
- the leaf with `$NAME` and `${NAME}` expanded from the environment its
  reader starts with (§3.2: the stage environment, or a command node's
  own). An unset variable expands to empty (in a shell script, and in any
  leaf of a command node, it is unjudgeable, below); one whose value is not
  known (§3.2) makes the leaf unjudgeable. Any other `$` form
  (`$(`, a backquote, `${NAME:-x}`) makes the leaf unjudgeable. A URL a form names that an expansion put environment text
  into is recorded as `sha256:<hex>` of its text, so no environment value
  reaches the record (§5.2);
- the leaf with a leading `~` or `~user` expanded.

Forms compose: each reading applies to every form, a form another
reading produced included, until no reading adds one, so text an
expansion, the shell or a JSON escape produced is read in every form too
(`$P` holding `…/%69cu` is percent-decoded, `%6'9'cu` and `\u002569cu`
read `icu`). A leaf has at most 16 forms, which together hold at most 16
times its bytes plus 1 MiB: a value that names variables is read again, and
one that names itself many times over (`A` holding `$A` 64 times) grows that
many times at each reading. Past either, the leaf is past the bound
(`bound`), before the form that passes it is built.

A **shell script** is a command node's `shell` field, and each entry of an
`argv` (or of a node stage's `run`) that runs a shell: one of whose words
names, by its file name, a
shell (`sh`, `bash`, `dash`, `zsh`, `ksh`, `mksh`, `ash`, `yash`, `fish`,
`csh`, `tcsh`, `rbash`, `posh`, `pdksh`, `oksh`, `loksh`, `busybox`,
`elvish`, `nu`, `xonsh`, `pwsh`, `powershell`, `cmd`, `cmd.exe`) or a
program that runs a command line it is given, or splits and expands one
(`ssh`, `mosh`, `rsh`, `su`, `sudo`, `doas`, `runuser`, `sg`, `machinectl`,
`watch`, `flock`, `env` (`env -S`), `script`, `sbatch` (`--wrap`), `bsub`,
`qsub`, `tmux`, `screen`, `byobu`, `nix-shell` (`--run`), `parallel`,
`npx`, `npm`, `devbox`, `watchexec`, `entr`, `nodemon`); and any `argv`
entry that holds a command list a program could hand to a shell (a `;`,
`&`, `|`, line break, backquote or `$(`: `sbatch --wrap 'cd x; cat y'`).
Any other `argv` entry is exec'd as it is: it is shell-unquoted, and may
hold shell operators, but the script rules (the unbalanced quote and the
script grammar below) do not apply to it.

**The script grammar.** A shell script is judged only when every form of it
parses into a narrow grammar (`custody::shell::script`). The grammar is an
allowlist: whatever it does not name is outside it, and a script with
anything outside it is unjudgeable. It holds:

- commands separated by `;`, `&`, `&&`, `||`, `|`, `|&` and line breaks,
  each a list of words and redirections: `>`, `>>`, `<`, `>|`, `<>`, `&>`
  and `&>>`, with a descriptor before them or not, then a target word; and
  `>&N`, `<&N` and `>&-`;
- words made of unquoted characters, `'…'`, `"…"` (holding only `$NAME`,
  `${NAME}` and the escapes ``\$ \` \" \\``), a backslash-escaped character,
  and `$NAME` or `${NAME}`;
- leading `NAME=word` and `NAME+=word` assignments, and `export` of
  `NAME=word` or `NAME`, for a `NAME` the shell does not read itself (`IFS`,
  `HOME`, `PWD`, `OLDPWD`, `CDPATH`, `ENV`, `SHELLOPTS`, `GLOBIGNORE`,
  `POSIXLY_CORRECT`, `PS4`, `PROMPT_COMMAND`, `FPATH`, `HISTFILE`,
  zsh's `ZDOTDIR`, `NULLCMD` and `READNULLCMD`, `PSModulePath`,
  `SSH_CLIENT` and `SSH2_CLIENT`, and every
  `BASH…`, `ZSH…`, `XDG_…`, `XONSH…`, `NU_…` and `POWERSHELL…`, which
  other shells read their startup files by);
- the reserved words `!`, `time` (with `-p`, `--` or both after it, and
  no other flag), `if`, `then`, `else`, `elif`, `while`, `until` and `do`
  before a command, `fi` and `done` alone, and `set` with
  the flags `e`, `u`, `x`, `v`, `f` and `C` and `-o` of `errexit`,
  `nounset`, `pipefail`, `xtrace`, `verbose`, `noclobber` or `noglob` only
  (`set -euo pipefail`).

Outside it, among others:

- an unquoted glob (`*`, `?`, `[`, `]`), brace (`{a,b}`), parenthesis (a
  subshell, a function), `~`, `#`, or `!` inside a word (`!`, `[`, `]`,
  `[[` and `]]` alone are words: `[ -e go ]`); a backquote, `$(`
  and any other `$` form; a here-document or here-string; process
  substitution; `;;`;
- `cd`, `pushd`, `popd`, `chdir`, `source`, `eval`, `exec`, `command` and
  `builtin` anywhere in the script, in any quoting (`c'd'`, `"c"d`, `\cd`),
  since any word may be a command to a program that hands it to a shell;
- as a command, `.` and each builtin that binds a variable, runs code or
  changes the shell (`declare`, `typeset`, `local`, `readonly`, `read`,
  `mapfile`, `readarray`, `getopts`, `let`, `unset`, `alias`, `unalias`,
  `for`, `select`, `case`, `function`, `coproc`, `trap`, `shopt`,
  `enable`, `hash`, `fc` and `history`, which re-run a command edited, and
  `compgen` and `complete`, which run a command or a function they are
  given: `compgen -C`, `-F`),
  `printf -v`, `wait` with a flag cluster that holds `p` (`wait -fp`), and
  `export` with a flag;
- a word that binds a name it computes: a `$NAME` before its first `=`
  (`env $N=…`, `declare "$N=…"`);
- after a program that hands its arguments to a shell (those that make an
  `argv` a script, above), any later word that is one of those commands,
  or later words whose text, read as a script from any word on where the
  shell's command may begin, falls outside the grammar
  (`ssh h cd /x \; cat y`, `watch . f`, `ssh h printf -v "$N" x`), and more
  than 128 such words;
- any `$` at all, anywhere in the script, when any command of it runs a
  runner that may run its command with an environment other than its own:
  text reaches that runner through its words, a pipe (`echo '…$X' | env
  -i sh`) or a file (`echo '…$X' > s; sudo sh s`), so none of it is read
  with the environment the judge knows. Such a runner resets it (`sudo`,
  `su`, `doas`, `runuser`, `setpriv`, `env -i`, `env -u NAME`, `env -`),
  runs the command elsewhere (`ssh`, a batch submitter or `srun`, `tmux`
  and `screen`, whose server has its own, a container or namespace
  launcher: `docker`, `podman`, `kubectl`, `systemd-run`, `chroot`,
  `unshare`, `nsenter`, …), or runs a startup file, hook or `$SHELL` first
  (`zsh`, `fish`, `nix-shell`, `conda`, `direnv`, `bash -l`, `sh -i`, `bash
  --rcfile f`, `flock f -c`). The list is an allowlist of what keeps the
  environment, read exactly (`custody::shell::replaces_env`); anything
  else fails closed:
  - a POSIX shell (`sh`, `bash`, `dash`, `ash`, `ksh`, …) whose flags before
    its first operand are only `set`'s (`-euxvfC`, `-o` of those `set -o`
    takes), `-c`, `-s`, `--norc`, `--noprofile` or `--posix`;
  - `env` whose flags are only `-0`, `-v`, `--null`, `--debug`,
    `--list-signal-handling`, `--block-signal`, `--default-signal`,
    `--ignore-signal` (as GNU env spells them: an abbreviation such as
    `--ignore-env` or `--unse=X` is not read, and `-S` in any spelling may
    hold `-i`; `-a -sh` makes a login shell, `-C` moves the base) and `--`,
    then assignments of names the shell does not read itself (`env
    BASH_ENV=f bash` runs `f` first);
  - `flock` running a command (not `-c`, which runs `$SHELL`), `watch`
    (`sh -c`), and `busybox sh`.

  A runner that is not the command's first word is read with that
  environment only when the command runs it through wrappers that keep it,
  each read exactly (`env`, `nice`, `nohup`, `timeout` and `flock` as
  above: `nice -n 5 sh -c …`, `timeout 5 env sh -c …`); one any other
  program runs (`docker run i sh -c …`, `stdbuf -oL sh -c …`) may be handed
  any environment (`custody::shell::runs_through_wrappers`). A leaf that
  holds a `$` is unjudgeable too when a reading of it the environment
  filled runs such a runner (`$RUN 'cat $X'`, `RUN` being `sudo sh -c`).
  This refuses a script that only mixes such a runner with a `$` it reads
  itself (`cat $OUT && ssh h ls`), and `env -S '… ${X}'`, over-refusals
  the allowlist accepts.

A script is read once per text and depth, and at most 4 MiB of text in all,
nested readings included; past that it is outside the grammar.

A command that runs a script may not set a variable the shell reads itself
(those above) through its `env` or `env_pass` (`"env": {"BASH_ENV": …}`).
A script is judged only when every such name in the environment its
command starts with (§3.2) is a base variable that has the launching
process's own value. These names run code or change the shell before the
script:

- bash sources `$BASH_ENV` and imports each `BASH_FUNC_name%%` as a
  function, and so does `/bin/sh` where it is bash;
- bash takes `SHELLOPTS` and `BASHOPTS` (`xtrace` runs `$PS4`'s
  substitutions, `extdebug` a debugger file);
- zsh reads `$HOME/.zshenv`, and fish reads
  `$HOME/.config/fish/config.fish`;
- Debian's bash sources `~/.bashrc` when `SSH_CLIENT` or `SSH2_CLIENT` is
  set, even for a non-interactive `bash -c` (its `SSH_SOURCE_BASHRC`
  build).

A DAG file that a command node hands to `blut run` takes its base
variables from that node's environment. A `HOME` the outer node sets
therefore makes every script in the file unjudgeable. A variable of the
launching process that a command node is not handed never reaches it
(§3.2), whatever its name, and a program that is not a shell may be handed
one.

Each quoted part of a word is read as a script of its own as well, since a
program may hand it to a shell (`sh -c 'cd x'`), four levels deep at most.
An `argv` that runs a shell is read whole as well, each entry one quoted
word, so a name bound in one entry and read in another is seen
(`env D=… sh -c 'cat $D'`).

**A script's variables.** A `$NAME` or `${NAME}` a script reads, at any
depth of quoting, must be one the environment its command node starts with
holds (§3.2), must not be one the shell sets itself (`$_`, `$REPLY`,
`$OPTARG`, `$MAPFILE`, `$PWD`, `$OLDPWD`, every `BASH…`, …), and must not
be spelled anywhere in the launch's inputs other than as a reference: not
in an assignment, not as a binder's word (`for D in`, `read D`, `env D=…`
in another `argv` entry), not as a key of a node's `env`. The script's
value is then not the environment's. An `env_pass` entry may name it: it
passes the environment's value. The same holds for a `$NAME` or `${NAME}`
in any other leaf of a command node (an `argv` entry exec'd as it is, a
key or value beside it): the program it is handed to may expand it itself
(`env -S`, `os.path.expandvars`), with the node's environment, so the
judge cannot know it reads the value the judge expands.

**Spans.** In each form the judge finds every span that names something:

1. **Handles.** A handle is `dataset://`, `model://`, `model-path://`,
   `run://` or `experiment://` (the run scheme before 0.4, which the engine
   still resolves), at any offset and in any case. These come from one
   table, `custody::HANDLE_SCHEMES`.
   - The registry's name index decides where the name ends: the longest
     registered name wins.
   - A handle resolves in the launch tenant. `dataset_registry::resolve_uri`
     re-derives restriction from the record's current metadata and never
     trusts a stored clinical bit.
   - A handle that resolves to nothing is Restricted (`unknown-handle`).
2. **Remote URLs.** Any other `scheme://` is a remote URL. It ends before
   white space, a control character, or a character a URL does not hold
   unencoded or a stage may split on (a quote, a backquote, `<`, `>`, `\`,
   `^`, a brace, `|`, `,`, `;` or a parenthesis), and in a shell script
   before `&` too, so it never covers a path glued after it
   (`https://h/a.csv,/srv/x`). It is open only when an owner-declared open
   URL prefix is a byte prefix of the text from the scheme on (scheme and
   host compared without case).
   - `file:` in any spelling (`file:/p`, `file://localhost/p`, `file:///p`)
     is a path, not a URL.
   - `file://` with any other host is unjudgeable.
3. **Identifiers.**
   - Every 25-character window shaped as a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`),
     at any offset, is a run read.
   - Every other run shaped as the start of a job id through its minutes at
     least (`YYYYMMDD-HHMM`, 13 to 24 characters), at any offset, is a read
     of each job the job store holds that it begins. When it begins none,
     it is inert. The CLI resolves a job prefix no shorter
     (`jobs::is_job_id_prefix`: `blut logs`, `blut runs`, `blut cancel`,
     `blut queue`), so every prefix it resolves is a read here.
   - Every 64-character window of a hex run 64 or more characters long is a
     hash read.
   - A hex run of 12 to 63 characters is a read of each hash that one of its
     12-character windows begins and that the lineage index, the dataset
     registry or the model registry knows, or that an artifact sidecar in
     the job directories holds (`<job>/stages/*/output.metadata.json`,
     `lineage::sidecar_hashes_under`). When it begins none, it is inert,
     so a git SHA is inert. The CLI resolves a hash prefix no shorter
     (`lineage::HASH_PREFIX_MIN`: `blut artifact inspect`), and it resolves
     one against those sidecars, a running job's included, whose artifacts
     no index holds yet; so the judge asks them too, once per judgement and
     reading at most `DIR_SCAN_BOUND` directory entries. Past that bound,
     or when a `stages` folder or a sidecar that exists cannot be read or
     parsed (one being written, or one unreadable now that a stage could
     read later), the stores are unreadable (`store`, §3.6): only what is
     absent is skipped. A sidecar is written whole (a temporary file
     beside it, synced and renamed over it), so a reader never finds part
     of one.
4. **Filesystem walks.** The filesystem, not a delimiter grammar, decides
   where a path ends.
   - **Starts.**
     - Every `/` starts a walk from `/`; repeated slashes collapse. A `/`
       inside a name (`out/`, `data/dev/x`) starts a guess, which reads only
       what lies two names or more below the root and nothing it cannot
       resolve. A `/` right after a glued short flag (`-d/data`, `-xvf/x`)
       is not inside a name: its walk is from `/`.
     - A `~` at the start of a word (after white space, `=`, `:`, `(`, `[`,
       `{`, `,` or a quote, or right after a glued short flag: `-i~/x`)
       walks from that home.
     - A relative walk starts from every base: at the start of the leaf,
       after any character that is not a letter, a digit or `.`, and right
       after a glued short flag (`-i`).
   - **Matching.** At each step the walk matches each entry of the current
     directory that is a prefix of the remaining text and ends where a name
     may end: at the end of the text, at `/`, or before a character outside
     `[A-Za-z0-9_.-]`. Each match is its own branch, so both `a` and `a b`
     are followed.
   - **Dots.** `./` stays in place. `../` is taken twice: once to the
     canonical parent (what the kernel does), once lexically (what
     `os.path.normpath` does). A `.` or `..` alone names its directory
     (`.`, `--data=.`, `'..'`), unless it follows a closing mark of the
     word it ends (`)`, `]`, `}`, `!`, `?` or a closing quote, as in
     `start).`): then it is trailing punctuation (item 6).
   - **Symlinks.** A symlink is followed to its canonical target. The walk is
     unresolvable if it hits:
     - a loop;
     - a permission error (a directory that may be searched but not listed
       included), an I/O error or a stale handle;
     - a target under `/proc`, `/dev/fd` or `/dev`. `/dev/shm` is not one
       of these: it is the POSIX shared-memory tmpfs, of ordinary files,
       and a host that keeps its work in RAM declares its open root there.
       A symlink there is followed to its target like any other.
   - **Results.** A walk that ends on an entry is an *existing read* of it,
     and so is an entry the text leaves again by `/..`. A walk that stops
     inside a directory `A` with text left over is an *absent span*
     `(A, rest)`; the rest runs to the end of the word. A relative walk that
     matched nothing is an absent span only when its word goes on past a
     `/`; otherwise its word is a token (item 6). A dangling symlink is an
     absent span at its target.
   - **Prefixes.** At an absent span, and at a token (item 6) under each
     base, each entry of `A` is an existing read when it is a strict prefix
     of the rest's first name (a path glued to more text), or when that name
     begins it up to a character other than a letter or a digit (a path cut
     short at a delimiter: `tuh`, `--subject tuh` and `--corpus=tuh` read
     `tuh_eeg`, as `./tuh` does).
   - **Large directories.** A directory of up to 65,536 entries is listed
     once and cached; one that answers to a name in another case is matched
     without case. The judge asks it for its names in another case: each
     name with its ASCII letters flipped (`Ärzte` asked as `ÄRZTE`), which
     every filesystem that matches without case folds, and with each letter
     of any script whose other case is one character that leads back to it
     flipped (`äRZTE`, `Σ001` asked as `σ001`; the dotless `ı`, the long `ſ`,
     the Kelvin sign and the final `ς` are kept). Any probe that finds an
     entry the listing does not hold decides that the directory matches
     without case; while none has, the next name is asked, up to eight
     probes. Larger directories are probed with `lstat` on each candidate
     prefix instead, and have no prefix reads.
5. **Registry names.** These are record reads wherever they occur in the
   leaf, matched without case at word boundaries, multi-word names included
   (`Ward 7 ICU`), and from the value of a glued short flag
   (`-iWard 7 ICU`). One function, `custody::record_spellings`, lists them,
   and `Authorities::names_in` must find each:
   - each record's name, and its name before `@`;
   - its id (a UUID, which the hex rule of item 3 does not catch);
   - each source id it declares (`sources[*].id` in its metadata);
   - the base name of its path.
6. **Tokens.** The leaf is split into words on white space, after
   shell-unquoting. Leading `(["'` and trailing `)]"',.;:!?` are stripped from
   each word. Each word is looked up under every base, and an entry that
   exists is an existing read: the relative walks of item 4 begin at every
   word. A word that names nothing under a base still asks the stores
   about the path it would name there (`Authorities::write_target`): when
   they hold restricted data at, inside or around it (a record they
   refuse, a job directory that is not Open) or cannot be read, the leaf
   is restricted with their reason, as a write target there would be;
   when they answer only that the path is not open, the word is inert.
   It has the prefix reads of item 4 under each base all the same.
   The stores, not the disk, decide what a relative name reaches: a
   folder a restricted record was registered in names it after the
   folder is gone. A word that ends in `?` (after its other trailing
   punctuation) is a glob to a stage that globs it: each entry it matches,
   in a base or in the directory a path reached (`../open/ic?`), is an
   existing read (`ic?`, `i??` and `???` read `icu`), in any field; a
   directory that cannot be listed in full, and `.?` (which matches `..`),
   are unresolvable. An entry whose name is not UTF-8 is an entry: a glob
   matches it counting each invalid byte, or each invalid sequence, as one
   character, and a name a stage may add a suffix to reaches it as it
   reaches any other (R1.1). A question in prose that matches
   nothing (`is it ready?`) names nothing.
7. **Config files.** An existing read named `.json`, `.yaml`, `.yml` or
   `.toml`, by the name the leaf spells it with (a symlink's name) or else by
   its target's, is parsed in that format. Its leaves are judged as origin
   `Config{path}`, with its own folder added as a base, two levels deep; a
   config named at a third level is past the bound (`bound`), and so is one
   larger than 1 MiB. A config that is not a regular file (a FIFO, a socket,
   a device), cannot be read or does not parse is unjudgeable; a directory
   so named is read as a directory. Its reads are the launch's reads; its
   leaves are not recorded as leaves (§5.2). A record the engine keeps
   directly in the job's own directory (`launch.json`, `plan.json`,
   `hpo.json`, `provenance.json`, `custody.json`, `custody-inputs.json`,
   `trial.json`, `k8s-plan.json`: `custody::judge::ENGINE_RECORDS`) is not
   parsed when the judge found it by a guess at its name, not by a leaf
   that names it as a config: it holds what the launch already says, and a
   token of the plan (its `launch` key) reads `launch.json` there by its
   prefix once the job has started. Every other config in the job's
   directory is parsed: a node's output that a later node reads, a config
   a token guesses that is no such record, and a record a leaf names
   (`…/launch.json`).
   A `.toml` config that is a BLUT DAG file (it lowers to a plan as
   `blut run FILE.toml` lowers it, `commands::dag_file`) is judged with the
   DAG schema (`custody::config_files::dag_view`): each `[[node]]`'s `sh` is
   a shell script and its `run` an argv, read with the command environment
   the node runs with (`[defaults]`'s `env` and `env_pass` with the node's
   own added, its `env` winning), as the plan's command nodes are, and its
   engine-owned fields (below) are dropped. A DAG
   file a command node names (`blut run inner.toml` in its `shell`) is run
   by a process with that node's environment, so its nodes' environments
   are built from the outer node's, not the launch's
   (`custody::StageEnv::nested`): a name the outer node does not hold is
   unset in them, and a reference to it unjudgeable; the run-facts
   variables, which the inner run sets anew, are unknown. A reason
   in such a file points at `/node/<i>/shell` or `/node/<i>/argv`. Any other
   config is judged as data: shell text in it under any key (a CI file's
   `run:`) is a leaf like any other, which its operators and redirections
   leave unjudgeable: a launch that names such a file is Restricted, an
   over-refusal the allowlist accepts.

**Engine-owned fields.** A field the engine reads itself and hands no
command, as argv, environment or file, restricts nothing: no reason is
raised for it, it is no read or grant of the launch, it grows no base,
names no config to parse and spells no variable name. Its leaves (its
value's whole subtree, keys included) are still judged in every form, to
decide only what the record keeps (§5.2): a leaf whose every form names
nothing and finds no reason is a token (one word) or text; any other, one
that names a path, a run, a hash or a record, withheld or open, or that
cannot be judged, is class `engine`, which no export shows (§7.2: it
leaves as `withheld`, and its text is no run token). Without this a node
id that happens to spell an existing name beside a base (`id = "local"`
in a node working in `/usr` read `/usr/local`) withheld every launch of
the DAG. Which fields they are is decided by the stage the engine hands
the value to and the shape it reads it with, never by a key name alone
(`custody::engine_fields`):

| Where | Engine-owned members |
|---|---|
| A plan node's own args (origins `Node`, `Template`, `Spawn`, `Delta`, `Resume`) whose registered stage the engine recorded with the value is `command` or `command_gpu`, and that parse as a command node's args (`CommandSpec`, which refuses unknown keys) | `node_id` (the node's cache key, its systemd unit's name, the failure report of `blut run`) and `effect` |
| Each node of a PlanSpec (origin `PlanSpec`, when the value parses as one), and of each map template in it at any depth | `needs`, `launch`, `cache`, `retry` and `timeout` (admission and scheduling metadata), and, when its `stage` is `command` or `command_gpu`, its `args` as above |
| Each `[[node]]` of the launch's own BLUT DAG file (item 7): the config its PlanSpec's `name` reads back, the only DAG file the judge knows the engine reads | `id`, `after`, `needs`, `launch`, `cache`, `timeout`, `retry` and `effect`; and `[defaults]`' `needs`, `timeout` and `retry`. `dag_view` drops them before the file is judged |

The stage comes from the compiled plan, never from the value: each plan
node's own args carry it in the launch's argument set
(`LaunchInputs::stages`), in its record (`stage` on the input entry, §5.2)
and in a node-start gate (`gate_staged_node`), so a rejudge, a resume and
a gate read the value as the launch did. A value with no recorded stage
(a record written before it, a remote node another host asked this one
to run, admission and scope args) is judged leaf by leaf.

Everything else stays a leaf. A `node_id` is judged like any other text in
args of any other stage (a node stage's `id` and `args` reach its
program), in the recipe args and every other origin, in a config a command
reads (one shaped like a command node's args included), and in an object
that is not a command node's args (an unknown key). A DAG file that any
other leaf names (any program's argv, `blut run FILE.toml` included, a
shell script, an `env` value, an input, a config) keeps its ids, edges and
scheduling keys as leaves: that program reads them as it likes. The judge
cannot tell `blut run`'s own operand from a program's
(`blut run -- python f.py FILE.toml`), nor blut from any program so named,
so a nested `blut run` of a DAG whose ids name something is over-refused. A stage name is judged: it reaches the command as
`BLUT_STAGE_NAME`. So is a `label`, which views and exports show. And the
same text wherever a command does read it is judged there: a node whose
id is `ward7` and whose argv is `ls ward7`, `env` holds `D = "ward7"`, or
`inputs` names `../ward7` is withheld by that argv, `env` or input, never
by its id.

**Coverage.** Every `/` and `\` of the form must lie inside one of:

- an open existing read;
- an open handle or URL span;
- an open write target (§3.4).

A span that is not open covers nothing. A `/` or `\` that no open span
covers makes the leaf Restricted with the reason of a span around it, or
`unjudgeable` when none is. An existing read must be open wherever it lies;
a write target that is not open is a reason only through what it leaves
uncovered, unless it names something withheld (§3.4), since every base has
its own absent spans for the same text.

Every word must be one of these, where the bytes a span claims (a path, a
URL, a handle, an id, a name) count as letters:

- a token: it begins with a letter, a digit, `_`, `.`, `$NAME`, `${NAME}` or
  `%XX` and goes on with those and `+`, `-`, `/` and `\`, and with a `'`
  between two letters or digits (`[A-Za-z0-9_][A-Za-z0-9_.+-]*` and more);
- a flag (`-x`, `--name`), or dashes alone (`-`, `--`, `---`);
- a flag with a value (`--name=V`, `-xV`, `@V`, `key=V`, `key:V`), whose value
  is judged as a word;
- a list `a,b,c` or a call `name(a,b)` of words (HPO's
  `loguniform(1e-5,1e-2)`);
- in a `shell` or `argv` field, a shell operator, or a redirection and its
  target;
- any of these with leading `([{"'` and trailing `)]}"',.;:!?` stripped,
  but for a `?` in a shell script, right after a span (`/srv/open/ic?`), or
  followed by more than trailing punctuation in its white-space word (an
  item of a list or a call, `ic?,notes.txt`), which is a glob.

Anything else makes the leaf unjudgeable. That includes:

- a glob outside a span;
- a quote inside a word, `+` alone, `%s` and other code (`'a'+'b'`);
- a control character in the leaf as written, but for a tab and a line
  break (a line feed, or a carriage return right before one), which
  separate words as a space does: each word is judged, so prose and a
  multi-line script are read. A carriage return anywhere else is one (a
  shell keeps it in the word, and a terminal hides the text before it), as
  are NUL, an escape, a vertical tab and DEL. In a form a decoding
  produced (the JSON escape `\r`, `%0B`), white space separates words and
  any other control character is unjudgeable: the JSON reading of a
  Windows path (`C:\runs\raw`) holds carriage returns, and a walk, not
  where a word ends, decides what a path names. In a shell script a
  carriage return is unjudgeable even before a line feed: raw, it is
  outside the script grammar, since a shell reads it as part of the word
  before it; escaped, its backslash lies in no open span;
- in a shell script, anything outside the script grammar (`eval`,
  `source`, `.`, `declare $N=…`, `printf -v "$N"`), and a variable it may
  not read: one the stage environment does not hold, one the shell sets
  itself, or one the launch names other than by reference (`D=…`,
  `export D`, `env D=… sh -c '…$D'`, a node's `env`). The script grammar
  and a script's variables are above.

**Markers.** One classifier, `custody::markers`, is shared with the registry.
A marker makes the launch Restricted. It runs over every object of every
origin, each HPO choice shape included. Keys are matched trimmed, in any case. Marked means any of:

- `restricted` or `clinical` set to anything but `false` (`null` included: it
  cannot say "not restricted", as registry metadata has always read it);
- a `classification`, `data_class`, `security_class` or `access_class` of
  `restricted`, `clinical` or `phi` (trimmed, any case), or of a value that is
  not a word (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`): a number, a boolean, an object,
  text with a space. A list is judged entry by entry, and `null` is no class;
- a `tenant` that is restricted, does not parse or is not a string (`null`
  included).

**What is recorded.** Each leaf is recorded by its JSON pointer into
`custody-inputs.json` (§5.2), an object key at its member's pointer followed
by `~key` (no pointer token ends so, since a `~` in one is escaped), with
one class:

- `token`: a single word that names nothing;
- `text`: several words that name nothing;
- `reads`: the reads it names.

### 3.4 When a read is open

**An existing read of a path `P`** is open when a positive grant covers it and
nothing negative lies near it.

The grants:

- **Record grant.** `P` is the canonical path of a record the predicate allows
  (§6.4), or lies inside an allowed directory record. For a file record, the
  live file must hold the record's bytes: either its stat identity (device,
  inode, size, mtime) matches the registry's stat cache, or its SHA-256 is
  recomputed and matches. Otherwise the read is unjudgeable (`drifted`).
  The cache holds an identity only when blut saw the file keep it while it
  hashed the bytes registered: a file rewritten after it was hashed, or
  bytes hashed elsewhere, are hashed again at the read.
- **Open-root grant.** `P` is at or inside an owner-declared open root,
  compared canonically. The built-in open roots are `/usr`, `/bin`, `/sbin`,
  `/lib`, `/lib64` and `/nix/store`. The folder a blut binary runs from is
  not one: it differs between the CLI and blut-web, and may be a download
  folder or `/tmp`. The owner declares blut's install prefix with
  `blut export open-root add`.
- **Job grant.** `P` is in the job's own directory (`self`), or in the
  directory of a job whose effective custody is Open.

The negative checks, all of which must hold:

- No registry record the predicate refuses lies at, inside or around `P`. This
  is the registry's whole-and-holding rule: an open file beside a clinical
  folder stays open, but the folder that holds both does not.
- `P` is not in, and does not hold, the directory of a job that is not Open
  (its own job aside). It is not at or around the jobs root or the data
  directory, unless every job directory inside is its own or Open.
- When `P` is a directory, every symlink inside it is judged as a read of its
  target. At most 65,536 entries are scanned; past that the read is
  unjudgeable (`bound`).

**An absent span `(A, rest)`** is a write target. It is open when all of these
hold:

- `A` is in the job's own directory (`A/rest` is in it, when the job's
  directory does not exist yet), in an open root, or in an allowed
  directory record;
- `rest` is one or more plain names: separated by `/`, none `.` or `..`,
  none beginning with `-` or `~`, each made of letters, digits,
  `_ . + , ^ # ~ -`, `%XX` escapes and `$NAME` or `${NAME}` (whose other
  forms are judged too). No glob, quote, space, control character, shell
  operator, `=`, `:` or `@`;
- no withheld record path (deleted but still registered ones included) and no
  directory of a job that is not Open is named by `A/rest` at a component
  boundary. The registry's path trie decides this.

Otherwise the span is not open and covers nothing (§3.3). An answer that
says only that the target is not open (`unknown-path`, `unresolvable`,
`unjudgeable`) is no reason by itself. Any other answer is: the trie
finding a withheld record or a job that is not Open at, inside or around
`A/rest` (`restricted-record`, `withheld-job`), and a store the judge cannot
read (`store`), even when another base's open span covers the same text.

The other reads:

| Read | Open when |
|---|---|
| Run `j` | `j` is its own job or is effectively Open (§6.2). An unknown job is unjudgeable |
| Hash | The hash is content-open (§6.3) |
| Record or pin | The record is allowed (§6.4). A record whose bytes are restricted, or that holds restricted bytes, is Restricted |
| Model | Registered only under open tenants, and its bytes are content-open |
| URL | A declared prefix covers it: the same scheme and host (any case), and the prefix's path segments, compared decoded, begin the URL's. A URL with a `.` or `..` segment (raw or percent-encoded), an encoded slash, an empty segment, a user part or a backslash lies under no prefix, and no prefix may hold one, a query or a fragment |

### 3.5 The verdict

A launch is **Open** when all of these hold:

- its tenant is open;
- no marker is set;
- every read in every form of every leaf of every origin is open;
- nothing is unjudgeable;
- the judge stayed within its bounds.

Otherwise it is **Restricted**, with reasons. Each reason is
`{code, origin, pointer}`, where `code` is one of:

- `marker`
- `tenant`
- `restricted-record`
- `withheld-job`
- `unknown-path`
- `unknown-hash`
- `unknown-job`
- `unknown-handle`
- `unknown-remote`
- `drifted`
- `unresolvable`
- `unjudgeable`
- `bound`
- `store`

Reasons are kept for local diagnosis only.

Every launch prints its verdict on stderr:

- `custody: open`, or
- `custody: restricted (<first three reasons>; blut export why <job>)`.

### 3.6 Bounds and failures

The judge's bounds:

- 16 MiB of string bytes;
- 65,536 leaves;
- 65,536 candidate spans;
- nesting depth 256;
- 16 forms per leaf, together 16 times its bytes plus 1 MiB;
- a deadline of 30 s.

Past any bound the launch is Restricted (`bound`). A store the judge cannot
read makes the launch Restricted (`store`).

## 4. Where it runs

### 4.1 At launch

**Who judges.** Every path that mints a job:

- through `prepare_compiled_plan_launch`:
  - `recipe run`, `plan run`, `cookbook run`;
  - `exp trial run`, `exp try`, `study run`;
  - `recipe partition backfill` and scheduled launches;
  - the experiment driver's trials and preflight smoke, which pass preset job
    ids through the same launch;
- `hpo run`;
- k8s launches;
- `plan resume` (§4.3).

The exec bridge and the GUI also reach this path. `POST /api/jobs` reaches
`recipe run`, and `POST /api/plan/run` reaches `plan run`, both with
`--require-open`.

**When.** After the plan's last launch-time change (default needs,
training-I/O admission) and before anything runs. The job id may be chosen
earlier, but the job directory records nothing until the judgement exists.
The record names the restriction epoch read **before** the judgement, so a
restriction that commits while the judge runs is newer than the record
says.

**What is written.** `custody::record_launch` is the only writer of
`custody.json`, `custody-inputs.json`, the `tenant` marker and the `custody`
word. Before it returns, it also writes the record's rows into the lineage
index (§5.6), so the sweep finds the job while it runs (§9). The `tenant`
marker is written before those rows: a sweep that finds the job in the index
finds its tenant too, and never revokes an Open launch for a marker not yet
written.
`run_record::start_run` takes the `CustodyReceipt` that `record_launch`
returns, so no run start is recorded without a custody record. If any of
these writes fails, the launch is refused.

Once the record is in the index, an Open launch whose restriction epoch
moved since its judgement (a restriction that committed while it was judged
or while it waited for the scheduler lock) is judged again, and one no
longer Open is revoked (`Revoked{epoch}`) before anything of it runs. A
revocation the log cannot record refuses the launch.

**Refusals before the record.** A launch that is not Open is refused before
any of its records is written, and nothing runs, when either:

- it was given `--require-open` (the exec bridge and the GUI give it); or
- its launcher runs the whole plan off the box (slurm, ray, k8s, cloud:
  `custody::gate::require_placeable`).

**Refusals at the record.** A launch let through for either reason only
because it was Open is asked again once it is recorded: one no longer Open
(revoked there, or by a sweep meanwhile) is refused, a `--require-open` one
with exit 77, and nothing more of it is written or runs (`k8s` creates
nothing in the cluster). A launch that asked for neither runs on, Restricted.

A k8s named recipe is compiled locally in judge mode. If that compile fails,
the launch is Restricted, so it is refused.

### 4.2 At runtime

- **Spawn admission.** `executor::spawn::inject_spawn` judges each sub-plan
  (HPO TPE, PBT and surrogate suggestions; map shards) with the record's bases
  before it injects it, with the environment values its command nodes are
  handed (their `env_pass` names and the owner's `judged_env` list, from the
  stage environment as it is now); a `judged_env` list it cannot read
  tightens the job. It writes the sub-plan to
  `custody-inputs.d/spawn-N.json`, environment values as digests. Under Open custody, a sub-plan that is not
  Open **tightens** the job: the log gets `Tightened{spawn}`, and the job runs
  on under Restricted custody. From then on it has no off-box dispatch and no
  remote cache, and exports withhold it.
- **Node-start gate.** Under Open custody the executor checks each node as
  its task begins and again just before each attempt starts: after the cache
  lookup, the pause gate, a host's hold, admission and any retry's wait, any
  of which can last hours. Each time:
  - the restriction epoch (the dataset and model registries', each with its
    generation, compared whole, §5.5) is read before the node is judged.
    When it moved since the job was last judged, everything judged so far
    is judged again (launch options, the HPO space, marker and environment
    values included, not only node args). When it moved while the node was
    judged, it is all judged again, so what was judged commits only at one
    epoch (a registry that keeps moving leaves the job unjudgeable). Spawn
    admission and the record (§4.1) settle the same way;
  - every string leaf of the node's args must be judged, by digest;
  - any leaf that was not judged is judged now as a `Delta`, because the DAG
    optimizer and training-I/O admission may rewrite args;
  - the environment values the node is handed (its `env_pass` names and the
    owner's `judged_env` list, from the stage environment as it is now,
    §3.2) are judged with its args, and recorded in a `Delta` when new;
  - the node's reads are re-judged against the filesystem and the registries
    as they are now.

  A delta or a re-judgement that is not Open tightens the job the same way
  (`Tightened{node}`). A cookbook node (`node`, `node_gpu`) whose args
  leave out an argument its declaration gives a default (the code
  snapshot's `blut-cookbook.toml`, or an arm's recorded declaration) is
  handed that default on its command line; neither source is a launch
  input, so the stage puts the defaults it fills in through this gate before
  its command starts. A stage another host sent here under the class it was
  given (a cloud worker's) has no record here to tighten: a default not Open
  by this host's stores refuses it, as its args would (§4.3). Each tightening (and a restricted resume) runs a
  quick sweep (§9), so the jobs that rest on the tightened one are re-judged
  and the sidecars hold them until they are. A node placed on an SSH host or a peer whose job
  tightened while it waited is placed again, and so stays on this machine;
  the request an SSH host gets carries the custody and record digest as they
  are just before it is sent. Under a launcher that runs the plan off the box
  (slurm, ray: a stage placed here submits itself to the cluster), a node of
  a job no longer Open is not run: it fails, as the last check before each
  attempt starts.
- **Right before bytes leave.** The node-start gate runs once per attempt,
  and a send can come long after it: a `--launcher p2p` stage waits for a
  busy peer up to its deadline, and a cloud stage's upload follows a queue.
  So every point where a job's bytes leave this machine asks the job's
  custody again right before it sends
  (`RunCustody::check_before_leaving`): the restriction epoch is read, and
  when it moved everything judged so far is judged again, as the
  node-start gate does. A job no longer Open is revoked (`Revoked{epoch}`)
  and nothing is sent. `is_open` alone reads only the job's log, which has
  no word of a registry change no sweep has reached. The points:
  - placement off the box (`NodeEnv::may_leave_box`) and
    `connector_store`'s put (`StageContext::may_leave_box`);
  - the mesh adapter: before it publishes the input, at each turn of its
    wait for a peer, and right before each grant and offer. The request
    carries the job's custody (`ExecutionRequest::leave_check`); the input
    is granted only to the peer it is offered to, served only while the
    custody still lets it leave (asked again at each read), and revoked when
    that peer refuses it or the dispatch ends;
  - the cloud submitter, before the input upload and before the enqueue;
    the legacy coordinator, after it waits for a peer's gate;
  - the remote cache write-through and the optional replication of a
    speculative node's output (§10);
  - `recipe run --launcher k8s`, right before `kubectl create` and before
    each status read of the follower (§4.4);
  - a running node that runs off the box, every two seconds while it runs:
    one a launcher that runs the plan off the box sends there (slurm, ray,
    cloud), and one placed off the box whatever the plan's launcher (by an
    adapter on a mesh peer or a cloud queue, or on an SSH host) (§4.3,
    §4.4).

  An adapter that refuses to send for this answers a custody refusal
  (`EXECUTION_CUSTODY`): the node is placed again, as a node whose job
  tightened before it started is, and runs here (under a launcher that runs
  the plan off the box it fails). A second refusal fails the node.
- **A tightening the log cannot record.** The log is the only durable carrier
  of a tightening: every reader off the process (exports, sidecars, another
  job's cache lookup) sees the job Open without it. When a `Tightened`,
  `Revoked` or `Resumed` line cannot be appended, the run is cancelled and
  what was about to run under it (the spawn, the node, the resume) does
  not.
- **Working directory.** Under Open custody, a stage process may start only in
  one of the record's bases (§3.2).
- **No record.** A run whose launcher gave no record (a library caller of
  `execute_plan`) is Restricted for every dispatch and uses no remote cache
  tier. No caller can declare a class in place of a record.

### 4.3 Resume and remote nodes

- **Resume.** `plan resume` judges the resumed plan with the resuming
  process's bases into `custody-inputs.d/resume-N.json`, and appends
  `Resumed{verdict}`. With it, everything the job recorded
  (`custody-inputs.json` and every runtime addition, §5.2) is judged again,
  with the resume's bases and with the record's, its environment values by
  name from the stage environment as it is now; a record whose inputs cannot
  be read resumes Restricted. An environment value is recorded only as its
  digest, so one the stage environment no longer holds with that digest
  (unset or changed since) cannot be judged again, and the resume is
  Restricted (`drifted`, naming the variable). The resume's verdict is the
  stricter of these, the effective custody the stricter of it and the
  record's, and the resumed run's gates start from all of it (§4.2): when
  the registry moves, they judge what the job recorded with the record's
  bases too, as the resume did. A job without a v2 record stays
  withheld (§12).
- **Remote nodes.** `node-exec` and SSH workers receive the submitting
  job's record digest and effective custody. They refuse anything that is
  not Open, or that names no record. Each writes `custody.remote.json`, which
  points at the origin's record. A peer's own exports withhold that work,
  because the peer cannot judge the origin's registry. The origin judged
  the node by its own stores; a path or variable open there may name what is
  restricted on the worker. So an SSH host and a P2P mesh worker also judge
  the node by their own stores before it runs
  (`custody::gate::judge_remote_node`): its args, with origin `Node{id}` and
  its stage recorded as the args' stage, so a command node's engine-owned
  fields name nothing there as they name nothing in a launch (§3.3), and
  the values of the worker's own stage environment it is handed (its
  `env_pass` names and the worker's `judged_env` list), resolved against the
  worker's bases: its own folder, the node's job directory there and the
  node's `cwd`, where a command node runs and reads relative paths (as a
  launch's own nodes are judged, §3.2). Anything not Open by the worker's
  stores is refused there (a mesh worker answers `stays-local`), and nothing
  of it runs. An SSH host keeps why in `node-exec-refused.json` in the
  node's job directory there (`<job_id>.n<node_idx>`), with the reasons,
  their leaves and the node's args, and answers the submitter with the
  reason codes and that directory's name only; `blut export why
  <job_id>.n<node_idx>` on the host prints the reasons, and such a directory
  is always withheld. A job the origin did not hold Open leaves nothing
  there. A checkout a node sends ahead of itself (`sync = "git"`,
  `node-exec --receive-tree`) is sent only as what its files hold (a clean
  checkout, no skip-worktree or assume-unchanged entry, no submodule, no
  symlink out of it, no `export-subst` or `export-ignore` path). Every
  path of its commit lies inside the checkout, which is judged Open by the
  submitter's stores as a whole-directory read (§3.4: withheld for a
  withheld record, a job not Open or a link to what is not Open inside it;
  each path is not judged as a read of its own, which would read a config
  file's text as names), asked again right before each send
  (`HostJudged`), and its path
  is judged by the host's as a place to write before anything is
  unpacked. Cloud workers receive
  the effective custody (the job's class at dispatch) and refuse anything
  that is not Open, and a `blut cloud worker` judges the job by its own
  stores the same way before it makes a stage directory: anything not Open
  there fails, and nothing of it runs or is uploaded. The legacy Task-frame
  mesh runner (`SharedCacheRunner`) judges each task the same way before it
  fetches its input. Each of them holds that judgement
  (`custody::gate::HostJudged`, which reads the restriction epoch before it
  judges) and asks it again right before the output leaves: the cloud
  worker before the upload, a mesh worker before it stores, grants and
  announces the output (its grant is served only while the work is still
  Open here, asked at each read), the Task-frame runner before it publishes,
  and an SSH host as the node's events go back (at most a second apart,
  and right before each event that carries the stage's own text: a
  failure, a retry's error, a prune's reason, a checkpoint's detail, a
  pause's reason, a step's update) and before its output does. The
  submitter watches such a node too: while a node placed on a mesh peer, a
  cloud queue or an SSH host runs, its job's custody is asked every two
  seconds, and once it may not leave the node is cancelled there (the
  adapter cancels its job, the SSH run is stopped), given 30 seconds, and
  fails, withdrawn, whatever the plan's launcher. When the epoch moved since, the work is judged
  again; one no longer Open is stopped, and its output stays on the worker
  (`EXECUTION_WITHHELD`, not retryable). A stage's failure goes back off
  the host too, and its text can quote what the stage read: an SSH host, a
  mesh worker, the Task-frame runner and a cloud worker ask the same
  judgement before a failure goes back, and one no longer Open is answered
  with the withheld refusal alone, none of the failure's text. A runner's
  output is granted to the dispatching peer only by the runner that stores
  it, with its check; the node adds no grant of its own for a task's
  result. Carrying the record
  digest to them needs a field on `ExecutionRequest` and `CloudJob`, so they
  write no `custody.remote.json` yet. A worker's stage directory is not a job directory: no export reads
  it, and it is removed when the stage ends.

### 4.4 Cluster launchers

A slurm, ray or k8s launch runs the whole plan off the box, so it is
refused unless Open (§4.1). What each launcher hands the cluster besides
the plan is held to the same rule: what it hands is judged with the launch,
or withheld.

- **Slurm environment.** `srun` and `sbatch` forward the submitting
  process's whole environment by default (`--export=ALL`): to the
  controller, which keeps a batch job's, to the node daemons, and to every
  task. A job is handed `PATH`, `HOME` and the variables its caller hands
  `Launcher::wrap_env` (or `SlurmLauncher::submit_async_env`), by name, on
  the command line: `--export=PATH,HOME,<names>`, where an inherited
  `SLURM_EXPORT_ENV` or `SBATCH_EXPORT` cannot override it. A job step of
  a multi-task batch job is handed the same names and its rendezvous
  (`MASTER_ADDR`, `MASTER_PORT`). Slurm adds its own `SLURM_*` variables of
  the submitting process; nothing turns those off but `--export=NONE`,
  which hands no `PATH`. An `--export` in the launcher's `extra`, and a
  name `--export` cannot carry (anything but letters, digits and `_`), are
  refused. A variable set on the `srun` process but not handed is not
  exported: `launcher_for(...).wrap(unit, inner)` hands the job `PATH` and
  `HOME` only.
- **Slurm working directory.** By default a Slurm job starts in the working
  directory of the process that submits it, which is no base the launch was
  judged with (a trainer submits from its own folder), and its path goes
  to the controller. A job starts in the BLUT job's directory it is handed
  (`BLUT_JOB_DIR`, absolute), else in the `HOME` it is handed, named with
  `--chdir`; a `--chdir` of `extra` is the caller's and is honoured, in any
  spelling Slurm takes (`--chdir=DIR`, `--chdir DIR`, `-DDIR`, `-D DIR`;
  the last one given wins). A batch job's default log, `slurm-<id>.out`
  (or the `--output` / `-o` of `extra`), is written there.
- **Slurm settings.** `BLUT_SLURM_PARTITION`, `BLUT_SLURM_MEM` and
  `BLUT_SLURM_TIME` go to the controller as text, and are judged with the
  launch (`Cluster`, `config::launcher::cluster_launch_inputs`). Numbers
  are inert.
- **Ray runtime environment.** `ray job submit` forwards no variable of the
  submitting process; a Ray job gets its runtime environment
  (`BLUT_RAY_RUNTIME_ENV`, `--runtime-env-json`). Ray zips and uploads
  what its `working_dir`, `py_modules` and `java_jars` name, and sets its
  `env_vars` in the job. It must be a JSON object whose upload entries are
  absolute paths or URIs (`config::launcher::check_ray_runtime_env`): Ray
  resolves a relative one against the directory the stage submits from,
  which the judge never saw. Anything else is refused before anything
  runs, by the launch's env check and by the launcher. The parsed object is
  judged with the launch (`Cluster`): an upload path is a read that must
  be Open, an `env_vars` value text that must be, a URI a remote URL an
  owner-declared prefix must cover.
- **K8s manifest.** A recipe file is shipped as `plan.<ext>` in a plan
  named `plan-<job>`: its own name, which no judge reads, never leaves. A
  named recipe's name is the cookbook image's too and is sent. The text of
  the settings the manifest carries is judged with the launch, as words
  (`ClusterSettings::manifest_words`): the image, the command and a store
  folder in the pod split at `/` (their segments name a registry, a
  repository or a pod folder, nothing here); the configured namespace and
  the store Secret's name. An image digest (`@sha256:` and 64 lowercase hex
  digits) is the registry's address of the image and is left out. An
  `s3://` store is judged whole, as a remote URL: it is Open only under an
  owner-declared open URL prefix (`blut export open-root add --url`).
- **K8s after submission.** The plan is created only while the job may
  leave (`check_before_leaving`, §4.2: a sweep may revoke it, or a registry
  change no sweep has reached restrict it, between its record and `kubectl
  create`). The follower asks the same before each status read, and
  deletes the plan (its Job and pods go with it) as soon as the job may not
  leave, tightened, revoked or restricted in the registry; the job ends
  `cancelled`.
- **Slurm, Ray and cloud after submission.** A node of a Slurm or Ray
  launch runs here and submits itself to the cluster; a node of a cloud
  launch is placed on the queue by the cloud adapter. While either runs,
  the executor asks every two seconds whether its job may still leave
  (`check_before_leaving`); once it may not, the node is told to stop (its
  cancel token: the stage stops its cluster job, the adapter cancels the
  queue job), given 30 seconds, and the node fails, not to be retried. A Slurm job of the node (named
  `StageContext::slurm_job_name`) is then cancelled with `scancel`. A Ray
  job is stopped only by the stage itself (§14).
- **Where the job goes is not judged.** `RAY_ADDRESS`, the Slurm
  controller, the kubectl context and binary, like `BLUT_CLOUD_QUEUE` and an
  SSH host's name, select the destination and are not sent as data.

What is still open (§14): a k8s plan whose follower is gone runs on after
its job is revoked; nothing in the sweep deletes it. A withdrawn Ray node's
job runs on unless its stage stops it.

## 5. Records

### 5.1 `<job>/custody.json` (immutable)

The file is created with `O_EXCL`, mode 0400, before the run starts. The job
directory is held to mode 0700: only the owner reads a job's custody files.

```json
{"schema":"blut.custody/v2","judge":1,"resolver":1,"job_id":"…","tenant":"research/dev",
 "minted_unix":0,"verdict":"open","reasons":[],
 "base":{"cwd":"/abs","home":"/abs","workspace":null,"node_cwds":["/abs"],
         "env_names":["…"],"env_digest":"…","host_id":"…"},
 "inputs_digest":"<sha256 of custody-inputs.json>",
 "grants":[{"record":{"id":"…","sha256":"…"}},{"root":"/abs"},{"url":"https://…"},
           {"job":"…"},{"hash":{"h":"…","via_job":"…"}},"self"],
 "reads":[{"kind":"path","value":"/canonical","stat":{"dev":0,"ino":0,"size":0,"mtime_ns":0}},
          {"kind":"write","value":"/canonical-ancestor","rest":"out/x"},
          {"kind":"record","value":"<id>"},{"kind":"run","value":"…"},
          {"kind":"hash","value":"…"},{"kind":"model","value":"…"},{"kind":"url","value":"…"}],
 "restriction_epoch":0}
```

A reason is `{"code":"unknown-path","origin":{"source":"node","id":"3"},
"pointer":"/data"}`. A reader refuses a record whose verdict is `open` with
reasons, or `restricted` without.

### 5.2 `<job>/custody-inputs.json` and `<job>/custody-inputs.d/`

This file holds the canonical full argument set with origins, plus each leaf's
class (§3.3), keyed by JSON pointer:
`{"schema":"blut.custody-inputs/v2","job_id":"…","inputs":[{"origin":…,"value":…}],
"leaves":{"/<entry index><pointer>":{"class":"token"}}}`. An entry that is a
plan node's own args also holds `"stage"`, the registered stage the engine
compiled it to (§3.3, "Engine-owned fields"); a leaf class is `token`,
`text`, `reads` or `engine`. It is written as
canonical JSON (every object's keys sorted, no whitespace), created once,
mode 0400, before `custody.json`. It is content-addressed: its digest, the
SHA-256 of its bytes, is `inputs_digest`, and a reader refuses inputs that do
not hash to it.

**Environment values are never stored.** An `Env` value is as often as not a
secret (an API token handed to a stage by `env_pass`). Its entry holds
`"value":null` and `"digest"`, the SHA-256 of the value's canonical JSON,
which a node-start gate compares a value against. What the judge found in it
stays as its leaves' classes: paths, records, runs, hashes and models are not
secrets. A URL one of its leaves names may carry a credential, so it is kept
as `sha256:<hex>` of its text, in the leaf's class and among the record's
reads; so is a URL any leaf names through a `$NAME` expansion (§3.3), as the
judge records it. No prefix can match it again: at export, and in a rejudge's
revalidation, it is clean while the record holds a URL grant, each of which
must still be declared (§6.2). A runtime addition carries no grants, so a
hashed URL in one is not clean.

Runtime additions are separate immutable files of the same shape, environment
values stored as above, under `custody-inputs.d/` (mode 0700), numbered from
1, each created once, mode 0400:

- `spawn-N.json`;
- `delta-N.json`;
- `resume-N.json`.

Together they make a job's custody re-judgeable when the judge changes, and
they are where an export reads an Open run's arguments from (§7.2).

### 5.3 `<job>/custody.log.jsonl` and effective custody

The log is append-only. Its entries:

| Entry | Written by |
|---|---|
| `Tightened{cause, reasons}` (cause: `spawn{seq}` or `node{node}`) | The spawn gate and the node-start gate |
| `Revoked{epoch, reasons}` | The sweep (§9), and a launch whose restriction epoch moved before its record was in the index (§4.1) |
| `Resumed{seq, verdict, reasons}` | `plan resume` |
| `Rejudged{verdict, judge, by, covers, reasons}` | The owner, with `blut export rejudge` only. `covers` is how many log entries it judged (the log's length when it read it) |
| `Attested{note, by}` | The owner, with `blut export attest` only, local CLI only, never the web |

Each entry also carries `at_unix`. A log line that does not parse fails the
whole log, and its reader treats the job as Restricted. So does a line whose
verdict and reasons disagree, as a record's may not: a `Tightened` or
`Revoked` without reasons, a restricted `Resumed` or `Rejudged` without
reasons, an open one with reasons.

`effective(record, log)` starts from the record's verdict. Any `Tightened`,
`Revoked` or `Resumed{restricted}` makes it Restricted.

Only an owner act may loosen it, and only in these cases:

- `Attested` may open a job that has no v2 record (legacy). It may also open
  a v2 record whose reasons are all `unknown-*`, `unjudgeable` or `bound`.
- `Rejudged{open}` reruns the current judge over the persisted inputs and
  bases, every runtime addition after them included. It may loosen:
  - reasons of those kinds;
  - `Tightened` and `Revoked` entries whose cause no longer holds, provided
    every read involved still has the stat identity recorded at launch.

Neither ever loosens `marker`, `tenant`, `restricted-record` or
`withheld-job`, nor `drifted`, `unresolvable` or `store`, nor a tightening
that gives no reasons (what it could not name may be any of those). So a
`Rejudged{open}` clears the tightenings before it only when every reason the
record and the log hold so far is given and of a loosenable kind, and an
`Attested` never undoes a tightening. A `Rejudged{open}` clears only the
tightenings among the first `covers` entries of the log: a tightening a
runtime gate appended while the rejudge judged stands, wherever it lands
relative to the `Rejudged` line. A `Rejudged` line without `covers` (written
before it existed) does not parse, so its job reads Restricted until the
owner rejudges it again. Whether a cause still holds, and whether
every read keeps its stat identity, is checked by `blut export rejudge` before
it writes the entry: every read the record and the runtime additions name is
revalidated (§6.2), and a runtime addition that cannot be read refuses the
rejudge. The command does not rerun the launch judge yet (the record keeps an
environment value only as its digest, so a leaf that expanded one cannot be
re-derived): it runs a records-only judge that re-derives nothing. That judge
cannot tell a cause is gone, so it keeps the record's reasons and those of
every tightening the last `Rejudged{open}` did not cover, and holds a record below the
judge floor Restricted: it never loosens.

**The judge floor.** `MIN_ACCEPTED_JUDGE` lives in `blut_types::trust`, so the
sidecars hold to it as the engine does, and `effective` applies it. A v2
record written by an older judge is Restricted until a `Rejudged` entry by an
accepted judge follows it; the latest `Rejudged` entry's judge stands, and an
`Attested` does not lift the floor.

### 5.4 The `custody` word marker

The one-word `custody` file now holds `v2`. `DataClass::from_marker` reads
any word other than `public` or `internal` as Restricted. So a tool that
still reads the word sees every v2 job as Restricted and stays silent.
Current readers ignore the word and read `custody.json`.

The sidecars published as 0.4.0-alpha.1 do not read the word, and they are
not silent (R2.10). blut-notify 0.4.0-alpha.1 classes a job's status lines
by its `tenant` marker and a line's own `data_class` alone
(`tailer.rs` `read_tenant`), and a ledger line by its `tenant` and
`data_class` fields (`ledger::ledger_custody`); blut-track 0.4.0-alpha.1
classes a run by its tenant (`Custody::of_tenant`). Each relays a job of an
open tenant whatever its `custody.json` says. No change to what a v2 job
writes can silence them without silencing the current readers too (every
line marked `restricted`) or changing the `tenant` marker every reader
shares. So a 0.4.0-alpha.1 sidecar must not run against stores a current
`blut` writes: upgrade the sidecars with the engine, or stop them first.
Whether a later release breaks the old readers on purpose is owner decision
O15 (§13.2).

Status lines say it themselves (G16). The status writer
(`framework::status::spawn_status_writer_checked`, and `jobs::append_status`)
stamps every line it writes while the job's custody is not Open
(`effective` over its record and log; a record or log that cannot be read,
or no record, is not Open) with `"data_class":"restricted"`. It reads the
custody again at each lifecycle line, and at a step line once 500 ms have
passed, so a runtime tightening reaches the next line. A blut-notify
0.4.0-alpha.1 keeps such a line on the box; an Open job's lines carry no
stamp, and every current reader already withholds a job that is not Open.
Ledger lines (the experiment ledger's verdict and champion lines) carry no
such stamp: those still need the upgrade above (O15).

`sla.jsonl` keeps older readers silent the same way. `sla::judge_breaches`
writes every breach as `data_class: Restricted`, and marks one whose job the
predicate admits with `admitted: true`. blut-notify 0.4.0-alpha.1 acts on
`data_class` alone, so it keeps a breach without `admitted` on the box, and
it refuses a line with `admitted` whole (`SlaBreach` denies unknown fields).
Current readers require `admitted`.

### 5.5 Registry additions

These live in the dataset registry database. They are created with
`IF NOT EXISTS` and are additive.

- **`open_roots(kind 'path'|'url', value, note, added_at)`.** Managed with
  `blut export open-root add|rm|list`.
- **`judged_env(name)`.** The owner's list of inherited environment variables
  to judge as sources.
- **`blut_restriction_epoch(id = 1, epoch)` and `blut_registry_changes(epoch,
  tbl, row, sha256, path, name)`.** These are filled by triggers on insert,
  update and delete of `datasets`, `dataset_refs`, `open_roots` and
  `judged_env`: each write bumps the epoch and writes a change row (an update
  writes one for the old row and one for the new). The model registry has its
  own epoch and change tables, with the same triggers on `models`. Triggers
  are named `blut_epoch_v<N>_<table>_{ai,au,ad}`, so a changed body takes a
  new name. Triggers fire for every writer of the database, not only blut. A
  missing trigger, or one whose SQL is not this build's, makes the epoch
  unknown (`custody::schema::restriction_epoch` answers none), and the
  sidecars then hold (§9). A table rebuild drops the triggers on it, and a
  write made then is recorded nowhere: the next open for writing that finds
  a trigger missing or changed puts it back and rotates the store's
  generation, in one transaction, so the next sweep is full.
- **`blut_store_generation(id = 1, nonce)`.** A random nonce written when
  the epoch tables are created, in each registry, and again whenever a
  missing or changed trigger is put back. A store replaced in place by
  another database carries another nonce, and the sweep that sees it is
  full (§9).
- **The restriction epoch a judgement is held against**
  (`custody::gate::RestrictionEpoch`) is each store's part, compared whole:
  the dataset registry's epoch and generation, and the model registry's (or
  that the store does not exist). A write to either, a store replaced or
  created, moves it (§4.2), and what was judged before settles again. An
  epoch that cannot be read (a store whose epoch table or a trigger is
  missing, as an older binary or a table rebuild leaves it, or a read
  error) is unknown and never the same as any other, so nothing judged at
  it holds: a launch or a resume judged at one is Restricted (`store`), a
  running job's next send settles to unjudgeable and is revoked, and a
  remote host keeps the work (`blut export migrate` puts the triggers
  back). A record and a `Revoked` line name the stores' epochs summed (0
  when unknown), for people to read; that number is never compared.
- **`dataset_stat(sha256, dev, ino, size, mtime_ns)`.** The stat cache for
  file records (§3.4).

### 5.6 Lineage index

The index gains these tables:

- `custody_records(job_id, schema, judge, verdict, effective, tenant,
  record_digest, inputs_digest, epoch)`;
- `custody_reads(job_id, kind, value)`, indexed for prefix queries;
- `custody_grants(job_id, kind, value)`;
- `custody_inputs(job_id, texts, reads)`: every string of the job's custody
  inputs and runtime additions, and the reads its runtime additions name.
  Ingest and the prune write it from the job directory, so the name rule
  (§6.2 item 8), the arguments check (§6.2 item 1) and the runtime reads
  still read them once the directory is pruned.
- `custody_env(job_id, env)`: the names of the job's stage environment
  (`base.env_names`) and the names whose values a launch or runtime gate
  judged, written with `custody_inputs` in one transaction, so the
  environment rule (§6.2 item 7) holds once the directory is pruned. A job
  whose environment no writer mirrored (an index an older binary wrote) is
  withheld while the owner's `judged_env` list is not empty.
- `custody_pending(job_id)`: each job the mirror stopped holding Open (a
  sweep's revocation, a rejudge, an ingest of a log a runtime gate
  tightened), written in the same transaction as its `effective`, until a
  sweep has re-judged what rests on it (§9). A record new to the index that
  is not Open (a Restricted launch) is left pending too: a job directory
  that is not Open is new under the jobs root, and an Open job reading at
  or around the root reads it (§6.2 item 5, STATE-5).

One writer fills them, `custody::schema::mirror`, one transaction per record.
`record_launch` calls it before the run starts, so a running job is in them
(§4.1, §9); ingest and `blut lineage reindex` call it again from the job
directories, and the rows mirror `custody.json` after a job directory is
pruned. The index holds one record per job: a row with another record digest
is refused. A mirror never loosens (G13): a row that holds the job
restricted stays so, whatever `effective` the writer read, so an ingest or a
reindex that read the log before a sweep revoked the job cannot write its
stale Open over the revocation. Only the owner's act opens it
(`blut export attest`, `blut export rejudge`, which set the word
themselves).

`blut queue prune-jobs` mirrors each job's custody before it removes the
directory (`custody::record::custody_before_prune`, G13): the record, the
custody inputs and environment names, and an `effective` that is Open only when the predicate
allows the job then, with its directory. Anything the predicate withholds it
for, the mirror holds restricted from then on (and pending, when it held it
Open). A directory without a record, or with one the index holds another of,
leaves the mirror restricted. A mirror it cannot write keeps the directory
(`unchecked`, `custody: …`). Before the mirror stops holding a job Open, the
prune makes the validation stale, so a prune that stops before its sweep
leaves every sidecar holding; it runs a quick sweep at its end, and also
whenever the index holds a job pending (§9).

The removal deletes the custody record first, so a directory part-removed
is withheld (the index mirrors a record the directory no longer holds) until
it is gone. Its marker says the run mirrored the custody first, and when the
job's `state` file was last written as that run read it; a run that resumes
the removal never mirrors the part-removed directory again and keeps that
mirror while `state` is unchanged or gone and what is left of the record
and the log does not say the job is not Open (a record beside its log by
their effective custody; a log alone by its last word, which only a rejudge
to Open opens again; one that cannot be read says so). Otherwise (a marker
that does not say so, an older binary's; a job that ran again in the
directory since; remains that tighten it) the mirror is held restricted,
mirroring a record left in the directory restricted when the index has
none.

- A read's `kind` is its kind (`path`, `write`, `record`, `run`, `hash`,
  `model`, `url`). A write target's value is its ancestor joined with the
  rest, so a prefix query finds it as a path.
- A grant's rows: `record` (the id) and `sha256` (its bytes) for a record
  grant; `root`; `url`; `job`; `hash` and `job` (its `via_job`) for a hash
  grant; `self`.

The old `run_reads` and `run_custody` tables are kept so an older binary still
opens the index, but nothing reads them.

### 5.7 `<data>/custody-validated.json`

The sweep (§9) writes this file last, by atomic rename. It holds:

- the epoch it validated of each store, by path, with the store's generation
  and the digest of its change rows up to that epoch (`epochs`), so the next
  sweep tells a store replaced in place, or restored from a backup, from the
  one it validated (§9);
- the stat fingerprint (device, inode, size, mtime) of each registry and
  model-registry database file and its `-wal`, by path (`files`); a file
  that did not exist, or was empty, is recorded as `null`, and must still
  not exist or be empty. An empty `-wal` holds no frames, so it reads as
  none: an open that writes nothing (a read-only open makes one, a
  read-write close removes it) leaves the validation fresh (R2.12);
- the Open jobs it covered, sorted (`jobs`): a sidecar admits only these;
- the time (`validated_unix`), under
  `"schema":"blut.custody-validated/v2+judge<N>"`, where `<N>` is the judge
  floor (`MIN_ACCEPTED_JUDGE`) it judged under. A file under any other
  schema is stale: one written before a binary raised the floor, a v1 file,
  and a `v2` one that names no floor. The sidecars hold every job then, and
  the next sweep is full, so a job resting on a record that fell below the
  floor is re-judged before any sidecar admits it (G15).

## 6. The allow predicate

### 6.1 The boundary

`ExportBoundary::open(&lineage, &Stores::from_env()?)` is built per command or
per request. It reads these once, read-only:

- the lineage index, with its custody tables;
- the dataset registry, with its open roots and stat cache;
- the model registry;
- the run ledger's tenants.

It reads each job's custody record lazily and checks it against the index
mirror's digest. Answers are memoized. A cycle withholds. Any store error
refuses the whole view with one fixed text, `export refused`; the details go
to local tracing only.

`allows(Subject)` is the predicate. The views do not use it as a bare bool:
they use `admit_*`, which returns an admitted value (§7).

A missing registry refuses every view whenever a custody record or an index
row names a record or a pin (D6). Otherwise the registry counts as empty.

### 6.2 Job

`allows(Job j)` holds when all of these hold:

1. **Record.** `custody.json` exists, from the job directory or the index
   mirror, with schema `blut.custody/v2` and judge at least
   `MIN_ACCEPTED_JUDGE`, or rejudged by such a judge (§5.3). Where both
   copies exist, their digests agree.
   `inputs_digest` matches the inputs file. When an index `runs.args_json`
   exists, it is one of the inputs. Once the directory is pruned, the
   index keeps the inputs' strings, not their values, so every string of
   the arguments (keys too) must be one the index's mirror of the inputs
   holds (`custody_inputs`): weaker than equality, but no string the
   launch did not judge leaves with them. Arguments that do not parse
   withhold the job (STATE-3).
2. **Effective.** `effective(record, log)` is Open.
3. **Tenant (J1).** The record's tenant, the `tenant` marker, the run
   ledger's `RunStarted` tenant and the index tenant all agree on one open
   label. A job minted from `TENANT_MARKER_CUTOVER` on must carry its tenant
   marker (D5).
4. **Grants revalidate against the stores as they are now.**
   - `record`: the record still exists, with the same SHA-256, and is allowed.
   - `root`, `url`: still declared.
   - `job{j2}`: `allows(Job j2)` holds.
   - `hash{h, via_job}`: `h` is still content-open, and `allows(Job via_job)`
     holds when it names a job (bytes of an allowed record or model are
     granted through none).
   - `self`: nothing more to check.
5. **The recorded reads stay clean.** No record the predicate refuses lies
   at, inside or around any recorded path read. No job directory that is not
   Open lies at or inside one. This is one merge walk over sorted paths. The
   reads the runtime additions name (`custody-inputs.d/`, or the index's
   `custody_inputs` once the directory is pruned) are held to the same; a
   runtime addition that cannot be read withholds the job, and so does a
   pruned job whose runtime additions the index never mirrored (an ingest
   that failed, a killed run pruned before one; G14, AL-P13). A runtime
   addition records no grants, so each path it read must also be covered now
   by a grant the launch judge would find (§3.4): the job's own directory or
   an Open job's, an allowed record at it or an allowed directory record
   around it, or an open root (a file record's bytes are not hashed again,
   as a launch's record grant's are not). A path read at runtime through an
   open root the owner has since removed withholds the job, as a launch's
   root grant does.
6. **Inputs (J6).** Every edge input the run recorded is content-open (§6.3),
   or is one of its own outputs: bytes it computed (an artifact row with
   `reused = 0`, or an edge it wrote). A cache-hit row of the bytes is not
   the job's own output, so the job is held to them as to any read
   (STATE-4); the same holds for a hash or model read.
7. **Environment.** No name of its stage environment (`base.env_names`) is
   on the owner's `judged_env` list unless a launch or runtime gate judged
   its value (an `env` input). Once the directory is pruned, the index's
   `custody_env` answers; none, while the list is not empty, withholds the
   job (STATE-3).
8. **Names (§3.3 item 5).** No record the predicate withholds now is
   spelled in its custody inputs (each string of the launch's inputs and
   runtime additions, keys too, as given and percent-decoded as in §9; the
   index's `custody_inputs` once the directory is pruned), by any of
   `custody::record_spellings`, matched as the launch judge matches them.
   Inputs that cannot be read withhold the job. A record withheld after the
   launch withholds the job at once, before any sweep (STATE-2); the
   sweep's name rule only finds the jobs to re-judge. The records are judged
   by every rule but this one (a memo of their own), as the sweep's name
   rule judged them: two jobs whose inputs spell each other's records (a
   base name every stage writes) are no cycle. A record withheld only
   because its own job's inputs spell a withheld name withholds a job that
   spells it once a sweep has revoked that job; the sweep reaches it (§9),
   and the sidecars hold meanwhile, since the registry write made the
   validation stale. Matching costs one pass of an automaton over each
   string, built once per boundary from every record's spellings.

An attested legacy job (§12) has no grants and no recorded reads. It still
needs 1 (in its legacy form, with no v2 record), 2, 3 and 6, and every output
it produced must pass the record and location rules of §6.3. It has no
custody inputs, so 7 and 8 do not apply.

### 6.3 Hash

A hash has two judgements.

**Content-open** (whether reading it taints the reader) holds when all of
these hold:

- one of the following is true:
  - **at least one computing producer** (an artifact row with `reused = 0`,
    or an edge writer) is an allowed job;
  - it has no producer, but it is the SHA-256 of an allowed record;
  - it has no producer, but it is a model registered only under open
    tenants;
- no registry record of its bytes is restricted whole;
- its file list is known (D2).

Its bytes are the hash itself, the SHA-256 of each of its files, and the
records at its artifact directories. A cache-hit row never makes bytes
content-open.

**Name-open** (`allows(Hash h)`) holds when all of these hold:

- it is content-open;
- **every** producer, cache hits included, is allowed;
- no binding of its bytes is restricted (D3);
- every model-registry tenant of it is open.

A hash that no authority knows is neither (D9 reversed).

**A file digest (AL-W4).** The SHA-256 a scan recorded of a file of one or
more artifacts (`artifact_digests`), and no producer's content id, is
judged by those artifacts: it is content-open only when every content id
holding it is name-open, and withheld with any one that is not. The bytes of
a withheld job's output, copied anywhere, are withheld with it. A registry
record or model of the same bytes is judged as well: when one exists, the
bytes are content-open only when one of them is open too.
`ExportBoundary::knows_hash` tells a hash some store knows (an artifact, an
edge, such a file, a record's or a binding's bytes, a model) from one none
does. An index that holds artifacts without a usable digest bridge (one only
an older binary wrote) cannot say which bytes their files hold, so it knows
every hash. With the bridge, an artifact whose file list is not known (never
recorded, or by an older scan) has file digests no store knows: while a job
that is not allowed holds such an artifact (as producer or from cache),
every hash counts as known. That is judged once per boundary, and only for
a hash no store names: one pass over `artifacts` looking each up in
`artifact_digests_known` by its key, then the verdict of each job holding
an unlisted artifact until one is withheld. A remote GUI's workspace answer is served with a file digest only when
the boundary allows it or no store knows it (a file made in the workspace),
and only the digest of the route's own `FileVersion` (`/answer/version`) is
asked that way; an object of its shape anywhere else is judged as written.

The registry part of these judgements works as follows:

- Restricted metadata makes a record restricted whole.
- The registry's whole-and-holding rule (`judge_bytes`) spreads that to:
  - records inside a whole-restricted record;
  - directory records at its path;
  - every record with the same bytes.
- **Location taint (X29).** A record that lies in the directory of a job
  that is not Open makes its bytes restricted whole. The exception: when an
  allowed record of the same bytes, outside every job directory, was
  registered earlier. A clinical copy of bytes that were already open
  reveals nothing.

### 6.4 Dataset record

`allows(Dataset r)` holds when all of these hold:

- its metadata classifies open under the one classifier: unmarked is open
  (O1), and unparseable is restricted;
- no record of its bytes is restricted;
- no binding of its bytes is restricted. A pin's restriction is re-derived
  from the tenant and the current metadata; the stored clinical bit is not
  trusted alone;
- no restricted record lies inside or around it (`restricted_near`);
- it is not in the directory of a job that is not Open, under any spelling
  the jobs root has had: the stores' own, given and canonical; each
  `paths::jobs_dir_spellings` names (`$BLUT_TRAIN_JOBS_DIR`,
  `$LAMU_TRAIN_JOBS_DIR`, `$BLUT_TRAIN_DATA_DIR/train-jobs`,
  `$LAMU_TRAIN_DATA_DIR/train-jobs`, and `blut/train-jobs` and the pre-0.4
  `lamu/train-jobs` under the data directory and `~/.local/share`), given
  and canonical; and any folder named `train-jobs` followed by a job id. A
  record registered before the jobs root moved still names its job
  (allowlist audit, 2026-12-24); a grant names only the stores' own root.
  A read at or around a spelling of the root reads the job directories in
  that spelling only;
- every content id holding its bytes is name-open.

A record withheld for what it is (its metadata, its bytes or a binding of
them, a withheld record around it, its job, where its bytes lie, an artifact
holding them) withholds every path inside it too. One withheld only for what
it holds (a withheld record inside it, restricted bytes inside it, lying
around the job directories) does not: an open file beside the restricted
record stays open. Whether a record covers its inside never depends on what
lies inside it, so the answer is the same in any order of asking.

### 6.5 Model, experiment and tenant

- `allows(Model{t, h})`: tenant `t` is open, the model registry holds `h`
  under exactly `t`, and `h` is name-open.
- `allows(Experiment{t})` and `allows(Tenant t)`: the tenant rule (§1).

### 6.6 Paths and text

Paths and text are never subjects.

A path leaves only as an admitted `Open<Path>`. That is either the path of an
allowed record (or a path inside an allowed directory record), a path in an
open root, or a path in an Open job's directory, and in every case the §3.4
negative checks must pass.

Text leaves only as §7 allows.

## 7. Emission

### 7.1 Admitted values

Every value that leaves the box has one of these types, from
`blut_types::cloud` and `blut::export::token`:

| Type | What it holds | Who makes it |
|---|---|---|
| `Open<K>` (K: `Job`, `Hash`, `Record`, `Model`, `Tenant`, `Experiment`, `Path`) | An id the predicate allowed | Only `ExportBoundary::admit_*`. No public constructor |
| `SidecarJob` | A job id | Only `JobCustody::of_record` (§9) |
| `Word` | A code literal or an enum variant | `word!("…")`, or `Word::of::<L: Literal>()`: a `const`, which no run-time text can become, leaked or not |
| `Label<V>` | Membership in a vocabulary: catalog stages, recipes and kinds, and a record's name, version, kind, modality and dtype, as an admitted row recorded them (`cloud::vocab::Recorded`); configured hosts, pools, sinks and providers; an Open run's recorded tokens. One word (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`, at most 64 bytes) with no id-shaped part, whatever the vocabulary holds | Vocabulary lookup |
| `Name<G>` | A name of an admitted subject that matches its grammar: experiment, arm, model pointer (`model://<name>@<alias>`), metric name, parameter key (O10), a licence's name and its source (`<record>/<source id>`). An engine export shows a name a user or a trainer chose (an experiment, arm, model, pointer, recipe, trial or metric) only when no spelling of a record the boundary withholds is found in it, as a word and without case (`ExportBoundary::admit_name`, `admit_experiment`; G1) | Grammar check, and the withheld spellings for a chosen name |
| `Measure<T>` | A number of one admitted row | `Admitted<R>::measure(fn(&R) -> T)` |
| `Agg<T>` | A count, sum, max or rank over admitted rows | `Agg::sum/count/max/rank(&[Admitted<R>], fn(&R) -> T)` |
| `Digest` | A hash over emitted content, or an admitted row's recorded fingerprint | `Digest::of(&impl Classified)`, or `Admitted<R: Fingerprinted>::digest()`, the one fingerprint the row's type declares |
| `Template` | Fixed text (`held`, `failed`, `refused`, `text`, `withheld`, ...) | A constant, `template!("…")` or `Template::of::<L: Literal>()` |

`Admitted<R>` is minted only by `ExportBoundary::admit(row)`, which admits a
row only when the boundary allows every subject its type names
(`Admissible::subjects`; a row about nothing is not admitted), so no caller
admits a withheld job's row under an open tenant. It mints through
`export::token`, a child module of `export::admit`, whose minting functions
only that parent reaches. `Admitted` itself is no class: classes are drawn
from it. `Agg::count` takes `fn(&R) -> bool` and `Agg::rank` a key
`fn(&R) -> K` and the row's index.

An `ExportLine` names its job by an admitted id only (`AdmittedJob`:
`Open<Job>` or `SidecarJob`), and only `ExportLine::of` makes one, from a
status line.
The grammar of metric names and parameter keys (`Ident`) is O10 with no
id-shaped part: no run of 8 or more digits, nor of 12 or more hex digits. No
class implements `Deserialize`.

`Measure`, `Agg` and `Digest` take function pointers, not closures. A summary
therefore cannot capture a value from outside the admitted rows.

Three mechanisms enforce these types:

- `#[derive(Classified)]` (crate `blut-export-derive`) refuses to compile a
  field without a class, and every serde attribute that routes a value
  through a function or type of its own (`with`, `serialize_with`, `getter`,
  `into`, `remote`). Every emitter is generic over `T: Classified`.
- In every build, release included, the `Gatekeeper` serializer fails on
  any scalar or string leaf that is not inside a class: every emitter checks
  the value before it serializes it.
- What visibility cannot hold across crates, the source guard holds to listed
  files (§15): `Admitted::admitted_by_the_boundary` is public in blut-types
  only because the engine is another crate.

The routes and commands that export enforce them too:

- **Web.**
  - Answers go through `CloudResponse::{json, html(Rendered), not_found,
    refused}`, which stamps them (`CloudStamp`).
  - Workspace answers carry `WorkspaceStamp`; static and tenant-free answers
    carry `NoTenantStamp`.
  - A middleware over the whole app turns any unstamped answer into 500
    `export refused`.
  - The router is built from one table, `blut_web::routes::ROUTES`, which a
    test holds equal to `export::surfaces::WEB_ROUTES`.
- **CLI.** The only printers of export commands are
  `json_out::emit_export<T: Classified>` and `print_cloud(Rendered)`.

### 7.2 The arguments of an Open run

`CloudArgs` is built from the run's custody inputs, leaf by leaf:

- **Numbers and booleans** become `Measure`s.
- **A token** (O11) leaves as `Label<RunVocab>`, unless it now matches, without
  case, one of these, checked against the stores as they are now:
  - the name, id, source id or base name of a record that is not allowed,
    found in the token as the launch judge finds registry names (§3.3 item
    5): at word boundaries, so `ward7_eeg`, `WARD7.v2` and `data/ward7` hold
    `ward7`, and `reward7` does not;
  - a job id.

  That check is a lookup, not parsing. A token that matches becomes
  `withheld`.

  No label is id-shaped (§7.1), so a token that could name a hash, a hex
  run of 12 characters or more (§3.3 item 3), is `withheld` whatever the
  stores hold, and so is a job id. A shorter hex token names no hash, at
  launch or here: no store is asked whether a hash begins with it, so it
  leaves as itself whatever restricted data the stores hold. Its answer
  would otherwise say whether some withheld hash begins with it, and an
  operator who can start an Open launch could read prefixes of withheld
  hashes off a trace, one token at a time (§15).
- **An object key** leaves as a parameter key (`Name<Ident>`), and only when
  the launch judge classed it a token (its leaf at `<member>~key`, §5.2). A
  key it found a read in, a key it classed as text, a key it did not class,
  a key that is no parameter key, and a key that matches what a token is
  withheld for are left out with their values (G7): the same text as a
  value would leave as `withheld` or `text`, never as itself.
- **Multi-word text** becomes the fixed word `text`.
- **A read** becomes the admitted `Open<…>`. A read that is content-open but
  not name-open (D3) becomes `withheld`.
- **An engine-owned field the judge classed `engine`** (it names something,
  §3.3) becomes `withheld`, and its text is no run token: only a leaf
  classed a token makes one.

A run whose index `runs.args_json` is none of its custody inputs is hidden
(§6.2, item 1): no view names its job, its arguments or a row drawn from it
(an artifact's stage, a card's run part, a trace step's run).

### 7.3 Text that never leaves

None of the following leaves the box:

- log tails and log lines (job logs, GUI runs);
- error text (failed stages, refusals);
- SLA summaries;
- the rule and reason text of queue holds, and any other project's name;
- experiment hypotheses and arm reasons;
- stored verdict sentences, which are rebuilt from typed fields;
- the amounts in budget refusals;
- plan node labels, output names, pids and supersede tags;
- multi-word argument text;
- the output of the CLI behind the exec bridge.

The local views keep all of it.

### 7.4 Aggregates

Aggregates are computed only over admitted rows (`Agg`). Nothing carries a
count, flag or total of withheld rows: no `partial`, `withheld_*`, `hidden_*`
or `legacy_used`. A queue position ranks a node among the nodes shown. A
pool's `used` counts the grants of shown jobs only (O6). Capacity is a host
fact, but it does not leave: a pool's capacity beside its `used` and a node
held for the pool, or a capacity or presence cap beside the use of the jobs
shown, counts the use of the jobs withheld (R2.7). The use a capacity or
presence hold reads does not leave either, since it sums every live lease.
No queue estimate leaves: a finish time is simulated over every
live job, and a duration is drawn from every past run of the workload.

### 7.5 Cards

A card (lineage card, web card, `exp card`) has one builder
(`export::cloud::card`). The builder uses admitted content only, and licences
only from allowed records; a licence's name or source its grammar does not
admit reads `text`. The card is hashed once, on the shape that is emitted, in
the local card's hash domain. It therefore verifies (`Card::verify`), and its
hash equals the local card's only when nothing was left out.

An `exp card` adds the experiment section: the arm, the seed, the scorecard
and suite as digests, and the verdicts whose champion the boundary admits,
each with its decision as a word. The scorecard is the newest one whose
producing jobs and checkpoint are admitted (§8).

`blut model show` is a local view: it shows `card_hash: None` when the card
is refused.

## 8. Surfaces

`blut::export::surfaces` classifies these, each as one class:

- every CLI command (`CLI_COMMANDS`);
- every web route (`WEB_ROUTES`) and every other sidecar route
  (`SIDECAR_ROUTES`);
- every program run by name (`PROGRAMS`);
- every off-box primitive (`EGRESS`).

The classes are:

| Class | Meaning |
|---|---|
| `Export(surface)` | It leaves the box |
| `Local` | A view for the box owner |
| `NoTenantData` | It shows no tenant data |
| `Workspace` | The GUI's workspace files; held, like `NoTenantData`, to reaching no store |
| `Custody` | A dispatch gated by effective custody |

Tests hold each table to the code in both directions. The `blut export`
commands are classified in `EXPORT_COMMANDS` until they exist, since the
`CLI_COMMANDS` check refuses a command that does not.

| Surface | Under the allowlist |
|---|---|
| CLI `lineage graph`, web `/api/lineage/graph/{hash}` | Nodes are admitted hashes. An edge is drawn only between two shown nodes. A withheld hop ends the walk, with no placeholder |
| CLI `lineage card`, web `/api/lineage/card/{hash}`, CLI `exp card` | One builder (§7.5) |
| CLI `lineage trace` | The chain of admitted artifacts, cut at the first withheld hop. Each run is admitted, and its args go out as `CloudArgs`. No sidecar paths. `matched` counts admitted matches only |
| Web `/api/lineage/diff/{a}/{b}` | Both runs admitted. Deltas over `CloudArgs`. Input hashes are the inputs of each run's edges whose input and output are both admitted, as the graph draws an edge; any other is left out, with no placeholder (§1) |
| CLI `dataset catalog search --cloud` | Admitted records, each with every field of its catalog entry, `clinical: false` included. Consumers and `produced_by` are admitted |
| Web `/api/models/{name}/{alias}` | `Model{tenant, hash}` for the pointer and for each history entry |
| Web `/api/exp*` (list, board, runs, curves, scorecard, verdicts) | See the experiment rules below |
| Web `/api/jobs` | Admitted jobs: id, state, last loss and step, drawn from no status line marked restricted (§9; `jobs::open_progress`, G2) |
| Web `/api/jobs/{id}/status`, `/events` (SSE) | An admitted job. Lines go out as `ExportLine` (§9). SSE admits the job again for each batch |
| Web `POST /api/jobs/{id}/cancel` | An admitted job. Fixed text |
| Web `POST /api/jobs` | Judged first with the CLI child's base, then run as `recipe run --require-open`. The CLI's judgement is the authority: the answer waits for its verdict (its `custody:` line or its exit, at most 45 s, past the judge's 30 s deadline). A refusal is 403 with fixed text; a CLI that has not said is 202 `judging`, never `started`. No CLI output is relayed |
| Web `/api/queue` (JSON and text) | Admitted jobs, with typed holds and ranks among shown nodes. `all=true` adds the last 20 finished jobs among the admitted ones: a withheld job takes no place in that window, so neither which admitted jobs it holds nor how many it holds counts one (`queue::snapshot_admitted`, EMIT-2). Pools show their name and `used` over shown jobs only, never their capacity (R2.7). The text frame is drawn from the cloud type |
| Web `/api/cost` | Rows of admitted jobs in open tenants. A row whose run id is not a job id is dropped. Totals and the forecast are `Agg` |
| Web `POST /api/plan/run` | Judged over the PlanSpec with the workspace as base, then run as `plan run --require-open` in the workspace. A PlanSpec with a key twice in one object has no one reading, and is refused (403) before anything is copied or started. 403 or 422 with fixed text; the answer waits for the CLI's verdict as `POST /api/jobs` does, and a dry run the CLI refuses (exit 77) is 403 too |
| Web `GET /api/plan/runs/{launch}` | `{launch, state, job: admitted or none, exit_code}`. No log tail. A withheld job answers 404 |
| Web `/api/host/presence` (`GET`, and a change's `POST`) | The Computer page (docs/GUI.md §8): `blut host presence show --json`, typed. To the launch token on a server no client on another machine can reach (a loopback bind without `--allow-remote-gui`) it is a local view instead (§11, O18): the whole typed view and a change's answer, free text and every GPU job included, marked `"local": true`, the stores not asked. Whether a server is one is decided once, at start-up, from its bind and the flag (`gui::remote_clients`), never from a request, and the controls served beside a GUI that other machines may use are never one; the controls alone (`--computer`) take no `--allow-remote-gui` and must not be put behind a proxy. Every other answer is the export below: on any other server (any other bind, `--allow-remote-gui`), to a store token on any server, and to a request with a proxy's header. A GPU job leaves only admitted, as an `Open` job with numbers drawn from its admitted row; a withheld one is left out, uncounted, and the CLI's host-wide count of frozen nodes never leaves. The host's own numbers (presence times, the override's, drain and grace limits, caps, a change's answer) are drawn from a row admitted for the `default` tenant the page's changes act in. States, release modes and sources are `Word`s; profile, trigger, class, node and cap names leave only as `Name<Ident>`, else not at all; free text (a `why`, the override's `by` and `reason`, a profile's summary) never, and a job's release fallback only as fixed text. Where the stores refuse, both are refused (503) before the CLI's answer is used or a change runs |
| Web `/api/host/outside` (`GET`) | The slot wrappers' outside jobs (docs/HOST_SCHEDULING.md, "Outside jobs"): command lines, folders and session names of this machine. A local view only (§11, O18): to the launch token on a server no client on another machine can reach, the list whole, marked `"local": true`. Every other answer, on any server, to a store token and to a request with a proxy's header, is one fixed refusal (404, `outside jobs are a local view of this machine's owner`), or the fixed refusal where the stores refuse; no outside job is read for it. They have no typed form: nothing of them leaves, and they are in no other view (they are not in the queue snapshot `/api/queue` reads) |
| Web workspace routes (`/api/plan/files`, `/file`, `/apply`, `/check`, `/star`, `/catalog`, `/api/comfy/import`) | `Workspace` (O9). Local without `--allow-remote-gui`, which only a loopback bind allows. With it, on any bind, each answer is judged: behind a TLS proxy on this machine the bind is loopback and every remote client arrives as a loopback peer, so the flag decides, not the bind (EMIT-1). Each answer is judged by the launch judge over the file, name and content, with the workspace as base, and is refused unless Open. The judged inputs are the request's query and JSON body (the file's name) and the answer, as JSON leaves; a string that holds a JSON document (a file's text) is judged as that document's leaves, and the route's own path is not judged. A JSON document anywhere in them with a key twice in one object has no one reading (the judge's parser keeps the last value, the answer's bytes hold the first too), so it refuses the answer (403). The SHA-256 the route computed of a file it answers with (a `FileVersion`'s `sha256`) is not a leaf, since no store knows a workspace file's digest (D9); it is asked of the stores alone, and refuses the answer when they withhold it for anything but being unknown (a clinical file's bytes copied into the workspace) |
| notify: status lines | `of_record` Open, judged after the job's lines are read. Lines go out as `ExportLine`. The job is a `SidecarJob`. An HTTP post follows no redirect (§9). A line held from an off-box sink while the validation is stale is owed to it, with every later line of its file, until a poll finds the validation fresh and judges each again; one held under a fresh validation is held for good. The same holds for SLA and ledger lines |
| notify: SLA breaches | `sla::judge_breaches` over the predicate marks the breach `admitted` (§5.4), then `of_record`. Typed `{rule, kind, job, observed, limit}`. The summary text stays local |
| notify: experiment ledger | The experiment's tenant is open. The event kind, and a trial's job only as a `SidecarJob`; a line naming a job that is not admitted is held. No name leaves: an arm, experiment or model is a name the user chose, and the sidecar cannot ask the registry whether it spells a withheld record (G1). A trial queued, approved or refused names no job while its trial's jobs may be withheld, so it is held: beside the trials started it would count those that ran on withheld data (G3). A verdict leaves only when every job behind it is admitted, as on the web: the eval job and trained run of each scorecard it names, every job of the trials of its seeds, and its champion only as a checkpoint its champion scorecards scored. What a verdict rests on is read from the whole ledger, and only from lines that are a kind this build knows at `blut.exp-ledger/v1`: any other line (a newer shape or schema, a later kind, a torn line) holds every verdict of the experiment it names, or of every experiment when it names none; a seed whose outcome says a job ran (anything but not admitted or refused) needs a recorded job of its trial; the verdict itself must be in the ledger read. A champion move needs such a verdict, and goes only between checkpoints it scored; an arm disposition that cites a verdict needs it too. Hashes never leave |
| track (MLflow, W&B, Trackio) | `of_record` Open, and the tenants agree, judged at each off-box call after what it sends was read; a refused call ends the run's poll without moving its cursor, and a job not Open sends nothing off the box, no names, numbers or metadata. Nothing drawn from a track record marked restricted, or from one without the mark, leaves (§9). Every metric name, parameter key and project leaves only once the engine admitted it (`blut export names`, G1; §9); with no verdict nothing is sent. A parameter leaves when its key matches the `Name` grammar and its value is a JSON number, a JSON boolean, or a JSON string that is one of the job's recorded tokens (a string is never read as a number). Metrics as `Name` and number. Tags: job, recipe `Label` (of the recipes the routes name), tenant, and the mirror's own numbers (`blut.seq`, `blut.attempt`, `blut.track.gap_dropped`). The run is named by its job, and found by its `blut.run_uid` tag: a run id the ledger recorded (`blut exp link --external-id`) is not sent; a project leaves only as a `Name`. MLflow follows no redirect; a W&B or Trackio run holds nothing the library gathers itself (§9) |
| metrics (OpenMetrics) | `of_record` Open, judged after the status file is read and again at each scrape. Labels: job, stage `Label` (of the `--stage` names), metric `Name`. A span leaves only when its name is a stage |
| Every dispatch off the box | §10 |

The GUI's session (`GET /api/gui/session`, `NoTenantData`) reads no store.
A GUI that clients on other machines may use (`--allow-remote-gui`, on any
bind) answers it with the principal's token id and role only: the
workspace's absolute path is this host's, and the principal's tenant would
leave without the boundary admitting it (EMIT-4). A local GUI names both,
for the operator at this machine.

The webhook ingress (`POST /events/{trigger}`, `NoTenantData`) answers a
request it has not verified against its trigger's own key with one answer,
401 and fixed text, whether the trigger is configured, enabled, keyed or
classified or not, whatever header is missing or stale, and whatever its
body is; a trigger with no key is verified against a throwaway one. At most
256 KiB of the body is read, and a longer body is never verified. The body
is parsed only once the signature over its raw bytes verifies, so only a
verified request may learn that its body is no JSON object (400), or that
its trigger's configuration is broken (500) (LG-2.5).

The experiment routes use the engine's export forms (`exp::view::*_export`),
whose types are in `blut_types::cloud::experiment`:

- A trial any of whose jobs is not admitted is left out before any row,
  count or sum is drawn.
- An arm whose name holds a withheld record's spelling is not shown (G1),
  nor any verdict, curve or diff of it; a move to its checkpoint shows no
  arm. A model, recipe, trial or metric name that holds one is left out.
- A scorecard is shown only when it names its producing job, and that job
  (any role, champion-eval included) and its checkpoint are admitted. A
  scorecard with no producer is withheld, and so is one marked restricted:
  drawn from a status line or track record marked restricted, or recorded
  with no mark (§9).
- A verdict is shown only when its champion and every scorecard it was
  computed from are admitted. A scorecard id the ledger holds no record of
  (a kind a newer writer added, a line cut short) is not admitted. Its label
  is rebuilt from typed fields. `exp card` shows only the verdict and
  scorecard records the experiment's export shows: a record, not an id, so
  another record under the id of one shown is not shown with it.
- A champion change is shown only when the checkpoint it moved to is
  admitted, and, when it names a verdict, the export of the experiment that
  wrote it shows that verdict and leaves out no record under its id (EXP-1):
  a promotion is its verdict's outcome, drawn from the scorecards the
  verdict was computed from. A verdict id the ledger holds no record of
  backs nothing. A change that names no verdict (a rollback, a re-pin, a
  move outside `blut exp`) back to a checkpoint such a change moved to is
  not shown either: it says the checkpoint was the champion. Nothing is
  drawn from a change that is not shown: the champion, an arm's `promoted`
  state, the `champion_changes` rows, the curves' champion arm and a
  verdict's staleness come from the changes shown. A change shown reads as
  the change from the checkpoint the change shown before it moved to (none,
  for the first), whatever checkpoint it names: as it reads when every
  change not shown was never recorded. The registry's `@champion` pointer
  is shown only at the checkpoint the newest change shown moved to (an
  allowlist): a pointer no change shown accounts for (its change not
  shown, missing from the ledger, or a line that does not parse) may be a
  withheld verdict's outcome, so the board names no pointer, and `exp
  card` resolves `@champion` to nothing and lists no `@champion` pointer.
- Arm hypotheses and reasons are never shown.
- A refusal is a kind plus fixed text (`{kind, text}`), with no amount, code
  or reason.
- Budget limits are numbers; `spent` is an `Agg` over the trials shown.
- A trial shows no host, phase, holds, project, queue position, estimate or
  tracker link. An arm shows no parent, preflight code, argument deltas or
  headline. The board shows no queue error and no ledger counts.

Until those forms and the lineage builders are wired into blut-web, its
`/api/exp*` and `/api/lineage/*` routes answer only the one fixed refusal
(503), for open data too, and the export matrix holds them to reaching no
store (`REFUSING_EXPORTS`).

A node's observed usage (its CPU, memory and GPU memory) is drawn from no
line marked restricted, nor from a `stage_step` forwarding an update marked
so (G2); the local view reads the same sample.

A queue hold is `{kind, resource Label, current, limit, unit}`. A number
leaves only when the hold's maker stated it is this host's own
(`HoldReason::numbers`, set where the hold is made; the default states
none): `current` for a probe of the whole host (free memory or disk, load, a
GPU's memory in use, the host's pressure, the owner's session), and `limit`
for such a rule's (whose credits are such probes too). The cap of a
capacity or presence hold (`HoldNumbers::Cap`) states the host's
configuration, but beside the use of the jobs shown it counts the use of
those withheld, so neither of its numbers leaves (R2.7). A reading that sums live leases, a fair share, a
count of processes or queued work, one process's GPU memory, a cgroup's
pressure and a command's output state nothing, and neither number leaves.
A hold another host took (a `host` hold, relabelled, or a p2p worker's,
which keeps its kind) shows neither, whatever it states.
A pool hold shows its kind alone, never the pool it waits for: beside that
pool's `used`, which counts the jobs shown, a shown node held for a pool
none of them uses would say that withheld jobs hold its slots (EMIT-5).
That a shown node waits at all, while the shown jobs use little, still
says something holds the host: a resource side channel (§14).
A dependency hold names its job only as an `Open<Job>`; otherwise it reads
"waits for an earlier job". A project appears only as the job's own, and
only for an admitted job.

## 9. Sidecars and the restriction epoch

blut-notify, blut-track and blut-metrics link only blut-types. They read the
records through one rule, `blut_types::trust::JobCustody::of_record`. The
caller does the reading, and `of_record` asks for each file itself, in a fixed
order (`CustodyFile::ORDER`): `custody-validated.json` first, then the
record, the `tenant` marker and the log, and it stats the store files last.
The sweep appends `Revoked` before it rewrites the validation, so a reader in
that order cannot pair a clean log with a validation newer than the change
it revoked for. A job may leave the box only when all of these hold:

- `custody.json` is v2, reads and parses, is this job's, and its tenant is
  canonical, open and equal to the `tenant` marker;
- its effective custody is Open, the judge floor included (§5.3), and the
  log, which must parse, holds no `Tightened`, `Revoked` or
  `Resumed{restricted}`;
- `custody-validated.json` reads, names at least one store file, and names
  this job among the jobs the sweep that wrote it covered;
- the current stat fingerprints of the registry and model-registry files it
  names (each `-wal` included) equal the ones it recorded, a file recorded
  as `null` being missing or empty.

Anything else holds the job's lines on the box: a missing record, an
unreadable one, a legacy job, a record below the judge floor, a stale
validation, or one that does not cover the job (it was launched, or its
dependency tightened, since the last sweep). Local sinks still get
them. A job held only by the validation (its record and log are Open) runs
the sweep from the sidecar, as below. The `custody` word marker is ignored.

A line of an admitted job may still say it carries restricted data: a
`data_class` that is not a string or that reads Restricted, on the line or
on the trainer update a `stage_step` line forwards as it was written
(`trust::line_marked_restricted`). Such a line leaves in no form:
`ExportLine::of` refuses it, whoever relays it (the web's status and event
stream, blut-notify), and no number an export shows is drawn from it (a
job's last step and loss, a node's observed usage; G2).

The mark travels with what a line becomes (EMIT-S1). The engine records each
control, metric, params, summary and identity line of a trainer in the job's
track files (CONTRACT.md §11), and each record carries the line's mark as
`restricted`, always written, read from the payload before it is reduced (a
summary keeps only numbers, an identity only its keys, params are
flattened). A record without the field was written before the engine kept
the mark; nothing judged it, so it reads as restricted. Its readers:

- blut-track sends an off-box sink nothing drawn from a restricted record
  (`Custody::export_batch`: a point, a summary value, a parameter); a
  loopback sink still gets it.
- The lineage index keeps every metric with a mark (`metrics.restricted`,
  an additive column, no version bump): a status line's own, a track point's
  record's, and for a run's final value the mark of the value it repeats. A
  row indexed before the column, or written by an older binary, is
  restricted until `blut lineage reindex` folds it again. The card and the
  cloud run diff read only unrestricted final rows
  (`LineageDb::open_final_metrics`, `open_headline_metrics`), and an
  experiment's exported curves only unrestricted points
  (`open_metric_series_node`, or the job's lines by their marks); a
  read-only index without the column gives them none. The local views read
  every row (§11).
- A scorecard of an eval job's final metric values (a job without a
  scorecard block, `exp::scorecard`) carries the mark in its record
  (`provenance.restricted`, always written; a record without the field
  reads as restricted). A scorecard from a block is drawn from the eval
  job's reports, which carry no line, but the job's own lines still say
  whether the evaluation touched restricted data (EXP-2). On both paths
  the mark is an allowlist over the job's raw records
  (`exp::scorecard::job_lines_open`): the scorecard is open only when
  every line of `status.jsonl` (and its rotated `.1`) parses as a stage
  event or trainer status update, is no `StepGap` and is not marked (on
  the line or the update it forwards), and every line of
  `track/metrics.jsonl` and `track/params.jsonl` is a metric point,
  parameters, summary or identity record whose `restricted` is `false`.
  Anything else marks it: a marked line with no numeric value, a marked
  summary, parameters or identity record, a gap record, a line or record
  of a kind this build does not know or that does not parse, and a file
  that is there but cannot be read. A job with no lines gives an open
  scorecard, and the job is judged as any other. The mark is not part of the
  scorecard's id. No export shows a marked scorecard (§8), nor a verdict
  computed from it, and the notify relay sends no notice of it and backs
  no verdict or champion move with it. The local views show it (§11). A
  scorecard recorded before the mark reads as marked, and D13 keeps the
  first record of a measurement, so it stays out of every export.
- The run ledger's `RunEnded.metrics` (a run's final values, drawn from
  the same rows with no mark) is read by no export: only the local `exp
  ledger` views read it.
- blut-metrics reads status lines by the same rule, the mark on a forwarded
  update included.

The sidecars' own clients:

- **Redirects** (EMIT-S2). The MLflow client and blut-notify's HTTP client
  follow none: a 307 or 308 would send the batch, or the notice, and the
  token with it, to a host no check saw (plain `http` too). A redirect
  fails the call.
- **The Python bridge** (EMIT-S3, EMIT-S4). A W&B or Trackio child starts
  with an empty environment and takes from the sidecar's only the variables
  `INHERITED_ENV` names: where the system, the user and the libraries keep
  things (`PATH`, `HOME`, the locale, `TMPDIR`, the XDG directories,
  `HF_HOME`, `TRACKIO_DIR`, wandb's config, cache and data directories),
  and, off-box only, the proxy and CA variables, and for W&B
  `WANDB_BASE_URL`. No inherited variable names a destination, a credential
  (a credential comes only from the sink's config), a dashboard or what a
  library gathers. A W&B run is opened with `wandb.Settings` that keep the
  machine out of the folder a sync uploads (wandb 0.31.3's
  `x_disable_meta`, `x_disable_stats`, `x_disable_machine_info`,
  `console="off"`, `disable_git`, `disable_code`, `save_code=False`,
  `x_save_requirements=False`, `disable_job_creation`, `host="blut-track"`);
  a Trackio run with `auto_log_gpu`, `auto_log_cpu`, `capture_console` and
  `embed` off (trackio 0.47.0), and `GRADIO_SHARE=False`,
  `GRADIO_SERVER_NAME=127.0.0.1`. An off-box sink whose library does not
  take them opens no run. The W&B server is still wandb's own:
  `WANDB_BASE_URL`, else its settings file.
- **Run ids** (EMIT-S5). A run id the experiment ledger recorded is free
  text (`blut exp link --external-id`); an off-box sink is not sent it, and
  finds its run by the job (MLflow's `blut.run_uid` tag, the bridges' ids
  `blut-<job>` and `<job>`). A loopback sink still follows the link.
- **The scrape** (EMIT-S6). blut-metrics serves the latest pass, and judges
  each job of it again at each scrape (`Pass::store`): a job revoked after
  the pass read it is not served, however long the next pass (and its
  sweep) takes.
- **Names** (owner decision 2026-12-26). A metric name, a parameter key and
  a project are chosen by the trainer or the operator, and a sidecar cannot
  read the registry. blut-track sends one to an off-box sink only once the
  engine has judged it by the rule every export holds a chosen name to
  (`ExportBoundary::admit_name`, G1): a `Name`, and no withheld record's
  spelling found in it as a word, in any case. It asks `blut export names`
  (the `[track] blut` CLI) with the names on stdin, one per line, and takes
  back `{"schema": "blut.export-names/v1", "open": [...]}`, only the names
  it asked. A name not admitted is dropped, with its value; a project not
  admitted is not sent. An off-box call goes only after the engine answered
  for that run's poll, so a CLI that is missing, fails, is killed after 30 s,
  predates the command, or answers anything else sends nothing off the box:
  the poll reports why and keeps its cursor, and the next poll that gets an
  answer sends what it held. A job whose custody is not Open never asks;
  stores the engine cannot read answer nothing. A loopback sink gets every
  name.

**The sweep.** `custody::sweep` makes revocation reach the sidecars. It runs:

- in the same command as every registry or model-registry write blut makes;
- after a runtime gate tightens a job (`RunCustody::tighten`, or a restricted
  resume), quick, so what rests on the job is re-judged; the validation is
  made stale first, so the sidecars hold until a sweep completes;
- after `blut export rejudge` finds a job Restricted that the record, its
  log or the mirror held Open (G15): `custody::attest::rejudge` makes the
  validation stale as a runtime tightening does, and the command then runs
  a quick sweep;
- after `blut queue prune-jobs` stopped the mirror holding a job Open (§5.6),
  the same way;
- on `blut lineage reindex` and `blut export sweep`;
- from a held sidecar, which may run `blut export sweep --quick` at most once
  per poll interval (O14). A sweep that cannot start, exits with an error
  or is killed at its 30 s timeout is reported on the sidecar's stderr with
  the last line the CLI wrote there, and the jobs stay held. At startup
  each sidecar runs `<cli> export sweep --help` and says so when it fails
  (an older `blut` on the `PATH`): no job leaves until a CLI that has the
  command validates the stores.

No sweep runs on a daemon tick or at launch: a job launched since the last
sweep is not covered by its validation, and is held until a sweep (one a
sidecar runs) re-judges it. A launch that is not Open makes the validation
stale, as a runtime tightening does, and is left pending in the index: its
directory is new under the jobs root, so the predicate withholds at once an
Open job that reads at or around the root, and every sidecar holds until
the next sweep has re-judged it (STATE-5). Each Restricted launch so pauses
the relays for at most one sidecar poll interval; a held line of blut-track
is retried, not dropped.

Each run of the sweep:

1. Reads the epoch and the change rows written since the last validation,
   when each store is the one it validated: the store's generation (a nonce
   its schema writes once, in `blut_store_generation`) is the one recorded,
   its epoch did not go back, and the digest of its change rows up to the
   recorded epoch is the recorded one. A store replaced in place, or
   restored from a backup, fails one of these, and the sweep is full.
2. Finds the Open jobs those changes affect:
   - by path, with a prefix query on `custody_reads`;
   - by record id, SHA-256 or job, through `custody_grants`;
   - by the reads their runtime additions name, which `custody_reads` does
     not hold: read from each job directory's `custody-inputs.d/`, or from
     the index's `custody_inputs` once it is pruned. A job whose runtime
     additions cannot be read, or a pruned one whose runtime additions the
     index never mirrored (G14), is re-judged, and so revoked (§6.2). A changed
     URL prefix reaches every job that read a URL at runtime, since no
     grant names one;
   - through the records a change re-judges: those at, inside or around a
     changed path, and those of changed bytes (and their paths);
   - through the artifacts whose files are changed bytes, and the jobs that
     read or consume them (their lineage edges);
   - over the bytes, until nothing new is reached (STATE-1): each hash
     reached reaches the bytes of every file a scan recorded of it
     (`artifact_digests`), and each record reached reaches its bytes; those
     bytes reach the jobs granted or reading them, the records holding them
     (and the jobs reading near their paths) and the artifacts whose files
     they are. The predicate judges a record by the artifacts holding its
     bytes and a file digest by its artifacts, so a job granted a copy of a
     withheld job's checkpoint is reached. Each hash and record is expanded
     once: one `artifact_digests` query per hash and one lookup of each
     digest, bounded by what the bytes connect;
   - through the outputs of the job whose directory holds a changed path;
   - by name: the names of the records a change re-judged, now withheld, are
     matched in the custody inputs of Open jobs, each string as given and
     percent-decoded, again until no escape is left (at most four times). A
     `%` that begins no escape stays as written and bytes that are not UTF-8
     become U+FFFD, so a bad escape hides no name elsewhere in the string.
     The match is the predicate's own (§6.2 item 8): the sweep only finds
     the jobs, and the predicate re-judges them. Inputs that cannot be read,
     or a pruned job whose inputs ingest never mirrored, cannot be checked:
     the job is re-judged, and so revoked. A full sweep re-judges every
     Open job already, so it matches no names. Each sweep reads every Open
     job's inputs once (its directory's inputs files, or the index's
     `custody_inputs`);
   - through every job revoked, every job the mirror holds Open whose log a
     runtime gate tightened, and every job `custody_pending` holds: the jobs
     granted or reading it (at launch or at runtime), the jobs that read a
     path at, inside or around its directory under any spelling of the jobs
     root, and at, inside or around it wherever the predicate places a read
     (as spelled and canonical, so a read spelled inside one job's directory
     that resolves into another's reaches both; and any folder named
     `train-jobs` followed by its id), at launch or at runtime (AL-P12: a
     runtime read records no grant naming the job), its outputs, and the
     records in its directory;
   - every Open job the last validation did not cover (launched since);
   - by environment: a name added to `judged_env` reaches every Open job
     whose stage environment (`base.env_names`, or the index's
     `custody_env` once the directory is pruned) held it. A job directory
     whose record cannot be read, and a pruned job whose environment was
     never mirrored, are re-judged. The predicate withholds a job whose
     stage environment held a `judged_env` name whose value no launch or
     runtime gate judged, and a pruned one whose environment was never
     mirrored (§6.2 item 7).

   A change it cannot map to jobs (a binding in `dataset_refs`, a table it
   does not know) makes the sweep full.
3. Re-judges those jobs with the predicate, and only with it, so the
   sidecars admit exactly what an export allows; it appends `Revoked` to
   each one that is no longer Open; a tightened job is restricted in the
   mirror. Then it clears from
   `custody_pending` every job it made Restricted or found pending, now that
   what rests on each has been re-judged.
4. Writes `custody-validated.json` last, naming the Open jobs it covered
   (every Open job in the mirror, less those it revoked), unless a runtime
   tightening was counted since it began. A tightening marks the
   validation stale under `.custody-validated.lock` and counts itself in
   `custody-tightenings`; the sweep reads the count first and writes under
   the same lock only while it holds, so a sweep that judged a job resting
   on the tightened one before the tightening cannot write the stale mark
   away. It passes again instead (at most three passes, as when a store
   changes under it).

A crash part-way leaves the validation stale, so the sidecars hold, and
leaves every job it made Restricted pending, so the next sweep reaches its
dependents even though the mirror no longer holds it Open. Exports were
never stale: they revalidate on every request (§6.2).

## 10. Dispatch and the stage cache

Every way bytes leave by dispatch obeys the job's effective custody, by the
one rule `custody_allows_off_box(tenant, custody)`, settled at the
restriction epoch right before the bytes are sent (§4.2):

- p2p and cloud placement, and SSH hosts (`NodeEnv::may_leave_box`), and
  each send of a p2p or cloud adapter (`ExecutionRequest::may_leave_now`);
- slurm, ray, k8s and cloud launchers, which are refused before minting
  (§4.1), with what they hand the cluster held to the same rule (§4.4);
- `node-exec`;
- `connector_store`'s `put` (`StageContext::may_leave_box`);
- a program a node runs, through `BLUT_MAY_LEAVE_BOX`, which the engine
  sets on every command and cookbook node after the node's own `env` and
  `env_pass` (`commands::stage::ENV_MAY_LEAVE_BOX`): `1` when
  `StageContext::may_leave_box` holds as the node starts, else `0`. A program
  BLUT ships that sends a job's data off the box sends only when it is
  exactly `1`: `blut-web comfy run`, the `comfy.prompt` node, sends its
  prompt to a ComfyUI server on another machine only then, and otherwise
  only to a loopback address or `localhost` (connected to at its loopback
  addresses only), refusing any other with exit 77 before a connection
  opens (EMIT-3). A program the user wrote is the user's (§14);
- `p2p node --dispatch-stage`, which has no job: the `--input` file is
  judged by this host's stores as a value the command line names (a read
  of the file), and is sent only when Open, asked again before it is
  published and before the task is sent. Its bytes are read again after the
  judgement and must not have changed.

`connector_fetch` URIs are reads, judged at launch (§3.3).

The stage cache is partitioned so that Open work never reuses Restricted
work:

- **Remote tier.** Attached only to an Open launch, under the key prefix
  `custody-v2/open/` (after the tenant's `cache/<tenant>/`). Entries written
  before this prefix existed are never read. A job that tightens stops
  reading and writing it, and a cache with no custody record (a library
  caller of `execute_plan`) never uses it. A write to it settles the job's
  custody at the restriction epoch first (§4.2): a job a registry change
  withheld writes its entry to the restricted partition and nothing
  through. Each entry's invocation record
  names its writer, as an `open` entry's does, and a lookup takes it only
  on the same terms: an entry of another host is a miss, since only the
  writer's host can tell whether it is still Open. A hit copied into a local
  tier keeps the record as the tier holds it, naming its writer.
- **Global shared cache.** Namespaced
  `<global>/<tenant>/custody-v2/{open,restricted}/` (the default tenant's
  `<tenant>/` is empty, as for every tenant-scoped cache entry: its
  partitions sit at `<global>/custody-v2/`). An Open launch reads and
  writes `open` only.
  - Every entry's invocation record (version 3) names the job that wrote
    it: its host, its job id and the SHA-256 of its `custody.json`. A
    lookup accepts an `open` entry only on the writer's host, while that job
    is effectively Open with that record; one that names no writer is a
    miss. An entry anywhere that names a writer is taken on the same terms.
  - Those three are in every entry the host writes to a shared tier, so
    anyone who can write the tier could name one of its Open jobs. A record
    that names a writer is sealed: a keyed BLAKE3 of all its fields under
    a key of the writer's host, kept beside its jobs directory
    (`<jobs>.cache-seal.key`, 32 random bytes, mode 0600) and never sent.
    An entry is taken only under the seal this host's key gives it; one
    sealed by another key, with fields changed since, or unsealed (version
    2) is a miss, and an insert replaces it. A host that cannot read or
    make its key names no writer, so what it writes goes to `restricted`.
  - The writer is part of the record, so it is never replaced without it.
    An insert finds an entry already there: one whose writer is not taken
    (or that does not decode) is removed first; one whose writer is taken
    stays (the same content is published already; other content is a
    conflict). The remote tier is published the same way, where it can
    delete.
  - A tightened job writes to `restricted` from then on.
- **Command cache.** Partitioned the same way: a command node's entry is
  a stage-cache entry, in the same tiers.
- **Cache keys.** The cache key of an Open launch's node also covers a digest
  of where its reads resolved:
  - the launch's working directory, the GUI workspace and each node's own
    working directory, by canonical path. One argument text resolved in two
    folders therefore never shares an entry;
  - every other read: a path by its canonical path (a write target as the
    path it names), and a record id, hash, run, model or URL as it is.

  A read inside those folders or the job's own directory is left out, and a
  path counts without its stat identity: the text that named it is in the key
  already, and the files a node writes (its outputs, a log it appends to)
  would otherwise change the digest of its next run, which would never meet
  its own entry again. The digest is the one the gate found just before the
  attempt that produced the entry started (§4.2). A speculative node's
  output is published (and rolled back) under the key its private run was
  salted to, the key the node's own run would write.

## 11. Local views

The box owner is trusted with every tenant. These views are local: `lineage
show`, `catalog show`, `model show`, `queue view`, `exp board` and the other
CLI experiment views, the TUI, `blut logs`, and `blut export why|audit`. Each
reads the stores directly, with no boundary, and no sidecar relays its
output. `blut export names` is local too, but reads through the boundary: it
prints which of the names it was given an export may show (§9), so it names
nothing it was not given.

Two web routes are local views for the box owner on a server no client on
another machine can reach: the Computer page (`/api/host/presence`, §8,
O18), which serves its launch token there what `blut host presence show`
prints in a terminal, and the slot wrappers' outside jobs
(`/api/host/outside`, §8), which `blut queue status` prints below the
queue. Outside jobs have no export at all: they are not in the queue
snapshot, the source scan `outside_jobs_are_named_only_by_the_local_views`
holds every other file to not naming them, and their readers
(`blut::queue::outside::list`, `list_at`) are in blut-web's
`disallowed-methods`. blut-web decides the server's reach once, at
start-up, from its bind and `--allow-remote-gui` (`gui::remote_clients`: a
loopback bind without the flag), and holds the answer with a capability:
`gui::ThisMachineOnly`, made only by `ThisMachineOnly::of` from that rule,
held by a server that is one and by no other. The owner is a second
capability: `gui::security::ByLaunchToken`, which only the guard makes,
for a request the launch token admitted, and never for a store token,
whatever its id. `stamp::LocalResponse`, the only maker of the local view's
stamp (`LocalStamp`), takes both. A server that other machines may reach
has no `ThisMachineOnly`, and a store token's request no `ByLaunchToken`,
so the local view's code is never reached for either; where either cannot
be decided, there is none, and the typed export is served. A request a
proxy forwarded (a `Forwarded`, `X-Forwarded-*`, `X-Real-IP` or `Via`
header, `host::local::PROXY_HEADERS`) gets the typed export too: headers
only take the local view away. Both `ThisMachineOnly::of` and
`LocalResponse::json` are in blut-web's `disallowed-methods`, so each call
carries an `#[allow]` that says why it is local.

Readers that skip the boundary need a `LocalOnly` capability. blut-web cannot
construct one: the constructor (`lineage_db::LocalOnly::box_owner`) is in
blut-web's `disallowed-methods`, the export matrix's source scan refuses the
name in web sources and export functions, and the engine's source guard
(`only_a_local_view_makes_the_walkers_capability`) holds its calls to the
local views it lists. The walkers take one: `LineageDb::trace`,
`graph_upstream`, `model_card` and `run_diff`, and
`dataset_sources::upstream_licences` and `model_card_with_licences` above
them. These readers skip the boundary but do not take one yet:

- `jobs::list_jobs`;
- the unfiltered lineage readers: `runs_for_experiment_tenant`,
  `top_runs_by_metric`, `metric_series`, `params` and `final_metrics`,
  which read metrics drawn from lines marked restricted too (§9);
- `experiment_registry::compare_latest`, which returns the unfiltered run
  diff of a recipe's two latest runs.

Each is in blut-web's `disallowed-methods`.

## 12. Legacy jobs and recovery

A job without a v2 custody record is withheld from every export and every
sidecar. That covers every job minted before this boundary, including those
whose `custody` word reads `internal`.

There is no reconstruction from partial records. A recipe launch's
`args.json` and `recipe.json` do not hold the compiled node args, and
`args_summary` drops nested args. A run judged from them could look open
while it read restricted data.

Ways back, all of them local owner acts:

- **Re-run the work.** Cache hits from the `open` namespace keep this cheap
  once the namespace is warm.
- **`blut export attest <job> --open --note TEXT`.** The job opens on the
  owner's word (§5.3, §6.2).
  - Bulk attestation (`--before DATE --tenant T`) first prints every job it
    would open, and requires `--yes`.
  - `blut export why <job>` shows what the legacy records name, to inform
    the decision. It never decides for the owner.
- **`blut export rejudge <job|--all>`.** For v2 jobs: reruns the current
  judge over the persisted inputs (§5.3). A judge bug fix raises
  `MIN_ACCEPTED_JUDGE`, and older records are withheld until rejudged.
- **`blut export audit`.** Lists every job, hash and record the allowlist
  withholds, with its reason codes. Run it before the boundary goes live, and
  after any open-root change.
- **`blut export migrate`** (also run by the first `lineage reindex`):
  - installs the registry tables and triggers;
  - rewrites every existing `custody` word to `restricted`;
  - writes the first `custody-validated.json`.

## 13. Owner decisions

### 13.1 Decisions in force

| Decision | State |
|---|---|
| D1 | Content restriction propagates through each run's reads and inputs. Kept |
| D2 | An artifact whose file list is unknown is neither content-open nor nameable. Now unconditional |
| D3 | A pin into a restricted tenant withholds the bytes by name only. Kept |
| D5 | A job minted from `TENANT_MARKER_CUTOVER` on must carry its tenant marker. Kept |
| D6 | A missing registry refuses the view when anything names a record or a pin. Kept |
| D7 | No export carries a count of what it withholds. Pool `used` counts shown jobs only (O6) |
| D8 | The web card is the CLI's: one builder. Kept |
| D9 | A hash no authority knows is withheld, and in launch args it makes the launch Restricted. Reversed |

### 13.2 Decisions to confirm (defaults in force until changed)

| | Decision | Default |
|---|---|---|
| O1 | An unmarked registry record is open | Yes |
| O2 | D9 reversed (above) | Yes |
| O3 | Open roots and open URL prefixes are owner-declared local policy; built-in roots as in §3.4 | Yes |
| O4 | Write targets (absent paths) are open only in the job's directory, an open root or an allowed directory record | Yes |
| O5 | Legacy jobs are withheld; recovery by re-run or per-job attestation; bulk attestation lists first and needs `--yes` | Yes |
| O6 | Pool `used` counts shown jobs only (drops D7's exception) | Yes |
| O7 | A k8s named recipe must compile locally in judge mode, or it is refused | Yes |
| O8 | A library `execute_plan` call without a record is Restricted for dispatch | Yes |
| O9 | Workspace routes are local on loopback, and judged per answer with `--allow-remote-gui` | Yes |
| O10 | Metric names and parameter keys leave only when they match `^[A-Za-z_][A-Za-z0-9_]{0,31}([./-][A-Za-z0-9_]{1,31}){0,3}$`, at most 64 bytes, with no id-shaped part | Yes |
| O11 | Single-word tokens of an Open run's args leave (multi-word text never) | Yes |
| O12 | Drift at a spawn or at node start tightens the job (rather than dropping the spawn) | Yes |
| O13 | Config files named in args (JSON, YAML, TOML) are parsed and judged | Yes |
| O14 | A held sidecar may run `blut export sweep --quick` | Yes |
| O15 | The 0.4.0-alpha.1 sidecars are not broken on purpose: they must be upgraded with the engine or stopped (§5.4, R2.10) | Yes |
| O16 | A remote launch whose words name withheld data is refused with the one `LAUNCH_REFUSED` answer, though the refusal tells its caller that a word names withheld data (§14, R2.5) | Yes |
| O17 | The quick sweep keeps no index between runs: each pass reads every Open job's record, log and runtime additions, and a chain of revocations re-reads them per round; a sweep the timeout kills is reported and its jobs stay held (R2.11, R2.13) | Yes |
| O18 | The Computer page (`/api/host/presence`, §8) is a local view on a server no client on another machine can reach (a loopback bind without `--allow-remote-gui`), as O9 makes the workspace routes local: it shows everything, the free text (a `why`, the override's `by` and `reason`, a profile's summary) and every GPU job included (§11). Wherever remote clients are allowed (any other bind, the flag, a TLS proxy), its host readings and settings leave as numbers of a row admitted for the `default` tenant, the one its changes act in, since the boundary admits no row about nothing, and its free text never leaves. Decided per server at start-up, never per request: headers can be forged behind a proxy; where it cannot be decided, the typed view. The local view is the owner's: only the launch token gets it, never a store token; a request with a proxy's header gets the typed view (a header can only narrow); `--allow-remote-gui` needs `--workspace`, so the Computer page alone is never served to other machines | Decided (owner, 2026-12-26) |

## 14. Not judged

These risks remain:

- **Undeclared reads.** Stage code may read things that nothing the judge
  sees names: not the stage's args, its config files, its `env_pass` and
  `judged_env` values, nor its working directory. Examples: hard-coded paths,
  other inherited environment variables, network fetches by code, config
  composition beyond the named files.
- **Filesystem changes after the check.** A file can change inside a node
  after its start gate. Files can be added under an open root or an open
  directory record after launch.
- **Unregistered copies.** Restricted bytes copied into an open root without
  being registered, including by a restricted job writing there.
- **Owner mistakes.** A record registered open by mistake, or an open root
  declared over restricted data that is not registered. A registered
  restricted record inside an open root still vetoes reads of it.
- **Single-word literals** authored into an Open launch's args (O11).
- **Attested legacy jobs.** Their reads were never judged; the attestation is
  the owner's word.
- **Peer hosts** cannot judge another host's registry.
- **Sends under way.** Custody is asked right before each send (§4.2,
  §4.3). A restriction that commits after that, while an upload runs or a
  peer runs the stage it was sent, cannot recall what already left. A peer's
  reads of a granted input stop at its next read.
- **Launch refusals.** A caller of a remote launch (`POST /api/jobs`, the
  `POST /api/plan/run`) learns from the `LAUNCH_REFUSED` answer that a word it
  sent names withheld data: a free word may spell a withheld record's name,
  so a launch token can probe names one launch at a time (O16, R2.5).
- **A k8s plan with no follower.** A plan whose `recipe run --launcher k8s`
  process is gone is not deleted when its job is tightened or revoked: the
  sweep does not reach the cluster. `blut cancel <job>` deletes it (the job
  records the plan in `k8s-plan.json`) (§4.4).
- **A Ray job its stage does not stop.** A withdrawn Ray node's stage is
  told to stop (§4.4), but the job it submitted is named by the stage, not
  recorded with the BLUT job, and stopping the `ray job submit` client does
  not stop it: it runs on the cluster unless the stage runs `ray job stop`.
  A Slurm job of a node whose stage names it otherwise than
  `slurm_job_name`, and a cluster job of a node whose process is gone, run
  on too.
- **Slurm's own variables.** Slurm hands a job the submitting process's
  `SLURM_*` variables whatever `--export` names (§4.4).
- **Other relative files of a Ray runtime environment.** Ray resolves a
  relative `pip` requirements file or `conda` environment file against the
  submitting directory too; only the upload fields are held to absolute
  paths (§4.4).
- **Startup files the base environment selects** (EXP-3). A command
  starts with only the base variables (`PATH`, `HOME`, `USER`, `LANG`,
  `TMPDIR`), its `env_pass` and its `env` (§3.2), so the launching
  process's own `SSH_CLIENT`/`SSH2_CLIENT` (blut started over SSH) never
  reach it, and Debian's bash sources no `~/.bashrc` for its `bash -c`;
  a launch that hands one on makes its scripts unjudgeable (§3.3). But
  zsh reads `$HOME/.zshenv` (and `/etc/zshenv`) at every start whatever
  the environment, as other runners that read startup files do (fish,
  `nix-shell`, `conda`, `direnv`). The judge refuses any `$` in a script
  such a runner runs, but reads its relative paths against the node's
  base: a startup file that changes directory (`cd`, `pushd`) moves the
  base they are read from. The host's own startup files are the owner's;
  keep them from changing directory for non-interactive shells.
- **The engine's own reads of a DAG file.** The engine-owned fields of a
  DAG file the engine reads (§3.3) are dropped. A program that reads the
  launch's own DAG file by a path no leaf names (`cat ../dag.toml` in a
  script names it and keeps them) and takes a node's `id` or `after` entry
  as a path reads what the judge did not see, as a program that hard-codes
  a path does. A node id also reaches its command's systemd unit name
  (`blut-cmd-<id>`), which only a program that reads its own cgroup sees.
- **Timing and resource side channels.**

## 15. Guards and tests

- **Judge conformance corpus** (`src/custody/tests`). Every restricted record
  and job is reached by every form. These cases must make the launch
  Restricted:
  - **Path spellings:**
    - spaces;
    - each delimiter;
    - a leading `//`;
    - `file:` in every spelling;
    - `%20` and ` `;
    - `~/`, `$VAR/` and `${VAR}`;
    - a glued `-i`, `@`, `--x=` and `key:`.
  - **Relative paths and links:**
    - relative paths, with and without a base entry;
    - `..` across delimiters and `link/..`;
    - symlinks, dangling symlinks and `/proc/self/cwd`;
    - `{"root":…,"sub":"../…"}`;
    - a command node's relative input.
  - **Names and absent paths:**
    - bare, numeric and glob names;
    - the absent child of a clinical folder;
    - a deleted but registered path;
    - a record name in prose, and a record base name.
  - **Identifiers and handles:**
    - hashes, and hex runs longer than 64;
    - job ids glued by `-`, `_` or `.`;
    - every handle, an unknown scheme, a URL.
  - **Shell and code:**
    - `cd` scripts and `python -c` concatenation;
    - printf templates;
    - an `env_pass` value and a config file.
  - **HPO, templates and spawns:**
    - HPO `choice()` markers and paths;
    - a marker only in a map template;
    - a spawned sub-plan.

  The open controls must stay Open. The count of controls is asserted, so the
  corpus cannot pass vacuously.
- **Property tests.**
  - The launch judge: a restricted path or name, embedded in random JSON
    with random encodings, separators and prefixes, never judges Open.
  - The export side: random and adversarial strings (path tricks, encodings,
    separators, id shapes, multi-word names) are placed in args, record names
    and paths, file names, log lines, hold reasons, hypotheses and refusals.
    The test then checks every surface's answer:
    - it serializes through the `Gatekeeper`;
    - every admitted id in it is in the boundary's test `ApprovalLog`;
    - no restricted identifier, nor any encoding of one, appears in it.
- **Export matrix** (`crates/blut-web/tests/export_matrix.rs`).
  - It has three worlds: Ø (open data only), A and B. A and B add only
    restricted data:
    - jobs, records, pins and models;
    - trials, cost rows in open tenants and queue entries;
    - pool grants and malformed ledger lines;
    - an extra upstream hop behind a withheld hash.
  - Every surface must answer A and B byte for byte as it answers Ø, the
    run diff too (asked of the boundary: no route serves it yet). A fixture
    run's leaves are classed as the launch judge classes them, so its tokens
    leave as labels and are compared; one run's tokens and keys are short
    hex that begins hashes A and B withhold. Only a time of the clock now is
    hidden before the answers are compared; the restricted jobs' files are
    dated 2100, so a time drawn from one differs.
  - No store may change.
  - Each launch surface (`WebRun`, `WebPlanRun`, the CLI) is driven with
    every read kind and form, a known restricted job, hash and model, and an
    unknown reference, and each must refuse with the refusal's own text; an
    open launch, and one naming a known open job, hash or model, runs. The
    web's CLI is a stand-in that records each argv and refuses, as the CLI
    does with `--require-open`, a launch only its own judgement finds
    restricted: each launch it starts must carry `--require-open`, and that
    refusal must reach the caller as the web's own.
- **Source guards.**
  - Route, program and egress scans parse with `syn` and skip only items
    marked `#[cfg(test)]` (a module file declared both with and without it
    ships). They read the code a macro holds, as expressions, statements or
    token by token, so `vec![…]`, `dbg!(…)` and `tokio::select! { … }`
    hide nothing; every socket constructor that dials out
    (`TcpStream::connect`, `connect_timeout`, `TcpSocket::new_v4`,
    `new_v6`, `UdpSocket::bind`) is an egress primitive.
  - The web router is the route table, and the stamp middleware is exercised
    by a planted unstamped route.
  - Off-box crates (`reqwest`, `lettre`, `object_store`'s S3 store, `quinn`,
    hyper's client, `kube`, and any other crate `cargo metadata` resolves that
    is or speaks a TLS or QUIC stack) and `Command::new` with a non-literal
    program may be used only in the files `EGRESS` lists. Clippy
    `disallowed-methods` (the repository's clippy.toml, and the web
    sidecar's own) holds each client's constructors to those files, each
    call under an `#[expect]` that fails the build once it no longer fires,
    and `egress_allowlist_matches_cargo_metadata_both_ways` holds that list
    to `cargo metadata` both ways. Clippy resolves such a path through a
    type's inherent impls only, so a trait impl's constructor
    (`reqwest::Client::default()`) cannot be named there; the egress scan
    holds it, as it holds sockets and `Command::new`, which every test opens
    on loopback. `disallowed-types` is not used: the types appear in
    signatures and test code that open nothing, and the egress scan reads
    the shipped code.
  - `Open<K>` may be constructed only in `src/export/token.rs`, and only
    `export::admit`, its parent, reaches its minting function.
  - The typed emission's guard (`the_typed_emission_is_held_to_its_files`,
    over every shipped source, test code left out):
    `Admitted::admitted_by_the_boundary` is called only in
    `src/export/token.rs`; `serialize_class` and `ClassTag` appear only in
    the class files and there; a manual `impl Classified` or
    `impl AdmittedJob` only in `cloud/classes.rs` and there; an
    `impl Vocabulary` only in `src/export/cloud/vocab.rs`; an `impl Grammar`
    (what a `Name<G>` admits) only in the files that list grammars
    (`cloud/classes.rs`, `cloud/experiment.rs`, `src/export/cloud/card.rs`,
    `src/export/cloud/diff.rs`, `crates/blut-web/src/lib.rs`,
    `crates/blut-web/src/gui/run/mod.rs`). A file that needs one adds itself
    to the list, where review sees it.
  - A hand-written `impl Serialize` for a type that is `Classified` (by
    derive or by hand, in the same crate) appears only in `cloud/classes.rs`
    and `src/export/token.rs`
    (`a_class_is_serialized_by_hand_only_with_the_classes`): such an impl
    would bypass the derive's field check.
  - No engine source but `custody::markers` spells a class key, so the
    registry and partitions cannot keep a copy of the classifier; each
    caller answers the whole marker table as it does.
  - Every `Authorities` implementation passes
    `custody::conformance::names_in_misses`: it finds a record by each of
    `custody::record_spellings` (§3.3 item 5).
  - A test enumerates every path that mints a job.
- **Plant tests in CI.** `tools/plant_check.py` (the slow tier) plants each
  in the shipped code, runs the test that guards it and restores the file;
  each plant must make that test fail:
  - a trace walked past a withheld hop;
  - a cloud builder calling a local walker;
  - the cost filter dropped;
  - the spawn gate or the node-start gate removed;
  - `--require-open` dropped, from `POST /api/jobs` and from the GUI's plan
    run;
  - a short hex token withheld because a hash the stores hold begins with
    it;
  - a run diff that shows a withheld input, or the input of an edge to a
    withheld output;
  - a local walker called inside a macro;
  - a route outside the table;
  - a `partial` flag on a list.
