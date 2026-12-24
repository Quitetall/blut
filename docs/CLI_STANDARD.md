# OH CLI v1

The command-line standard for the owner's tools. BLUT adopts it first; other
tools adopt it in their own changes. "Must" is a rule; "should" is a default
that needs a reason to break. `tool` stands for the program's name.

## 1. Grammar

- Things the user manages are `tool <noun> <verb>`.
- At most 7 top-level activity verbs for daily actions (`run`, `status`, …).
- A bare `tool <noun>` lists.
- One verb set, reused: `list show add rm set use edit`, and for running work
  `start stop pause resume cancel logs`.
- One word means one thing. ("promote" moves an alias, nothing else.)
- No free-text positional beside subcommands: a typo must be a usage error,
  never a command run with the typo as its input.

## 2. Help

- `--help` prints to stdout and exits 0, even when the config is broken.
- Top-level help groups the commands under task headings, at most 7 groups,
  and ends with the exit-code table (section 5).
- Every about is one line of at most 80 characters that says what the
  command does. A long about adds at most one paragraph and an `Examples:`
  block; every leaf command has at least one example.
- No ADR, issue, version, internal-id or domain jargon in help. A lint over
  the rendered command tree enforces it.
- A shortcut is shown with its expansion.

## 3. Shared flags

Defined once, global, accepted before or after the command name. A test
holds the tree to one definition of each.

| Flag | Meaning |
|---|---|
| `--json` | Print one JSON object on stdout (section 4), errors included. A command without JSON output refuses it (exit 2) rather than ignore it. |
| `-y`, `--yes` | Apply without asking (below). |
| `-q`, `--quiet` | Print only errors and the result. Conflicts with `-v`. |
| `-v`, `--verbose` | Also print debug notices on stderr. |
| `--color auto\|always\|never` | `auto`: color a terminal, unless `NO_COLOR` is set (non-empty); `CLICOLOR_FORCE` (non-empty, not `0`) colors a pipe. `NO_COLOR` wins over `CLICOLOR_FORCE`; the flag wins over both. |

**Confirmation.** A command that changes or deletes something:

- with `--yes`, applies;
- without it, at a terminal (stdin and stderr), shows the plan and asks;
- without it, on a pipe or with `--json`, shows the plan and changes nothing
  (exit 0).

Off a terminal, a destructive command is therefore a dry run by default. A
long acknowledgement flag (`--i-understand-…`) is kept only for real,
unrecoverable data loss, in addition to `--yes`.

## 4. Machine output

- Every `--json` output is one object whose first key is
  `"schema": "<tool>.<noun>/v<major>"`.
- A new field keeps the version; a removed, renamed or retyped field bumps
  the major. An optional field is absent, not `null`.
- Data goes to stdout. Logs, progress and prompts go to stderr.
- An error under `--json` is one object on stdout (and the text form on
  stderr):

  ```json
  {"schema":"<tool>.error/v1","code":"usage","message":"…",
   "hint":"tool x --help","remedy":{"argv":["tool","x"]}}
  ```

  `hint` and `remedy` are optional. This includes argument-parse errors
  whenever `--json` appears in the arguments. A command that already printed
  its own object (a run result carrying its error) prints no second one.

## 5. Exit codes

One table, in one source file, printed under the top-level `--help`. No
other code names an exit code by number. BLUT's table is public as
`blut::cli::EXIT_*`, so a sidecar binary adopts it by exiting with those
constants (`blut-web comfy` does).

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | failed, or a check found something |
| 2 | usage error or refusal |
| 3 | not comparable, not ready or not certain |
| 75 | temporarily unavailable (not admitted); try again later |
| 77 | refused: the launch's custody is not open (`--require-open`) |
| 127 | a needed program is not installed |
| 130 | interrupted (Ctrl-C, a signal, a cancel) |

## 6. Errors

```text
tool: error: <what went wrong>
  caused by: <why>
hint: <the exact command to run next>
```

- On stderr; the first line always starts `tool: error:`.
- `hint:` is a command the user can paste, when there is one.
- Every error has a `code` from an append-only registry: a published code is
  never renamed, reused or removed. Codes so far: `failed`, `usage`,
  `not_comparable`, `not_admitted`, `not_installed`, `interrupted`, `moved`,
  `json_unsupported`, `not_open`.
- A check that already printed its finding exits non-zero without a second
  message.

## 7. Configuration

- One user config file per tool, plus `--set key=value`.
- Precedence: default < file < `TOOL_*` environment < flags. The environment
  is an allowlist; an unknown `TOOL_*` variable is warned about once. The
  precedence line is printed in `--help`.
- `tool config path|show|set`.
- An unknown config key is refused.
- Secrets never go on argv: they come from stdin, a file, or `secrets run`.

## 8. Help matches code

Tests check:

- the documented exit codes against the table;
- that every doc path printed in help exists;
- that the generated `docs/CLI.md` reference matches the command tree;
- that every `--json` output carries a schema;
- that every hint and remedy in the moved table parses (section 10).

A successful check prints nothing.

## 9. Lifecycle commands

`completions <shell>`, `man`, `doctor [--json]`, `init` (idempotent first
run) and `update`. `--version` includes the git commit.

## 10. Renames

- An old spelling is refused at once, before parsing, with exit 2, code
  `moved`, and the message ``error: `tool old` is now `tool new` ``.
- It is a refusal, never an alias: scripts fail loudly and get fixed.
- Moved spellings live in one table. A test parses every replacement against
  the real command tree.

## 11. Terminal UI

- A bare `tool` at a terminal opens the TUI; on a pipe it prints help.
- The key legend is generated from the keymap, never written by hand.
- Esc never quits.
- A destructive action confirms in a modal.
