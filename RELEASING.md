# BLUT Release Procedure

Public preview train: `blut-export-derive` → `blut-types` → `blut-stats` →
`blut-notify` → `blut` → `blut-dsl`, then
`blut-operator` and `blut-tui`, which are published last only so they never
hold up the engine chain.
`blut-export-derive` is the single chain ROOT (no in-repo path deps; the
`Classified` derive of the export boundary, which `blut-types` depends on and
re-exports). `blut-notify` and `blut` depend on `blut-types`, so it must be
indexed on crates.io before either will package — otherwise `no matching
package named 'blut-types' found`.
`blut-notify` goes before `blut`: the root package declares it as a
dev-dependency with a version (`Cargo.toml`), and `cargo publish` resolves that
requirement against the registry. Publishing `blut` first fails with
`failed to select a version for the requirement blut-notify = "^0.2.0-alpha.2"`
(it did for 0.2.0-alpha.2, before anything uploaded). Members share the exact
preview version.

`blut-graph-core` is NOT part of this train. The LamQuant semantic-graph adapter that used it
moved out of the engine into the unpublished `crates/blut-semantic` sidecar
(ADR 0034 — graph-core carries ABIR domain vocabulary and the engine is
domain-agnostic), so nothing in the chain depends on it. Publish it on its own
schedule once its surface settles; it is the newest and fastest-moving crate in
the repo.

`blut-tui` and `blut-operator` are published with every release. The
standalone-workspace sidecars `blut-web` and `blut-store-s3` are
`publish = false`. The `release.yml` `binaries` job
attaches `blut-tui`, `blut-web`, `blut-operator` and the runnable `blut-notify`
member binary to the GitHub Release. No container images are published: the
operator and cookbook images are built from `docker/` by whoever deploys them. (`blut-worker` was deleted at ADR 0083 M3 — superseded by `src/cloud`
and the `blut-web` sidecar.)

## Automation (ADR 0083 M6)

Two workflows carry the release; both are reviewable in `.github/workflows/`:

- **`release.yml`** — on a `v*` tag it runs the release-critical gates, including
  the real kind CRD-admission smoke, and builds all four sidecar/member binaries;
  the crate publish is a SEPARATE, MANUAL `workflow_dispatch`
  (`publish_crates=true`) behind the protected `crates-io` environment and the
  `CARGO_REGISTRY_TOKEN` secret. The operator must also enter this exact
  candidate SHA as `quiet_benchmark_sha`, proving the designated-host benchmark
  gate was run for the bytes being published. A missing/mismatched SHA or token
  refuses before publication (fail-closed).
- **`docs.yml`** — builds the mdBook site (`book.toml` / `book_src`, which
  `{{#include}}`s the top-level docs so there is no drift) and deploys it to
  GitHub Pages on every `main` push that touches a doc.
- **`scripts/k8s_kind_smoke.sh`** — the cheap operator gate, run by
  `release.yml` and available locally: installs the shipped CRDs on an
  ephemeral `kind` cluster, asserts a `BlutPlan` is accepted, and that a
  `Restricted` ceiling and a spec edit are refused.
- **`scripts/k8s_kind_e2e.sh`** — the operator end to end, run by `ci.yml`
  (`operator · kind end-to-end`): builds the operator and cookbook images, runs
  real plans on a three-node kind cluster with MinIO, and checks status, store
  outputs, cache reuse, bad-spec refusals, deletion, retries, a node drain, an
  operator restart and RBAC. See [docs/OPERATOR.md](docs/OPERATOR.md).

The step-by-step below is the AUTHORITATIVE manual procedure the automation
mirrors — run it (or the `release.yml` publish job) at the reviewed tag SHA.

## Candidate gate

Run from a clean checkout at the proposed tag SHA:

```bash
bash scripts/scope_guard.sh
cargo +1.100.1 fmt --all -- --check
cargo +1.100.1 check --locked --workspace --all-targets --all-features
cargo +1.100.1 clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo +1.100.1 test --locked --workspace --all-targets --all-features
RUSTDOCFLAGS="-D warnings" cargo +1.100.1 doc --locked --workspace --all-features --no-deps
cargo +1.100.1 check --locked -p blut-types --target wasm32-unknown-unknown
cargo deny --locked check
cargo deny --locked --manifest-path crates/blut-dsl/Cargo.toml --config deny.toml check
cargo deny --locked --manifest-path crates/blut-operator/Cargo.toml --config deny.toml check
gitleaks git --log-opts="--all"
cargo +1.100.1 run --locked --example first_cookbook
bash scripts/run_benchmarks.sh compare
```

Also gate detached workspaces:

```bash
(cd crates/blut-dsl && cargo +1.100.1 fmt --all -- --check && cargo +1.100.1 clippy --locked --all-targets -- -D warnings && cargo +1.100.1 test --locked && RUSTDOCFLAGS="-D warnings" cargo +1.100.1 doc --locked --no-deps)
(cd crates/blut-web && cargo +1.100.1 fmt --all -- --check && cargo +1.100.1 clippy --locked --all-targets -- -D warnings && cargo +1.100.1 test --locked)
(cd crates/blut-tui && cargo +1.100.1 fmt --all -- --check && cargo +1.100.1 build --locked --all-targets && cargo +1.100.1 clippy --locked --all-targets -- -D warnings && cargo +1.100.1 test --locked && ./target/debug/blut-tui --check)
(cd crates/blut-operator && cargo +1.100.1 fmt --all -- --check && cargo +1.100.1 clippy --locked --all-targets -- -D warnings && cargo +1.100.1 test --locked && RUSTDOCFLAGS="-D warnings" cargo +1.100.1 doc --locked --no-deps && cargo +1.100.1 publish --dry-run --locked)
BLUT_COOKBOOK_DIR=<blut-cookbooks checkout> bash scripts/k8s_kind_e2e.sh
```

Required GitHub checks must be green at this exact SHA. Do not infer release
readiness from an older successful run.

Pull requests run only CI's fast tier. Windows, the operator kind end to end and
published API compatibility run nightly, on `v*` tags and on demand. Before
tagging, run the full tier on the candidate SHA and require all three green:

```bash
gh workflow run ci.yml --ref main   # main must be at the candidate SHA
```

Every commit in the candidate range must have been reviewed, and the review
recorded. This used to name `mcp__local-llm__review_commit` as the only
acceptable reviewer and call an unavailable one a release blocker. That cannot
survive publication: it is a private, local tool that no outside contributor can
run, so as written the procedure said nobody but this machine may cut a release.

What the requirement actually protects is that no commit reaches a release
unexamined. Human review on a pull request satisfies it. So does a recorded
model review where one is available. What does not satisfy it is a commit that
went straight to `main` with nothing but CI behind it — CI checks that the code
builds and passes its gates, which is not the same as somebody having read it. The benchmark command
above requires the committed `release-0.2` quiet-host baseline; establish it
with `bash scripts/run_benchmarks.sh --save` only on the designated quiet host.
GitHub's heterogeneous hosted runners compile the benchmark harness but do not
claim comparable timings; the manual publish job requires the exact-SHA quiet
host attestation instead.

## Public source gate

Crates.io publication must not precede source availability:

```bash
test "$(gh repo view Quitetall/blut --json visibility --jq .visibility)" = PUBLIC
```

Verify the README, security policy, CLA, and immutable validation links from an
unauthenticated browser before continuing. A private repository is a hard stop.

## Registry sequence

Each publish is irreversible. Confirm package contents before removing
`--dry-run`.

```bash
(cd crates/blut-export-derive && cargo publish --dry-run --locked)
(cd crates/blut-export-derive && cargo publish --locked)
# Wait until crates.io resolves blut-export-derive: blut-types depends on it
# at the exact preview version.

(cd crates/blut-types && cargo publish --dry-run --locked)
(cd crates/blut-types && cargo publish --locked)
# Wait until crates.io resolves blut-types at the exact preview version.
# (CI verifies the engine chain's tarballs together, against each other, on
# every run; only blut-dsl's waits for blut to be indexed, below.)

cargo publish --dry-run --locked -p blut-stats
cargo publish --locked -p blut-stats
# Wait until crates.io resolves blut-stats (new in 0.4.0-alpha.1): the root
# package depends on it at the exact preview version.

cargo publish --dry-run --locked -p blut-notify
cargo publish --locked -p blut-notify
# Wait until crates.io resolves blut-notify; the root package's
# dev-dependency on it cannot resolve before then.

cargo publish --dry-run --locked
cargo publish --locked
# Wait until crates.io resolves blut at the exact preview version, then
# re-run exact-SHA CI: blut-dsl's tarball verification needs blut indexed.

(cd crates/blut-dsl && cargo publish --dry-run --locked)
(cd crates/blut-dsl && cargo publish --locked)

# Independent of the chain; publish only with the owner's go-ahead for this
# release:
(cd crates/blut-operator && cargo publish --dry-run --locked)
(cd crates/blut-operator && cargo publish --locked)

(cd crates/blut-tui && cargo publish --dry-run --locked)
(cd crates/blut-tui && cargo publish --locked)
```

Run the kind smoke and the operator end to end before tagging (the operator's
CRD schemas are part of the public contract):

```bash
bash scripts/k8s_kind_smoke.sh   # needs kind + kubectl
BLUT_COOKBOOK_DIR=<blut-cookbooks checkout> bash scripts/k8s_kind_e2e.sh   # also docker
```

Then verify from an empty directory and clean Cargo home:

```bash
cargo new --lib blut-consumer
cd blut-consumer
cargo add blut@=0.4.0-alpha.1
cargo check
cargo install blut-dsl --version =0.4.0-alpha.1
```

## Tagging

Tag at the reviewed SHA, **after** publishing, one tag per crate published:

```bash
git tag -a blut-types-v0.3.0-alpha.2 -F tagmsg.txt <sha>
git push origin blut-types-v0.3.0-alpha.2
```

**The `<crate>-v<version>` shape is load-bearing, not cosmetic.** A single
umbrella tag cannot be accurate: the 0.2.0-alpha.1 train shipped from two
commits (`blut`/`blut-types`/`blut-notify` from `e34c557`, `blut-dsl`/`blut-tui`
from `ffecee5`), and `blut-graph-core` releases on its own schedule entirely.
The prefix also keeps these tags clear of `release.yml`'s `v*` trigger, so
recording a release fires no build — which is what makes backfilling history
safe.

Verify the tag against what was actually published rather than trusting the
commit you think you cut it from. Every published `.crate` carries
`.cargo_vcs_info.json`:

```bash
curl -sL https://static.crates.io/crates/<crate>/<crate>-<version>.crate \
  | tar xzO '<crate>-<version>/.cargo_vcs_info.json'
```

Release notes must link this changelog, the exact CI run, package checksums, and
the supported-version statement. Mark alpha releases prerelease, or GitHub will
advertise one as "Latest".

## The benchmark gate, and one gate that ends red by design

**`scripts/run_benchmarks.sh compare`** compares against the committed
`release-0.2` baseline. A baseline is only comparable on the machine that
recorded it, so for each release: rent a machine taken in full, check out the
release commit, run `--save` then `compare` there, and commit the baseline it
wrote. Hash the tree `compare` ran on and check it equals the commit's tree, so
the commit you publish is the one that passed. Do not delete the check.
[docs/BENCH_RESULTS.md](docs/BENCH_RESULTS.md) is the benchmark ledger: how
to run the script, the committed baselines and past trials.

Until 2026-10-20 the comparison could not fail either. Criterion prints
"Performance has regressed" and still exits 0. `compare` now ends with
`scripts/bench_regression_gate.py`. It fails when any benchmark's median is
slower than the baseline by more than `BLUT_BENCH_MAX_REGRESSION` (default
`0.10`), even at the lower bound of its confidence interval. A planted +40%
regression fails it.

Since 2026-11-13 a slowdown has to show twice. On a whole idle 16-core machine
(load 0.01 to 0.05 before the runs), unchanged code compared against its own
baseline failed one pass and passed the next: one benchmark sat 17.3% over in
the first and level in the second, and others moved 5% to 9%. `compare` now
waits for the host's load to fall to `BLUT_BENCH_MAX_LOAD` (default `1.0`),
runs a pass, and when that pass flags a benchmark, waits again and runs a
second pass. Only a benchmark over the limit in both fails the gate.

**What "quiet host" has to mean.** A trial on a rented, shared 8-core
instance compared unchanged code against its own baseline. The medians moved
between −11.8% and +7.7%, with tight confidence intervals: other tenants'
load, not sampling noise. A 10% limit is not safe on such a host. The
designated host must be a whole machine nobody else is using: owned
hardware, or a rented machine taken in full. Record its CPU model, core count
and kernel with the baseline.

**`release.yml`'s `gate` job ends BLOCKED by design.** This one still does not
pass, by design. Its last step runs
`tools/check_blut_release_state.py`, which reports BLOCKED whenever the two
external cookbook components (`blut-cookbook-standard`, `blut-cookbook-lamquant`)
are not checked out — which they never are in CI. A `v*` tag therefore produces a
red release run that is not evidence of a problem. `ci.yml` treats any verdict of
exit ≤ 2 as a report rather than a failure; until `release.yml` does the same, or
the externals are fetched, read that red with this paragraph in hand.
