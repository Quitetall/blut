<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Participation: any computer helps, on its owner's terms

Any computer, strong or weak, joins a BLUT cluster with one command. It gives
all of itself when nobody is using it, and a fixed share when someone is. The
operating system enforces that share. BLUT knows how long jobs take on each
machine and places work across the cluster accordingly.

This file is the decision record for that work. The federated ADR log is frozen
(docs/adr/README.md), so the decisions live here, as they do for
[EXPERIMENTS.md](EXPERIMENTS.md) and [GENERAL_RUNNER.md](GENERAL_RUNNER.md), and
no file under docs/adr/ is edited.

Status: decided 2026-12-19. Merged from section 4: PT-ADM (#281), PT-CAP
(#282), PT-PROOF (#280), PT-EST (#284; its history is now also keyed by
profile), PT-GPU (#283), PT-JOIN (#286, with security fixes #288), PT-GAME
(#287), PT-PLACE (#289) and PT-PROOF2 (#290), all in 0.4.0-alpha.1; gossip of
adverts (P9), key rotation (P11) and GPU release modes (P12, PT-REL,
decided 2026-12-23) landed after it, unreleased. The release
went out without the recorded proof. The `present`, `away` and `trace13` runs
recorded on 2026-12-20 failed (docs/DISTRIBUTED_VALIDATION.md); their reruns,
after the owner decides the `present` profile's policy (its CPUs decided
2026-12-24, P13, PT-PIN, unreleased; fitting work to its memory cap decided
2026-12-26, P14; its memory made the free-memory budget 2027-01-01, P15),
and the two-machine run are still owed. Memory admission (P14, PT-MEM,
decided 2026-12-26, design below), the present free-memory budget (P15,
PT-FREE) and participation modes (P16, PT-MODE, decided 2027-01-01) are
unreleased.

## Memory admission: design (P14, 2026-12-26)

The owner's words: "As long as nothing OOMs, then you can use 100%
resources. The issue is OOMing and linux killing things. BLUT should not
remove or get rid of performance, you should be able to use whatever, but
the PC should be usable while jobs are running and you're on, and be as fast
as possible when you're not online."

- **Where.** In the host ledger, per node, for every class by default
  (`[queue.admission] ram = true`). CPU stays ungated (P1). The launch-wide
  gates no longer read the box's free RAM at all: they refuse only a
  footprint the box can never hold, and size the executor from the tenant's
  share of the box.
- **The footprint of a node** (what admission bills it): its declared `ram=`
  (or its stage's declared envelope), raised to the peak BLUT measured for
  the same step on an earlier run; with neither, the measured peak; with
  nothing, the default, `[queue.admission] default_ram`, 2 GiB. A step is
  one node of one plan: the project, the plan (recipe), the node's position
  and stage there, and a digest of its arguments (the command, for a command
  node), `step|<project>|<plan>|<idx>-<stage>|<digest>`. Its label or
  command text plays no part, so two nodes whose scripts start alike, or
  whose argv agree in their first 80 characters, never share a footprint,
  and one node's small clean run never replaces another's OOM bound. A node
  whose arguments change (a seed, an output path) starts again at the
  default; a node with no plan identity (a fused chain) is billed its
  declaration or the default and learns nothing. 2 GiB is the compatibility
  floor the launch gate already billed an undeclared plan: above what most
  command steps peak at, and corrected after one run. A measured or default
  footprint is billed at most what BLUT may commit (below), and never more
  than the memory cap of the unit it runs in (`MemoryMax=`, which no bill
  raises). Such a node runs alone rather than never: when it does not fit
  beside what is in use outside BLUT, it is admitted as soon as no BLUT
  lease holds RAM and some memory is free beyond the reserve (the ledger's
  live reading: with none, it would only OOM), however much the desktop
  uses, and until then it keeps
  its place (the queue behind it waits for the leases running now to end,
  not forever). Only a declared `ram=` can be refused for size, and what is
  in use outside BLUT never makes a node "never fit".
- **Committed memory** is, over BLUT's running nodes (leases), each node at
  the larger of its footprint and what its systemd units use now, plus
  everything else in use: `MemTotal - MemAvailable` less what those units
  use. Page cache the kernel can drop is not in use (`MemAvailable` counts it
  as available), and a unit's use is its cgroup's `memory.current` less its
  file pages, so cache is counted nowhere. A node whose use BLUT cannot read
  (no systemd unit, another backend) counts at its footprint and also in the
  outside use: twice, never less.
- **The rule.** A node starts when committed + its footprint fits in the
  box's RAM less the OS reserve (`[queue.admission] reserve`, 2 GiB).
  Otherwise it waits on `capacity.ram` in the queue: never refused. A node
  that declares its footprint is never started into swap. One billed by an
  estimate (measured or default) waits only while a BLUT lease holds RAM
  or nothing is free beyond the reserve: otherwise it starts alone,
  whatever else is in use outside BLUT, since that use may never drop.
  Such a start is not an admission of its memory (`ram_admitted` is false
  on its lease, so a mesh worker checks a peer's stage against free memory
  itself, below); if the desktop then grows, the backstop below kills
  the BLUT unit, not the desktop, and that kill raises nothing. A declared
  footprint larger than the box less the reserve is refused at once, saying
  so. With `[queue.capacity] ram` set, that number
  is what BLUT may commit: no reserve is taken from it and nothing outside
  BLUT is read (the owner who set it has made that room).
- **Without `broker.toml`** there is no host queue, so nothing waits: a
  launch is refused only when its footprint could never fit the box less the
  reserve, and the backstop below is what stands between an overrun and the
  desktop. The launch-wide gates of a local launch never read the free RAM,
  with or without the queue.
- **A peer's stage on a mesh worker** cannot wait on the worker's host. It
  is billed as the ledger bills a node with nothing learned: its envelope's
  RAM, else `default_ram`. When the worker's ledger admitted its memory
  (`HostLease::ram_admitted`), only a footprint the box can never hold is
  refused, as for a local launch. Otherwise (no `broker.toml`, its class
  has `ram = false`, or it was let through to run alone) nothing there
  checked it against free memory, so the worker checks
  the stage against what is free now and refuses it (`no_memory`) for its
  submitter to place elsewhere. Each stage it admitted that way counts
  against what is free only until its memory shows up: the stages run in
  the worker's process, and while one such stage is live, what that
  process (not the box) has grown by since it started, at most its own
  footprint, is already out of `MemAvailable`. With several live, growth
  cannot be told apart and each counts whole; so does one left after
  others ended, whose growth the allocator may keep. A `BLUT_MEMINFO` that
  cannot be read is logged and `/proc/meminfo` is read instead, so RAM is
  never left ungated by it.
- **Present.** The same, and, for a class the profile in force caps, the
  free-memory budget (P15, owner decision 2027-01-01, below): what is in
  use plus the node's footprint must leave the profile's `ram_reserve`
  (8 GiB by default) of the box free, read at each admission, or it waits
  on `presence.ram` until it does or the owner is away. A profile with a
  fixed `ram` instead fits its classes' footprints to that cap, as the
  2026-12-24 decision had it. PT-PIN keeps the work off the desktop's
  cores as before.
- **Why this is not the admission that lost the 2026-12-19 bake-off.** That
  run gated CPU: declared `cpu=` reserved against 32 cores made CI wait 2 to
  8 minutes behind a batch trial while the kernel had idle cores. CPU stays
  ungated. Memory is the one resource the kernel cannot share by weights: an
  overrun is an OOM kill, not a slower job. A node waits only when the box
  would otherwise run out of memory, and its footprint comes from its own
  measured peak, so a step that uses little is billed little.
- **Why away is not slowed.** No CPU gate and no CPU quota; no cap on BLUT's
  slice; nothing is reserved for a desktop that is not there (only the 2 GiB
  OS reserve). Measured peaks replace the default after a step's first run.
- **The backstop.** If a node exceeds its footprint anyway, it dies, not the
  desktop: every unit BLUT starts gets `OOMScoreAdjust=500` (or the user
  manager's own, if higher) and `OOMPolicy=kill` unless its class sets its
  own, so the kernel picks a BLUT unit first and takes the whole unit. That
  includes the units BLUT starts with its own `systemd-run` line: a
  recovered job's runner (`blut recover`) and an experiment's trial driver,
  which run the engine and every library stage in process. A node that
  declares `ram=` is also capped at it (`MemoryMax=`, as before).
  When the node's lease is released, the peak its command stage measured
  (`usage.json`, with the `MemoryMax=` its unit had) is recorded for its
  step, so the next run is admitted with room for it. Only a successful run
  (exit 0, no OOM kill) that peaked below 90% of its cap (its declared
  `ram=`, or its unit's `MemoryMax=`, the smaller) is a measurement, the
  step's footprint from then on (the largest such peak; it may be below the
  default). An OOM kill of its own (at its unit's cap, or above what it was
  billed) is a bound the next run is billed a quarter above, but never above
  its unit's `MemoryMax=`: a step killed at its cap is billed the cap, and
  the log says to give its class a larger `mem_max`. An OOM kill within what
  it was billed and below its cap was the host's pressure (the desktop grew
  and the backstop chose the BLUT unit): it is logged and raises nothing. A
  run that failed, or rode its cap, is a bound only when it peaked above
  what it was billed: a crash or an early exit never lowers a step below the
  default or an earlier bound. Library stages write no `usage.json`, so a
  library-stage node learns nothing and is billed its declaration or the
  default on every run (open: the engine runs them in its own process, where
  one node's peak cannot be told from another's). The store is
  `footprints.json` (`blut queue footprint list`, which also lists each
  step's `|unit-cap`). Every writer holds its lock (`footprints.json.lock`),
  reads it again, and writes through a temp file of its own; each write
  keeps the file it replaces as `footprints.json.bak`. A store that cannot
  be read is never read as empty: its last good copy is read instead, or,
  with none, every node with no declared `ram=` is billed the whole capacity
  (it runs alone); either way nothing is written to it until it is fixed or
  moved away, and the log says so.

## 1. The owner's goal

Owner, 2026-12-19, verbatim:

> have CI running and be able to play games at decent fps when using the
> computer while using blut, or distribute CI across multiple devices while
> coordinating across the cluster, or generally being a good api for
> contributing to a distributed cluster, that lets itself limit itself when
> needed so that when you're able to, 100% of the computer is used, and CI/jobs
> are done fast, but when you need it, you can set blut to not take more than x
> amount of resources to do the jobs, and it can know how long jobs can take.
> [...] A super easy api so that any computer can be added to a compute cluster
> and help out, no matter how strong or weak, and the participation to this
> cluster is able to be configured, for example when not used, the gaming PC
> does 100%, while when used, it can use 6gb ram and 10-40% cpu or something
> for BLUT compute, or the GPU for things like training.

And, the same day: "Make admission configurable and make the default behavior
not be limiting."

## 2. Why: what the bake-off measured

The recorded H2 bake-off of 2026-12-19 (schedule `trace13`, two repetitions,
evidence in `artifacts/BLUT/keep/bakeoff/2026-12-19/trace13/`) ran today's
wrappers against BLUT on this desktop. All 14 jobs ended identically in both
arms. The results:

| Metric | Wrappers | BLUT |
|---|---|---|
| Makespan | 1804 s | 1186 s |
| Median job completion | 262 s | 822 s |
| 95th-percentile job completion | 551 s | 1054 s |
| Desktop latency and session pressure | | no difference |

The admission ledger shows the cause. The broker reserved each node's declared
`cpu=` against the 32 probed cores, although `cpu_quota_from_needs = false`
made that number admission-only. Three things followed:

1. At t=0 a batch trial at idle CPU weight took 16 of the 32 reserved cores.
2. CI nodes waited 2 to 8 minutes on `capacity.cpu`.
3. 1-CPU link steps waited behind compile steps that did not fit (`queue.order`).

The kernel was already sharing the CPU through the weights BLUT puts on each
unit, and the wrappers, which start everything at once, cost the desktop
nothing measurable. BLUT acted as a second CPU scheduler in front of the
kernel, and it was the slower of the two.

## 3. Decisions

**P1. The default does not limit.** With no configuration, BLUT starts work as
soon as it arrives. CPU is not an admission resource, and a node's `cpu=`
does not become a CPU quota. Declared needs are still recorded, for estimates
and placement. RAM is the exception since 2026-12-26 (P14): a node waits
while starting it could run the box out of memory.

**P2. Limits are operating-system limits on BLUT's own slice.**
- A participation cap is applied to the slice that holds all of BLUT's work, so
  the kernel enforces it: `CPUQuota=`, `MemoryHigh=`/`MemoryMax=`, `IOWeight=`,
  and GPU device access.
- It is applied as BLUT's own runtime drop-ins on that slice and a
  `systemctl --user daemon-reload`, and changes live without restarting
  anything. Lifting a cap removes BLUT's drop-in, so the owner's own limits
  on the slice come back (docs/HOST_SCHEDULING.md, PT-CAP).
- A cap is never an admission reservation. The kernel shares what is left inside
  the cap, by the per-class weights that already exist (S1a).

**P3. Admission gates only what cannot be shared.**
- GPU devices (exclusive assignment) and named pools (slots a job asks for by
  name, such as the `heavy` disk-write slots) stay gated.
- CPU admission is an opt-in switch, globally and per class
  (`[queue.admission]`, PT-ADM), for anyone who wants the 0.3 behaviour back.
- RAM admission is on by default since 2026-12-26 (P14) and can be turned
  off the same way (`ram = false`, globally or for one class).

**P4. Participation is set on the machine, by its owner.**
- Each node's profiles live in that node's own `broker.toml`.
- A cluster can see a node's current profile and capacity, but cannot raise
  them. A mesh worker already obeys its own host's `broker.toml`, and this
  keeps that rule.

**P5. Presence switches profiles.**
- The presence tick (S2b, S2c) moves a node between profiles: `away` (no cap),
  `present` (for example `cpu = "10-40%"`, `ram = "free"`, `gpu = false`),
  and any named profile a trigger selects (P6).
- A switch never kills work:
  - Lowering the CPU cap throttles it.
  - Lowering the memory cap sets `MemoryHigh` first, so the kernel reclaims and
    throttles.
  - If usage stays above the new cap, BLUT freezes batch work (S2c) before it
    tightens `MemoryMax`.
- In a range such as `"10-40%"`, the upper bound is a hard ceiling
  (`CPUQuota`). The lower bound is best-effort: cgroup v2 has no CPU floor, so
  it is expressed as a weight that wins against the desktop's background tasks,
  not against the user's foreground application.

**P6. Interactive triggers.**
- Besides idle time, a profile can be selected by things the user does: a game
  started through Feral GameMode, a fullscreen window, a named process, or
  another process using the GPU.
- The trigger picks a profile, and the profile says what to do. It can cap
  further, freeze batch, or release the GPU (P7).

**P7. The GPU is released by checkpointing, not by freezing.**
- A frozen trainer keeps its VRAM, so a game still stutters.
- A GPU job that wants to be preemptible declares it. BLUT signals it to
  checkpoint and exit, through the existing resume contract (CONTRACT §5,
  §8), then requeues it, and it resumes when the GPU is offered again.
- A job that does not declare it is never started on a node whose profiles can
  take the GPU away.

**P8. Estimates are per node.**
- Run history (#141, `broker::history`) is also keyed by node.
- BLUT can then say how long a job takes on this machine, under its current
  profile, not just how long it took somewhere.
- A new node with no history borrows a relative speed from a short calibration
  run at join.
- History is also keyed by profile. Each run records the profile in force on
  its node when the node was admitted: the ledger names it on
  `stage_admitted` (here, or on an SSH host that sends it back), and a mesh
  placement on `stage_placed`, from the peer's own advert. A switch while the
  run goes on does not move it. A profile another machine names counts only
  when it is a profile name (lowercase letters, digits, `-` and `_`, at most
  64 bytes); anything else is dropped where it arrives, and the run is filed
  under `unknown`.
- An estimate under a profile uses the node's own runs under that profile.
  With fewer than three, it falls back in order, and each estimate names the
  step it used:
  1. the node's runs under `unknown` (basis `unknown_profile`);
  2. its runs under every profile (`any_profile`);
  3. every node's runs, scaled by calibrated speed (`calibrated`, or
     `all_nodes` without speeds).
- `unknown` holds the runs recorded under no known profile: every run from
  before profiles were recorded, and runs on a node without `[presence]`.
  Lines from before read as `unknown`, and the first ingest after the upgrade
  writes `"profile": "unknown"` into them, once. No profile may be named
  `unknown`.
- Profiles are matched only within a node. Each node names its own (P4), so
  another node's `present` is not this one's.
- `blut queue estimate --node local` estimates under this machine's profile
  in force; `--profile NAME` names another. Another node is estimated over
  every profile, unless `--profile` names one.
- Placement (`--place`, the mesh, `launch = "auto"`) estimates each node under
  its profile in force: this machine's from its `[presence]`, a peer's from
  its advert. SSH hosts are estimated over every profile.
- The stretch for headroom under a cap (PT-PLACE) is unchanged. It counts
  declared needs and running tasks. A cap also slows work that uses more than
  it declares, and that is what the profile's own history adds.

**P9. Joining is one command.**
- `blut cluster join <cluster>` sets up identity and keys, then advertises the node's
  capacity, profiles, current profile and speed. From then on the node serves
  as a mesh worker (ADR 0079).
- `blut cluster leave` and `blut cluster status` complete the set.
- The submitter's queue class travels with the work, which closes the known
  0.3 gap "Queue class on the mesh". Under P4 the worker runs it at the less
  privileged of that class and its own, and never as `interactive`: a remote
  `interactive`, or any class above the worker's, is downgraded, not refused.
- A node answers for its advert only to peers its own registry trusts at
  `registered` (the trust `blut cluster join` gives a seed) or more, and to its
  own machine's cluster client. Anyone else learns only its peer id and public
  keys. Members relay it further (gossip of adverts, below), only to peers
  they in turn trust at `registered` or more.
- **Gossip of adverts (0.5).** A node signs its advert with its mesh key,
  with a generation and an expiry (5 minutes by default: at least three
  gossip intervals, at most an hour). With gossip running, it pushes that
  advert and the adverts it has verified to every connected member, on
  connect and every gossip interval. It takes pushed adverts only from
  members, verifies each, and keeps them in a bounded cache. An advert
  therefore travels only along trust edges at `registered` or more.
  - A relayer cannot change an advert (the signature covers it byte for
    byte), cannot speak for another node (the advert must name the key that
    signed it), and cannot replay an older generation or an expired advert.
    An advert issued more than a minute in the future is refused.
  - Every string in an advert is peer text (P11): the node identity is empty
    or a node name, and the host, code identity and profiles are at most 256
    bytes with no control or text-direction character. An advert with
    anything else is refused where it enters, and a refusal quotes the peer
    only escaped.
  - The node that takes a pushed advert asks the key check of P11: an
    advert whose key is retired here, or that names a node bound here to
    another key, is refused. When a rotation is accepted, the old key's
    cached advert is dropped.
  - The cache cannot be flooded out by throwaway keys. It holds at most 256
    nodes by default, one entry per signer, and at most 64 relayed by one
    member; past that share, a member's new advert can only take the place
    of one it relayed itself. An entry is held until its expiry, but at
    most the node's own advert lifetime after a member last relayed it, so
    a far-future expiry buys nothing and stale entries age out. Entries
    rank first by whether this node's registry trusts the signer at
    `registered` or more, then by how long they are held; a full cache takes
    a newcomer only in place of an entry ranked below it, so an unknown
    signer never evicts one the owner vouched for.
  - A gossiped advert names no peers or addresses. Gossip never dials,
    trusts or binds a node identity on its strength: binding (below) still
    takes only the authenticated peer's own answer, and placement (`blut
    queue estimate --place` and the mesh) passes over a node known only by
    gossip.
  - `blut cluster status` verifies the relayed adverts again and checks
    their keys against this machine's registry and node bindings. It lists
    a node it did not reach, or that withheld its details from this
    machine, as `indirect`, with the relayer and the advert's age. It drops
    a gossiped advert whose key it refuses for the node named, or whose node
    identity is already claimed by a node that answered itself or by
    another gossiped advert, and it does not record those as refused keys.
    For a node it dialed, it takes only an advert signed by the key it
    dialed. Everything a node said is escaped where it is printed.
- A submitter records a stage a peer ran under the peer's node identity only
  when the advert is the authenticated peer's own, the identity is not the
  submitter's own, and the submitter's registry trusts the peer at
  `registered` or more (read again from disk for each new binding, so a
  running node sees a peer lowered or removed since it started). The first such peer to run a stage under an identity
  is bound to it (`history/node_peers.json`); another peer naming it is
  recorded under its peer id only. `blut p2p peers remove <peer>`, or
  lowering its trust below `registered` with `blut p2p peers trust`, drops
  that peer's bindings. A key rotated with `blut p2p keys rotate` keeps its
  bindings and trust by itself (P11).

**P10. Charter.**
- None of this adds an HTTP server to the engine or a resident scheduler
  service.
- Profile switches are driven by the presence tick (waiting processes and a
  systemd timer).
- Cluster membership uses the existing `p2p node`.

**P11. Key rotation is detected automatically.**

Decided 2026-12-22. Before this, a machine that changed its mesh key lost its
node: the new key was a stranger to every peer, and the owner had to remove or
lower the old key on each of them before the new one could rebind.

- **The statement.** `blut p2p keys rotate` makes a new key pair and a
  rotation statement: the node identity, a generation (1, 2, ...), the old
  and new Ed25519 keys, the new X25519 key and the time. The old key signs
  it, and the new key countersigns it. Each rotation extends the node's
  chain, kept beside its key file (`identity.rotations.json`): A→B
  (generation 1), B→C (generation 2). The node identity (`node.json`) does not
  change. A membership that `blut cluster join` recorded follows the new key.
  `blut p2p keys rotate` and `blut p2p keys show` print the new key's
  fingerprint, which an owner accepting it by hand elsewhere reads there.
  The fingerprint is 64 hex: blake3 over `blut-key-fingerprint-v1\n`, then
  the Ed25519 public key, then the X25519 public key (32 bytes each). It
  pins both halves of the pubkey line, the key that signs and the key that
  dispatched inputs are sealed to. It is not the peer id, which hashes the
  Ed25519 key alone.
- **The only automatic path.** A restarted `p2p node` presents its chain to
  each peer it connects to, in either direction. The peer accepts it only
  when all of these hold:
  - every statement is signed by the key before it and countersigned by
    the key after it;
  - the generations count up by one, and one node identity runs through;
  - the chain ends at the key that presented it over mutual TLS;
  - it starts from a key the peer's registry knows.
  Nothing else moves trust or a node binding to a new key.
- **An accepted rotation retires the old key.**
  - The new key takes the old key's trust (or keeps its own, if that is
    higher), its reputation and its node bindings
    (`history/node_peers.json`).
  - The old key is recorded as retired in the peer registry, with its
    successor and generation.
  - A retired key is never registered again (a handshake from it changes
    nothing), never binds a node, and a statement it signs later is refused.
  - The registry is saved before the presenter gets its answer, so a
    submitter that reads it from disk sees the new key at once.
  - A peer that knew only A follows A→B→C in one step. A peer that already
    took A→B follows on from B.
  - A statement never rewrites a retirement. Every key the chain passes
    through, from the key known here on, is either not retired here or was
    retired by that very statement (the same successor and generation; a
    key retired by hand matches any generation). A chain that runs through
    a key retired here by another rotation, or whose new key is a retired
    key, is refused, and the registry refuses to replace a retirement
    record that names another successor. Only the owner's
    `blut p2p peers rotate` replaces one.
- **What is refused.**
  - A statement not signed by the old key it names (forged).
  - A statement presented by a retired key, or one whose old key was already
    rotated to another key or at another generation (replayed, or a fork
    made with a stolen old key).
  - A chain presented by a key other than its last.
  - A chain that names a node bound here to a key outside the chain
    (squatting), or whose first known key speaks for another node.
  - A known node advertised by a new key with no statement at all.
  - A statement whose node identity is not a node name (below).
  A refusal changes nothing. It is recorded beside the registry
  (`key_conflicts.json`), once per node and refused key, at most 64 records.
  A later sighting with nothing to offer, such as the refused key's own
  advert for the node, leaves an offered record (below) as it was.
  When the store is full the informational records go first, so strangers
  cycling keys cannot push out one the owner may act on. A chain from keys
  nobody here knows, for a node nobody here knows, is a new peer's: it is
  answered without error, changes nothing and is not recorded.
- **Accepting a refused key by hand.** `blut cluster status` and `blut
  doctor` (`p2p.rotation`) list every refused key. Whether they offer the
  command that accepts it depends on what was presented, and by whom:
  - **Offered:** the refused chain is a hand-over the node's own key
    signed, and the refused key is in this machine's registry at
    `registered` or more (the owner trusted it). A hand-over the node's key
    signed (`rotation::signed_by_bound`) is a chain whose every statement
    verifies, that ends at the key that presented it, and one of whose
    statements is signed by the key the node is bound to here, or by a key
    retired here into that one (the owner's chain refused as a fork, say).
    The listing says to run `blut p2p keys show` on that machine itself,
    then gives the command with the fingerprint left to fill in:
    `blut p2p peers rotate <old> <new pubkey line> --fingerprint <fingerprint read on that machine>`.
    The pubkey line comes from this machine's registry, never from the
    peer's message. Neither the listing nor `--json` gives the fingerprint,
    so running the command as printed cannot pass for reading it on the
    machine. A record stays offered only while the registry holds the key
    so. It is checked again each time it is listed
    (`rotation::read_conflicts`): lowering the key below `registered`
    (`blut p2p peers trust`), removing it (`blut p2p peers remove`), or its
    registration under another pubkey line withdraws the command at once.
  - **Informational:** any other refusal: an anonymous or unknown key; a
    chain that does not verify (forged, malformed or broken), whatever keys
    it names; a valid chain signed only by other keys than the node's (a
    key that merely connected here once, or the presenter's own); and a
    new key advertising a known node with no statement at all, whatever
    its trust. It is listed with why, and with no command that names the
    peer's key, so no peer, a `registered` member included, can make this
    machine suggest handing it a node whose key never signed it over. An
    owner who knows it is a machine of theirs (a key replaced without
    `blut p2p keys rotate`, say) reads the pubkey line and fingerprint on
    that machine and runs the same command.
  `blut p2p peers rotate` refuses a `--fingerprint` that is not the
  fingerprint of the new key's pubkey line, and a line whose X25519 key
  differs from the one this registry holds for the same Ed25519 key;
  either refusal changes nothing. Otherwise it does what an accepted
  statement does, registers the X25519 key the fingerprint confirmed, and
  records the retirement as generation 0.
- **Peer text.** Node names, hosts, profiles and every other string a peer
  supplies are checked where they enter and escaped wherever they are
  printed or logged (`p2p::peer_text`, the one module for it).
  - A node identity in a statement, or bound from a worker, is a node name:
    1 to 64 of `A-Z a-z 0-9 - _ .`. A statement naming anything else fails
    verification; such a worker's runs stay anonymous.
  - Free text in a handshake (the GPU model) is at most 256 bytes with no
    control or text-direction character; a handshake with anything else is
    refused.
  - `blut cluster status`, `blut doctor`, `blut p2p peers list` and the
    node's logs show any control or text-direction character a peer sent,
    or that reached the disk before these checks, as `\u{..}`, so a peer
    cannot move the cursor, recolour, clear or forge a line.
- **One check for everyone else.** Anything that sees a node identity with a
  key asks the same question (`p2p::rotation::check_key`, or
  `MeshNode::check_node_key` on a running node): unbound, current, retired,
  or in conflict with the key the node is bound to. A gossiped advert's key
  goes through it on the node that takes it and in `blut cluster status`
  (P9). An advert whose node identity is not a node name is not checked or
  recorded; a gossiped one is refused outright.
- **Limits.**
  - A peer that meets a chain made with a stolen old key before the
    owner's real rotation accepts the first one it sees. Rotate as soon as a
    key may be lost. The owner's chain is then refused there as a fork and
    listed. Its new key is only `anonymous` there (its handshake registered
    it), so the listing says how to accept it with the pubkey line and
    fingerprint read on the machine itself; once the owner raises that key
    to `registered` there (`blut p2p peers trust`) and it presents again,
    the listing offers the command.
  - A seed's own rotation is not followed by its members yet. They pin the
    seed's key when they dial it, and a worker accepts stages only from the
    submitter key it was given. Members of a seed whose key changed run
    `blut cluster join` again with its new token.
  - `blut p2p peers rotate` writes the registry file. Run it while this
    machine's `p2p node` is stopped, or restart the node after, as for
    `blut p2p peers trust`.
  - The fingerprint check proves the owner typed in a fingerprint that
    matches both halves of the key they meant; it cannot prove where they
    read it, or that the machine is theirs. Read it on the machine itself.

**P12. The owner chooses how the GPU is taken back.** (decided 2026-12-23)
- The owner's words: "training script is running prior to you logging in,
  you log in, play games, do whatever, before you go to bed, you manually or
  it automatically sets the gpu goes back to training", and "you can either
  queue pausing the job at the next checkpoint or stopping instantly and
  just getting computer resource access instantly."
- There are three release modes, from mildest to strongest:
  - `next-checkpoint`: BLUT creates the node's drain file. The command
    finishes its current interval, writes its scheduled checkpoint and exits
    75. Nothing is lost; the GPU comes back when that checkpoint is written.
  - `graceful`: P7 as it was. SIGTERM, then `preempt_grace_secs` to
    checkpoint and exit, then the node is killed.
  - `now`: SIGKILL to every process of the node at once. The work since the
    last checkpoint is lost; the GPU comes back at once.
- The mode comes from, first match first: the owner's request (`blut host
  presence set ... --release MODE`, or a button in the web or terminal
  console), the trigger in force (`release` on `[[presence.triggers]]`),
  the profile in force (`release` on a profile), else `[presence] release`,
  which defaults to `graceful`. A `release` on a profile or trigger whose
  profile caps no GPU is refused when the config is read.
- A node that cannot drain gets `graceful` for `next-checkpoint`, and the
  reports say why. A node drains only when it declares `drain = true`
  (CONTRACT.md §13), which needs `preemptible`. A library stage of a
  compiled-in cookbook takes part the same way: it declares
  `Stage::preemptible` and `Stage::drains`, forwards the drain and status
  files from its context to its trainer, and hands the engine a handle that
  sends its trainer SIGTERM and SIGKILL.
- A release only gets stronger. A stronger mode asked while a node releases
  raises it; a milder one changes nothing. A drain still pending after
  `[presence] drain_max_secs` (default 1800, 60 to 86400) becomes
  `graceful`.
- Giving the GPU back (`away`, `clear`, or the trigger ending) while a drain
  is pending cancels it: BLUT removes the drain file and the job runs on. A
  SIGTERM or SIGKILL already sent cannot be undone; that job resumes when
  the GPU is offered again.
- A command that stops at a checkpoint on request (exit 75) is preempted,
  not done and not failed, and costs no retry; a library stage says so with
  `StageError::Preempted`. Exit 75 (or `Preempted`) when nothing asked it to
  stop is a failure, so a node cannot requeue itself forever. A run that
  ends there is recorded in the run ledger as `preempted`.
- The GPU jobs a switch would stop, their state, the mode under way, and
  what `now` would lose (the seconds since the last checkpoint, from the
  command's checkpoint status file) are in `blut host presence show --json`,
  for the console and the desktop app.

**P13. While the owner is there, BLUT keeps off the desktop's cores.**
(decided 2026-12-24)
- The owner's words: "The point is that when you're there, builds and
  whatnot should slow down because it's not afk where you can use 100%
  system resources." Of the options put to them, they chose "Keep off
  desktop cores" (this decision) and "Fit to memory cap" (admission against
  the `ram` cap, decided 2026-12-26 as part of P14).
- A profile that caps BLUT's slice (`present`, and a named profile such as
  `game`) also pins it to the host's efficiency cores (`AllowedCPUs=`), read
  from the kernel each tick, never hard-coded. `away` lifts the pin with the
  other caps, so BLUT gets every core back.
- `cpuset` in the profile sets it: `"auto"` (the default of such a profile),
  a CPU list for a host the kernel marks no efficiency cores on, or `"off"`.
- A host with no efficiency cores, or whose user manager lacks the cpuset
  controller (so `AllowedCPUs=` would not be enforced), gets no pin, and BLUT
  says so in `blut host show`, `blut doctor` and the tick's report, instead of
  pinning in vain. The other caps apply either way.
- The pin is a PT-CAP property: the same drop-in, lease, lift on away and
  lift after a crash (docs/HOST_SCHEDULING.md PT-PIN).

**P14. Memory is admitted so that nothing runs the box out of it.**
(decided 2026-12-26; design at the top of this file)
- The owner's words: "As long as nothing OOMs, then you can use 100%
  resources. The issue is OOMing and linux killing things."
- Every node is billed a footprint (declared, else measured, else
  `[queue.admission] default_ram`, 2 GiB) and starts only when BLUT's
  committed memory plus that footprint fits the box's RAM less
  `[queue.admission] reserve` (2 GiB). Committed memory counts what is in use
  outside BLUT (`MemTotal - MemAvailable`, so page cache is not in use) and
  each running node at the larger of its footprint and its units' use.
- A node that does not fit waits (`capacity.ram`); only a footprint the box
  could never hold is refused. A node billed by an estimate (measured or
  default, not declared) runs alone rather than never: once no BLUT lease
  holds RAM it starts, whatever is in use outside BLUT. The launch-wide
  gates no longer read the free RAM at all, so a launch is never failed
  because other jobs hold memory.
- While present, the classes the profile names are admitted by the
  free-memory budget (P15), or, with a fixed `ram`, their footprints must
  fit that cap (`presence.ram` either way).
- On by default for every class; `ram = false` in `[queue.admission]`, for
  all classes or one, turns it off. CPU stays ungated (P1).
- An overrun kills the BLUT unit, not the desktop (`OOMScoreAdjust=500`,
  `OOMPolicy=kill` by default, on the recovered runner and the experiment
  driver too), and raises the step's footprint for its next run, never past
  its unit's `MemoryMax=`. A kill under host pressure raises nothing. A step
  is one node of one plan with its arguments, never its display text.

**P15. While the owner is there, BLUT uses what memory is free, less a
reserve for the desktop.** (decided 2027-01-01)
- Why: the `present` bake-off of 2026-12-31 (trace13 under `ram = "6G"`)
  held 8 of its 14 jobs, whose nodes declare 8 to 12 GiB, the whole 60
  minutes on `presence.ram`: a fixed cap below the jobs' size never lets
  them start while the owner is there. Asked what `present` should do with
  big jobs, the owner chose "Use free RAM", on the grounds of P14: "As long
  as nothing OOMs, then you can use 100% resources. The issue is OOMing and
  linux killing things. BLUT should not remove or get rid of performance...
  the PC should be usable while jobs are running and you're on, and be as
  fast as possible when you're not online."
- **The budget.** `ram = "free"` in a profile, the default of every profile
  but `away` that names classes and sets no fixed `ram`. A node of a capped
  class starts only when what is in use plus its footprint leaves
  `ram_reserve` of the box's memory free (`ram_reserve` in the profile,
  8 GiB by default, the 8 GB the owner's own `batch_free_ram` rule keeps
  for the desktop; never less than `[queue.admission] reserve`). In use is
  what P14 counts: every BLUT lease at the larger of its footprint and what
  its units use now, and `MemTotal - MemAvailable` less those units' use
  for everything outside BLUT. Otherwise it waits on `presence.ram`, which
  names the budget, the reserve and the use outside BLUT, and keeps its
  place; it starts as soon as the desktop shrinks, a lease ends or the
  owner leaves.
- **Why this reading.** `MemTotal` less what is in use outside BLUT, rather
  than `MemAvailable` alone: the two agree on what the desktop uses (page
  cache counts as free in both), but a node admitted a moment ago has not
  allocated yet, so `MemAvailable` would let the next admissions spend the
  same free memory again. Each lease counts at least its footprint, so a
  burst of admissions cannot overcommit, and a lease that outgrew its
  footprint counts what it uses. Both come from `/proc/meminfo` and the
  units' cgroups (`memory.current` less file pages), which BLUT already
  reads for P14.
- **Live.** The budget is read at every admission, not fixed at the switch
  to `present`: a desktop that grows stops new starts at once, and one that
  shrinks gives the room back. A reading that cannot be taken bounds
  nothing here, as for the box (P14), and the box's own rule still applies.
  With `[queue.capacity] ram` set, the box's rule reads nothing outside
  BLUT, but the present budget still does.
- **Nothing running is touched.** The budget is admission only: no
  `MemoryHigh=` or `MemoryMax=` goes on BLUT's slice for it. A switch from
  `away` to `present` writes no memory property, so jobs already over the
  budget run on; a switch from a profile with a fixed `ram` lifts that cap
  (a raise, never a lowering). If the desktop then outgrows the reserve,
  nothing new starts, and if the box does run out, the P14 backstop kills
  a BLUT unit (`OOMScoreAdjust=500`), not the desktop. A soft `MemoryHigh`
  that follows the budget was considered and not taken: it would move with
  the desktop at every tick (a drop-in and a reload each time), and set
  below what the jobs use it throttles them into reclaim, the lost
  performance P14 rules out.
- **Unchanged.** `away` budgets nothing for a desktop that is not there
  (`ram = "free"` and `ram_reserve` are refused there), so away is as fast
  as before. A fixed `ram = "6G"` is still honoured for an owner who wants
  one: `MemoryHigh=`/`MemoryMax=` on the slice and a `presence.ram` hold at
  the cap (P5, P14). The CPU caps and the pin to the efficiency cores
  (P13) are as before: the bake-off's `present` is still `cpu = "40%"` and
  `cpuset = "auto"`.
- **On this desktop.** What BLUT's jobs may commit while present is
  `MemTotal` less what is in use outside them less `ram_reserve`; away, less
  the 2 GiB OS reserve instead, so present gives up 6 GiB against away and
  nothing more. Read on 2027-01-01 (`/proc/meminfo`, the owner's usual
  session with other work running): `MemTotal` 62.55 GiB, `MemAvailable`
  35.77 GiB, so 26.77 GiB in use outside BLUT, a present budget of 27.8 GiB
  and an away one of 33.8 GiB. trace13's 8 to 12 GiB nodes fit it two or
  three at a time, where the 6 GiB cap admitted none of them.

**P16. How much BLUT takes while the owner is there is a setting.**
(decided 2027-01-01)
- Why: the owner, the same day: "Make it a setting. Certain times, desktop
  responsiveness and experience is prioritized, so blut is paused or
  limited. Otherwise, if idle for a while or if set to finish jobs in
  background, it will do so. There is a setting to not let idling let blut
  jobs start at the cost of responsiveness." It uses what is there:
  presence, profiles, triggers and overrides. Nothing new runs beside the
  presence tick.
- **Precedence**, first match first: an override (`blut host presence
  set`) > a time window (`[[presence.windows]]`) > the mode (`blut host
  presence mode`, else `[presence] mode`) > presence detection (triggers,
  idle and the lock). `blut host presence --help` prints this line.
- **The mode**, `[presence] mode`, also set live with `blut host presence
  mode MODE [--paused|--limited] [--for DUR] [--reason TEXT]` (it writes
  `presence_mode.json` in the admission state directory and lasts until
  `--for` ends or `blut host presence mode --reset`):
  - `auto` (the default): what BLUT did before modes. Present runs the
    present profile, with P15's free-memory budget; idle or locked for
    `away_idle_secs` runs `away`, full speed; a trigger runs its profile.
  - `responsive`: the desktop first, whatever the readings, idle or not.
    BLUT runs `responsive_profile` (default `present`; any profile but
    `away`), `limited` (the default of `[presence] responsive`) or
    `paused`. Triggers say nothing while it is in force.
  - `background`: finish jobs in the background. While present BLUT runs
    `background_profile`: BLUT's own `background` unless the owner writes
    one, which caps the present profile's classes by the free-memory
    budget (P15, with the present profile's `ram_reserve`) and the present
    profile's GPU caps (a switch to it takes no GPU away and gives none
    back), and puts nothing on the slice: no CPU or I/O cap, no pin. Away
    still runs `away`.
- **Paused** starts nothing new of the responsive profile's classes: each
  waits on a `presence.paused` hold, keeps its place and starts when the
  pause ends. What runs is left running under the profile's caps, except
  the batch nodes declared `--freezable`: the presence tick freezes them
  one per tick under the `[presence.freeze]` rules, as a `freeze_batch`
  profile does (P6), and thaws them when the pause ends. So does work on
  the GPU: the responsive profile's `gpu` cap takes it back by its release
  mode (P12), `next-checkpoint` included, so training stops at its next
  checkpoint and loses nothing. Freezing rather than stopping the rest: a
  stop loses the work since the last checkpoint, and only a node that
  declares one can resume.
- **Time windows**, `[[presence.windows]]` with `days` (`mon` to `sun`,
  every day when left out), `hours` (`"09:00-17:30"` local time; a window
  that ends before it starts ends the next day; all day when left out), an
  optional `name` and an optional `responsive` (else `[presence]
  responsive`). While one covers the host's local time BLUT runs the
  responsive profile, whatever the mode. An override still comes first.
- **`idle_takes_over`** (default `true`). `false`: idleness and the lock never
  give BLUT the away profile. While away, `auto` keeps the present profile
  and `background` its own; only an override (`blut host presence set away`)
  gives BLUT full speed.
- **What is shown.** `blut host presence show` (a `rule` line; `rule` and
  `precedence` in `--json`), `blut status` (the presence line: `by RULE
  (why)`), `blut host show`'s participation object and the TUI status bar,
  the queue views' presence (`rule`, `rule_why`) and the web Computer page
  (a `rule` fact) all name the rule in force and why. The tick's report
  carries it too.
- **Unchanged.** With no `mode`, windows or `idle_takes_over` set, the
  profile in force is what it was: no existing configuration changes. The
  profile names a mode runs need no trigger to select them.

## 4. Work packages

| Package | What | Depends on | Release |
|---|---|---|---|
| PT-ADM | Configurable admission: `[queue.admission]` CPU and RAM switches, globally and per class. Default off (RAM on since P14, PT-MEM), and `cpu_quota_from_needs` defaults to false. GPU and pools stay gated. | none | 0.4 |
| PT-CAP | Participation profiles as live caps on BLUT's slice: profile syntax (`cpu = "40%"` or `"10-40%"`, `ram`, `io`, `gpu`), applied as BLUT's runtime drop-ins. The presence envelope's CPU and RAM caps move here; only `gpu` stays an admission cap (and `ram` again since P14, PT-MEM). Memory-cap lowering follows P5: `MemoryHigh`, then freeze, then `MemoryMax`. `blut host show` reports the profile in force. | PT-ADM | 0.4 |
| PT-PROOF | Evidence on this desktop: (1) a bake-off schedule that runs a frame-time probe under full CI load with the `present` profile, recording frame-time percentiles against an idle baseline; (2) utilisation near 100% under `away`; (3) the trace13 rerun under PT-ADM defaults. Results go in DISTRIBUTED_VALIDATION.md. | PT-CAP | 0.4 |
| PT-GAME | Interactive triggers (P6): GameMode over D-Bus, fullscreen, named processes, foreign GPU use. Each selects a named profile, and switches back when it ends. | PT-CAP | 0.4 |
| PT-EST | Per-node estimates (P8): history keyed by node, a calibration run at join, and `queue estimate` per node and profile. | none | 0.5 |
| PT-JOIN | `blut cluster join`, `blut cluster leave`, `blut cluster status` (P9), over the existing mesh, with no hand-edited peer lists. | PT-EST | 0.5 |
| PT-PLACE | Cluster placement: pick the node with the earliest estimated finish under its current profile, weighted by data locality. The class travels with `ExecutionRequest`. Fair share across the cluster. | PT-JOIN | 0.5 |
| PT-GPU | GPU release by checkpoint-and-exit (P7): a preemptible declaration, the signal, the requeue and the resume. Running it on a real GPU needs the owner's go. | PT-CAP | 0.5 |
| PT-PROOF2 | Two-machine evidence: CI spread across the desktop and a second machine, each under its own profile, against the same CI on one machine. | PT-PLACE | 0.5 |
| PT-REL | GPU release modes (P12): `release` on `[presence]`, profiles and triggers, `drain_max_secs`, the `drain = true` node declaration with `BLUT_DRAIN_FILE` and `BLUT_CHECKPOINT_STATUS` (CONTRACT.md §13), library stages (`Stage::drains`, `StageContext::handoff` and `release`, `StageRelease`, `StageError::Preempted`), exit 75 as preempted, the run ledger outcome `preempted`, escalation and drain cancellation by the presence tick, SIGKILL for `now`, `gpu_jobs` in `blut host presence show --json`, and `blut host presence set --profile --release`. | PT-GPU | 0.5 |
| PT-PIN | Off the desktop's cores while present (P13): `cpuset` in a profile (`"auto"`, a CPU list or `"off"`; `"auto"` by default where the slice is capped) as `AllowedCPUs=` on BLUT's slice, the efficiency cores from `/sys/devices/cpu_atom/cpus`, the cpuset delegation check (`participation.cpuset` in `blut host show`, `presence.cpuset` in `blut doctor`), and the bake-off's `away` arm failing on a pin left in force. | PT-CAP | unreleased |
| PT-MEM | Memory admission (P14): `[queue.admission] ram` on by default with `reserve` and `default_ram`; footprints billed at filing (declared, measured per step, default) and recorded at release from the node's `usage.json` (a successful run below its cap as measured, an OOM kill of its own or a failed run's higher peak as a bound, never above the unit's `MemoryMax=`; a kill under host pressure as nothing), keyed by the node's identity; an estimate-billed node runs alone rather than never; a store that cannot be read fails closed; committed memory from `/proc/meminfo` and the units' cgroups in the ledger; the `presence.ram` hold; the launch-wide gates without the free-RAM reading, except a mesh worker's for a peer's stage no ledger admitted; `OOMScoreAdjust=500` and `OOMPolicy=kill` on every unit by default, the recovered runner and the experiment driver included; library stages still learn no footprint (open); the simulator billing the default footprint. | PT-ADM, PT-CAP | unreleased |
| PT-FREE | The present free-memory budget (P15): `ram = "free"` (the default of every profile but `away` that names classes) and `ram_reserve` (8 GiB by default, at least `[queue.admission] reserve`) in a profile; the `presence.ram` hold against `MemTotal` less what is in use (BLUT's leases at the larger of footprint and use, and everything outside BLUT) less the reserve, read at each admission, also with `[queue.capacity] ram`; nothing on the slice's memory; a fixed `ram` as before; the bake-off's `present` at `ram = "free"`, judged on the host's free memory (`memory_available_min`) instead of a memory cap. | PT-MEM | unreleased |
| PT-MODE | Participation modes (P16): `[presence] mode` (`auto`, `responsive`, `background`), `responsive` (`limited`, `paused`), `responsive_profile`, `background_profile` (BLUT's own `background` by default), `idle_takes_over` and `[[presence.windows]]`; `blut host presence mode` and `presence_mode.json`; the precedence override > window > mode > detection in the admission envelope, the slice caps, preemption and the presence tick; the `presence.paused` hold and the freeze of freezable batch work while paused; the rule in force in `presence show`, `blut status`, `host show`, the queue views, the TUI status bar and the web Computer page. | PT-FREE, PT-GAME | unreleased |
| PT-ROT | Key rotation detected automatically (P11): `blut p2p keys rotate`, the signed chain presented on connect, retired keys that no statement rewrites, refused keys in `cluster status` and `doctor` (a command offered only for a registered key's hand-over that the node's key signed), `blut p2p peers rotate --fingerprint` by hand, and `p2p::peer_text` for every string a peer supplies. | PT-JOIN | 0.5 |

PT-ADM merges first. After it, PT-CAP and PT-EST can run in parallel. PT-PROOF
follows PT-CAP, and PT-GAME and PT-GPU follow PT-CAP as well.

## 5. Not decided here

- Which second machine PT-PROOF2 uses.
- The frame-time probe's exact workload. It must run without the owner present,
  so it is a scripted renderer, not a game the owner plays.
- Whether a cluster-wide budget ("at most N cores across all my machines")
  belongs in 0.5 or later.
