// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Simulations that check the error rates and the power the tests claim.
//!
//! The simulator scores items: item difficulty `a_i ~ N(0, 1)`, a checkpoint
//! effect `s ~ N(0, sigma_seed)` per trained checkpoint, an optional arm x
//! cluster effect `v ~ N(0, 0.5)` drawn independently per side and cluster,
//! the arm's true effect `delta`, and noise `e ~ N(0, 1)`:
//! `score = a_i + s + v + delta + e`. A binary metric is `score > 0`.
//!
//! Checkpoint-level tests use `sigma_seed = 0`: with `sigma_seed > 0` two
//! checkpoints really differ, and a checkpoint test is right to promote one.
//! Config-level tests use `sigma_seed = 0.5`.
//!
//! Every count of false promotions must stay at or below [`bound`], the exact
//! 99% upper quantile of the binomial count at the nominal rate. Every
//! falsification (a wrong analysis on purpose) must exceed it, which shows the
//! simulations can see the errors the engine guards against. The master seed is
//! fixed and Monte Carlo tests use 999 resamples; the p-value `(1 + #) / (B +
//! 1)` is valid for any `B`, and one test runs the production 9999. Wall time
//! is printed, never asserted.

use std::collections::BTreeMap;
use std::time::Instant;

use blut_types::experiment::{
    Aggregate, Decision, Direction, ItemScoresRef, MetricOutcome, MetricPolicy, MetricRole,
    MetricScore, MetricSet, Replication, ScoreProvenance, Scorecard, ScoredSubject, StatsLevel,
    StatsPolicy,
};

use crate::needs::{self, Levels};
use crate::normal::ppf;
use crate::rng::Rng;
use crate::special::{SQRT_2, exp, ln, sqrt};
use crate::{ArmEvidence, ChampionEvidence, Evaluation, ItemTable, SeedEvidence, evaluate};

const MASTER: u64 = 0x424C_5554_4341_4C31; // "BLUTCAL1"
const B: u32 = 999;
const SIMS: usize = 200;
const FALSIFY: usize = 400;

// ── binomial bounds ─────────────────────────────────────────────────

/// P(X = k) for k = 0..=n, X ~ Binomial(n, p).
fn pmf(n: usize, p: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n + 1);
    let mut cur = exp(n as f64 * ln(1.0 - p));
    out.push(cur);
    for k in 0..n {
        cur *= (n - k) as f64 / (k + 1) as f64 * p / (1.0 - p);
        out.push(cur);
    }
    out
}

/// The exact 99% upper quantile of Binomial(n, alpha): the smallest `k` with
/// `P(X <= k) >= 0.99`.
fn bound(n: usize, alpha: f64) -> usize {
    quantile(n, alpha, 0.99)
}

fn quantile(n: usize, p: f64, q: f64) -> usize {
    let mut cdf = 0.0;
    for (k, mass) in pmf(n, p).into_iter().enumerate() {
        cdf += mass;
        if cdf >= q {
            return k;
        }
    }
    n
}

/// The two-sided 99% interval of Binomial(n, p).
fn interval(n: usize, p: f64) -> (usize, usize) {
    (quantile(n, p, 0.005), quantile(n, p, 0.995))
}

// ── the simulator ───────────────────────────────────────────────────

struct Sim {
    rng: Rng,
    spare: Option<f64>,
}

impl Sim {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            spare: None,
        }
    }

    /// A standard normal draw (Marsaglia's polar method).
    fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.rng.next_f64() - 1.0;
            let v = 2.0 * self.rng.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let f = sqrt(-2.0 * ln(s) / s);
                self.spare = Some(v * f);
                return u * f;
            }
        }
    }

    fn normals(&mut self, n: usize, sd: f64) -> Vec<f64> {
        (0..n).map(|_| sd * self.normal()).collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct Design {
    items: usize,
    /// Items are split evenly into this many clusters; 0 for none.
    clusters: usize,
    /// The arm x cluster effect's standard deviation.
    cluster_sd: f64,
    sigma_seed: f64,
    binary: bool,
}

impl Design {
    fn items(items: usize) -> Self {
        Self {
            items,
            clusters: 0,
            cluster_sd: 0.0,
            sigma_seed: 0.0,
            binary: false,
        }
    }
}

/// The items of one simulation: their ids, clusters and difficulty per metric.
struct World {
    design: Design,
    ids: Vec<String>,
    clusters: Vec<Option<String>>,
    cluster_of: Vec<usize>,
    difficulty: BTreeMap<String, Vec<f64>>,
}

impl World {
    fn new(sim: &mut Sim, design: Design, metrics: &[&str]) -> Self {
        let ids: Vec<String> = (0..design.items).map(|i| format!("i{i:05}")).collect();
        let per = if design.clusters == 0 {
            1
        } else {
            design.items.div_ceil(design.clusters)
        };
        let cluster_of: Vec<usize> = (0..design.items).map(|i| i / per).collect();
        let clusters = cluster_of
            .iter()
            .map(|&c| (design.clusters > 0).then(|| format!("c{c:04}")))
            .collect();
        let difficulty = metrics
            .iter()
            .map(|m| (m.to_string(), sim.normals(design.items, 1.0)))
            .collect();
        Self {
            design,
            ids,
            clusters,
            cluster_of,
            difficulty,
        }
    }

    /// One trained checkpoint's scores, per metric, with true effects
    /// `delta` (0 when absent) and checkpoint effect `s`.
    fn checkpoint(
        &self,
        sim: &mut Sim,
        delta: &BTreeMap<&str, f64>,
        s: f64,
    ) -> BTreeMap<String, Vec<f64>> {
        let d = self.design;
        self.difficulty
            .iter()
            .map(|(metric, a)| {
                let shift = delta.get(metric.as_str()).copied().unwrap_or(0.0);
                let n_clusters = self.cluster_of.last().map_or(0, |&c| c + 1);
                let v = if d.clusters > 0 {
                    sim.normals(n_clusters, d.cluster_sd)
                } else {
                    Vec::new()
                };
                let scores = (0..d.items)
                    .map(|i| {
                        let cluster = v.get(self.cluster_of[i]).copied().unwrap_or(0.0);
                        let latent = a[i] + s + cluster + shift + sim.normal();
                        if d.binary {
                            if latent > 0.0 { 1.0 } else { 0.0 }
                        } else {
                            latent
                        }
                    })
                    .collect();
                (metric.clone(), scores)
            })
            .collect()
    }

    /// A trained checkpoint: its seed effect drawn from `sigma_seed`.
    fn trained(&self, sim: &mut Sim, delta: &BTreeMap<&str, f64>) -> BTreeMap<String, Vec<f64>> {
        let s = self.design.sigma_seed * sim.normal();
        self.checkpoint(sim, delta, s)
    }

    /// The evidence of a checkpoint with `scores`, its items attached when
    /// `items`, and clusters dropped when `!clusters`.
    fn evidence(
        &self,
        scores: &BTreeMap<String, Vec<f64>>,
        seed: u64,
        model: &str,
        fingerprint: &str,
        items: bool,
        clusters: bool,
    ) -> SeedEvidence {
        let n = self.design.items as u64;
        let metrics = scores
            .iter()
            .map(|(m, s)| {
                let value = s.iter().sum::<f64>() / s.len() as f64;
                let score = MetricScore::measured(value, n, Aggregate::Mean)
                    .with_items(Some(ItemScoresRef::new(format!("sha-{model}"), n, "ids")));
                (m.clone(), score)
            })
            .collect();
        let subject = ScoredSubject::Trial {
            arm: "arm".into(),
            trial_id: format!("cal.{model}"),
            seed,
            seed_index: 0,
            run_uid: format!("job-{model}"),
            model_id: model.into(),
            config_fingerprint: fingerprint.into(),
        };
        let card = Scorecard::new(
            "cal",
            "default",
            subject,
            "suite",
            metrics,
            ScoreProvenance::new("job", Vec::new()),
        );
        let mut e = SeedEvidence::scored(seed, 0, card);
        if items {
            let clusters = if clusters {
                self.clusters.clone()
            } else {
                vec![None; self.ids.len()]
            };
            let table = ItemTable::from_columns(
                self.ids.clone(),
                clusters,
                vec![None; self.ids.len()],
                scores
                    .iter()
                    .map(|(m, s)| (m.clone(), s.iter().map(|&x| Some(x)).collect()))
                    .collect(),
            );
            for m in scores.keys() {
                e = e.with_item_table(m.clone(), table.clone());
            }
        }
        e
    }
}

fn policy(targets: &[(&str, f64)], guardrails: &[(&str, f64)]) -> MetricSet {
    let mut metrics: Vec<MetricPolicy> = targets
        .iter()
        .map(|&(m, effect)| {
            MetricPolicy::new(m, Direction::Maximize, MetricRole::Target)
                .with_min_effect(Some(effect))
        })
        .collect();
    metrics.extend(guardrails.iter().map(|&(m, margin)| {
        MetricPolicy::new(m, Direction::Maximize, MetricRole::Guardrail).with_margin(Some(margin))
    }));
    MetricSet::new(metrics).with_stats(StatsPolicy::new().with_resamples(B))
}

fn names(set: &MetricSet) -> Vec<&str> {
    set.metrics.iter().map(|m| m.metric.as_str()).collect()
}

fn reseed(set: &MetricSet, seed: u64) -> MetricSet {
    let mut set = set.clone();
    set.stats.rng_seed = seed;
    set
}

fn promoted(e: &Evaluation) -> bool {
    matches!(e.decision, Decision::Promote)
}

fn outcome(e: &Evaluation, metric: &str) -> MetricOutcome {
    e.metrics
        .iter()
        .find(|m| m.metric == metric)
        .map(|m| m.outcome.clone())
        .expect("metric")
}

/// One checkpoint-level comparison: the champion checkpoint against
/// `arm_seeds` arm checkpoints, with true effects `delta`.
#[allow(clippy::too_many_arguments)]
fn checkpoint_eval(
    sim: &mut Sim,
    design: Design,
    set: &MetricSet,
    delta: &BTreeMap<&str, f64>,
    arm_seeds: usize,
    family: u32,
    look: u32,
    clusters: bool,
) -> Evaluation {
    let world = World::new(sim, design, &names(set));
    let none = BTreeMap::new();
    let champion = world.trained(sim, &none);
    let champion = world.evidence(&champion, 0, "champion", "fp-c", true, clusters);
    let arm: Vec<SeedEvidence> = (0..arm_seeds)
        .map(|k| {
            let scores = world.trained(sim, delta);
            let mut e = world.evidence(
                &scores,
                k as u64,
                &format!("arm{k}"),
                "fp-a",
                true,
                clusters,
            );
            e.seed_index = k as u32;
            e
        })
        .collect();
    let set = reseed(set, sim.rng.next_u64());
    evaluate(
        &set,
        &ChampionEvidence::new(champion),
        &ArmEvidence::new(arm).with_family_size(family),
        &[],
        look,
    )
    .expect("evaluates")
}

/// One config-level comparison: `champion_seeds` seeds of the champion's
/// config against `arm_seeds` of the arm's.
fn config_eval(
    sim: &mut Sim,
    design: Design,
    set: &MetricSet,
    delta: &BTreeMap<&str, f64>,
    champion_seeds: usize,
    arm_seeds: usize,
) -> Evaluation {
    let world = World::new(sim, design, &names(set));
    let none = BTreeMap::new();
    let seeds = |sim: &mut Sim, n: usize, side: &str, delta: &BTreeMap<&str, f64>| {
        (0..n)
            .map(|k| {
                let scores = world.trained(sim, delta);
                let mut e = world.evidence(
                    &scores,
                    k as u64,
                    &format!("{side}{k}"),
                    &format!("fp-{side}"),
                    false,
                    false,
                );
                e.seed_index = k as u32;
                e
            })
            .collect::<Vec<_>>()
    };
    let champion = seeds(sim, champion_seeds, "c", &none);
    let arm = seeds(sim, arm_seeds, "a", delta);
    let set = reseed(set, sim.rng.next_u64());
    evaluate(
        &set,
        &ChampionEvidence::new(champion[0].clone()).with_config_seeds(champion),
        &ArmEvidence::new(arm),
        &[],
        1,
    )
    .expect("evaluates")
}

/// Print a count against its bound, so a run's log shows the margins.
fn report(what: &str, count: usize, sims: usize, bound: usize) {
    eprintln!("  count {what}: {count} of {sims}, bound {bound}");
}

fn timed<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    eprintln!("calibration {name}: {:.2?}", start.elapsed());
    out
}

fn null() -> BTreeMap<&'static str, f64> {
    BTreeMap::new()
}

// ── error rates ─────────────────────────────────────────────────────

#[test]
fn raw_p_values_are_calibrated() {
    timed("raw", || {
        let set = policy(&[("m", 0.0)], &[]);
        for items in [50, 12] {
            let mut sim = Sim::new(MASTER ^ 1 ^ items as u64);
            let p: Vec<f64> = (0..SIMS)
                .map(|_| {
                    let e = checkpoint_eval(
                        &mut sim,
                        Design::items(items),
                        &set,
                        &null(),
                        1,
                        1,
                        1,
                        true,
                    );
                    e.metrics[0].p_better_raw.expect("tested")
                })
                .collect();
            let small = p.iter().filter(|&&p| p <= 0.05).count();
            report(
                &format!("raw p <= 0.05 at {items} items"),
                small,
                SIMS,
                bound(SIMS, 0.05),
            );
            assert!(small <= bound(SIMS, 0.05), "{items} items: {small}");
            let half = p.iter().filter(|&&p| p <= 0.5).count();
            let (lo, hi) = interval(SIMS, 0.5);
            assert!(
                (lo..=hi).contains(&half),
                "{items} items: {half} not in {lo}..={hi}"
            );
        }
    });
}

#[test]
fn a_against_a_rarely_promotes() {
    timed("A/A", || {
        let mut set = policy(&[("acc", 0.1)], &[("lat", 0.1)]);
        set.metrics.push(MetricPolicy::new(
            "time",
            Direction::Minimize,
            MetricRole::Cost,
        ));
        let mut sim = Sim::new(MASTER ^ 2);
        let promotes = (0..SIMS)
            .filter(|_| {
                promoted(&checkpoint_eval(
                    &mut sim,
                    Design::items(50),
                    &set,
                    &null(),
                    1,
                    1,
                    1,
                    true,
                ))
            })
            .count();
        report("A/A promotions", promotes, SIMS, bound(SIMS, 0.05));
        assert!(promotes <= bound(SIMS, 0.05), "{promotes}");
    });
}

#[test]
fn holm_keeps_five_null_targets_at_alpha() {
    timed("Holm", || {
        let targets = [
            ("t1", 0.0),
            ("t2", 0.0),
            ("t3", 0.0),
            ("t4", 0.0),
            ("t5", 0.0),
        ];
        let set = policy(&targets, &[]);
        let mut sim = Sim::new(MASTER ^ 3);
        let wins = (0..SIMS)
            .filter(|_| {
                let e = checkpoint_eval(&mut sim, Design::items(40), &set, &null(), 1, 1, 1, true);
                e.metrics.iter().any(|m| m.outcome == MetricOutcome::Win)
            })
            .count();
        report("Holm family-wise wins", wins, SIMS, bound(SIMS, 0.05));
        assert!(wins <= bound(SIMS, 0.05), "{wins}");
    });
}

#[test]
fn a_guardrail_at_its_margin_rarely_passes() {
    timed("guardrail", || {
        for binary in [false, true] {
            for items in [30, 200] {
                let margin = if binary { 0.05 } else { 0.25 };
                // A binary score is 1 with probability Phi(delta / sqrt 2)
                // (difficulty and noise are N(0, 1)), so this latent shift
                // costs exactly `margin` of accuracy.
                let shift = if binary {
                    SQRT_2 * ppf(0.5 - margin)
                } else {
                    -margin
                };
                let set = policy(&[("t", 0.0)], &[("g", margin)]);
                let design = Design {
                    binary,
                    ..Design::items(items)
                };
                let delta = BTreeMap::from([("g", shift)]);
                let mut sim = Sim::new(MASTER ^ 4 ^ items as u64 ^ u64::from(binary) << 20);
                let passes = (0..SIMS)
                    .filter(|_| {
                        let e = checkpoint_eval(&mut sim, design, &set, &delta, 1, 1, 1, true);
                        outcome(&e, "g") == MetricOutcome::Pass
                    })
                    .count();
                let what = format!("guardrail passes, binary {binary}, {items} items");
                report(&what, passes, SIMS, bound(SIMS, 0.05));
                assert!(passes <= bound(SIMS, 0.05), "{what}: {passes}");
            }
        }
    });
}

fn clustered() -> Design {
    Design {
        clusters: 20,
        cluster_sd: 0.5,
        ..Design::items(400)
    }
}

#[test]
fn clustered_a_against_a_is_calibrated_when_analysed_with_clusters() {
    timed("clustered A/A", || {
        let set = policy(&[("m", 0.0)], &[]);
        let mut sim = Sim::new(MASTER ^ 5);
        let promotes = (0..SIMS)
            .filter(|_| {
                promoted(&checkpoint_eval(
                    &mut sim,
                    clustered(),
                    &set,
                    &null(),
                    1,
                    1,
                    1,
                    true,
                ))
            })
            .count();
        report(
            "clustered A/A promotions",
            promotes,
            SIMS,
            bound(SIMS, 0.05),
        );
        assert!(promotes <= bound(SIMS, 0.05), "{promotes}");
    });
}

#[test]
fn config_level_a_against_a_is_calibrated() {
    timed("config A/A", || {
        let set = policy(&[("m", 0.0)], &[]);
        let set = MetricSet::new(set.metrics.clone())
            .with_stats(set.stats.clone().with_level(StatsLevel::Config));
        let design = Design {
            sigma_seed: 0.5,
            ..Design::items(20)
        };
        for n in [4, 5] {
            let mut sim = Sim::new(MASTER ^ 6 ^ n as u64);
            let promotes = (0..SIMS)
                .filter(|_| {
                    let e = config_eval(&mut sim, design, &set, &null(), n, n);
                    assert_eq!(e.level, StatsLevel::Config);
                    promoted(&e)
                })
                .count();
            report(
                &format!("config A/A {n}v{n} promotions"),
                promotes,
                SIMS,
                bound(SIMS, 0.05),
            );
            assert!(promotes <= bound(SIMS, 0.05), "{n}v{n}: {promotes}");
        }
    });
}

#[test]
fn auto_a_against_a_at_five_seeds_is_calibrated() {
    timed("auto A/A", || {
        let set = policy(&[("m", 0.0)], &[]);
        let stats = set
            .stats
            .clone()
            .with_level(StatsLevel::Auto)
            .with_max_looks(2u32);
        let set = MetricSet::new(set.metrics.clone()).with_stats(stats);
        let design = Design {
            sigma_seed: 0.5,
            ..Design::items(20)
        };
        let mut sim = Sim::new(MASTER ^ 7);
        let promotes = (0..SIMS)
            .filter(|_| {
                let e = config_eval(&mut sim, design, &set, &null(), 5, 5);
                assert_eq!(e.level, StatsLevel::Config);
                assert_eq!(e.alpha_effective, 0.025);
                promoted(&e)
            })
            .count();
        report(
            "auto A/A 5v5 promotions",
            promotes,
            SIMS,
            bound(SIMS, 0.025),
        );
        assert!(promotes <= bound(SIMS, 0.025), "{promotes}");
    });
}

/// Promotions over `looks` nested looks at 40, 80, ... items, each tested at
/// `alpha / looks`; or, `naive`, each at the full alpha as if it were the
/// first and only look.
fn looks_promotions(seed: u64, sims: usize, looks: u32, naive: bool) -> usize {
    let set = policy(&[("m", 0.0)], &[]);
    let max_looks = if naive { 1 } else { looks };
    let set =
        MetricSet::new(set.metrics.clone()).with_stats(set.stats.clone().with_max_looks(max_looks));
    let mut sim = Sim::new(seed);
    (0..sims)
        .filter(|_| {
            let all = 40 * looks as usize;
            let world = World::new(&mut sim, Design::items(all), &["m"]);
            let champion = world.trained(&mut sim, &null());
            let arm = world.trained(&mut sim, &null());
            let rng_seed = sim.rng.next_u64();
            (1..=looks).any(|look| {
                let n = 40 * look as usize;
                let cut = |scores: &BTreeMap<String, Vec<f64>>| {
                    scores
                        .iter()
                        .map(|(m, s)| (m.clone(), s[..n].to_vec()))
                        .collect::<BTreeMap<_, _>>()
                };
                let part = World {
                    design: Design::items(n),
                    ids: world.ids[..n].to_vec(),
                    clusters: world.clusters[..n].to_vec(),
                    cluster_of: world.cluster_of[..n].to_vec(),
                    difficulty: BTreeMap::new(),
                };
                let c = part.evidence(&cut(&champion), 0, "champion", "fp-c", true, true);
                let a = part.evidence(&cut(&arm), 0, "arm0", "fp-a", true, true);
                let e = evaluate(
                    &reseed(&set, rng_seed),
                    &ChampionEvidence::new(c),
                    &ArmEvidence::new(vec![a]),
                    &[],
                    if naive { 1 } else { look },
                )
                .expect("evaluates");
                promoted(&e)
            })
        })
        .count()
}

#[test]
fn three_looks_with_items_added_stay_at_alpha() {
    timed("looks", || {
        let promotes = looks_promotions(MASTER ^ 8, SIMS, 3, false);
        report("promotions over 3 looks", promotes, SIMS, bound(SIMS, 0.05));
        assert!(promotes <= bound(SIMS, 0.05), "{promotes}");
    });
}

/// Over a family of 16 null generated arms, each a call of its own against
/// one champion, any false promotion counts.
fn family_promotions(seed: u64, sims: usize, family: u32) -> usize {
    let set = policy(&[("m", 0.0)], &[]);
    let mut sim = Sim::new(seed);
    (0..sims)
        .filter(|_| {
            let world = World::new(&mut sim, Design::items(30), &["m"]);
            let champion = world.trained(&mut sim, &null());
            let champion = world.evidence(&champion, 0, "champion", "fp-c", true, true);
            let rng_seed = sim.rng.next_u64();
            let mut any = false;
            for arm in 0..16 {
                let scores = world.trained(&mut sim, &null());
                let a = world.evidence(&scores, 0, &format!("arm{arm}"), "fp-a", true, true);
                let e = evaluate(
                    &reseed(&set, rng_seed ^ arm),
                    &ChampionEvidence::new(champion.clone()),
                    &ArmEvidence::new(vec![a]).with_family_size(family),
                    &[],
                    1,
                )
                .expect("evaluates");
                any |= promoted(&e);
            }
            any
        })
        .count()
}

#[test]
fn a_generated_family_shares_alpha() {
    timed("family", || {
        let promotes = family_promotions(MASTER ^ 9, SIMS, 16);
        report("family promotions", promotes, SIMS, bound(SIMS, 0.05));
        assert!(promotes <= bound(SIMS, 0.05), "{promotes}");
    });
}

#[test]
fn the_production_resample_count_is_calibrated_too() {
    timed("A/A at 9999", || {
        let mut set = policy(&[("acc", 0.1)], &[("lat", 0.1)]);
        set.stats.resamples = 9999;
        let mut sim = Sim::new(MASTER ^ 10);
        let sims = 50;
        let promotes = (0..sims)
            .filter(|_| {
                let e = checkpoint_eval(&mut sim, Design::items(50), &set, &null(), 1, 1, 1, true);
                assert_eq!(e.resamples, 9999);
                promoted(&e)
            })
            .count();
        report("A/A promotions at 9999", promotes, sims, bound(sims, 0.05));
        assert!(promotes <= bound(sims, 0.05), "{promotes}");
    });
}

// ── power ───────────────────────────────────────────────────────────

#[test]
fn checkpoint_power_meets_the_needs_it_states() {
    timed("checkpoint power", || {
        let effect = 0.5;
        // d = (a + delta + e1) - (a + e2): sd sqrt 2 per item.
        let sd = SQRT_2;
        for (replication, seeds) in [(Replication::FirstSeed, 1), (Replication::EachSeed, 2)] {
            let set = policy(&[("t", effect)], &[("g", effect)]);
            let set = MetricSet::new(set.metrics.clone())
                .with_stats(set.stats.clone().with_replication(replication));
            let levels = Levels::new(&set, 1, Levels::tested_seeds(replication, seeds));
            let items = needs::checkpoint_items(&set, &levels, |_| Some((sd, 1.0))).expect("items")
                as usize;
            let delta = BTreeMap::from([("t", effect)]);
            let mut sim = Sim::new(MASTER ^ 11 ^ seeds as u64);
            let promotes = (0..SIMS)
                .filter(|_| {
                    promoted(&checkpoint_eval(
                        &mut sim,
                        Design::items(items),
                        &set,
                        &delta,
                        seeds,
                        1,
                        1,
                        true,
                    ))
                })
                .count();
            eprintln!("checkpoint power, {seeds} seed(s), {items} items: {promotes}/{SIMS}");
            assert!(
                promotes >= 140,
                "{seeds} seed(s), {items} items: {promotes}"
            );
        }
    });
}

#[test]
fn config_power_meets_the_needs_it_states() {
    timed("config power", || {
        let effect = 0.7;
        let items = 100;
        let design = Design {
            sigma_seed: 0.5,
            ..Design::items(items)
        };
        // A seed's value is mean(a) + s + mean(e) + delta; mean(a) is shared.
        let sigma = sqrt(0.25 + 1.0 / items as f64);
        let set = policy(&[("t", effect)], &[]);
        let set = MetricSet::new(set.metrics.clone())
            .with_stats(set.stats.clone().with_level(StatsLevel::Config));
        let levels = Levels::new(&set, 1, 1);
        let seeds = needs::config_seeds(&set, &levels, 4, |_| Some(sigma))
            .per_arm
            .expect("seeds") as usize;
        let delta = BTreeMap::from([("t", effect)]);
        let mut sim = Sim::new(MASTER ^ 12);
        let promotes = (0..SIMS)
            .filter(|_| promoted(&config_eval(&mut sim, design, &set, &delta, 4, seeds)))
            .count();
        eprintln!("config power, {seeds} seeds against 4: {promotes}/{SIMS}");
        assert!(promotes >= 140, "{seeds} seeds: {promotes}");
    });
}

// ── falsification: wrong analyses must be caught ────────────────────

#[test]
fn unadjusted_targets_are_caught() {
    timed("falsify: unadjusted", || {
        let targets = [
            ("t1", 0.0),
            ("t2", 0.0),
            ("t3", 0.0),
            ("t4", 0.0),
            ("t5", 0.0),
        ];
        let set = policy(&targets, &[]);
        let mut sim = Sim::new(MASTER ^ 13);
        let wins = (0..FALSIFY)
            .filter(|_| {
                let e = checkpoint_eval(&mut sim, Design::items(40), &set, &null(), 1, 1, 1, true);
                e.metrics
                    .iter()
                    .any(|m| m.p_better_raw.is_some_and(|p| p <= 0.05))
            })
            .count();
        report(
            "unadjusted family-wise wins",
            wins,
            FALSIFY,
            bound(FALSIFY, 0.05),
        );
        assert!(wins > bound(FALSIFY, 0.05), "{wins}");
    });
}

#[test]
fn ignoring_clusters_is_caught() {
    timed("falsify: no clusters", || {
        let set = policy(&[("m", 0.0)], &[]);
        let mut sim = Sim::new(MASTER ^ 14);
        let promotes = (0..FALSIFY)
            .filter(|_| {
                promoted(&checkpoint_eval(
                    &mut sim,
                    clustered(),
                    &set,
                    &null(),
                    1,
                    1,
                    1,
                    false,
                ))
            })
            .count();
        report(
            "promotions ignoring clusters",
            promotes,
            FALSIFY,
            bound(FALSIFY, 0.05),
        );
        assert!(promotes > bound(FALSIFY, 0.05), "{promotes}");
    });
}

#[test]
fn a_full_alpha_at_every_look_is_caught() {
    timed("falsify: looks", || {
        // Five looks, each at the full alpha, as if each were the only one.
        let promotes = looks_promotions(MASTER ^ 15, FALSIFY, 5, true);
        report(
            "promotions at full alpha per look",
            promotes,
            FALSIFY,
            bound(FALSIFY, 0.05),
        );
        assert!(promotes > bound(FALSIFY, 0.05), "{promotes}");
    });
}

#[test]
fn a_full_alpha_for_every_generated_arm_is_caught() {
    timed("falsify: family", || {
        let promotes = family_promotions(MASTER ^ 16, FALSIFY, 1);
        report(
            "promotions at full alpha per arm",
            promotes,
            FALSIFY,
            bound(FALSIFY, 0.05),
        );
        assert!(promotes > bound(FALSIFY, 0.05), "{promotes}");
    });
}

#[test]
fn pooling_items_across_seeds_is_caught() {
    timed("falsify: pooling", || {
        // A config claim from items averaged over each side's four seeds,
        // tested as if one checkpoint against another.
        let set = policy(&[("m", 0.0)], &[]);
        let design = Design {
            sigma_seed: 0.5,
            ..Design::items(100)
        };
        let mut sim = Sim::new(MASTER ^ 17);
        let promotes = (0..FALSIFY)
            .filter(|_| {
                let world = World::new(&mut sim, design, &["m"]);
                let pooled = |sim: &mut Sim| {
                    let mut sum = vec![0.0; design.items];
                    for _ in 0..4 {
                        let scores = world.trained(sim, &null());
                        for (s, x) in sum.iter_mut().zip(&scores["m"]) {
                            *s += x / 4.0;
                        }
                    }
                    BTreeMap::from([("m".to_string(), sum)])
                };
                let c = pooled(&mut sim);
                let a = pooled(&mut sim);
                let c = world.evidence(&c, 0, "champion", "fp-c", true, true);
                let a = world.evidence(&a, 0, "arm0", "fp-a", true, true);
                let e = evaluate(
                    &reseed(&set, sim.rng.next_u64()),
                    &ChampionEvidence::new(c),
                    &ArmEvidence::new(vec![a]),
                    &[],
                    1,
                )
                .expect("evaluates");
                promoted(&e)
            })
            .count();
        report(
            "promotions pooling items over seeds",
            promotes,
            FALSIFY,
            bound(FALSIFY, 0.05),
        );
        assert!(promotes > bound(FALSIFY, 0.05), "{promotes}");
    });
}

#[test]
fn the_bounds_are_binomial_quantiles() {
    // Binomial(200, 0.05): mean 10, P(X <= 17) < 0.99 <= P(X <= 18).
    assert_eq!(bound(200, 0.05), 18);
    let (lo, hi) = interval(200, 0.5);
    assert_eq!((lo, hi), (82, 118));
}
