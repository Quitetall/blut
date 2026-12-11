// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The numerical building blocks against references: the random streams, the
//! normal distribution, Holm's adjustment, and the two permutation tests.

use blut_stats::holm::{adjust, holm};
use blut_stats::normal::{cdf, ppf};
use blut_stats::paired::{PairedUnits, sign_flip, sign_flip_one, statistic};
use blut_stats::rng::{Rng, SplitMix64, fnv1a64, stream_seed};
use blut_stats::seeds::{is_exact, min_exact_p};
use blut_stats::{Alternative, seed_permutation};
use blut_types::experiment::TargetRule;

// ── random streams ──────────────────────────────────────────────────

/// The reference vectors of Vigna's C code: SplitMix64 from 1234567, and
/// xoshiro256** from the state [1, 2, 3, 4].
#[test]
fn the_generators_match_their_reference_outputs() {
    let mut sm = SplitMix64::new(1_234_567);
    let got: Vec<u64> = (0..8).map(|_| sm.next_u64()).collect();
    assert_eq!(
        got,
        [
            6_457_827_717_110_365_317,
            3_203_168_211_198_807_973,
            9_817_491_932_198_370_423,
            4_593_380_528_125_082_431,
            16_408_922_859_458_223_821,
            7_804_594_928_223_864_054,
            10_895_525_637_215_051_397,
            5_078_158_048_327_840_177,
        ]
    );
    let mut x = Rng::from_state([1, 2, 3, 4]);
    let got: Vec<u64> = (0..8).map(|_| x.next_u64()).collect();
    assert_eq!(
        got,
        [
            11_520,
            0,
            1_509_978_240,
            1_215_971_899_390_074_240,
            1_216_172_134_540_287_360,
            607_988_272_756_665_600,
            16_172_922_978_634_559_625,
            8_476_171_486_693_032_832,
        ]
    );
    // Seeded the engine's way: four SplitMix64 outputs from 0.
    let mut rng = Rng::new(0);
    let got: Vec<u64> = (0..8).map(|_| rng.next_u64()).collect();
    assert_eq!(
        got,
        [
            11_091_344_671_253_066_420,
            13_793_997_310_169_335_082,
            1_900_383_378_846_508_768,
            7_684_712_102_626_143_532,
            13_521_403_990_117_723_737,
            18_442_103_541_295_991_498,
            7_788_427_924_976_520_344,
            9_881_088_229_871_127_103,
        ]
    );
}

#[test]
fn each_metric_and_look_has_its_own_stream() {
    let base = 0x424C_5554_4558_5031;
    assert_eq!(
        stream_seed(base, "accuracy", 1),
        base ^ fnv1a64(b"accuracy") ^ 1
    );
    assert_ne!(
        stream_seed(base, "accuracy", 1),
        stream_seed(base, "accuracy", 2)
    );
    assert_ne!(
        stream_seed(base, "accuracy", 1),
        stream_seed(base, "nll", 1)
    );
}

// ── the normal distribution ─────────────────────────────────────────

#[test]
fn the_normal_matches_mpmath() {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/normal_ref.txt"),
    )
    .expect("normal_ref.txt");
    let (mut ppfs, mut cdfs) = (0, 0);
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let (x, want): (f64, f64) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
        let got = match fields[0] {
            "ppf" => {
                ppfs += 1;
                ppf(x)
            }
            "cdf" => {
                cdfs += 1;
                cdf(x)
            }
            other => panic!("unknown line kind {other}"),
        };
        assert!((got - want).abs() <= 1e-12, "{line}: got {got:e}");
    }
    assert_eq!((ppfs, cdfs), (6, 11));
}

// ── Holm ────────────────────────────────────────────────────────────

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-15)
}

#[test]
fn holm_matches_hand_computed_values() {
    // k = 1: unchanged.
    assert!(close(&holm(&[0.03]), &[0.03]));
    // k = 2: sorted 0.01, 0.04 -> 2 * 0.01, max(0.02, 1 * 0.04).
    assert!(close(&holm(&[0.04, 0.01]), &[0.04, 0.02]));
    // k = 3: 0.01 * 3 = 0.03; 0.02 * 2 = 0.04; 0.5 * 1 = 0.5.
    assert!(close(&holm(&[0.5, 0.01, 0.02]), &[0.5, 0.03, 0.04]));
    // k = 4, monotone: 0.01 * 4 = 0.04; 0.011 * 3 = 0.033 -> 0.04;
    // 0.02 * 2 = 0.04; 0.03 * 1 = 0.03 -> 0.04.
    assert!(close(
        &holm(&[0.03, 0.02, 0.011, 0.01]),
        &[0.04, 0.04, 0.04, 0.04]
    ));
    // k = 5, capped: 0.3 * 5 = 1.5 -> 1.
    assert!(close(
        &holm(&[0.3, 0.4, 0.5, 0.6, 0.7]),
        &[1.0, 1.0, 1.0, 1.0, 1.0]
    ));
    // k = 5, mixed.
    assert!(close(
        &holm(&[0.001, 0.2, 0.01, 0.04, 0.03]),
        &[0.005, 0.2, 0.04, 0.09, 0.09]
    ));
}

#[test]
fn holm_is_monotone_capped_and_skipped_under_all() {
    let p = [0.2, 0.001, 0.04, 0.9, 0.012, 0.3, 0.03];
    let adj = holm(&p);
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    for w in order.windows(2) {
        assert!(adj[w[0]] <= adj[w[1]]);
    }
    assert!(adj.iter().zip(&p).all(|(a, p)| *a >= *p && *a <= 1.0));
    assert_eq!(adjust(&p, TargetRule::All), p.to_vec());
    assert_eq!(adjust(&p, TargetRule::Any), adj);
}

// ── the paired test ─────────────────────────────────────────────────

fn units(d: &[f64]) -> PairedUnits {
    PairedUnits::unweighted(d.to_vec()).unwrap()
}

#[test]
fn exact_and_monte_carlo_agree() {
    // 18 units: the engine samples. Count all 2^18 assignments here.
    let d = [
        0.8, -0.2, 0.5, 1.1, 0.3, -0.4, 0.9, 0.2, 0.6, -0.1, 0.7, 0.05, 0.4, -0.3, 0.15, -0.6,
        -0.05, 0.1,
    ];
    let w = vec![1.0; d.len()];
    let t_obs = statistic(&d, &w);
    let (mut up, mut down) = (0u64, 0u64);
    let mut y = d.to_vec();
    for mask in 0u32..(1 << d.len()) {
        for (i, yi) in y.iter_mut().enumerate() {
            *yi = if mask >> i & 1 == 1 { -d[i] } else { d[i] };
        }
        let t = statistic(&y, &w);
        up += u64::from(t >= t_obs - 1e-9);
        down += u64::from(t <= t_obs + 1e-9);
    }
    let total = f64::from(1u32 << d.len());
    let exact = (up as f64 / total, down as f64 / total);
    let b = 20_000u32;
    let mc = sign_flip(&units(&d), 0.0, b, 99).unwrap();
    assert!(!mc.exact);
    for (e, m) in [(exact.0, mc.greater), (exact.1, mc.less)] {
        let tol = 3.0 * (e * (1.0 - e) / f64::from(b)).sqrt();
        assert!(
            (e - m).abs() <= tol,
            "exact {e}, monte carlo {m}, tolerance {tol}"
        );
    }
    // At 16 units the engine counts every assignment.
    assert!(sign_flip(&units(&d[..16]), 0.0, b, 99).unwrap().exact);
}

#[test]
fn monte_carlo_p_is_never_zero_and_agrees_with_its_own_resamples() {
    // 40 units all clearly positive: no flip reaches the observed statistic.
    let d: Vec<f64> = (0..40).map(|i| 1.0 + f64::from(i) / 40.0).collect();
    let t = sign_flip(&units(&d), 0.0, 999, 5).unwrap();
    assert!(!t.exact);
    assert_eq!(t.greater, 1.0 / 1000.0);
    assert_eq!(t.min_p, 1.0 / 1000.0);
    assert_eq!(t.less, 1.0);
}

#[test]
fn all_zero_differences_give_p_one() {
    for n in [5, 30] {
        let t = sign_flip(&units(&vec![0.0; n]), 0.0, 999, 1).unwrap();
        assert_eq!((t.greater, t.less, t.statistic), (1.0, 1.0, 0.0), "{n}");
    }
}

#[test]
fn the_se_zero_convention_is_the_same_for_data_and_its_identity_flip() {
    // Every difference equal: se = 0 and T = +inf, for the data and for the
    // identity flip alike, so the identity counts and p is 1/2^n, not 0.
    let d = vec![0.25; 6];
    assert_eq!(statistic(&d, &[1.0; 6]), f64::INFINITY);
    let t = sign_flip(&units(&d), 0.0, 1, 0).unwrap();
    assert_eq!(t.statistic, f64::INFINITY);
    assert_eq!(t.greater, 1.0 / 64.0);
    assert_eq!(t.less, 1.0);
    let neg = sign_flip(&units(&[-0.25; 6]), 0.0, 1, 0).unwrap();
    assert_eq!((neg.statistic, neg.less), (f64::NEG_INFINITY, 1.0 / 64.0));
}

#[test]
fn a_one_sided_test_reads_one_tail() {
    let d = [0.5, 0.4, 0.6, 0.3, -0.1, 0.45];
    let tails = sign_flip(&units(&d), 0.0, 1, 0).unwrap();
    let greater = sign_flip_one(&units(&d), 0.0, Alternative::Greater, 1, 0).unwrap();
    assert_eq!(greater.p, tails.greater);
    // 2 of 64 assignments reach it: the data, and the data with the one
    // negative difference flipped.
    assert_eq!(tails.greater, 2.0 / 64.0);
}

// ── the seed test ───────────────────────────────────────────────────

#[test]
fn the_seed_test_floors_are_one_over_the_binomial() {
    assert_eq!(min_exact_p(3, 3), 1.0 / 20.0);
    assert_eq!(min_exact_p(4, 4), 1.0 / 70.0);
    let a = [0.1, 0.2, 0.3];
    let b = [1.1, 1.2, 1.3];
    let t = seed_permutation(&a, &b, Alternative::Greater, 999, 1).unwrap();
    assert!(t.exact);
    assert_eq!((t.p, t.min_p), (1.0 / 20.0, 1.0 / 20.0));
    let a = [0.1, 0.2, 0.3, 0.4];
    let b = [1.1, 1.2, 1.3, 1.4];
    let t = seed_permutation(&a, &b, Alternative::Greater, 999, 1).unwrap();
    assert_eq!((t.p, t.min_p), (1.0 / 70.0, 1.0 / 70.0));
    let less = seed_permutation(&a, &b, Alternative::Less, 999, 1).unwrap();
    assert_eq!(less.p, 1.0);
}

#[test]
fn thirteen_seeds_a_side_are_sampled() {
    // C(20, 10) = 184 756 labellings are counted; C(22, 11) = 705 432 are not.
    assert!(is_exact(10, 10));
    assert!(!is_exact(11, 11));
    assert!(!is_exact(13, 13));
    let a: Vec<f64> = (0..13).map(|i| f64::from(i) / 13.0).collect();
    let b: Vec<f64> = a.iter().map(|x| x + 2.0).collect();
    let t = seed_permutation(&a, &b, Alternative::Greater, 999, 7).unwrap();
    assert!(!t.exact);
    assert_eq!((t.p, t.min_p), (1.0 / 1000.0, 1.0 / 1000.0));
}

#[test]
fn a_shifted_null_is_tested_by_shifting_the_challenger() {
    // The challenger is exactly 1.0 better. H0: gain <= 0.5 is rejected;
    // H0: gain <= 1.5 is not, and H0: gain >= 1.5 is.
    let a = [0.0, 0.3, -0.2, 0.1, 0.25];
    let b: Vec<f64> = [0.05, 0.2, -0.1, 0.15, 0.3]
        .iter()
        .map(|x| x + 1.0)
        .collect();
    let shift = |c: f64| -> Vec<f64> { b.iter().map(|x| x - c).collect() };
    let p = |c: f64, alt| seed_permutation(&a, &shift(c), alt, 999, 3).unwrap().p;
    assert!(p(0.5, Alternative::Greater) <= 0.05);
    assert!(p(1.5, Alternative::Greater) > 0.5);
    assert!(p(1.5, Alternative::Less) <= 0.05);
}

#[test]
fn bad_seed_input_is_refused() {
    assert!(seed_permutation(&[], &[1.0], Alternative::Greater, 9, 0).is_err());
    assert!(seed_permutation(&[f64::NAN], &[1.0], Alternative::Greater, 9, 0).is_err());
}
