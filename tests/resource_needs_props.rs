// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `ResourceNeeds` (the `--needs` / TOML `needs` spec): its `Display` form
//! parses back to the same value, and parsing arbitrary text never panics.

use std::collections::BTreeMap;

use blut_types::admission::ResourceNeeds;
use proptest::prelude::*;

fn pool_name() -> impl Strategy<Value = String> {
    "[A-Za-z0-9_.-]{1,12}"
}

fn needs() -> impl Strategy<Value = ResourceNeeds> {
    (
        any::<u32>(),
        prop_oneof![
            any::<u64>(),
            (0u64..1 << 20).prop_map(|n| n << 30),
            (0u64..1 << 20).prop_map(|n| n << 20),
        ],
        0u32..16,
        prop_oneof![
            Just(0u64),
            1u64..1 << 24,
            (1u64..1 << 10).prop_map(|g| g << 10)
        ],
        proptest::option::of(1u16..=10000),
        proptest::collection::btree_map(pool_name(), 0u32..64, 0..4),
    )
        .prop_map(
            |(cpu, ram, gpus, vram, io, pools): (_, _, _, _, _, BTreeMap<_, _>)| {
                let mut needs = ResourceNeeds::new()
                    .with_cpu_millis(cpu)
                    .with_ram_bytes(ram)
                    .with_gpu(gpus, vram);
                if let Some(weight) = io {
                    needs = needs.with_io_weight(weight);
                }
                for (name, slots) in pools {
                    needs = needs.with_pool(name, slots);
                }
                needs
            },
        )
}

proptest! {
    #[test]
    fn display_parses_back_to_the_same_needs(needs in needs()) {
        let text = needs.to_string();
        let parsed: ResourceNeeds = text
            .parse()
            .unwrap_or_else(|error| panic!("{text:?} does not parse: {error}"));
        prop_assert_eq!(&parsed, &needs);
        prop_assert_eq!(parsed.to_string(), text);
    }

    #[test]
    fn parsing_arbitrary_text_never_panics(text in ".{0,64}") {
        if let Ok(needs) = text.parse::<ResourceNeeds>() {
            // Whatever parses has a canonical form that is a fixed point.
            let canonical = needs.to_string();
            prop_assert_eq!(canonical.parse::<ResourceNeeds>().unwrap(), needs);
        }
    }

    #[test]
    fn spec_like_text_never_panics(
        text in "(cpu|ram|gpu|vram|io|pool|x)=[0-9a-zA-Z.:_-]{0,8}(,(cpu|ram|gpu|vram|io|pool)=[0-9a-zA-Z.:_-]{0,8}){0,4}"
    ) {
        let _ = text.parse::<ResourceNeeds>();
    }
}

#[test]
fn documented_examples_parse() {
    let needs: ResourceNeeds = "cpu=0.5,ram=8G,gpu=1,vram=24G,io=200,pool=licence:2"
        .parse()
        .unwrap();
    assert_eq!(needs.cpu_millis, 500);
    assert_eq!(needs.ram_bytes, 8 << 30);
    assert_eq!(needs.gpu.count, 1);
    assert_eq!(needs.gpu.min_vram_mib, 24 << 10);
    assert_eq!(needs.io.as_ref().map(|io| io.weight), Some(200));
    assert_eq!(needs.pools.get("licence"), Some(&2));
    assert_eq!(
        needs.to_string(),
        "cpu=0.5,ram=8G,gpu=1,vram=24G,io=200,pool=licence:2"
    );
}
