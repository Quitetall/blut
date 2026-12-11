// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The fingerprint that names a config, so two runs of it can be told from two
//! different ones.
//!
//! Every package that needs one calls [`arm_fingerprint`]. A second
//! implementation would silently split the replicates of a config.

use serde_json::Value;

use crate::framework::cache::CacheHandle;

const TAG: &[u8] = b"blut.arm.fingerprint.v1";

/// The fingerprint of `target_id` (a recipe, or `node` for a script) run with
/// `args`: 64 hex digits, whatever the order of the keys.
///
/// `trial_keys` are dotted paths left out of it: the seed and the run name.
/// They are what differs between replicates, and the run ledger groups
/// replicates by this value.
pub fn arm_fingerprint(target_id: &str, args: &Value, trial_keys: &[String]) -> String {
    let mut args = args.clone();
    for key in trial_keys {
        remove_path(&mut args, key);
    }
    super::ids::digest(&[
        TAG,
        &CacheHandle::canonical_json_bytes(&Value::from(target_id)),
        &CacheHandle::canonical_json_bytes(&args),
    ])
}

/// Remove the value at the dotted `path`, if there is one.
fn remove_path(value: &mut Value, path: &str) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    match path.split_once('.') {
        None => {
            object.remove(path);
        }
        Some((head, rest)) => {
            if let Some(child) = object.get_mut(head) {
                remove_path(child, rest);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn paths_reach_into_objects_and_stop_at_anything_else() {
        let mut args = json!({"seed": 1, "train": {"seed": 2, "lr": 3}, "list": [{"seed": 4}]});
        for path in [
            "seed",
            "train.seed",
            "train.lr.x",
            "absent.seed",
            "list.seed",
        ] {
            remove_path(&mut args, path);
        }
        assert_eq!(args, json!({"train": {"lr": 3}, "list": [{"seed": 4}]}));
    }
}
