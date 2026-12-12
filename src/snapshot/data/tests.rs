// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of data pins.

use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, SystemTime};

use super::*;
use crate::snapshot::code::tests::{Kit, write};

fn set_mtime(path: &Path, when: SystemTime) {
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(when))
        .unwrap();
}

#[test]
fn absolute_relative_home_and_folders() {
    let mut kit = Kit::new();
    let root = kit.folder("project");
    let outside = write(&kit.path(), "datasets/train.npz", "outside the project\n");
    let p = pin(&root, outside.to_str().unwrap()).unwrap();
    assert_eq!(p.path, outside.to_str().unwrap());
    assert_eq!(p.bytes, 20);
    assert_eq!(
        p.sha256,
        faster_hex::hex_string(&Sha256::digest(b"outside the project\n"))
    );
    assert_eq!(locate(&root, &p).unwrap(), outside);

    write(&root, "data/a.bin", "a");
    write(&root, "data/sub/b.bin", "bb");
    let folder = pin(&root, "data").unwrap();
    assert_eq!(folder.path, "data");
    assert_eq!(folder.bytes, 3);
    let lines = format!(
        "a.bin\t{}\nsub/b.bin\t{}\n",
        faster_hex::hex_string(&Sha256::digest(b"a")),
        faster_hex::hex_string(&Sha256::digest(b"bb"))
    );
    assert_eq!(
        folder.sha256,
        faster_hex::hex_string(&Sha256::digest(lines.as_bytes()))
    );
    assert_eq!(locate(&root, &folder).unwrap(), root.join("data"));
    write(&root, "data/sub/c.bin", "new file");
    let err = format!("{:#}", locate(&root, &folder).unwrap_err());
    assert!(
        err.contains("data changed since this arm was submitted"),
        "{err}"
    );

    let home = kit.folder("home");
    kit.set("HOME", Some(home.clone().into_os_string()));
    write(&home, "corpus.npz", "home data");
    let p = pin(&root, "~/corpus.npz").unwrap();
    assert_eq!(p.path, home.join("corpus.npz").to_str().unwrap());

    let err = format!("{:#}", pin(&root, "data/missing.npz").unwrap_err());
    assert!(
        err.contains("data data/missing.npz does not exist"),
        "{err}"
    );
}

#[test]
fn touched_changed_and_cached() {
    let kit = Kit::new();
    let root = kit.folder("project");
    let file = write(&root, "data/train.npz", "version one");
    let pinned = pin(&root, "data/train.npz").unwrap();

    // Touched, same bytes: still found, and the cache follows the new stat.
    set_mtime(&file, SystemTime::now() - Duration::from_secs(3600));
    assert_eq!(locate(&root, &pinned).unwrap(), file);

    // A second pin of an unchanged file reads no content: with the file
    // unreadable it still succeeds from the cache.
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
    let readable = std::fs::File::open(&file).is_ok(); // true only as root
    let again = pin(&root, "data/train.npz");
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
    if !readable {
        assert_eq!(again.unwrap(), pinned);
    }
    let cache: serde_json::Value =
        serde_json::from_slice(&std::fs::read(kit.store().join("data.json")).unwrap()).unwrap();
    assert_eq!(cache["files"].as_object().unwrap().len(), 1);

    // Changed bytes fail, naming the path as written.
    std::fs::write(&file, "version two").unwrap();
    let err = format!("{:#}", locate(&root, &pinned).unwrap_err());
    assert!(
        err.contains("data/train.npz changed since this arm was submitted"),
        "{err}"
    );
}
