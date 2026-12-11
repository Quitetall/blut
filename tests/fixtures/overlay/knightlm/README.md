# KnightLM arms, for the overlay goldens

`main/`, `t4-encoder/` and `t5-encoder-cgt/` are copies of KnightLM's
`arms/<name>/arm.toml` at commit `e16810ece5952ca0f1aa502b520262e9dd4540ae`
(origin/main, 2026-12-11; git blobs `afa1b121`, `d75a9e60` and `9cc81044`).
`t5-encoder-cgt` extends `t4-encoder`, which extends `main`, so the chain covers
nested tables, a list of strings and a list of tables (`[[train.steps]]`).

`expected/<name>.json` is the arm as KnightLM's own `scripts/arm.py` resolves it
(git blob `9e242c92`), written once on the development host with Python 3.14.10,
from the KnightLM checkout at that commit:

```sh
python3 -I -c '
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import arm
root = Path(sys.argv[1])
for name in ("main", "t4-encoder", "t5-encoder-cgt"):
    spec = arm.resolve(name, arms_dir=root)
    (root / "expected" / f"{name}.json").write_text(
        json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
' <blut>/tests/fixtures/overlay/knightlm
```

tests/exp_overlay.rs resolves the same chain with `config::overlay::merge_tables`
and compares the result byte for byte. To refresh, copy the three `arm.toml`
files again, rerun the command, and record the new commit here.
