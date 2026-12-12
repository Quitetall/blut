# The design's digits experiment

`digits/experiment.toml` and `digits/arms/conv.toml` are copied verbatim from
sections 1.2 and 1.3 of the script-arm design
(`/mnt/4tb/artifacts/BLUT/keep/2026-12-10-script-arms-cookbook-format/DESIGN.md`,
sha256 `68897e1d6ddcfdc5ff77cf31a67338e2d8d545baa341a015370f3b06a6fc6884`, lines
192-235 and 301-312): what `blut exp init digits --script train.py --score
score.py:score --metric accuracy:higher:0.002` and `blut exp arm new digits conv
--script train_v2.py` write. tests/exp_spec.rs reads both; writing them is
SA-script's test.
