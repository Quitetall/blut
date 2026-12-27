# blut-export-derive

`#[derive(Classified)]` for BLUT's export boundary
(`docs/EXPORT_BOUNDARY.md` §7.1 in the BLUT repository).

A type an export emits implements `blut_types::cloud::Classified`. The
derive implements it for a struct or enum when every field it serializes is
itself `Classified`, so a field without a class (a `String`, a number, a
`serde_json::Value`) does not compile. It also refuses the serde attributes
that hand a value to a function of its own (`with`, `serialize_with`,
`getter`, `into`, `remote`).

Use it through `blut-types`, which re-exports it beside the trait:

```rust
use blut_types::cloud::{Classified, Measure, Word};

#[derive(serde::Serialize, Classified)]
struct Row {
    kind: Word,
    loss: Option<Measure<f64>>,
}
```
