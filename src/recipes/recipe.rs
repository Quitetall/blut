// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recipe trait + erased catalog entry (`RecipeDef`).
//!
//! Each recipe declares its target backend via `type Backend`,
//! holds a typed `Args` struct (serde + JsonSchema), and a
//! `compile` method producing a `Plan<(), Self::Backend>`. The erased
//! [`RecipeDef`] lets the CLI / MCP layer list, schema, and run a recipe
//! by name regardless of which backend it targets — erasure happens at
//! the `Plan<(), B>::into_compiled() → CompiledPlan` boundary.
//!
//! blut-core ships ZERO concrete recipes: the static catalog + lookup
//! helpers moved to the cookbook crates (`cookbook-lamu` at C2b,
//! `cookbook-lamquant` at C2a). Recipes are composed at runtime via
//! [`crate::framework::Registry`] (find / by_category / all over the
//! union of registered cookbooks).

use crate::backends::TrainingBackend;
use crate::framework::error::RecipeError;
use crate::framework::plan::{CompiledPlan, Plan};

pub trait Recipe: Send + Sync + 'static {
    const NAME: &'static str;
    const DESCRIPTION: &'static str;
    /// Cockpit menu bucket (`blut recipe list --category`, TUI sections).
    /// Defaulted so the trait extension stays additive; every shipped recipe
    /// overrides it in its `impl Recipe` ([`macro@crate::register_recipe`] just copies it
    /// into the `RecipeDef`).
    const CATEGORY: RecipeCategory = RecipeCategory::User;
    /// Artifact `Kind` IDs the first stage consumes. Default none
    /// (graph-input recipe, `Input = ()`).
    const INPUT_KINDS: &'static [&'static str] = &[];
    /// Artifact `Kind` ID the last stage produces. Default `""`; real
    /// recipes override it (the macro copies it into `RecipeDef`).
    const OUTPUT_KIND: &'static str = "";
    /// Optional default `systemd` `OnCalendar` for `blut schedule install`
    /// when no `--calendar` is given. `None` = no built-in schedule.
    const SCHEDULE: Option<&'static str> = None;
    type Backend: TrainingBackend;
    type Args: serde::de::DeserializeOwned + schemars::JsonSchema + Send + Sync + 'static;
    fn compile(&self, args: Self::Args) -> Result<Plan<(), Self::Backend>, RecipeError>;
}

/// Build the args JSON schema for a recipe's `Args` type. This is the body
/// every recipe's `RecipeDef.args_schema_fn` used to hand-inline; the macro
/// references it so the schemars-gen call lives in exactly one place.
///
/// `subschema_for` emits `{"$ref":"#/definitions/Args"}` and parks the actual
/// definition(s) in the generator. The hand-DEFs forgot to attach them, so the
/// schema was a dangling `$ref` and every `definitions`-walking consumer
/// (`blut tui` template prefill, E2's `args_template`) silently fell back to
/// `{}`. Centralizing here lets us attach `take_definitions()` once, fixing
/// that for every recipe.
pub fn schema_of<A: schemars::JsonSchema>() -> serde_json::Value {
    let mut g = schemars::r#gen::SchemaGenerator::default();
    let root = g.subschema_for::<A>();
    let mut v = serde_json::to_value(root).unwrap_or_else(|e| {
        panic!(
            "schema for {} must serialize: {e}",
            std::any::type_name::<A>()
        )
    });
    // A `#[derive(JsonSchema)]` struct/enum is *referenceable*, so
    // `subschema_for::<A>()` always parks A's own schema in the generator under
    // its name and returns `{"$ref":"#/definitions/<A>"}`. Attach the collected
    // definitions so that `$ref` resolves (the bug the hand-DEFs left dangling).
    // `expect`, not swallow — dropping defs here would re-create the dangling ref.
    let defs = g.take_definitions();
    if !defs.is_empty() {
        let defs_val = serde_json::to_value(&defs).unwrap_or_else(|e| {
            panic!(
                "definitions for {} must serialize: {e}",
                std::any::type_name::<A>()
            )
        });
        if let serde_json::Value::Object(map) = &mut v {
            map.insert("definitions".to_string(), defs_val);
        }
    }
    v
}

/// Parse JSON args and compile a recipe to a backend-erased [`CompiledPlan`].
/// This is the body every recipe's `RecipeDef.compile_fn` used to hand-inline.
/// Requires `Default` to construct the (unit-struct) recipe instance — the
/// macro adds `#[derive(Default)]` expectations to migrated recipes.
pub fn compile_erased<R: Recipe + Default>(
    raw: serde_json::Value,
) -> Result<CompiledPlan, RecipeError> {
    // Schema PREFLIGHT (B / P5): validate `raw` against the recipe's own
    // schema BEFORE serde deserializes it — so a missing required arg or a
    // wrong-typed field fails with a FIELD-NAMED message (`arg 'lr' expected
    // number, got string`) instead of serde's positional `expected f64 at
    // line 1 column 17`. serde's `from_value` still backstops deeper structure.
    let schema = schema_of::<R::Args>();
    validate_args_against_schema(R::NAME, &schema, &raw)?;
    // Prefix the recipe name so a bad-args error names the culprit. This was
    // hand-done in only 2 of the migrated recipes; centralizing here gives the
    // prefix to every recipe uniformly.
    //
    // ZERO-ARG RECIPES: a recipe that takes no args declares a unit-struct
    // `Args` (`struct Foo;`), which serde deserializes from `null` — but the CLI
    // / TUI default missing args to an empty object `{}`. Coerce `{}` → `null` on
    // failure so `recipe run <name>` works with no `--args` for such recipes.
    let args: R::Args = serde_json::from_value(raw.clone())
        .or_else(|e| {
            if raw.as_object().is_some_and(|o| o.is_empty()) {
                serde_json::from_value(serde_json::Value::Null)
            } else {
                Err(e)
            }
        })
        .map_err(|e| RecipeError::InvalidArgs {
            field: None,
            message: format!("{}: {e}", R::NAME),
        })?;
    R::default().compile(args).map(|p| p.into_compiled())
}

/// Whether a JSON value satisfies a schema `type` keyword. `integer` accepts
/// only whole numbers; `number` accepts any. A `null` is tolerated (an
/// `Option<T>` field schemars-types as `["string","null"]`, which arrives here
/// as a non-string `type` and is skipped — see the caller).
fn json_type_matches(v: &serde_json::Value, expected: &str) -> bool {
    use serde_json::Value;
    match expected {
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        // Accept a whole-valued float (`8.0`) too — serde happily takes it for a
        // u32, so the preflight must not be STRICTER than serde (a false reject).
        "integer" => matches!(v, Value::Number(n)
            if n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)),
        "number" => v.is_number(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => true, // unknown keyword → don't reject (serde backstops)
    }
}

/// Field-named preflight: every `required` field is present, and every supplied
/// field whose schema declares a scalar `type` matches it. Deliberately shallow
/// (recipe `Args` are flat structs) — it catches the common operator mistakes
/// (typo'd / missing / wrong-typed arg) with a precise message; serde validates
/// the rest. A `null` value or a field schemars typed as a `["T","null"]` union
/// (Option) is not type-checked here (it's nullable by construction).
///
/// `pub` so the `blut-tui` sidecar's Editor (F2/U3; ADR 0083 M2) runs the SAME
/// preflight before it launches a recipe — a non-AI human gets the precise
/// message in-TUI instead of a detached job that fails deep in the executor.
pub fn validate_args_against_schema(
    recipe: &str,
    schema: &serde_json::Value,
    raw: &serde_json::Value,
) -> Result<(), RecipeError> {
    let Some(root) = schema_root(schema) else {
        return Ok(()); // no resolvable schema → let serde handle it
    };
    let bad = |m: String| {
        Err(RecipeError::InvalidArgs {
            field: None,
            message: format!("{recipe}: {m}"),
        })
    };
    let Some(obj) = raw.as_object() else {
        // A unit/`()` Args serializes as null; only object-args reach here.
        return if raw.is_null() {
            Ok(())
        } else {
            bad("args must be a JSON object".into())
        };
    };
    if let Some(req) = root.get("required").and_then(|r| r.as_array()) {
        for field in req.iter().filter_map(|v| v.as_str()) {
            if !obj.contains_key(field) {
                return bad(format!("missing required arg '{field}'"));
            }
        }
    }
    if let Some(props) = root.get("properties").and_then(|p| p.as_object()) {
        for (k, v) in obj {
            // Only check a declared field with a SCALAR `type` string; a union
            // type (Option) has `type: [..]` (not a str) → skipped.
            if let Some(expected) = props
                .get(k)
                .and_then(|d| d.get("type"))
                .and_then(|t| t.as_str())
                && !v.is_null()
                && !json_type_matches(v, expected)
            {
                return bad(format!(
                    "arg '{k}' expected {expected}, got {}",
                    json_kind(v)
                ));
            }
        }
        // A key the args type does not declare is a typo serde would drop in
        // silence for any `#[serde(default)]` field: `{"epoch": 50}` against
        // `epochs` trained on the default. Refuse it, naming the accepted
        // keys. Skipped when the schema admits extra keys (a flattened map)
        // or is composed from subschemas this shallow check cannot see into.
        if closed_object(root) {
            let unknown: Vec<&str> = obj
                .keys()
                .filter(|k| !props.contains_key(k.as_str()))
                .map(String::as_str)
                .collect();
            if !unknown.is_empty() {
                let mut known: Vec<&str> = props.keys().map(String::as_str).collect();
                known.sort_unstable();
                return bad(format!(
                    "unknown arg(s) {} (accepted: {})",
                    unknown
                        .iter()
                        .map(|k| format!("'{k}'"))
                        .collect::<Vec<_>>()
                        .join(", "),
                    known.join(", ")
                ));
            }
        }
    }
    Ok(())
}

/// The complete set of top-level arg names a recipe's args schema accepts, or
/// `None` when the schema admits keys it does not list (a flattened map, a
/// composed schema). Used to refuse a name that can never be an arg before
/// anything is persisted under it.
pub(crate) fn closed_arg_names(schema: &serde_json::Value) -> Option<Vec<String>> {
    let root = schema_root(schema)?;
    if !closed_object(root) {
        return None;
    }
    let props = root.get("properties")?.as_object()?;
    let mut names: Vec<String> = props.keys().cloned().collect();
    names.sort_unstable();
    Some(names)
}

/// Whether an object schema lists every key it accepts: no
/// `additionalProperties` schema/`true`, and no `allOf`/`anyOf`/`oneOf`/`$ref`
/// that could contribute keys of its own.
fn closed_object(root: &serde_json::Map<String, serde_json::Value>) -> bool {
    let extra_allowed = match root.get("additionalProperties") {
        None | Some(serde_json::Value::Bool(false)) => false,
        Some(_) => true,
    };
    !extra_allowed
        && !["allOf", "anyOf", "oneOf", "$ref"]
            .iter()
            .any(|k| root.contains_key(*k))
}

fn json_kind(v: &serde_json::Value) -> &'static str {
    use serde_json::Value;
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Resolve the root args object of a `schema_of`-shaped schema
/// (`{"$ref":"#/definitions/<Name>","definitions":{...}}`) to the `<Name>`
/// definition object. Falls back to the conventional `"Args"` key.
fn schema_root(schema: &serde_json::Value) -> Option<&serde_json::Map<String, serde_json::Value>> {
    let defs = schema.get("definitions")?.as_object()?;
    let name = schema
        .get("$ref")
        .and_then(|r| r.as_str())
        .and_then(|r| r.rsplit('/').next())
        .unwrap_or("Args");
    defs.get(name)
        .or_else(|| defs.get("Args"))
        .and_then(|d| d.as_object())
}

/// Type-aware placeholder for a required field that declares no default.
fn placeholder_for(prop: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    let ty = prop.get("type").and_then(|t| t.as_str());
    match ty {
        Some("number") | Some("integer") => Value::Number(0.into()),
        Some("boolean") => Value::Bool(false),
        Some("array") => Value::Array(vec![]),
        Some("object") => Value::Object(serde_json::Map::new()),
        // string + unknown (incl. Option-typed `["string","null"]`) → TODO.
        _ => Value::String("<TODO>".into()),
    }
}

/// Build a starting-point args object for a recipe straight from its schema
/// (E2): every field with a non-null `default` (the `#[serde(default=…)]`
/// source-of-truth schemars embeds) gets that default; every REQUIRED field
/// without a default gets a type-aware `<TODO>` placeholder. This is the
/// single defaults source — cookbooks no longer hand-duplicate them; a
/// cookbook's `default_args` overlay only adds domain paths + curated
/// non-default starts on top (see `Registry::prefill_args`).
pub fn args_template(def: &RecipeDef) -> serde_json::Value {
    args_template_from_schema(&(def.args_schema_fn)())
}

/// The same starting-args template as [`args_template`], but from a raw JSON
/// schema `Value` rather than a `RecipeDef` — so the console DAG builder can
/// prefill a STAGE's args (via `StageDyn::args_schema`) exactly the way the
/// recipe editor prefills a recipe's.
pub fn args_template_from_schema(schema: &serde_json::Value) -> serde_json::Value {
    use serde_json::{Map, Value};
    let Some(root) = schema_root(schema) else {
        return Value::Object(Map::new());
    };
    let required: std::collections::HashSet<&str> = root
        .get("required")
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    let mut out = Map::new();
    if let Some(props) = root.get("properties").and_then(|p| p.as_object()) {
        for (k, v) in props {
            match v.get("default") {
                Some(d) if !d.is_null() => {
                    out.insert(k.clone(), d.clone());
                }
                // A required field never carries a serde default (they're
                // mutually exclusive), so this only fires for genuinely
                // user-supplied fields (the domain paths).
                _ if required.contains(k.as_str()) => {
                    out.insert(k.clone(), placeholder_for(v));
                }
                _ => {}
            }
        }
    }
    Value::Object(out)
}

/// Emit a recipe's `pub static DEF: RecipeDef` from its [`Recipe`] impl.
///
/// Every field is derived from trait consts + associated types, so
/// `backend_id`/`schema`/`compile`/`category` can never drift from the impl.
/// Invoke at module level in a recipe file, after the `impl Recipe`:
///
/// ```ignore
/// #[derive(Default)]
/// pub struct MyRecipe;
/// impl Recipe for MyRecipe { /* … CATEGORY, OUTPUT_KIND, … */ }
/// blut::register_recipe!(MyRecipe);   // → pub static DEF
/// ```
///
/// `$crate` keeps every path resolved against `blut` regardless of the
/// invoking cookbook crate.
///
/// One recipe per module: the macro emits an unnamespaced `pub static DEF`, so
/// a second invocation in the same module is a duplicate-symbol error. This
/// matches the cookbook layout (one recipe file = one `DEF`).
#[macro_export]
macro_rules! register_recipe {
    ($ty:ty) => {
        pub static DEF: $crate::recipes::recipe::RecipeDef =
                    $crate::recipes::recipe::RecipeDef {
                        name: <$ty as $crate::recipes::recipe::Recipe>::NAME,
                        description: <$ty as $crate::recipes::recipe::Recipe>::DESCRIPTION,
                        backend_id: <<$ty as $crate::recipes::recipe::Recipe>::Backend
                            as $crate::backends::TrainingBackend>::ID,
                        category: <$ty as $crate::recipes::recipe::Recipe>::CATEGORY,
                        input_kinds: <$ty as $crate::recipes::recipe::Recipe>::INPUT_KINDS,
                        output_kind: <$ty as $crate::recipes::recipe::Recipe>::OUTPUT_KIND,
                        schedule: <$ty as $crate::recipes::recipe::Recipe>::SCHEDULE,
                        args_schema_fn: || {
                            $crate::recipes::recipe::schema_of::<
                                <$ty as $crate::recipes::recipe::Recipe>::Args,
                            >()
                        },
                        compile_fn: |raw| $crate::recipes::recipe::compile_erased::<$ty>(raw),
                    };
    };
}

/// Category bucket the BLUT Training Cockpit menu groups by.
///
/// Each recipe declares its category statically; the TUI lists
/// recipes under the matching section ("DATA PREPARATION",
/// "PRETRAINING", "TRAINING", "EVALUATION", "GATE", "EXPORT",
/// "PIPELINE", "USER").
/// Courses are also used by `blut recipe list --category <…>`
/// for filtered CLI browsing.
///
/// "Course" is the culinary cookbook-taxonomy grouping layer
/// (ADR 0055: BLUT → Cookbook → Course → Recipe → Ingredient) — a
/// static tag, not a registered object. `RecipeCategory` remains as a
/// back-compat alias below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Course {
    /// Recipes that prepare / convert / index raw input → typed
    /// artifacts (e.g. a data-prep recipe packs a corpus into a typed
    /// artifact).
    DataPrep,
    /// Self-supervised / unlabelled pretraining that produces a
    /// backbone consumed by a later `Train` course (e.g. a masked-
    /// autoencoder or SSL pretrain stage).
    Pretrain,
    /// Recipes that consume artifacts + produce checkpoints
    /// (`Checkpoint`, `HfCheckpoint`, etc.).
    Train,
    /// Recipes that consume checkpoints + produce `EvalReport`.
    Eval,
    /// Acceptance-gate course — the fail-closed accept/reject
    /// asset-check run after evaluation (ADR 0037 asset-check ≡ gate).
    Gate,
    /// Recipes that take a checkpoint + materialize a deployable
    /// artifact (`HardenedCkpt`, `FirmwareBundle`, `GgufModel`).
    Export,
    /// Recipes that chain multiple courses end-to-end (e.g. a
    /// pipeline recipe = data prep → train → gate).
    Pipeline,
    /// User-authored recipes from `blut/src/recipes/user/`.
    User,
}

impl Course {
    /// Menu position in pipeline (lifecycle-phase) order, used to group +
    /// sort recipes in `blut tui` and `blut recipe list`. The match is
    /// exhaustive, so a newly-added course cannot compile without being
    /// given a position here — there is no silent "sorts last" fallback.
    pub fn order(self) -> u8 {
        match self {
            Self::DataPrep => 0,
            Self::Pretrain => 1,
            Self::Train => 2,
            Self::Eval => 3,
            Self::Gate => 4,
            Self::Export => 5,
            Self::Pipeline => 6,
            Self::User => 7,
        }
    }

    /// Human-readable section header used by `blut tui` + `blut
    /// recipe list`.
    pub fn label(self) -> &'static str {
        match self {
            Self::DataPrep => "DATA PREPARATION",
            Self::Pretrain => "PRETRAINING",
            Self::Train => "TRAINING",
            Self::Eval => "EVALUATION",
            Self::Gate => "GATE",
            Self::Export => "EXPORT",
            Self::Pipeline => "PIPELINE",
            Self::User => "USER",
        }
    }
}

/// Back-compat alias. The canonical name is [`Course`] (ADR 0055 — the
/// culinary cookbook taxonomy BLUT → Cookbook → Course → Recipe →
/// Ingredient). Existing `RecipeCategory` references keep compiling; new
/// code should prefer `Course`.
pub type RecipeCategory = Course;

/// Erased registry entry. Stored in the static `RECIPES` slice.
pub struct RecipeDef {
    pub name: &'static str,
    pub description: &'static str,
    /// Backend identity (e.g. "hf_trainer", "my_backend").
    /// Set from `<Recipe>::Backend::ID` in each recipe's DEF.
    pub backend_id: &'static str,
    /// Where this recipe lives in the cockpit menu hierarchy.
    pub category: RecipeCategory,
    /// Artifact `Kind` IDs the recipe consumes (the first stage's
    /// `Input::KIND`, or its tuple flattening for multi-input
    /// stages). Empty when the recipe's first stage is graph-input
    /// (`Input = ()`). Used by `blut tui` to filter the dataset
    /// picker to compatible kinds.
    pub input_kinds: &'static [&'static str],
    /// Artifact `Kind` ID the recipe ultimately produces (the last
    /// stage's `Output::KIND`). Used by `blut tui` to surface
    /// swap-candidate recipes (those with matching I/O kinds).
    pub output_kind: &'static str,
    /// Optional default `systemd` `OnCalendar` expression. When set,
    /// `blut schedule install <recipe>` uses it if no `--calendar` is
    /// given. `None` = the recipe ships no built-in schedule (E1↔E5).
    pub schedule: Option<&'static str>,
    /// Returns the recipe's args JSON schema.
    pub args_schema_fn: fn() -> serde_json::Value,
    /// Parse JSON args + compile to a backend-erased CompiledPlan.
    /// Recipe DEFs wrap their `Plan<(), B>` via `.into_compiled()`.
    pub compile_fn: fn(serde_json::Value) -> Result<CompiledPlan, RecipeError>,
}

// blut-core ships NO static recipe catalog and NO by-name lookup over
// one. Concrete recipes live in cookbook crates; the
// [`crate::framework::Registry`] composes the live catalog (find /
// by_category / all) over the union of registered cookbooks. The old
// free-fn lookups + the static catalog slices moved out with the recipes
// (C2a/C2b).

// ── Dotted paths into an args schema (EX-overlay) ───────────────────
//
// `validate_args_against_schema` stays shallow, as `recipe run` has always
// used it. The two readers below go as deep as the schema does: they follow
// `$ref`s into `definitions`, read the `allOf` a documented or flattened field
// produces as a union, and read `anyOf`/`oneOf` (an `Option` or an enum) as a
// union too. A map (`additionalProperties`) and an untyped value (a
// `serde_json::Value`) admit any key, so a path under one is open, never
// unknown. An object schema without `additionalProperties` lists every key it
// takes, the same reading as `closed_object`.

/// What a recipe's args schema says about one dotted path (`a.b.c`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathStatus {
    /// The schema declares the path, and its value has type `ty`.
    Known {
        /// The declared type.
        ty: ArgType,
    },
    /// The schema has no such path.
    Unknown {
        /// The declared path closest to it: the key that went wrong replaced
        /// by a declared key at most two edits away. `None` when no key is
        /// that close.
        suggestion: Option<String>,
        /// The keys declared where the path went wrong, sorted.
        accepted: Vec<String>,
    },
    /// The schema admits the path without describing it: it is under a map,
    /// under or at an untyped value, or behind a `$ref` that does not resolve.
    Open,
}

/// The kind of value an argument takes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgKind {
    /// A JSON string.
    String,
    /// A whole number.
    Integer,
    /// Any number.
    Number,
    /// `true` or `false`.
    Boolean,
    /// A list.
    Array,
    /// A table.
    Object,
    /// More than one kind, or a schema that names none.
    Any,
}

/// The type of a declared argument.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgType {
    /// What it takes.
    pub kind: ArgKind,
    /// `null` is accepted too (an `Option`).
    pub nullable: bool,
    /// The type of a list's items, when the schema gives one.
    pub items: Option<Box<ArgType>>,
}

impl ArgType {
    /// A `kind` that does not take `null`.
    pub fn new(kind: ArgKind) -> Self {
        Self {
            kind,
            nullable: false,
            items: None,
        }
    }
}

/// Where a schema chain gives up: `$ref` hops, and nested combinators.
const SCHEMA_DEPTH_LIMIT: usize = 64;

/// Follow `$ref`s (any local pointer: `#/definitions/X`, `#/$defs/X`) to the
/// schema they name. A ref that does not resolve is returned as it is, and
/// reads as untyped.
fn deref_schema<'a>(
    root: &'a serde_json::Value,
    mut node: &'a serde_json::Value,
) -> &'a serde_json::Value {
    for _ in 0..SCHEMA_DEPTH_LIMIT {
        let target = node
            .get("$ref")
            .and_then(|r| r.as_str())
            .and_then(|r| r.strip_prefix('#'))
            .and_then(|pointer| root.pointer(pointer));
        match target {
            Some(target) => node = target,
            None => return node,
        }
    }
    node
}

/// The node a path starts from: the `$ref`'d root definition of a
/// `schema_of` schema, `definitions.Args` when there is no `$ref` (the
/// fallback of `schema_root`), else the schema itself.
fn args_root(schema: &serde_json::Value) -> &serde_json::Value {
    if schema.get("$ref").is_none()
        && schema.get("properties").is_none()
        && let Some(args) = schema.get("definitions").and_then(|d| d.get("Args"))
    {
        return args;
    }
    deref_schema(schema, schema)
}

/// Whether a schema node says nothing about its value: `true`, `{}`, a bare
/// description, or an unresolved `$ref`.
fn schema_is_untyped(root: &serde_json::Value, node: &serde_json::Value) -> bool {
    const DESCRIBING: [&str; 10] = [
        "type",
        "enum",
        "const",
        "properties",
        "additionalProperties",
        "patternProperties",
        "allOf",
        "anyOf",
        "oneOf",
        "items",
    ];
    match deref_schema(root, node) {
        serde_json::Value::Bool(admits) => *admits,
        serde_json::Value::Object(obj) => !DESCRIBING.iter().any(|k| obj.contains_key(*k)),
        _ => true,
    }
}

/// What a union of schema nodes says about one key of an object.
#[derive(Default)]
struct KeyLookup<'a> {
    /// The key's schemas, one per node that declares it.
    found: Vec<&'a serde_json::Value>,
    /// Some node admits any key.
    open: bool,
    /// Every key the nodes declare.
    names: std::collections::BTreeSet<String>,
}

fn lookup_key<'a>(
    root: &'a serde_json::Value,
    node: &'a serde_json::Value,
    key: &str,
    out: &mut KeyLookup<'a>,
    depth: usize,
) {
    if depth > SCHEMA_DEPTH_LIMIT || schema_is_untyped(root, node) {
        out.open = true;
        return;
    }
    let Some(obj) = deref_schema(root, node).as_object() else {
        return; // `false` admits nothing
    };
    if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
        out.names.extend(props.keys().cloned());
        if let Some(sub) = props.get(key) {
            out.found.push(sub);
        }
    }
    if !matches!(
        obj.get("additionalProperties"),
        None | Some(serde_json::Value::Bool(false))
    ) || obj.contains_key("patternProperties")
    {
        out.open = true;
    }
    for combinator in ["allOf", "anyOf", "oneOf"] {
        for branch in obj
            .get(combinator)
            .and_then(|b| b.as_array())
            .into_iter()
            .flatten()
        {
            lookup_key(root, branch, key, out, depth + 1);
        }
    }
}

/// Collect the types a schema node allows; `nullable` is set when it
/// allows `null`.
fn collect_arg_types(
    root: &serde_json::Value,
    node: &serde_json::Value,
    out: &mut Vec<ArgType>,
    nullable: &mut bool,
    depth: usize,
) {
    use serde_json::Value;
    if depth > SCHEMA_DEPTH_LIMIT || schema_is_untyped(root, node) {
        out.push(ArgType::new(ArgKind::Any));
        return;
    }
    let Some(obj) = deref_schema(root, node).as_object() else {
        return;
    };
    let mut named = |name: &str, out: &mut Vec<ArgType>| {
        let kind = match name {
            "null" => {
                *nullable = true;
                return;
            }
            "string" => ArgKind::String,
            "integer" => ArgKind::Integer,
            "number" => ArgKind::Number,
            "boolean" => ArgKind::Boolean,
            "object" => ArgKind::Object,
            "array" => ArgKind::Array,
            _ => ArgKind::Any,
        };
        let mut ty = ArgType::new(kind);
        if kind == ArgKind::Array
            && let Some(items) = obj.get("items").filter(|i| !i.is_array())
        {
            ty.items = Some(Box::new(arg_type_of(root, &[items])));
        }
        out.push(ty);
    };
    match obj.get("type") {
        Some(Value::String(name)) => return named(name, out),
        Some(Value::Array(names)) => {
            for name in names.iter().filter_map(Value::as_str) {
                named(name, out);
            }
            return;
        }
        _ => {}
    }
    let values: Vec<&Value> = match (obj.get("enum"), obj.get("const")) {
        (Some(Value::Array(values)), _) => values.iter().collect(),
        (_, Some(value)) => vec![value],
        _ => Vec::new(),
    };
    if !values.is_empty() {
        for value in values {
            match value {
                Value::Null => *nullable = true,
                Value::String(_) => out.push(ArgType::new(ArgKind::String)),
                Value::Bool(_) => out.push(ArgType::new(ArgKind::Boolean)),
                Value::Number(n) if n.is_f64() => out.push(ArgType::new(ArgKind::Number)),
                Value::Number(_) => out.push(ArgType::new(ArgKind::Integer)),
                Value::Array(_) => out.push(ArgType::new(ArgKind::Array)),
                Value::Object(_) => out.push(ArgType::new(ArgKind::Object)),
            }
        }
        return;
    }
    let mut branches = ["allOf", "anyOf", "oneOf"]
        .iter()
        .filter_map(|c| obj.get(*c).and_then(Value::as_array))
        .flatten()
        .peekable();
    if branches.peek().is_some() {
        for branch in branches {
            collect_arg_types(root, branch, out, nullable, depth + 1);
        }
    } else if obj.contains_key("properties")
        || obj.contains_key("additionalProperties")
        || obj.contains_key("patternProperties")
    {
        out.push(ArgType::new(ArgKind::Object));
    } else {
        out.push(ArgType::new(ArgKind::Any));
    }
}

/// The one type a union of schema nodes allows: their common kind, a number
/// for integers mixed with numbers, else [`ArgKind::Any`].
fn arg_type_of(root: &serde_json::Value, nodes: &[&serde_json::Value]) -> ArgType {
    let mut types = Vec::new();
    let mut nullable = false;
    for node in nodes {
        collect_arg_types(root, node, &mut types, &mut nullable, 0);
    }
    let mut kinds = types.iter().map(|t| t.kind);
    let kind = match kinds.next() {
        None => ArgKind::Any,
        Some(first) => kinds.fold(first, |acc, k| match (acc, k) {
            (a, b) if a == b => a,
            (ArgKind::Integer, ArgKind::Number) | (ArgKind::Number, ArgKind::Integer) => {
                ArgKind::Number
            }
            _ => ArgKind::Any,
        }),
    };
    let items = match kind {
        ArgKind::Array => {
            let mut each = types.iter().map(|t| t.items.clone());
            let first = each.next().flatten();
            if each.all(|items| items == first) {
                first
            } else {
                None
            }
        }
        _ => None,
    };
    ArgType {
        kind,
        nullable,
        items,
    }
}

/// The edit distance between `a` and `b` (insert, delete, substitute).
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            cur.push((prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The name in `names` closest to `key`, if it is at most two edits away.
/// Ties go to the name that sorts first.
pub(crate) fn closest_name<'a>(
    key: &str,
    names: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    let mut sorted: Vec<&str> = names.into_iter().filter(|n| *n != key).collect();
    sorted.sort_unstable();
    sorted
        .into_iter()
        .map(|name| (edit_distance(key, name), name))
        .filter(|(distance, _)| *distance <= 2)
        .min_by_key(|(distance, _)| *distance)
        .map(|(_, name)| name)
}

/// What `schema` (a recipe's args schema) says about the dotted `path`.
/// See [`PathStatus`]; the reading rules are at the top of this section.
pub fn schema_path_status(schema: &serde_json::Value, path: &str) -> PathStatus {
    let keys: Vec<&str> = path.split('.').collect();
    let mut nodes: Vec<&serde_json::Value> = vec![args_root(schema)];
    for (i, key) in keys.iter().enumerate() {
        let mut look = KeyLookup::default();
        for node in &nodes {
            lookup_key(schema, node, key, &mut look, 0);
        }
        if !look.found.is_empty() {
            nodes = look.found;
            continue;
        }
        if look.open {
            return PathStatus::Open;
        }
        let suggestion = closest_name(key, look.names.iter().map(String::as_str)).map(|near| {
            let mut fixed = keys.clone();
            fixed[i] = near;
            fixed.join(".")
        });
        return PathStatus::Unknown {
            suggestion,
            accepted: look.names.into_iter().collect(),
        };
    }
    if nodes.iter().any(|node| schema_is_untyped(schema, node)) {
        return PathStatus::Open;
    }
    PathStatus::Known {
        ty: arg_type_of(schema, &nodes),
    }
}

/// The object a union of schema nodes describes: its keys, the keys it
/// requires, and whether it takes keys it does not list.
#[derive(Default)]
struct ObjectShape<'a> {
    properties: std::collections::BTreeMap<String, Vec<&'a serde_json::Value>>,
    required: std::collections::BTreeSet<String>,
    open: bool,
    is_object: bool,
}

fn collect_object_shape<'a>(
    root: &'a serde_json::Value,
    node: &'a serde_json::Value,
    shape: &mut ObjectShape<'a>,
    depth: usize,
) {
    use serde_json::Value;
    if depth > SCHEMA_DEPTH_LIMIT || schema_is_untyped(root, node) {
        shape.open = true;
        shape.is_object = true;
        return;
    }
    let Some(obj) = deref_schema(root, node).as_object() else {
        return;
    };
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        shape.is_object = true;
        for (key, sub) in props {
            shape.properties.entry(key.clone()).or_default().push(sub);
        }
        if let Some(required) = obj.get("required").and_then(Value::as_array) {
            shape.required.extend(
                required
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string),
            );
        }
    }
    if !matches!(
        obj.get("additionalProperties"),
        None | Some(Value::Bool(false))
    ) || obj.contains_key("patternProperties")
    {
        shape.open = true;
        shape.is_object = true;
    }
    let names_object = |t: &Value| match t {
        Value::String(name) => name == "object",
        Value::Array(names) => names.iter().any(|n| n == "object"),
        _ => false,
    };
    if obj.get("type").is_some_and(names_object) {
        shape.is_object = true;
    }
    // Every `allOf` branch applies, so its required keys count.
    for branch in obj
        .get("allOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        collect_object_shape(root, branch, shape, depth + 1);
    }
    // Of `anyOf`/`oneOf`, only the branches that describe an object matter.
    // One such branch (an `Option` of a struct) applies whole; of several (an
    // enum), a key is known if any knows it, and none is required.
    for combinator in ["anyOf", "oneOf"] {
        let objects: Vec<ObjectShape<'a>> = obj
            .get(combinator)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|branch| {
                let mut sub = ObjectShape::default();
                collect_object_shape(root, branch, &mut sub, depth + 1);
                sub
            })
            .filter(|sub| sub.is_object)
            .collect();
        let single = objects.len() == 1;
        for sub in objects {
            shape.is_object = true;
            shape.open |= sub.open;
            for (key, subs) in sub.properties {
                shape.properties.entry(key).or_default().extend(subs);
            }
            if single {
                shape.required.extend(sub.required);
            }
        }
    }
}

fn kind_name(kind: ArgKind) -> &'static str {
    match kind {
        ArgKind::String => "string",
        ArgKind::Integer => "integer",
        ArgKind::Number => "number",
        ArgKind::Boolean => "boolean",
        ArgKind::Array => "array",
        ArgKind::Object => "object",
        ArgKind::Any => "any",
    }
}

fn join_arg_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn check_arg_value(
    root: &serde_json::Value,
    nodes: &[&serde_json::Value],
    value: &serde_json::Value,
    path: &str,
    out: &mut Vec<String>,
) {
    use serde_json::Value;
    if nodes.is_empty() || nodes.iter().any(|n| schema_is_untyped(root, n)) {
        return;
    }
    if !path.is_empty() && !value.is_null() {
        let ty = arg_type_of(root, nodes);
        if ty.kind != ArgKind::Any && !json_type_matches(value, kind_name(ty.kind)) {
            out.push(format!(
                "arg '{path}' expected {}, got {}",
                kind_name(ty.kind),
                json_kind(value)
            ));
            return;
        }
    }
    match value {
        Value::Object(obj) => {
            let mut shape = ObjectShape::default();
            for node in nodes {
                collect_object_shape(root, node, &mut shape, 0);
            }
            if !shape.is_object {
                return;
            }
            for key in &shape.required {
                if !obj.contains_key(key) {
                    out.push(format!(
                        "missing required arg '{}'",
                        join_arg_path(path, key)
                    ));
                }
            }
            let mut unknown = Vec::new();
            for (key, child) in obj {
                let child_path = join_arg_path(path, key);
                match shape.properties.get(key) {
                    Some(subs) => check_arg_value(root, subs, child, &child_path, out),
                    None if !shape.open => unknown.push(format!("'{child_path}'")),
                    None => {}
                }
            }
            if !unknown.is_empty() {
                let accepted: Vec<&str> = shape.properties.keys().map(String::as_str).collect();
                let place = if path.is_empty() {
                    String::new()
                } else {
                    format!(" in '{path}'")
                };
                out.push(format!(
                    "unknown arg(s) {} (accepted{place}: {})",
                    unknown.join(", "),
                    accepted.join(", ")
                ));
            }
        }
        Value::Array(items) => {
            let mut item_nodes = Vec::new();
            for node in nodes {
                collect_item_schemas(root, node, &mut item_nodes, 0);
            }
            if item_nodes.is_empty() {
                return;
            }
            for (i, item) in items.iter().enumerate() {
                check_arg_value(root, &item_nodes, item, &format!("{path}[{i}]"), out);
            }
        }
        _ => {}
    }
}

/// The `items` schemas of a list schema, through `$ref`s and combinators.
/// A tuple (`items` as a list) gives none.
fn collect_item_schemas<'a>(
    root: &'a serde_json::Value,
    node: &'a serde_json::Value,
    out: &mut Vec<&'a serde_json::Value>,
    depth: usize,
) {
    if depth > SCHEMA_DEPTH_LIMIT {
        return;
    }
    let Some(obj) = deref_schema(root, node).as_object() else {
        return;
    };
    if let Some(items) = obj.get("items").filter(|i| !i.is_array()) {
        out.push(items);
    }
    for combinator in ["allOf", "anyOf", "oneOf"] {
        for branch in obj
            .get(combinator)
            .and_then(|b| b.as_array())
            .into_iter()
            .flatten()
        {
            collect_item_schemas(root, branch, out, depth + 1);
        }
    }
}

/// [`validate_args_against_schema`]'s rules at every depth: each required
/// key is there, each value has its declared type, and a closed object has
/// no key it does not declare. Returns every problem, each naming its dotted
/// path (`a.b`, `a.list[2].c`); empty means none. A `null` value is never
/// type-checked, and nothing under an open map or an untyped value is
/// checked, as in the shallow check. serde still checks the rest.
pub fn validate_args_deep(schema: &serde_json::Value, args: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    match args {
        serde_json::Value::Null => {}
        serde_json::Value::Object(_) => {
            check_arg_value(schema, &[args_root(schema)], args, "", &mut out);
        }
        _ => out.push("args must be a JSON object".to_string()),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A neutral, domain-free `RecipeDef` fixture so the erased-catalog
    /// invariants (non-empty metadata, schema serializes) can be checked
    /// without any concrete cookbook in scope. blut-core owns the
    /// machinery, not the recipes.
    static FIXTURE: RecipeDef = RecipeDef {
        name: "fixture_recipe",
        description: "test-only RecipeDef for engine invariants",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &["dataset.jsonl"],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: || serde_json::json!({"type": "object", "properties": {}}),
        compile_fn: |_raw| Err(RecipeError::CompileFailed("fixture not runnable".into())),
    };

    #[test]
    fn recipe_def_metadata_is_well_formed() {
        // U1 invariant: a RecipeDef must declare non-empty name /
        // description / output_kind and a schema that serializes.
        assert!(!FIXTURE.name.is_empty(), "recipe missing name");
        assert!(!FIXTURE.description.is_empty(), "empty description");
        assert!(!FIXTURE.output_kind.is_empty(), "empty output_kind");
        let schema = (FIXTURE.args_schema_fn)();
        assert!(schema != serde_json::Value::Null);
        assert!(schema.is_object());
        let _ = FIXTURE.category;
    }

    #[test]
    fn validate_args_catches_missing_required_and_bad_types() {
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Args {
            lr: f64,
            epochs: u32,
        }
        let schema = schema_of::<Args>();
        // Valid → Ok.
        assert!(
            validate_args_against_schema(
                "r",
                &schema,
                &serde_json::json!({"lr": 0.1, "epochs": 8})
            )
            .is_ok()
        );
        // Missing a required field → field-named error.
        let e = validate_args_against_schema("r", &schema, &serde_json::json!({"lr": 0.1}))
            .unwrap_err()
            .to_string();
        assert!(e.contains("epochs"), "names the missing field: {e}");
        // Wrong type → field-named error mentioning the field + expectation.
        let e = validate_args_against_schema(
            "r",
            &schema,
            &serde_json::json!({"lr": "fast", "epochs": 8}),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("lr") && e.contains("number"),
            "names the field + type: {e}"
        );
        // A unit/`()`-args recipe serializes its args as null → tolerated.
        let empty = serde_json::json!({"type": "object", "properties": {}});
        assert!(validate_args_against_schema("r", &empty, &serde_json::Value::Null).is_ok());
    }

    /// `--args '{"step": 5}'` against a defaulted `steps` field compiled and
    /// ran on the default: serde drops unknown keys unless the args type
    /// opts into `deny_unknown_fields`, and almost none do.
    #[test]
    fn validate_args_refuses_an_unknown_key_and_names_the_accepted_ones() {
        #[derive(schemars::JsonSchema, serde::Deserialize, Default)]
        #[serde(default)]
        #[allow(dead_code)]
        struct Args {
            steps: u32,
            sleep_ms: u64,
        }
        let schema = schema_of::<Args>();
        let e = validate_args_against_schema("count", &schema, &serde_json::json!({"step": 5}))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("'step'") && e.contains("sleep_ms, steps"),
            "names the typo and the accepted keys: {e}"
        );
        assert!(validate_args_against_schema("count", &schema, &serde_json::json!({})).is_ok());
    }

    /// Flattened fields count as declared; a flattened map admits any key.
    #[test]
    fn validate_args_accepts_flattened_fields_and_open_maps() {
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Inner {
            tier: u32,
        }
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Args {
            mode: String,
            #[serde(flatten)]
            inner: Inner,
        }
        let schema = schema_of::<Args>();
        assert!(
            validate_args_against_schema(
                "r",
                &schema,
                &serde_json::json!({"mode": "car", "tier": 2})
            )
            .is_ok()
        );
        assert!(
            validate_args_against_schema(
                "r",
                &schema,
                &serde_json::json!({"mode": "car", "tier": 2, "tierr": 3})
            )
            .is_err()
        );

        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Open {
            mode: String,
            #[serde(flatten)]
            extra: std::collections::BTreeMap<String, serde_json::Value>,
        }
        let schema = schema_of::<Open>();
        assert!(
            validate_args_against_schema(
                "r",
                &schema,
                &serde_json::json!({"mode": "car", "anything": 1})
            )
            .is_ok()
        );
    }

    #[test]
    fn schema_of_builds_an_object_schema() {
        // `schema_of` is the body every `RecipeDef.args_schema_fn` now
        // references through `register_recipe!`. The full macro expansion +
        // `compile_erased` are exercised end-to-end by each cookbook's recipe
        // tests (they build real Plans); here we pin the standalone helper.
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Args {
            lr: f64,
            epochs: u32,
        }
        let schema = schema_of::<Args>();
        assert!(schema.is_object(), "args schema must be a JSON object");
        // The fix: definitions are now attached (was a dangling $ref), so the
        // TUI/registry can resolve `#/definitions/Args` → properties.
        let props = schema
            .get("definitions")
            .and_then(|d| d.get("Args"))
            .and_then(|a| a.get("properties"))
            .and_then(|p| p.as_object())
            .expect("schema must carry definitions/Args/properties");
        assert!(props.contains_key("lr") && props.contains_key("epochs"));
    }

    #[test]
    fn schema_of_attaches_definitions_even_for_primitive_only_struct() {
        // Refutes the "flat struct → no definitions → dangling $ref" concern:
        // a `#[derive(JsonSchema)]` struct is itself referenceable, so it lands
        // in definitions regardless of whether its FIELDS are primitives.
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Flat {
            name: String,
            enabled: bool,
            count: i32,
        }
        let schema = schema_of::<Flat>();
        let defs = schema
            .get("definitions")
            .and_then(|d| d.as_object())
            .expect("definitions must be attached for a referenceable struct");
        let flat = defs
            .get("Flat")
            .and_then(|a| a.get("properties"))
            .and_then(|p| p.as_object())
            .expect("definitions/Flat/properties must resolve the $ref");
        assert!(flat.contains_key("name") && flat.contains_key("enabled"));
    }

    #[test]
    fn args_template_harvests_defaults_and_placeholders() {
        fn default_preset() -> String {
            "production".into()
        }
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct Args {
            #[serde(default = "default_preset")]
            preset: String,
            #[serde(default)]
            epochs: Option<u32>, // null default → omitted (noise)
            lma_root: String, // required, no default → placeholder
        }
        static D: RecipeDef = RecipeDef {
            name: "t",
            description: "d",
            backend_id: "b",
            category: RecipeCategory::Train,
            input_kinds: &[],
            output_kind: "k",
            schedule: None,
            args_schema_fn: || schema_of::<Args>(),
            compile_fn: |_| Err(RecipeError::CompileFailed("x".into())),
        };
        let t = args_template(&D);
        assert_eq!(t["preset"], serde_json::json!("production"));
        assert_eq!(t["lma_root"], serde_json::json!("<TODO>"));
        assert!(
            t.get("epochs").is_none(),
            "null defaults are omitted as noise"
        );
    }

    #[test]
    fn category_label_is_stable() {
        assert_eq!(Course::Train.label(), "TRAINING");
        assert_eq!(Course::DataPrep.label(), "DATA PREPARATION");
        assert_eq!(Course::Pretrain.label(), "PRETRAINING");
        assert_eq!(Course::Gate.label(), "GATE");
    }

    /// `order()` and `label()` are both exhaustive matches, so the compiler
    /// forces every course to have a menu position + header — a new variant
    /// cannot drop silently. This only checks the values are sane: orders
    /// are distinct + contiguous (0..8) and labels are unique.
    #[test]
    fn course_order_and_label_are_well_formed() {
        let courses = [
            Course::DataPrep,
            Course::Pretrain,
            Course::Train,
            Course::Eval,
            Course::Gate,
            Course::Export,
            Course::Pipeline,
            Course::User,
        ];
        let mut orders: Vec<u8> = courses.iter().map(|c| c.order()).collect();
        orders.sort_unstable();
        assert_eq!(
            orders,
            (0..8).collect::<Vec<u8>>(),
            "course orders must be distinct + contiguous 0..8"
        );
        let mut labels: Vec<&str> = courses.iter().map(|c| c.label()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), 8, "every course must have a unique label");
    }
}
