// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The JSONL artifact and the `check_jsonl` stages: their args and field specs.

use super::*;

// ── artifact ───────────────────────────────────────────────────────

/// A JSONL file artifact — one UTF-8 file, one JSON value per line. File-backed
/// (the bytes live on disk; this struct is the handle), like every BLUT artifact.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonlArtifact {
    pub path: PathBuf,
    pub content_hash: ContentHash,
}

impl JsonlArtifact {
    /// A handle for an existing JSONL file: its path and content hash. What an
    /// adapter stage returns to put a cookbook's JSONL in front of the checks
    /// stages (see the module docs).
    pub fn from_file(path: impl Into<PathBuf>) -> std::io::Result<Self> {
        let path = path.into();
        let content_hash = ContentHash::hash_file(&path)?;
        Ok(Self { path, content_hash })
    }
}

impl Artifact for JsonlArtifact {
    const KIND: &'static str = "checks.jsonl";
    const SCHEMA: u32 = 1;
    // Check stages intentionally pass through source files owned by upstream
    // stages or datasets. Such handles remain usable but are not published as
    // portable cache objects unless their bytes live beneath producer root.
    const ALLOW_EXTERNAL_PATHS: bool = true;
    fn content_hash(&self) -> ContentHash {
        self.content_hash
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

// ── check_jsonl ────────────────────────────────────────────────────

/// Args for [`CheckJsonl`]: row-count bounds + breach policy.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckJsonlArgs {
    /// Minimum row count (inclusive). `None` = no lower bound.
    #[serde(default)]
    pub min_rows: Option<u64>,
    /// Maximum row count (inclusive). `None` = no upper bound.
    #[serde(default)]
    pub max_rows: Option<u64>,
    /// Breach policy (default: `block` — fail-closed).
    #[serde(default)]
    pub on_breach: OnBreach,
}

/// Args for [`CheckJsonlLines`], the stage a plan's `check_jsonl` resolves to:
/// row-count bounds, line checks and breach policy. The module docs describe
/// the `schema` format and the order rows are checked in. Every line-check
/// argument defaults to "off" and is left out when the args are serialized,
/// so row-count-only args keep their shape. `#[non_exhaustive]`: start from
/// `CheckJsonlLinesArgs::default()` and set the fields you want.
#[non_exhaustive]
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckJsonlLinesArgs {
    /// Minimum row count (inclusive). `None` = no lower bound.
    #[serde(default)]
    pub min_rows: Option<u64>,
    /// Maximum row count (inclusive). `None` = no upper bound.
    #[serde(default)]
    pub max_rows: Option<u64>,
    /// Breach policy (default: `block` — fail-closed).
    #[serde(default)]
    pub on_breach: OnBreach,
    /// Line schema: top-level field name → rule, a type name (`string`,
    /// `number`, `integer`, `boolean`, `object`, `array`, `null`) or
    /// `{"type": …, "nullable": bool, "optional": bool}`. `None` = no schema.
    /// When set, even to `{}`, every row must be a JSON object.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_schema"
    )]
    pub schema: Option<BTreeMap<String, FieldSpec>>,
    /// Keys every row must carry, non-null unless `schema` allows null for
    /// that field. Empty = none.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "de_required_fields"
    )]
    pub required_fields: Vec<String>,
    /// How many breaching rows each line-breach code names in its message
    /// (default 10, at most 1000). The first breaching row is always named,
    /// so `0` acts as `1`; every breaching row is counted either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_reported: Option<u32>,
}

impl From<CheckJsonlArgs> for CheckJsonlLinesArgs {
    /// The same row bounds and breach policy, with every line check off.
    fn from(args: CheckJsonlArgs) -> Self {
        let CheckJsonlArgs {
            min_rows,
            max_rows,
            on_breach,
        } = args;
        Self {
            min_rows,
            max_rows,
            on_breach,
            ..Self::default()
        }
    }
}

/// Rows each line-breach code names when `max_reported` is not set.
const DEFAULT_MAX_REPORTED: u32 = 10;

/// The most rows a line-breach code names, whatever `max_reported` says. What
/// the scan holds must not scale with a file that fails on every row.
pub(super) const MAX_REPORTED_CEILING: u32 = 1000;

/// The JSON type a [`FieldSpec`] requires; the module docs say what each one
/// matches. Spelled in args as its lowercase name.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldType {
    String,
    Number,
    Integer,
    Boolean,
    Object,
    Array,
    Null,
}

impl FieldType {
    const ALL: [FieldType; 7] = [
        FieldType::String,
        FieldType::Number,
        FieldType::Integer,
        FieldType::Boolean,
        FieldType::Object,
        FieldType::Array,
        FieldType::Null,
    ];

    /// The name args spell this type with.
    pub fn name(self) -> &'static str {
        match self {
            FieldType::String => "string",
            FieldType::Number => "number",
            FieldType::Integer => "integer",
            FieldType::Boolean => "boolean",
            FieldType::Object => "object",
            FieldType::Array => "array",
            FieldType::Null => "null",
        }
    }

    /// Whether `value` is of this type. `integer` takes any number without a
    /// fractional part (`3.0` included, as JSON Schema counts it).
    pub fn matches(self, value: &serde_json::Value) -> bool {
        use serde_json::Value;
        match self {
            FieldType::String => value.is_string(),
            FieldType::Number => value.is_number(),
            FieldType::Integer => matches!(value, Value::Number(n) if is_whole(n)),
            FieldType::Boolean => value.is_boolean(),
            FieldType::Object => value.is_object(),
            FieldType::Array => value.is_array(),
            FieldType::Null => value.is_null(),
        }
    }

    fn parse(name: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|t| t.name() == name)
            .ok_or_else(|| format!("unknown type {name:?}; expected one of {}", type_names()))
    }
}

fn type_names() -> String {
    FieldType::ALL.map(FieldType::name).join(", ")
}

fn is_whole(n: &serde_json::Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

/// The JSON kind of `value`, for breach messages: never the value itself.
pub(super) fn json_kind(value: &serde_json::Value) -> &'static str {
    use serde_json::Value;
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if is_whole(n) => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// One field's rule in a `check_jsonl` line schema. In args it is either a
/// type name (`"integer"`) or an object `{"type": "integer", "nullable":
/// true, "optional": true}`; both flags default to `false`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FieldSpec {
    /// The type a present, non-null value must have.
    #[serde(rename = "type")]
    pub ty: FieldType,
    /// `null` is accepted in place of a value of `ty`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub nullable: bool,
    /// The field may be absent.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
}

impl FieldSpec {
    /// A rule requiring a present, non-null value of `ty`.
    pub fn new(ty: FieldType) -> Self {
        Self {
            ty,
            nullable: false,
            optional: false,
        }
    }

    /// The same rule, also accepting `null` (sets [`nullable`](Self::nullable)).
    pub fn allow_null(mut self) -> Self {
        self.nullable = true;
        self
    }

    /// The same rule, also accepting an absent field (sets
    /// [`optional`](Self::optional)).
    pub fn allow_missing(mut self) -> Self {
        self.optional = true;
        self
    }

    pub(super) fn allows_null(&self) -> bool {
        self.nullable || self.ty == FieldType::Null
    }

    /// Parse a rule from its args form, with a message naming what is wrong.
    fn from_json(raw: &serde_json::Value) -> Result<Self, String> {
        use serde_json::Value;
        match raw {
            Value::String(name) => Ok(Self::new(FieldType::parse(name)?)),
            Value::Object(map) => {
                let flag = |key: &str, v: &Value| {
                    v.as_bool()
                        .ok_or_else(|| format!("{key:?} must be true or false"))
                };
                let (mut ty, mut nullable, mut optional) = (None, false, false);
                for (key, v) in map {
                    match key.as_str() {
                        "type" => {
                            let name = v.as_str().ok_or_else(|| {
                                format!("\"type\" must be a string, one of {}", type_names())
                            })?;
                            ty = Some(FieldType::parse(name)?);
                        }
                        "nullable" => nullable = flag(key, v)?,
                        "optional" => optional = flag(key, v)?,
                        other => {
                            return Err(format!(
                                "unknown key {other:?}; a rule takes \"type\", \"nullable\" \
                                 and \"optional\""
                            ));
                        }
                    }
                }
                let ty = ty.ok_or_else(|| "a rule object needs a \"type\"".to_string())?;
                Ok(Self {
                    ty,
                    nullable,
                    optional,
                })
            }
            other => Err(format!(
                "a rule is a type name or a {{\"type\", \"nullable\", \"optional\"}} object, \
                 not {}",
                json_kind(other)
            )),
        }
    }
}

impl<'de> Deserialize<'de> for FieldSpec {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = serde_json::Value::deserialize(d)?;
        Self::from_json(&raw).map_err(serde::de::Error::custom)
    }
}

/// The documented shape of a [`FieldSpec`] for the args JSON schema: the
/// type-name shorthand or the rule object. Only its schema is used.
#[allow(dead_code)]
#[derive(schemars::JsonSchema)]
#[serde(untagged)]
enum FieldSpecShape {
    /// A type name: the field must be present, non-null and of this type.
    Type(FieldType),
    /// A rule object.
    Rule(FieldRuleShape),
}

#[allow(dead_code)]
#[derive(schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct FieldRuleShape {
    /// The type a present, non-null value must have.
    #[serde(rename = "type")]
    ty: FieldType,
    /// Accept `null` in place of a value (default false).
    #[serde(default)]
    nullable: bool,
    /// Accept an absent field (default false).
    #[serde(default)]
    optional: bool,
}

impl schemars::JsonSchema for FieldSpec {
    fn schema_name() -> String {
        "FieldSpec".to_string()
    }
    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        FieldSpecShape::json_schema(generator)
    }
}

/// `schema`: refuse an empty field name and parse every rule, naming the
/// field whose rule is wrong (the plan-build check runs this decode).
fn de_schema<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<BTreeMap<String, FieldSpec>>, D::Error> {
    use serde::de::Error as _;
    let Some(raw) = Option::<BTreeMap<String, serde_json::Value>>::deserialize(d)? else {
        return Ok(None);
    };
    let mut schema = BTreeMap::new();
    for (name, rule) in raw {
        if name.is_empty() {
            return Err(D::Error::custom("schema: a field name is empty"));
        }
        let spec = FieldSpec::from_json(&rule)
            .map_err(|e| D::Error::custom(format!("schema field {name:?}: {e}")))?;
        schema.insert(name, spec);
    }
    Ok(Some(schema))
}

/// `required_fields`: refuse an empty or repeated name; `null` means none.
fn de_required_fields<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    use serde::de::Error as _;
    let fields = Option::<Vec<String>>::deserialize(d)?.unwrap_or_default();
    let mut seen = std::collections::BTreeSet::new();
    for field in &fields {
        if field.is_empty() {
            return Err(D::Error::custom("required_fields: a field name is empty"));
        }
        if !seen.insert(field.as_str()) {
            return Err(D::Error::custom(format!(
                "required_fields: {field:?} is listed twice"
            )));
        }
    }
    Ok(fields)
}

/// Stage name of the JSONL guard.
pub const CHECK_JSONL: &str = "check_jsonl";

/// Count non-empty lines of the input JSONL and enforce `min_rows`/`max_rows`,
/// then pass the input through unchanged (same path + content hash). The
/// row-count form for Rust callers; see the module docs. It runs
/// [`CheckJsonlLines`] with every line check off.
pub struct CheckJsonl;

#[async_trait]
impl Stage for CheckJsonl {
    const NAME: &'static str = CHECK_JSONL;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::InProcess;
    type Input = JsonlArtifact;
    type Output = JsonlArtifact;
    type Args = CheckJsonlArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        CheckJsonlLines.run(ctx, input, &args.clone().into()).await
    }
}

/// The stage registered as `check_jsonl`: count the non-blank rows of the
/// input JSONL and enforce `min_rows` / `max_rows`; with `schema` or
/// `required_fields`, also check every row (see the module docs). Then pass
/// the input through unchanged (same path + content hash).
pub struct CheckJsonlLines;

#[async_trait]
impl Stage for CheckJsonlLines {
    const NAME: &'static str = CHECK_JSONL;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::InProcess;
    type Input = JsonlArtifact;
    type Output = JsonlArtifact;
    type Args = CheckJsonlLinesArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        // Stream the file on a blocking thread: O(1) memory (never loads the
        // whole file) and off the async runtime, so a multi-GB JSONL neither
        // spikes RAM nor stalls the executor's reactor.
        let path = input.path.clone();
        let rules = LineRules::from_args(args);
        let cap = args
            .max_reported
            .unwrap_or(DEFAULT_MAX_REPORTED)
            .min(MAX_REPORTED_CEILING) as usize;
        let scan = tokio::task::spawn_blocking(move || scan_jsonl(&path, rules.as_ref(), cap))
            .await
            .map_err(|e| StageError::Backend(anyhow::anyhow!("check_jsonl join: {e}")))?
            .map_err(|e| {
                StageError::Backend(anyhow::anyhow!(
                    "check_jsonl read {}: {e}",
                    input.path.display()
                ))
            })?;
        let rows = scan.rows;

        if let Some(min) = args.min_rows
            && rows < min
        {
            handle_breach(
                ctx,
                CHECK_JSONL,
                "DATA_QUALITY_MIN_ROWS",
                args.on_breach,
                format!("row count {rows} below min_rows {min}"),
                &[("rows", rows.to_string()), ("min_rows", min.to_string())],
            )?;
        }
        if let Some(max) = args.max_rows
            && rows > max
        {
            handle_breach(
                ctx,
                CHECK_JSONL,
                "DATA_QUALITY_MAX_ROWS",
                args.on_breach,
                format!("row count {rows} above max_rows {max}"),
                &[("rows", rows.to_string()), ("max_rows", max.to_string())],
            )?;
        }
        handle_line_breaches(ctx, &scan, args.on_breach)?;
        // Passthrough: same path + hash → downstream sees byte-identical input.
        Ok(input)
    }
}
