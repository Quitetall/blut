// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading an arm file into an [`ArmSpec`].

use super::*;

// ── arm files ───────────────────────────────────────────────────────

/// Every top-level key of an arm file.
const ARM_KEYS: &[&str] = &[
    "schema",
    "name",
    "hypothesis",
    "author",
    "tags",
    "created",
    "control",
    "parent",
    "set",
    "overrides",
    "seeds",
    "generator",
    "script",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorFile {
    kind: AuthorKind,
    id: String,
    on_behalf_of: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParentFile {
    reference: String,
    model: Option<String>,
    job: Option<String>,
    fingerprint: Option<String>,
    champion_seq: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmSeedsFile {
    count: Option<u32>,
    list: Option<Vec<toml::Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratorFile {
    algo: String,
    space_sha: String,
    seed: u64,
    index: u32,
    batch_id: String,
    batch_size: u32,
    history_digest: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptFile {
    run: Option<toml::Value>,
    call: Option<String>,
    args: Option<toml::Value>,
    loader: Option<String>,
    saves: Option<String>,
    python: Option<String>,
    data: Option<Vec<String>>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    smoke: Option<toml::Table>,
    needs: Option<String>,
}

#[derive(Default)]
struct ArmParts {
    schema: Option<Spanned>,
    name: Option<String>,
    hypothesis: Option<String>,
    author: Option<AuthorFile>,
    tags: Option<Vec<String>>,
    created: Option<String>,
    control: Option<bool>,
    parent: Option<ParentFile>,
    set: Option<Value>,
    overrides: Option<Vec<String>>,
    seeds: Option<SeedSpec>,
    generator: Option<GeneratorFile>,
    script: Option<ArmScript>,
}

/// Whether `hypothesis` says nothing yet.
pub(super) fn is_placeholder(hypothesis: &str) -> bool {
    let text = hypothesis.trim();
    let bare = text.trim_start_matches('<').trim_end_matches('>');
    text.is_empty()
        || bare.eq_ignore_ascii_case("todo")
        || text.starts_with("TODO:")
        || text.starts_with("TODO ")
}

/// Read the text of the file of arm `name`: the file's stem, or the name of
/// its folder for `arms/<arm>/arm.toml`. The error lists everything that is
/// wrong with the text on its own; [`check_arm`] checks it against its
/// experiment.
///
/// `[parent]` defaults to `reference = "@champion"`.
pub fn parse_arm(text: &str, name: &str) -> Result<ArmSpec, SpecErrors> {
    let (mut reader, doc) = Reader::open(text).map_err(|errors| SpecErrors::new("", errors))?;
    let mut parts = ArmParts::default();
    for (key, value) in doc {
        match key.as_str() {
            "schema" => parts.schema = Some(value),
            "name" => parts.name = reader.read("`name`", value),
            "hypothesis" => parts.hypothesis = reader.read("`hypothesis`", value),
            "author" => parts.author = reader.read("`author`", value),
            "tags" => parts.tags = reader.read("`tags`", value),
            "created" => {
                let line = reader.line(&value);
                match value.into_inner() {
                    toml::Value::String(text) => parts.created = Some(text),
                    toml::Value::Datetime(date) => parts.created = Some(date.to_string()),
                    other => reader.error(format!(
                        "`created` (line {line}) is an RFC 3339 time, not {}",
                        other.type_str()
                    )),
                }
            }
            "control" => parts.control = reader.read("`control`", value),
            "parent" => parts.parent = reader.read("[parent]", value),
            "set" => {
                let line = reader.line(&value);
                match value.into_inner() {
                    toml::Value::Table(table) => match table_to_json(&table) {
                        Ok(set) => parts.set = Some(Value::Object(set)),
                        Err(error) => reader.error(format!("[set] (line {line}): {error}")),
                    },
                    other => reader.error(format!(
                        "`set` (line {line}) is a table, not {}",
                        other.type_str()
                    )),
                }
            }
            "overrides" => parts.overrides = reader.read("`overrides`", value),
            "seeds" => {
                let line = reader.line(&value);
                if let Some(seeds) = reader.read::<ArmSeedsFile>("[seeds]", value) {
                    parts.seeds = read_arm_seeds(&mut reader, seeds, line);
                }
            }
            "generator" => parts.generator = reader.read("[generator]", value),
            "script" => {
                let line = reader.line(&value);
                if let Some(script) = reader.read::<ScriptFile>("[script]", value) {
                    parts.script = Some(read_arm_script(&mut reader, script, line));
                }
            }
            _ => reader.unknown(&key, &value, ARM_KEYS),
        }
    }
    let schema = parts.schema.take();
    reader.schema(schema, ARM_SCHEMA);
    let arm = build_arm(&mut reader, parts, name);
    match arm {
        Some(arm) if reader.errors.is_empty() => Ok(arm),
        _ => Err(SpecErrors::new("", reader.errors)),
    }
}

fn read_arm_seeds(reader: &mut Reader<'_>, seeds: ArmSeedsFile, line: usize) -> Option<SeedSpec> {
    match (seeds.count, seeds.list) {
        (Some(count), None) => Some(SeedSpec::Count(count)),
        (None, Some(list)) => match seed_list(list, "[seeds] list") {
            Ok(list) => Some(SeedSpec::List(list)),
            Err(error) => {
                reader.error(error);
                None
            }
        },
        _ => {
            reader.error(format!(
                "[seeds] (line {line}) holds exactly one of count and list"
            ));
            None
        }
    }
}

fn read_arm_script(reader: &mut Reader<'_>, script: ScriptFile, line: usize) -> ArmScript {
    let what = format!("[script] (line {line})");
    let run = reader
        .keep_opt(script.run, |run| run_list(run, &what))
        .flatten();
    let args = read_args(reader, script.args.as_ref(), "[script.args]");
    let smoke = read_smoke(reader, script.smoke.as_ref(), &what);
    if let Some(needs) = &script.needs
        && let Err(error) = parse_needs(needs, "[script] needs")
    {
        reader.error(error);
    }
    ArmScript::new()
        .with_run(run)
        .with_call(script.call)
        .with_args(args)
        .with_loader(script.loader)
        .with_saves(script.saves)
        .with_python(script.python)
        .with_data(script.data.unwrap_or_default())
        .with_include(script.include.unwrap_or_default())
        .with_exclude(script.exclude.unwrap_or_default())
        .with_smoke(smoke)
        .with_needs(script.needs)
}

fn build_arm(reader: &mut Reader<'_>, parts: ArmParts, stem: &str) -> Option<ArmSpec> {
    match parts.name.as_deref() {
        None => reader.error(format!("`name` is missing: write name = \"{stem}\"")),
        Some(name) if name != stem => reader.error(format!(
            "name = \"{name}\" differs from its file, which names the arm `{stem}`"
        )),
        Some(name) if is_reserved_arm_name(name) => reader.error(format!(
            "arm name `{name}` is reserved: only the engine makes `champion` and `champion-*` arms"
        )),
        Some(name) if !is_valid_arm_name(name) => reader.error(format!(
            "arm name `{name}` is not valid: a lower-case letter or digit, then up to 62 of a-z, \
             0-9 and -"
        )),
        Some(_) => {}
    }
    match parts.hypothesis.as_deref() {
        None => reader
            .error("`hypothesis` is missing: say why this arm should beat what it starts from"),
        Some(text) if is_placeholder(text) => reader.error(format!(
            "hypothesis = \"{text}\" says nothing yet: say why this arm should beat what it \
             starts from"
        )),
        Some(_) => {}
    }
    let author = match parts.author {
        Some(author) if author.id.trim().is_empty() => {
            reader.error("`author` has an empty id");
            None
        }
        Some(author) => {
            Some(Author::new(author.kind, author.id).with_on_behalf_of(author.on_behalf_of))
        }
        None => {
            reader.error("`author` is missing: write author = { kind = \"user\", id = \"<you>\" }");
            None
        }
    };
    if let Some(SeedSpec::List(list)) = &parts.seeds {
        for error in seed_errors(list, "[seeds] list") {
            reader.error(error);
        }
    }
    let parent = match parts.parent {
        Some(parent) => ParentRef::new(parent.reference)
            .with_model(parent.model)
            .with_job(parent.job)
            .with_fingerprint(parent.fingerprint)
            .with_champion_seq(parent.champion_seq),
        None => ParentRef::new("@champion"),
    };
    let generator = parts.generator.map(|generator| {
        GeneratorRecord::new(
            generator.algo,
            generator.space_sha,
            generator.seed,
            generator.batch_id,
            generator.index,
            generator.batch_size,
        )
        .with_history_digest(generator.history_digest.unwrap_or_default())
    });
    let arm = ArmSpec::new(parts.name?, parts.hypothesis?, author?, parent)
        .with_tags(parts.tags.unwrap_or_default())
        .with_created(parts.created.unwrap_or_default())
        .with_control(parts.control.unwrap_or_default())
        .with_set(parts.set.unwrap_or(Value::Null))
        .with_overrides(parts.overrides.unwrap_or_default())
        .with_seeds(parts.seeds)
        .with_generator(generator)
        .with_script(parts.script);
    Some(arm)
}

/// What is wrong with `arm` as an arm of `spec`.
///
/// An arm's `[script]` changes a script, so there must be one: the arm's own
/// `run` or `call`, or the experiment's script target.
pub fn check_arm(arm: &ArmSpec, spec: &ExperimentSpec) -> Vec<String> {
    let mut errors = Vec::new();
    if let Some(script) = &arm.script
        && script.run.is_none()
        && script.call.is_none()
        && spec.target.is_none()
    {
        errors.push(format!(
            "arm `{}`: [script] changes a script, but the arm names none (`run` or `call`) and \
             experiment `{}` trains the recipe `{}`",
            arm.name, spec.name, spec.recipe
        ));
    }
    errors
}
