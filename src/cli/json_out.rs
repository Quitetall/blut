// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `--json` envelope (API.md, "The `--json` envelope").
//!
//! A command's `--json` output is one JSON object whose first key is
//! `schema`, `blut.<noun>/v<major>`, and whose other keys are the payload.
//! A field is added without changing the version; a field removed, renamed
//! or given another type bumps the major. An optional field is absent, not
//! `null`, when it has no value.
//!
//! The run commands (`blut run`, `recipe run`, `recipe declare --run`,
//! `plan run`, `cookbook run`) print a [`RunResult`] on ONE line, as the last
//! line of stdout: their stages may write to the same stream before it.

use serde::Serialize;

use crate::jobs::JobState;

/// `blut run`, `recipe run`, `recipe declare --run`, `plan run` and
/// `cookbook run` with `--json`.
pub(crate) const RUN_RESULT_SCHEMA: &str = "blut.run-result/v1";

/// A payload under its schema tag: `{"schema": .., <the payload's fields>}`.
/// The payload must serialize as a struct or map.
#[derive(Serialize)]
pub(crate) struct Envelope<'a, T: Serialize> {
    schema: &'a str,
    #[serde(flatten)]
    body: T,
}

impl<'a, T: Serialize> Envelope<'a, T> {
    pub(crate) fn new(schema: &'a str, body: T) -> Self {
        Self { schema, body }
    }
}

/// Pretty-print `body` under `schema` on stdout. This is the only way a
/// command prints its `--json` object, so none can print one without a
/// schema. `body` must serialize as a struct or map; a list goes under a
/// named key ([`emit_list`]).
pub(crate) fn emit<T: Serialize>(schema: &str, body: T) -> anyhow::Result<()> {
    println!("{}", pretty(schema, body)?);
    super::error_report::note_stdout_json();
    Ok(())
}

/// [`emit`] for an export (docs/EXPORT_BOUNDARY.md §7.1): `body`, a typed
/// export ([`blut_types::cloud::Classified`]) that serializes as an object,
/// printed through the Gatekeeper with `schema` spliced in as its first key.
/// Every export command prints its `--json` through this, never [`emit`].
pub(crate) fn emit_export<T: blut_types::cloud::Classified>(
    schema: blut_types::cloud::Word,
    body: &T,
) -> anyhow::Result<()> {
    println!("{}", export_text(schema, body)?);
    super::error_report::note_stdout_json();
    Ok(())
}

/// The text [`emit_export`] prints.
fn export_text<T: blut_types::cloud::Classified>(
    schema: blut_types::cloud::Word,
    body: &T,
) -> anyhow::Result<String> {
    let refused = || anyhow::anyhow!("{}", crate::export::EXPORT_REFUSED);
    let text = blut_types::cloud::gatekeeper::to_string_pretty(body).map_err(|_| refused())?;
    let tag = serde_json::to_string(&schema).map_err(|_| refused())?;
    let Some(rest) = text.strip_prefix('{') else {
        return Err(refused());
    };
    Ok(match rest {
        "}" => format!("{{\n  \"schema\": {tag}\n}}"),
        rest => format!("{{\n  \"schema\": {tag},{rest}"),
    })
}

/// Print `rendered`, the text of a typed export
/// ([`crate::export::cloud::Rendered`]): the only printer of an export
/// command's text.
pub(crate) fn print_cloud(
    rendered: Result<crate::export::cloud::Rendered, blut_types::cloud::gatekeeper::EmitError>,
) -> anyhow::Result<()> {
    let rendered = rendered.map_err(|e| anyhow::anyhow!("export refused: {e}"))?;
    print!("{}", rendered.as_str());
    Ok(())
}

/// Pretty-print `value`, a type that carries its own `schema` field, on
/// stdout, its fields in the type's order. A value without a `blut.` schema
/// is an error, not output.
pub(crate) fn emit_tagged<T: Serialize>(value: &T) -> anyhow::Result<()> {
    let tree =
        serde_json::to_value(value).map_err(|e| anyhow::anyhow!("serialize --json output: {e}"))?;
    match tree.get("schema").and_then(serde_json::Value::as_str) {
        Some(schema) if schema.starts_with("blut.") => {}
        _ => anyhow::bail!("--json output has no `blut.` schema field"),
    }
    println!(
        "{}",
        serde_json::to_string_pretty(value)
            .map_err(|e| anyhow::anyhow!("serialize --json output: {e}"))?
    );
    super::error_report::note_stdout_json();
    Ok(())
}

/// `items` under `key`: `{"schema": .., key: [..]}`, each item's fields in
/// its type's order.
pub(crate) fn emit_list<T: Serialize>(schema: &str, key: &str, items: T) -> anyhow::Result<()> {
    emit(schema, keyed(key, items))
}

/// `{key: value}`, whose field name is chosen at run time, with `value`'s
/// fields in its type's order (a `json!` object would sort them).
pub(crate) fn keyed<'a, T: Serialize + 'a>(key: &'a str, value: T) -> impl Serialize + 'a {
    Keyed { key, value }
}

/// One field, `{key: value}`, whose name is chosen at run time.
struct Keyed<'a, T> {
    key: &'a str,
    value: T,
}

impl<T: Serialize> Serialize for Keyed<'_, T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap as _;
        let mut map = serializer.serialize_map(Some(1))?;
        map.serialize_entry(self.key, &self.value)?;
        map.end()
    }
}

/// The envelope, pretty-printed. Serializing an in-memory value fails only on
/// pathological data (a non-string map key) or a body that is not an object:
/// either is an error, not a panic or an empty line.
pub(crate) fn pretty<T: Serialize>(schema: &str, body: T) -> anyhow::Result<String> {
    serde_json::to_string_pretty(&Envelope::new(schema, body))
        .map_err(|e| anyhow::anyhow!("serialize --json output: {e}"))
}

/// The envelope on one line, for a stream of objects (JSON Lines).
pub(crate) fn line<T: Serialize>(schema: &str, body: T) -> anyhow::Result<String> {
    serde_json::to_string(&Envelope::new(schema, body))
        .map_err(|e| anyhow::anyhow!("serialize --json output: {e}"))
}

/// `value` without its top-level `null` fields: an optional field is absent
/// when it has no value.
pub(crate) fn without_nulls(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(object) = value.as_object_mut() {
        object.retain(|_, field| !field.is_null());
    }
    value
}

/// The job a run started and how it ended, carried by the error of a plan
/// that started and failed. Display and source are those of the
/// `plan execution failed` context it replaces, so messages, exit codes and
/// the [`PlanError`](crate::framework::PlanError) chain are unchanged.
#[derive(Debug)]
pub(crate) struct LaunchEnded {
    pub(crate) job_id: String,
    pub(crate) state: JobState,
    pub(crate) source: crate::framework::PlanError,
}

impl std::fmt::Display for LaunchEnded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("plan execution failed")
    }
}

impl std::error::Error for LaunchEnded {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// The `blut.run-result/v1` payload.
#[derive(Debug, Serialize, PartialEq)]
pub(crate) struct RunResult {
    /// Absent when the run was refused before a job existed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) job_id: Option<String>,
    /// `done`, `failed`, `cancelled`, or `not_started` when no job exists.
    pub(crate) state: &'static str,
    /// The error, for every state but `done`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
}

impl RunResult {
    /// What a run command ended with: `Ok(Some(job))` for a job that
    /// finished, `Ok(None)` for one that launched nothing.
    pub(crate) fn of(result: &anyhow::Result<Option<String>>) -> Self {
        match result {
            Ok(Some(job_id)) => Self {
                job_id: Some(job_id.clone()),
                state: JobState::Done.as_str(),
                error: None,
            },
            Ok(None) => Self {
                job_id: None,
                state: NOT_STARTED,
                error: None,
            },
            Err(err) => {
                let ended = launch_ended(err);
                Self {
                    job_id: ended.map(|e| e.job_id.clone()),
                    state: ended.map_or(NOT_STARTED, |e| e.state.as_str()),
                    error: Some(format!("{err:#}")),
                }
            }
        }
    }

    /// The envelope on one line.
    pub(crate) fn line(&self) -> anyhow::Result<String> {
        serde_json::to_string(&Envelope::new(RUN_RESULT_SCHEMA, self))
            .map_err(|e| anyhow::anyhow!("serialize --json output: {e}"))
    }

    /// Print it on one line of stdout.
    pub(crate) fn emit(&self) -> anyhow::Result<()> {
        println!("{}", self.line()?);
        super::error_report::note_stdout_json();
        Ok(())
    }
}

/// The state of a run refused before a job existed.
const NOT_STARTED: &str = "not_started";

/// The [`LaunchEnded`] in `err`, looking through the exit-code wrapper,
/// whose own `source` skips the error it wraps.
fn launch_ended(err: &anyhow::Error) -> Option<&LaunchEnded> {
    err.chain().find_map(|cause| {
        cause.downcast_ref::<LaunchEnded>().or_else(|| {
            cause
                .downcast_ref::<super::exit::CliExit>()
                .and_then(|exit| launch_ended(exit.inner()))
        })
    })
}

/// A run command's end: with `json`, print its [`RunResult`]; then hand the
/// result back without the job id.
pub(crate) fn finish(json: bool, result: anyhow::Result<Option<String>>) -> anyhow::Result<()> {
    if json {
        RunResult::of(&result).emit()?;
    }
    result.map(drop)
}

/// `--json` with a form of a run command that does not launch one job.
pub(crate) fn refuse(what: &str) -> anyhow::Error {
    super::exit::CliExit::new(
        super::exit::EXIT_USAGE,
        format!("--json reports one launched job; {what} does not launch one"),
    )
}
