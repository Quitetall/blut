// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Makes the command line of a node. It is the only place that does. A value
//! stays one argument whatever it contains, and nothing passes through a shell.
//!
//! The rules are docs/COOKBOOK_FORMAT.md's "How the command line is made":
//!
//! - placeholders fill part of one element: `{args.NAME}`, `{in.NAME}`,
//!   `{out}`, `{out.NAME}`, `{seed}`, and the engine's own `{helper}` and
//!   `{model_code}`. `{{` and `}}` are literal braces;
//! - `{args}` stands alone and becomes every argument, in name order;
//! - `call = "module:function"` becomes `python -c STUB module:function JSON`;
//! - the program, the first element, is resolved: `python` is the
//!   environment's interpreter, a name with a slash is a file in the copy and
//!   is made absolute, and any other name is looked up on PATH when it starts.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail};
use blut_types::cookbook::{ArgDecl, ArgType, RESERVED_ARG};
use serde_json::{Map, Value};

/// The one line `python -c` runs for a node declared with `call`. It takes
/// `module:function` and the keyword arguments as JSON, and works the same in
/// any shell.
pub const CALL_STUB: &str = "import importlib, json, sys; m, f = sys.argv[1].split(\":\"); getattr(importlib.import_module(m), f)(**json.loads(sys.argv[2]))";

/// The program name that means the environment's interpreter.
pub const PYTHON: &str = "python";

/// Placeholders only the engine binds. A person's declaration may not use them.
pub const ENGINE_PLACEHOLDERS: &[&str] = &["helper", "model_code"];

/// What the placeholders of a command line stand for.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct Bindings<'a> {
    /// The values of the arguments.
    pub args: &'a Map<String, Value>,
    /// Their declarations.
    pub decls: &'a BTreeMap<String, ArgDecl>,
    /// The trial's seed.
    pub seed: Option<u64>,
    /// The copy of the project the program runs in.
    pub work: &'a Path,
    /// The output directory.
    pub out_dir: &'a Path,
    /// Where each input is.
    pub inputs: &'a BTreeMap<String, PathBuf>,
    /// Where each output goes.
    pub outputs: &'a BTreeMap<String, PathBuf>,
    /// The interpreter `python` stands for.
    pub python: Option<&'a Path>,
    /// Paths only the engine binds, such as `{helper}`.
    pub extra: &'a BTreeMap<String, PathBuf>,
}

static NO_PATHS: BTreeMap<String, PathBuf> = BTreeMap::new();

impl<'a> Bindings<'a> {
    /// The arguments `args`, declared as `decls`, for a program that runs in
    /// `work` and writes to `out_dir`.
    pub fn new(
        args: &'a Map<String, Value>,
        decls: &'a BTreeMap<String, ArgDecl>,
        work: &'a Path,
        out_dir: &'a Path,
    ) -> Self {
        Self {
            args,
            decls,
            seed: None,
            work,
            out_dir,
            inputs: &NO_PATHS,
            outputs: &NO_PATHS,
            python: None,
            extra: &NO_PATHS,
        }
    }

    /// Set the seed.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Set where the inputs are.
    pub fn with_inputs(mut self, inputs: &'a BTreeMap<String, PathBuf>) -> Self {
        self.inputs = inputs;
        self
    }

    /// Set where the outputs go.
    pub fn with_outputs(mut self, outputs: &'a BTreeMap<String, PathBuf>) -> Self {
        self.outputs = outputs;
        self
    }

    /// Set the interpreter.
    pub fn with_python(mut self, python: Option<&'a Path>) -> Self {
        self.python = python;
        self
    }

    /// Set the paths only the engine binds.
    pub fn with_extra(mut self, extra: &'a BTreeMap<String, PathBuf>) -> Self {
        self.extra = extra;
        self
    }
}

// ── placeholders ────────────────────────────────────────────────────

/// One placeholder, `{...}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Placeholder {
    /// `{args}`: every argument.
    Args,
    /// `{args.NAME}`: one argument's value.
    Arg(String),
    /// `{in.NAME}`: an input's path.
    In(String),
    /// `{out}`: the output directory.
    OutDir,
    /// `{out.NAME}`: an output's path.
    Out(String),
    /// `{seed}`: the trial's seed.
    Seed,
    /// `{helper}`, `{model_code}`: bound by the engine only.
    Engine(String),
}

/// A piece of one element of a command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Piece {
    /// Text as it is, with `{{` and `}}` already made single.
    Text(String),
    /// A placeholder.
    Hole(Placeholder),
}

/// The pieces of `element`, or why it cannot be read.
pub(crate) fn pieces(element: &str) -> Result<Vec<Piece>, String> {
    let mut out: Vec<Piece> = Vec::new();
    let mut text = String::new();
    let mut chars = element.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                text.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                text.push('}');
            }
            '}' => {
                return Err(format!(
                    "`{element}` has a `}}` that closes nothing; write `}}}}` for a literal brace"
                ));
            }
            '{' => {
                let mut name = String::new();
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == '}' {
                        closed = true;
                        break;
                    }
                    name.push(c);
                }
                if !closed {
                    return Err(format!(
                        "`{element}` has a `{{` that is never closed; write `{{{{` for a literal brace"
                    ));
                }
                if !text.is_empty() {
                    out.push(Piece::Text(std::mem::take(&mut text)));
                }
                out.push(Piece::Hole(placeholder(&name)?));
            }
            c => text.push(c),
        }
    }
    if !text.is_empty() {
        out.push(Piece::Text(text));
    }
    Ok(out)
}

/// The placeholder `{name}`.
fn placeholder(name: &str) -> Result<Placeholder, String> {
    let named = |rest: &str, make: fn(String) -> Placeholder| {
        if rest.is_empty() {
            Err(format!("`{{{name}}}` names nothing after the dot"))
        } else {
            Ok(make(rest.to_string()))
        }
    };
    match name {
        "args" => Ok(Placeholder::Args),
        "out" => Ok(Placeholder::OutDir),
        "seed" => Ok(Placeholder::Seed),
        _ if ENGINE_PLACEHOLDERS.contains(&name) => Ok(Placeholder::Engine(name.to_string())),
        _ => {
            if let Some(rest) = name.strip_prefix("args.") {
                named(rest, Placeholder::Arg)
            } else if let Some(rest) = name.strip_prefix("in.") {
                named(rest, Placeholder::In)
            } else if let Some(rest) = name.strip_prefix("out.") {
                named(rest, Placeholder::Out)
            } else {
                Err(format!(
                    "unknown placeholder `{{{name}}}`; the known ones are {{args}}, \
                     {{args.NAME}}, {{in.NAME}}, {{out}}, {{out.NAME}} and {{seed}}"
                ))
            }
        }
    }
}

// ── values ──────────────────────────────────────────────────────────

/// Whether `value` has the type `ty`. Null fits every type: it means the
/// argument is left out.
pub(crate) fn fits_type(ty: ArgType, value: &Value) -> bool {
    match (ty, value) {
        (_, Value::Null) => true,
        (ArgType::Int, Value::Number(n)) => n.is_i64() || n.is_u64(),
        (ArgType::Float, Value::Number(_)) => true,
        (ArgType::Str, Value::String(_)) => true,
        (ArgType::Bool, Value::Bool(_)) => true,
        (ArgType::List, Value::Array(_)) => true,
        (ArgType::Json, _) => true,
        _ => false,
    }
}

/// The name of `ty` as a manifest writes it.
pub(crate) fn type_name(ty: ArgType) -> &'static str {
    match ty {
        ArgType::Int => "int",
        ArgType::Float => "float",
        ArgType::Str => "str",
        ArgType::Bool => "bool",
        ArgType::List => "list",
        ArgType::Json => "json",
        _ => "an unknown type",
    }
}

/// Why `value` is not a value of the argument `decl`: its type, its choices
/// and its range.
pub(crate) fn check_value(decl: &ArgDecl, value: &Value) -> Result<(), String> {
    if value.is_null() {
        return Ok(());
    }
    if !fits_type(decl.ty, value) {
        return Err(format!(
            "{} is not of type {}",
            compact(value),
            type_name(decl.ty)
        ));
    }
    if !decl.choices.is_empty() && !decl.choices.iter().any(|choice| same_value(choice, value)) {
        let choices: Vec<String> = decl.choices.iter().map(compact).collect();
        return Err(format!(
            "{} is not one of {}",
            compact(value),
            choices.join(", ")
        ));
    }
    if let Some(x) = value.as_f64() {
        if let Some(min) = decl.min
            && x < min
        {
            return Err(format!("{} is below the minimum {min}", compact(value)));
        }
        if let Some(max) = decl.max
            && x > max
        {
            return Err(format!("{} is above the maximum {max}", compact(value)));
        }
    }
    Ok(())
}

/// Equal as values: `1` and `1.0` are the same number.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x == y || x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

/// `value` as compact JSON.
pub(crate) fn compact(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// `value` as one word: text as it is, numbers and flags as written, anything
/// else as compact JSON.
fn word(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => compact(other),
    }
}

/// The value each declared argument takes: the one given, else the default.
/// A declared argument named `seed` takes the trial's seed when there is one.
fn effective_args(b: &Bindings<'_>) -> anyhow::Result<BTreeMap<String, Value>> {
    if let Some(name) = b.args.keys().find(|name| !b.decls.contains_key(*name)) {
        let known: Vec<&str> = b.decls.keys().map(String::as_str).collect();
        bail!(
            "argument '{name}' is not declared; the declared ones are: {}",
            if known.is_empty() {
                "none".to_string()
            } else {
                known.join(", ")
            }
        );
    }
    let mut values = BTreeMap::new();
    for (name, decl) in b.decls {
        let value = if name == "seed"
            && let Some(seed) = b.seed
        {
            Value::from(seed)
        } else {
            match b.args.get(name).or(decl.default.as_ref()) {
                Some(value) => value.clone(),
                None => bail!("argument '{name}' is required and has no value"),
            }
        };
        check_value(decl, &value).map_err(|why| anyhow!("argument '{name}': {why}"))?;
        values.insert(name.clone(), value);
    }
    Ok(values)
}

/// What `{args}` becomes: every argument in name order.
fn expand_args(b: &Bindings<'_>, values: &BTreeMap<String, Value>) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    for (name, value) in values {
        let decl = &b.decls[name];
        let flag = format!("--{name}");
        match (decl.ty, value) {
            (_, Value::Null) => {}
            (ArgType::Bool, Value::Bool(on)) => {
                if decl.default.as_ref() == Some(value) {
                    continue;
                }
                if *on {
                    out.push(flag);
                } else if let Some(off) = &decl.off {
                    out.push(off.clone());
                } else {
                    bail!(
                        "argument '{name}' is false, but its default is true and it declares no \
                         `off` flag, so the program cannot be told; add off = \"--no-{name}\" \
                         (or the program's own flag) to its declaration"
                    );
                }
            }
            (ArgType::List, Value::Array(items)) => {
                if !items.is_empty() {
                    out.push(flag);
                    out.extend(items.iter().map(word));
                }
            }
            (ArgType::Json, value) => {
                out.push(flag);
                out.push(compact(value));
            }
            (_, value) => {
                out.push(flag);
                out.push(word(value));
            }
        }
    }
    Ok(out)
}

/// `path` as text, or an error naming `what`.
fn path_text(path: &Path, what: &str) -> anyhow::Result<String> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow!("the path of {what} is not UTF-8: {}", path.display()))
}

/// What one placeholder becomes inside an element.
fn fill(
    hole: &Placeholder,
    b: &Bindings<'_>,
    values: &BTreeMap<String, Value>,
) -> anyhow::Result<String> {
    Ok(match hole {
        Placeholder::Args => bail!("{{args}} must be an element of its own"),
        Placeholder::Arg(name) => match values.get(name) {
            None => bail!("{{args.{name}}} names no declared argument"),
            Some(Value::Null) => bail!(
                "argument '{name}' is null, so {{args.{name}}} has no value; use {{args}}, which \
                 leaves it out"
            ),
            Some(Value::Array(_)) => {
                bail!("argument '{name}' is a list, which is several elements; use {{args}} for it")
            }
            Some(value) => word(value),
        },
        Placeholder::In(name) => match b.inputs.get(name) {
            Some(path) => path_text(path, &format!("input '{name}'"))?,
            None => bail!("{{in.{name}}}: input '{name}' has no path"),
        },
        Placeholder::Out(name) => match b.outputs.get(name) {
            Some(path) => path_text(path, &format!("output '{name}'"))?,
            None => bail!("{{out.{name}}}: output '{name}' has no path"),
        },
        Placeholder::OutDir => path_text(b.out_dir, "the output directory")?,
        Placeholder::Seed => match b.seed {
            Some(seed) => seed.to_string(),
            None => bail!("{{seed}} is used, but this run has no seed"),
        },
        Placeholder::Engine(name) => match b.extra.get(name) {
            Some(path) => path_text(path, &format!("{{{name}}}"))?,
            None => bail!("{{{name}}} is bound by the engine, and nothing bound it here"),
        },
    })
}

/// `relative`, a file in the copy `work`, as an absolute path with no `.`
/// in it.
fn in_work(work: &Path, relative: &str) -> anyhow::Result<String> {
    if !work.is_absolute() {
        bail!(
            "the program `{relative}` is a file in the copy, but the copy's path `{}` is not \
             absolute",
            work.display()
        );
    }
    let mut path = work.to_path_buf();
    for part in Path::new(relative).components() {
        match part {
            Component::CurDir => {}
            Component::Normal(part) => path.push(part),
            _ => bail!("the program `{relative}` must stay inside the copy of the project"),
        }
    }
    path_text(&path, &format!("the program `{relative}`"))
}

/// The program, resolved: `python` is the interpreter, a name with a slash a
/// file in `work`, anything else a name looked up on PATH.
fn program(first: String, b: &Bindings<'_>) -> anyhow::Result<String> {
    if first == PYTHON {
        return match b.python {
            Some(python) => path_text(python, "the interpreter"),
            None => Ok(first),
        };
    }
    if Path::new(&first).is_absolute() {
        return Ok(first);
    }
    if first.contains('/') || first.contains(std::path::MAIN_SEPARATOR) {
        return in_work(b.work, &first);
    }
    Ok(first)
}

/// The command line of a node declared with `run` or with `call`.
pub fn render(
    decl_run: &[String],
    call: Option<&str>,
    b: &Bindings<'_>,
) -> anyhow::Result<Vec<String>> {
    let values = effective_args(b)?;
    match (decl_run.is_empty(), call) {
        (true, Some(call)) => render_call(call, b, values),
        (false, None) => render_run(decl_run, b, &values),
        (false, Some(_)) => bail!("a node has `run` or `call`, not both"),
        (true, None) => bail!("a node needs `run` or `call`"),
    }
}

fn render_run(
    decl_run: &[String],
    b: &Bindings<'_>,
    values: &BTreeMap<String, Value>,
) -> anyhow::Result<Vec<String>> {
    let mut argv: Vec<String> = Vec::new();
    for (i, element) in decl_run.iter().enumerate() {
        let pieces = pieces(element).map_err(|why| anyhow!(why))?;
        if pieces == [Piece::Hole(Placeholder::Args)] {
            if i == 0 {
                bail!("{{args}} cannot be the program");
            }
            argv.extend(expand_args(b, values)?);
            continue;
        }
        let mut text = String::new();
        for piece in &pieces {
            match piece {
                Piece::Text(literal) => text.push_str(literal),
                Piece::Hole(Placeholder::Args) => {
                    bail!("`{element}`: {{args}} must be an element of its own")
                }
                Piece::Hole(hole) => text.push_str(&fill(hole, b, values)?),
            }
        }
        if i == 0 {
            text = program(text, b)?;
        }
        argv.push(text);
    }
    Ok(argv)
}

fn render_call(
    call: &str,
    b: &Bindings<'_>,
    values: BTreeMap<String, Value>,
) -> anyhow::Result<Vec<String>> {
    let mut kwargs: Map<String, Value> = values.into_iter().collect();
    for (kind, paths) in [("input", b.inputs), ("output", b.outputs)] {
        for (name, path) in paths {
            if name == RESERVED_ARG || kwargs.contains_key(name) {
                bail!(
                    "{kind} '{name}' has the name of another argument, input or output; with \
                     `call` they are all keyword arguments, so each name must be different"
                );
            }
            let text = path_text(path, &format!("{kind} '{name}'"))?;
            kwargs.insert(name.clone(), Value::String(text));
        }
    }
    let python = program(PYTHON.to_string(), b)?;
    Ok(vec![
        python,
        "-c".to_string(),
        CALL_STUB.to_string(),
        call.to_string(),
        compact(&Value::Object(kwargs)),
    ])
}

/// `argv` as a line a person can paste into a POSIX shell. For display only.
pub fn shell_line(argv: &[String]) -> String {
    argv.iter()
        .map(|word| shell_quote(word))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `word` quoted for a POSIX shell, or as it is when nothing in it is special.
fn shell_quote(word: &str) -> String {
    let plain = !word.is_empty()
        && word
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_@%+=:,./-".contains(&b));
    if plain {
        word.to_string()
    } else {
        format!("'{}'", word.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn braces_double_to_stay_literal() {
        assert_eq!(pieces("{{x}}").unwrap(), [Piece::Text("{x}".to_string())]);
        assert!(pieces("{x").is_err());
        assert!(pieces("x}").is_err());
        assert!(pieces("{nope}").is_err());
        assert!(pieces("{args.}").is_err());
        assert_eq!(
            pieces("--lr={args.lr}").unwrap(),
            [
                Piece::Text("--lr=".to_string()),
                Piece::Hole(Placeholder::Arg("lr".to_string()))
            ]
        );
    }

    #[test]
    fn shell_quoting_quotes_only_what_a_shell_would_read() {
        assert_eq!(shell_line(&["a".into(), "b c".into()]), "a 'b c'");
        assert_eq!(shell_line(&["it's".into()]), r"'it'\''s'");
        assert_eq!(shell_line(&[String::new()]), "''");
    }

    #[test]
    fn values_follow_type_choices_and_range() {
        let decl = ArgDecl::new(ArgType::Int)
            .with_min(Some(1.0))
            .with_max(Some(3.0));
        assert!(check_value(&decl, &json!(2)).is_ok());
        assert!(check_value(&decl, &json!(0)).is_err());
        assert!(check_value(&decl, &json!(2.5)).is_err());
        assert!(check_value(&decl, &Value::Null).is_ok());
        let float = ArgDecl::new(ArgType::Float).with_choices(vec![json!(1.0)]);
        assert!(check_value(&float, &json!(1)).is_ok());
    }
}
