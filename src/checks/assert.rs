// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `assert` stage: compare a value against a bound.

use super::*;

// ── assert ─────────────────────────────────────────────────────────

/// Comparison operator for [`Assert`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CmpOp {
    #[default]
    Ge,
    Gt,
    Le,
    Lt,
    Eq,
    Ne,
}

impl CmpOp {
    fn holds(self, actual: f64, expected: f64, tol: f64) -> bool {
        match self {
            CmpOp::Ge => actual >= expected - tol,
            CmpOp::Gt => actual > expected - tol,
            CmpOp::Le => actual <= expected + tol,
            CmpOp::Lt => actual < expected + tol,
            CmpOp::Eq => (actual - expected).abs() <= tol,
            CmpOp::Ne => (actual - expected).abs() > tol,
        }
    }

    fn symbol(self) -> &'static str {
        match self {
            CmpOp::Ge => ">=",
            CmpOp::Gt => ">",
            CmpOp::Le => "<=",
            CmpOp::Lt => "<",
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
        }
    }
}

/// Args for [`Assert`]: a scalar predicate `actual <op> expected` (± tolerance).
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssertArgs {
    /// The value to test, as a literal arg. The engine does not read an
    /// upstream stage's emitted metrics into it: whoever builds the plan
    /// supplies the number.
    pub actual: f64,
    /// The comparison operator.
    #[serde(default)]
    pub op: CmpOp,
    /// The bound to compare against.
    pub expected: f64,
    /// Absolute tolerance applied to the comparison (default 0). Band semantics:
    /// `Ge`/`Gt` relax the bound to `expected - tolerance`; `Le`/`Lt` relax it to
    /// `expected + tolerance`; `Eq`/`Ne` treat `|actual - expected| <= tolerance`
    /// as equal. Note a `NaN` `actual` fails every predicate except `Ne` (NaN is
    /// unequal to everything) — intentional: an unmeasured value never satisfies
    /// a data-quality floor.
    #[serde(default)]
    pub tolerance: f64,
    /// Breach policy (default: `block`).
    #[serde(default)]
    pub on_breach: OnBreach,
}

/// Stage name of the scalar assertion guard.
pub const ASSERT: &str = "assert";

/// Assert a scalar predicate over `args`, passing the input artifact through
/// unchanged. A guard node in a JSONL pipeline: it neither reads nor rewrites the
/// artifact, only enforces `actual <op> expected` and forwards the input.
pub struct Assert;

#[async_trait]
impl Stage for Assert {
    const NAME: &'static str = ASSERT;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::InProcess;
    type Input = JsonlArtifact;
    type Output = JsonlArtifact;
    type Args = AssertArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        if !args.op.holds(args.actual, args.expected, args.tolerance) {
            handle_breach(
                ctx,
                ASSERT,
                "ASSERT_FAILED",
                args.on_breach,
                format!(
                    "assertion failed: {} {} {} (tol {})",
                    args.actual,
                    args.op.symbol(),
                    args.expected,
                    args.tolerance
                ),
                &[
                    ("actual", args.actual.to_string()),
                    ("expected", args.expected.to_string()),
                    ("op", args.op.symbol().to_string()),
                ],
            )?;
        }
        Ok(input)
    }
}
