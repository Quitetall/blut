// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Generic command nodes (#137): any host command as a plan node, and the
//! command DAG TOML that lowers to a PlanSpec (`dag_file`).
//!
//! - [`spec::CommandSpec`] is a node's args: argv or a shell script, `cwd`,
//!   environment, declared inputs and outputs, success codes and effect;
//! - [`stage::CommandStage`] (`command`) and [`stage::CommandGpuStage`]
//!   (`command_gpu`) run it under the host's containment backend;
//! - [`output::CommandOutput`] is what a node produced, with the bytes of
//!   its outputs when they are captured for the cache;
//! - `cache` keys a node on its inputs, environment and toolchain, and
//!   captures and restores its outputs (#143);
//! - [`dag_file::lower_toml`] turns a command DAG file into a PlanSpec, which
//!   `blut run FILE.toml` launches as `plan run` launches a PlanSpec;
//! - [`node`] is the node of a cookbook or a script, which runs through the same
//!   function as a command.
//!
//! [`register`] adds the built-in `commands` cookbook to every CLI registry.
//! It is part of the engine build, so it leaves the registry's code identity
//! (and so every cache key) unchanged.

pub(crate) mod cache;
pub mod dag_file;
pub mod node;
pub mod output;
pub mod spec;
pub mod stage;

use crate::framework::cookbook::Cookbook;
use crate::framework::stage::{ErasedStageCtor, Stage};
use crate::recipes::recipe::RecipeDef;

/// The built-in `commands` cookbook: the `command` and `command_gpu` stages.
pub struct CommandsCookbook;

impl Cookbook for CommandsCookbook {
    fn name(&self) -> &'static str {
        "commands"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn identity(&self) -> Option<crate::framework::code_identity::BuildIdentity> {
        Some(crate::framework::code_identity::BuildIdentity::engine())
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            (stage::CommandStage::NAME, || {
                std::sync::Arc::new(stage::CommandStage)
            }),
            (stage::CommandGpuStage::NAME, || {
                std::sync::Arc::new(stage::CommandGpuStage)
            }),
        ];
        STAGES
    }
}

/// Register the built-in `commands` cookbook into `reg`.
pub fn register(reg: &mut crate::framework::Registry) {
    reg.register(Box::new(CommandsCookbook));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::Registry;

    #[test]
    fn registering_the_cookbook_leaves_the_code_identity_unchanged() {
        let bare = Registry::new();
        let mut with_commands = Registry::new();
        register(&mut with_commands);
        assert_eq!(
            bare.code_identity().digest(),
            with_commands.code_identity().digest()
        );
    }

    #[test]
    fn both_stages_resolve_by_name() {
        let mut reg = Registry::new();
        register(&mut reg);
        for name in ["command", "command_gpu"] {
            let ctor = reg.find_erased_stage(name).expect(name);
            assert_eq!(ctor().name(), name);
        }
    }
}
