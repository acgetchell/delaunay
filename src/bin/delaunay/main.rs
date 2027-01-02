#![forbid(unsafe_code)]
#![deny(dead_code_pub_in_binary)]

//! Companion command-line entrypoint for notebook and scriptable artifact workflows.

mod cli_output;
mod config;
mod generate;
mod spherical_hero;
mod validation_demo;
#[path = "../shared/vertex_count.rs"]
mod vertex_count;

use std::process::ExitCode;

use cli_output::exit_with_error;
use config::ValidatedDelaunayCommand;

fn main() -> ExitCode {
    ValidatedDelaunayCommand::try_from_args()
        .and_then(|command| command.run())
        .map_or_else(exit_with_error, |()| ExitCode::SUCCESS)
}
