//! `ember-capture`: replay one recorded launch or diff two records.
//!
//! This binary is deliberately separate from `ember`: a capture record is
//! useful on a cell that has one GPU and no serving boot, and the replay must
//! not depend on the 4-GPU server.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ember_capture::diff;
use ember_capture::record::Record;
use ember_capture::replay::{replay, ReplayOptions};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "ember-capture",
    about = "Replay one captured Ember kernel launch, or diff two records"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Replay a record on one GPU and compare every output buffer.
    Replay {
        /// Record directory written by `EMBER_CAPTURE`.
        record: PathBuf,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        /// Substitute a cubin (our kernel) instead of reading the package.
        #[arg(long)]
        cubin: Option<PathBuf>,
        /// Substitute an entry point (in the package module or the cubin).
        #[arg(long)]
        entry: Option<String>,
        /// Read the module from this package instead of the record's path.
        #[arg(long)]
        package: Option<PathBuf>,
        /// Publisher profile; required to decrypt a format-4 or payload-2
        /// package's module when it is not already available.
        #[arg(long)]
        publisher: Option<PathBuf>,
        #[arg(long)]
        namespace: Option<String>,
        /// Rank whose signed directory holds the module.
        #[arg(long)]
        rank: Option<u32>,
        /// Time this many launches after the comparison launch.
        #[arg(long, default_value_t = 0)]
        time: u32,
        #[arg(long)]
        json: bool,
    },
    /// Compare two records of the same launch.
    Diff {
        a: PathBuf,
        b: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("ember-capture: {error:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Replay {
            record,
            gpu,
            cubin,
            entry,
            package,
            publisher,
            namespace,
            rank,
            time,
            json,
        } => {
            let options = ReplayOptions {
                record,
                gpu,
                cubin,
                entry,
                package,
                publisher,
                namespace,
                rank,
                time,
            };
            let report = replay(&options)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", report.render());
            }
            Ok(if report.matches {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        Cmd::Diff { a, b, json } => {
            let left =
                Record::load(&a).with_context(|| format!("loading record {}", a.display()))?;
            let right =
                Record::load(&b).with_context(|| format!("loading record {}", b.display()))?;
            let report = diff::diff(&left, &right)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", report.render());
            }
            Ok(if report.same {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
    }
}
