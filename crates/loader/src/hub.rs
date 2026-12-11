//! Hugging Face Hub weight resolution and selective inference-only downloads.
//!
//! Runs synchronously inside CLI commands or blocking worker threads.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::PathBuf};

use hf_hub::HFClientSync;
use lipsync_rs_core::EngineKind;
use tracing::debug;

use crate::{
    error::{LoaderError, Result},
    manifest::repo_spec_for,
};

/// Resolves (downloading if uncached) only the inference-required files for `engine`.
///
/// Explicitly skips multi-gigabyte training/evaluation artifacts declared in
/// [`crate::ModelRepoSpec::skipped_training_artifacts`].
///
/// # Errors
///
/// Returns [`LoaderError::Hub`] if the Hugging Face Hub client cannot be initialized, the
/// repository ID is invalid, or any required file download fails.
pub fn resolve_repo_files(engine: EngineKind) -> Result<BTreeMap<String, PathBuf>> {
    let spec = repo_spec_for(engine);
    let (owner, name) = spec
        .repo_id
        .split_once('/')
        .ok_or_else(|| LoaderError::Hub {
            repo: spec.repo_id.to_owned(),
            message: "expected `owner/repo` Hugging Face repository ID".to_owned(),
        })?;

    debug!(
        repo = spec.repo_id,
        license = spec.license.spdx_id(),
        required_count = spec.required_files.len(),
        skipped_count = spec.skipped_training_artifacts.len(),
        "resolving inference weights from Hugging Face Hub"
    );

    let client = HFClientSync::new().map_err(|e| LoaderError::Hub {
        repo: spec.repo_id.to_owned(),
        message: e.to_string(),
    })?;
    let repo = client.model(owner, name);

    let mut resolved = BTreeMap::new();
    for &file in spec.required_files {
        let path = repo
            .download_file()
            .filename(file)
            .send()
            .map_err(|e| LoaderError::Hub {
                repo: spec.repo_id.to_owned(),
                message: format!("failed to fetch `{file}`: {e}"),
            })?;
        resolved.insert(file.to_owned(), path);
    }

    Ok(resolved)
}
