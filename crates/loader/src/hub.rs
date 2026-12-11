//! Hugging Face Hub weight resolution, progress tracking, and local model directory installation.
//!
//! Runs synchronously inside CLI commands or blocking worker threads.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use hf_hub::{
    HFClientSync,
    progress::{DownloadEvent, Progress, ProgressEvent, ProgressHandler},
};
use lipsync_rs_core::EngineKind;
use tracing::debug;

use crate::{
    error::{LoaderError, Result},
    manifest::{ModelAsset, asset_spec_for},
};

/// Lock-free progress tracker updated by `hf-hub` download callbacks.
///
/// Designed to be shared via [`Arc`] between a blocking download task and an async status/UI
/// poller without blocking `hf-hub`'s transfer loop.
#[derive(Debug, Default)]
pub struct DownloadProgress {
    completed_prefix_bytes: AtomicU64,
    current_file_bytes: AtomicU64,
    current_file_total: AtomicU64,
    estimated_total_bytes: AtomicU64,
    files_completed: AtomicU64,
    total_files: AtomicU64,
}

/// Immutable snapshot of an in-flight model download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgressSnapshot {
    /// Bytes transferred so far across the current asset download.
    pub bytes_completed: u64,
    /// Total expected bytes (exact when known from HTTP/xet, otherwise manifest estimate).
    pub total_bytes: u64,
    /// Number of files completed so far.
    pub files_completed: u64,
    /// Total files in this asset manifest.
    pub total_files: u64,
}

impl DownloadProgress {
    /// Creates a new tracker initialized with the manifest's file count and estimated total size.
    #[must_use]
    pub fn for_asset(asset: ModelAsset) -> Arc<Self> {
        let spec = asset_spec_for(asset);
        Arc::new(Self {
            completed_prefix_bytes: AtomicU64::new(0),
            current_file_bytes: AtomicU64::new(0),
            current_file_total: AtomicU64::new(0),
            estimated_total_bytes: AtomicU64::new(spec.approx_size_bytes),
            files_completed: AtomicU64::new(0),
            total_files: AtomicU64::new(spec.required_files.len() as u64),
        })
    }

    /// Captures a point-in-time progress snapshot.
    #[must_use]
    pub fn snapshot(&self) -> DownloadProgressSnapshot {
        let prefix = self.completed_prefix_bytes.load(Ordering::Relaxed);
        let cur = self.current_file_bytes.load(Ordering::Relaxed);
        let cur_total = self.current_file_total.load(Ordering::Relaxed);
        let est_total = self.estimated_total_bytes.load(Ordering::Relaxed);
        let bytes_completed = prefix.saturating_add(cur);
        let total_bytes = est_total
            .max(prefix.saturating_add(cur_total))
            .max(bytes_completed);
        DownloadProgressSnapshot {
            bytes_completed,
            total_bytes,
            files_completed: self.files_completed.load(Ordering::Relaxed),
            total_files: self.total_files.load(Ordering::Relaxed),
        }
    }

    fn finish_file(&self, actual_bytes: u64) {
        let observed = self
            .current_file_total
            .swap(0, Ordering::Relaxed)
            .max(actual_bytes);
        self.current_file_bytes.store(0, Ordering::Relaxed);
        self.completed_prefix_bytes
            .fetch_add(observed, Ordering::Relaxed);
        self.files_completed.fetch_add(1, Ordering::Relaxed);
    }
}

struct FileProgressAdapter {
    tracker: Arc<DownloadProgress>,
}

impl ProgressHandler for FileProgressAdapter {
    fn on_progress(&self, event: &ProgressEvent) {
        if let ProgressEvent::Download(dl) = event {
            match dl {
                DownloadEvent::Start { total_bytes, .. } => {
                    if *total_bytes > 0 {
                        self.tracker
                            .current_file_total
                            .store(*total_bytes, Ordering::Relaxed);
                    }
                }
                DownloadEvent::Progress { files } => {
                    if let Some(last) = files.last() {
                        self.tracker
                            .current_file_bytes
                            .store(last.bytes_completed, Ordering::Relaxed);
                        if last.total_bytes > 0 {
                            self.tracker
                                .current_file_total
                                .store(last.total_bytes, Ordering::Relaxed);
                        }
                    }
                }
                DownloadEvent::AggregateProgress {
                    bytes_completed,
                    total_bytes,
                    ..
                } => {
                    self.tracker
                        .current_file_bytes
                        .store(*bytes_completed, Ordering::Relaxed);
                    if *total_bytes > 0 {
                        self.tracker
                            .current_file_total
                            .store(*total_bytes, Ordering::Relaxed);
                    }
                }
                DownloadEvent::Complete => {
                    let cur_total = self.tracker.current_file_total.load(Ordering::Relaxed);
                    if cur_total > 0 {
                        self.tracker
                            .current_file_bytes
                            .store(cur_total, Ordering::Relaxed);
                    }
                }
            }
        }
    }
}

/// Resolves (downloading if uncached) all inference-required files for `asset`.
///
/// Pass an optional [`DownloadProgress`] tracker to observe live byte-level progress from another
/// thread or async task.
///
/// # Errors
///
/// Returns [`LoaderError::Hub`] if the Hugging Face Hub client cannot be initialized, the
/// repository ID is invalid, or any required file download fails.
pub fn resolve_asset_files(
    asset: ModelAsset,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<BTreeMap<String, PathBuf>> {
    let spec = asset_spec_for(asset);
    let (owner, name) = spec
        .repo_id
        .split_once('/')
        .ok_or_else(|| LoaderError::Hub {
            repo: spec.repo_id.to_owned(),
            message: "expected `owner/repo` Hugging Face repository ID".to_owned(),
        })?;

    debug!(
        asset = asset.as_str(),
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
        let path = if let Some(tracker) = &progress {
            repo.download_file()
                .filename(file)
                .progress(Progress::new(FileProgressAdapter {
                    tracker: Arc::clone(tracker),
                }))
                .send()
        } else {
            repo.download_file().filename(file).send()
        }
        .map_err(|e| LoaderError::Hub {
            repo: spec.repo_id.to_owned(),
            message: format!("failed to fetch `{file}`: {e}"),
        })?;
        if let Some(tracker) = &progress {
            let actual_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            tracker.finish_file(actual_bytes);
        }
        resolved.insert(file.to_owned(), path);
    }

    Ok(resolved)
}

/// Downloads `asset` from Hugging Face Hub and links/copies its files into
/// `<models_dir>/<subdir>/`.
///
/// Existing destination files are preserved so repeated calls are idempotent.
///
/// # Errors
///
/// Returns [`LoaderError::Hub`] on download failure or [`LoaderError::Io`] if target directories
/// or links/copies cannot be created.
pub fn install_asset_into(
    asset: ModelAsset,
    models_dir: &Path,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<BTreeMap<String, PathBuf>> {
    let cached_files = resolve_asset_files(asset, progress)?;
    let subdir = models_dir.join(asset.local_subdir());
    fs::create_dir_all(&subdir).map_err(|source| LoaderError::Io {
        path: subdir.clone(),
        source,
    })?;

    let mut installed = BTreeMap::new();
    for (rel_name, cached_path) in cached_files {
        let dest = subdir.join(&rel_name);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|source| LoaderError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        if !dest.exists() {
            // Remove dangling symlinks if any before creating a fresh link.
            if dest.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&dest);
            }
            link_or_copy(&cached_path, &dest)?;
        }
        installed.insert(rel_name, dest);
    }

    Ok(installed)
}

fn link_or_copy(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(src, dst).is_ok() {
            return Ok(());
        }
    }
    fs::copy(src, dst).map_err(|source| LoaderError::Io {
        path: dst.to_path_buf(),
        source,
    })?;
    Ok(())
}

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
    resolve_asset_files(engine.into(), None)
}
