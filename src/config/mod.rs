pub mod types;
pub mod validation;

pub use types::*;
pub use validation::*;

/// Configuration errors
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Validation failed: {reason}")]
    ValidationFailed { reason: String },

    #[error("Invalid value for field '{field}': {value} - {reason}")]
    InvalidValue {
        field: String,
        value: String,
        reason: String,
    },

    #[error("Incompatible configuration: {reason}")]
    IncompatibleConfig { reason: String },

    #[error("Missing required field: {field}")]
    MissingRequired { field: String },
}

/// Result type for configuration operations
pub type ConfigResult<T> = Result<T, ConfigError>;

pub use crate::kv_index::config::{
    parse_pd_kv_events, parse_static_kv_event_sources, KvSourceOptions,
};

/// Parse the explicit Prefill-to-Decode allowlist for a mixed P/D pool.
pub fn parse_pd_worker_pairs(
    specs: &[String],
) -> ConfigResult<std::collections::HashMap<String, Vec<String>>> {
    let mut pairs = std::collections::HashMap::new();
    for spec in specs {
        let invalid = || ConfigError::ValidationFailed {
            reason: format!(
                "--pd-pair expects one PREFILL=DECODE[,DECODE...] entry per Prefill, got '{spec}'"
            ),
        };
        let (prefill, decodes) = spec.split_once('=').ok_or_else(invalid)?;
        let prefill = prefill.trim();
        let decodes: Vec<_> = decodes
            .split(',')
            .map(str::trim)
            .map(str::to_owned)
            .collect();
        if prefill.is_empty()
            || decodes.iter().any(String::is_empty)
            || pairs.insert(prefill.to_owned(), decodes).is_some()
        {
            return Err(invalid());
        }
    }
    Ok(pairs)
}

/// Validate a single worker URL inside a `--cell-group` entry.
pub(crate) fn is_valid_cell_worker_url(raw: &str) -> bool {
    if raw.is_empty() || raw.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
        return false;
    }
    let base = crate::backend::strip_dp_suffix(raw);
    url::Url::parse(base).is_ok_and(|parsed| {
        matches!(parsed.scheme(), "http" | "https" | "grpc") && parsed.host_str().is_some()
    })
}

/// Parse repeatable `--cell-group CELL_ID=URL[,URL...]` specifications into a
/// `cell_id -> worker_urls` map, merging repeated definitions for the same cell
/// and rejecting workers assigned to multiple distinct cells.
pub fn parse_cell_groups(
    specs: &[String],
) -> ConfigResult<std::collections::HashMap<String, Vec<String>>> {
    let mut groups: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    let mut owner_by_url: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for spec in specs {
        let invalid = || ConfigError::ValidationFailed {
            reason: format!("--cell-group expects CELL_ID=URL[,URL...], got '{spec}'"),
        };
        let (cell_id, raw_urls) = spec.split_once('=').ok_or_else(invalid)?;
        let cell_id = cell_id.trim();
        if cell_id.is_empty() || cell_id.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
            return Err(invalid());
        }
        let urls: Vec<&str> = raw_urls.split(',').map(str::trim).collect();
        if urls.is_empty() || urls.iter().any(|u| !is_valid_cell_worker_url(u)) {
            return Err(invalid());
        }
        let entry = groups.entry(cell_id.to_owned()).or_default();
        for url in urls {
            let normalized = url.trim_end_matches('/').to_owned();
            if let Some(existing_cell) = owner_by_url.get(&normalized) {
                if existing_cell != cell_id {
                    return Err(ConfigError::ValidationFailed {
                        reason: format!(
                            "worker '{url}' cannot belong to both cell '{existing_cell}' and cell '{cell_id}'"
                        ),
                    });
                }
                continue;
            }
            owner_by_url.insert(normalized, cell_id.to_owned());
            entry.push(url.to_owned());
        }
    }
    Ok(groups)
}
