//! Soft cell-affinity topology for two-level Rendezvous placement
//! (`Prefix -> Home Cell -> Prefix-Home within Cell`) and cross-cell
//! `X-Peer-L1-Hint` gating on large multi-cell clusters.

use crate::core::Worker;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

/// Soft cell-affinity topology mapping workers to cell IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CellTopology {
    /// Normalized worker URL (trailing `/` trimmed) -> cell ID.
    worker_to_cell: HashMap<String, String>,
    /// Whether `X-Peer-L1-Hint` may cross cell boundaries during spillover.
    cross_cell_peer_l1_hint: bool,
}

impl CellTopology {
    /// Build a cell topology from `cell_id -> worker_urls` groups.
    pub fn from_groups(
        cell_groups: &HashMap<String, Vec<String>>,
        cross_cell_peer_l1_hint: bool,
    ) -> Self {
        let mut worker_to_cell = HashMap::new();
        for (cell_id, urls) in cell_groups {
            for url in urls {
                worker_to_cell.insert(Self::normalize_url(url).to_owned(), cell_id.clone());
            }
        }
        Self {
            worker_to_cell,
            cross_cell_peer_l1_hint,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.worker_to_cell.is_empty()
    }

    pub fn cross_cell_peer_l1_hint(&self) -> bool {
        self.cross_cell_peer_l1_hint
    }

    fn normalize_url(url: &str) -> &str {
        url.trim_end_matches('/')
    }

    /// Look up the cell ID for a worker URL (trying exact URL first, then base
    /// URL with any `@dp_rank` suffix stripped).
    pub fn cell_of_url(&self, url: &str) -> Option<&str> {
        let normalized = Self::normalize_url(url);
        if let Some(cell) = self.worker_to_cell.get(normalized) {
            return Some(cell.as_str());
        }
        let base = Self::normalize_url(crate::backend::strip_dp_suffix(normalized));
        if base != normalized {
            return self.worker_to_cell.get(base).map(String::as_str);
        }
        None
    }

    /// Look up the cell ID for a worker handle.
    pub fn cell_of(&self, worker: &dyn Worker) -> Option<&str> {
        let url = Self::normalize_url(worker.url());
        if let Some(cell) = self.worker_to_cell.get(url) {
            return Some(cell.as_str());
        }
        let base = Self::normalize_url(worker.base_url());
        if base != url {
            return self.worker_to_cell.get(base).map(String::as_str);
        }
        None
    }

    /// Return whether emitting `X-Peer-L1-Hint: hint_url` to `picked_url` is
    /// permitted under this topology. Self-hints are always suppressed; cross-
    /// cell hints require `cross_cell_peer_l1_hint == true`.
    pub fn allows_peer_hint(&self, picked_url: &str, hint_url: &str) -> bool {
        if picked_url == hint_url || hint_url.is_empty() {
            return false;
        }
        if self.is_empty() || self.cross_cell_peer_l1_hint {
            return true;
        }
        match (self.cell_of_url(picked_url), self.cell_of_url(hint_url)) {
            (Some(picked_cell), Some(hint_cell)) => picked_cell == hint_cell,
            (None, None) => true,
            _ => false,
        }
    }

    /// Filter an optional Peer-L1 hint URL against self-hint and cell rules.
    pub fn filter_peer_hint(&self, picked_url: &str, hint_url: Option<String>) -> Option<String> {
        hint_url.filter(|hint| self.allows_peer_hint(picked_url, hint))
    }

    /// Collect all positions in `0..candidate_indices.len()` whose worker
    /// belongs to `cell_id`.
    pub fn cell_positions(
        &self,
        workers: &[Arc<dyn Worker>],
        candidate_indices: &[usize],
        cell_id: &str,
    ) -> Vec<usize> {
        candidate_indices
            .iter()
            .enumerate()
            .filter_map(|(pos, &worker_idx)| {
                (self.cell_of(workers[worker_idx].as_ref()) == Some(cell_id)).then_some(pos)
            })
            .collect()
    }

    /// Two-level Rendezvous placement:
    /// 1. `Prefix -> Home Cell` among cells with at least one healthy candidate
    ///    (automatic spillover if the highest-scoring cell has no healthy workers).
    /// 2. `Prefix-Home within Home Cell` among healthy workers in that cell.
    ///
    /// Returns `(home_pos, Some(home_cell_positions))` where positions index into
    /// `candidate_indices`, or falls back to single-level Rendezvous with `None`
    /// cell positions when no cell topology applies.
    pub fn two_level_prefix_home(
        &self,
        workers: &[Arc<dyn Worker>],
        candidate_indices: &[usize],
        prefix_key: &[u8],
    ) -> Option<(usize, Option<Vec<usize>>)> {
        if candidate_indices.is_empty() {
            return None;
        }
        if self.is_empty() {
            let pos = super::rendezvous_hrw_position(
                candidate_indices.iter().map(|&idx| workers[idx].url()),
                prefix_key,
            )?;
            return Some((pos, None));
        }

        let cells: Vec<&str> = candidate_indices
            .iter()
            .filter_map(|&idx| self.cell_of(workers[idx].as_ref()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if cells.is_empty() {
            let pos = super::rendezvous_hrw_position(
                candidate_indices.iter().map(|&idx| workers[idx].url()),
                prefix_key,
            )?;
            return Some((pos, None));
        }

        let home_cell_idx = super::rendezvous_hrw_position(cells.iter().copied(), prefix_key)?;
        let home_cell = cells[home_cell_idx];
        let cell_positions = self.cell_positions(workers, candidate_indices, home_cell);
        let local_offset = super::rendezvous_hrw_position(
            cell_positions
                .iter()
                .map(|&pos| workers[candidate_indices[pos]].url()),
            prefix_key,
        )?;
        Some((cell_positions[local_offset], Some(cell_positions)))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular))
    }

    #[test]
    fn two_level_rendezvous_pins_to_home_cell_and_spills_when_unhealthy() {
        let mut groups = HashMap::new();
        groups.insert(
            "cell0".to_owned(),
            vec!["http://c0-w0:8000".to_owned(), "http://c0-w1:8000".to_owned()],
        );
        groups.insert(
            "cell1".to_owned(),
            vec!["http://c1-w0:8000".to_owned(), "http://c1-w1:8000".to_owned()],
        );
        let topo = CellTopology::from_groups(&groups, false);
        let workers = vec![
            worker("http://c0-w0:8000"),
            worker("http://c0-w1:8000"),
            worker("http://c1-w0:8000"),
            worker("http://c1-w1:8000"),
        ];
        let all = [0usize, 1, 2, 3];
        let (home_pos, cell_pos) = topo
            .two_level_prefix_home(&workers, &all, b"prefix-a")
            .unwrap();
        let cell_pos = cell_pos.unwrap();
        assert_eq!(cell_pos.len(), 2);
        assert!(cell_pos.contains(&home_pos));
        let home_cell = topo.cell_of(workers[home_pos].as_ref()).unwrap().to_owned();

        // Removing the entire home cell spills over to the other healthy cell.
        let remaining: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&i| topo.cell_of(workers[i].as_ref()) != Some(home_cell.as_str()))
            .collect();
        let (spill_pos, spill_cell_pos) = topo
            .two_level_prefix_home(&workers, &remaining, b"prefix-a")
            .unwrap();
        let spill_worker = &workers[remaining[spill_pos]];
        assert_ne!(topo.cell_of(spill_worker.as_ref()), Some(home_cell.as_str()));
        assert_eq!(spill_cell_pos.unwrap().len(), 2);
    }

    #[test]
    fn peer_hint_gating_respects_cell_boundary_and_override_flag() {
        let mut groups = HashMap::new();
        groups.insert(
            "cell0".to_owned(),
            vec!["http://c0-w0:8000".to_owned(), "http://c0-w1:8000".to_owned()],
        );
        groups.insert("cell1".to_owned(), vec!["http://c1-w0:8000".to_owned()]);

        let intra_only = CellTopology::from_groups(&groups, false);
        assert!(intra_only.allows_peer_hint("http://c0-w0:8000", "http://c0-w1:8000"));
        assert!(!intra_only.allows_peer_hint("http://c0-w0:8000", "http://c0-w0:8000"));
        assert!(!intra_only.allows_peer_hint("http://c1-w0:8000", "http://c0-w0:8000"));
        // DP rank suffixes resolve via base URL.
        assert!(intra_only.allows_peer_hint("http://c0-w0:8000@0", "http://c0-w1:8000@1"));
        assert!(!intra_only.allows_peer_hint("http://c1-w0:8000@0", "http://c0-w0:8000@0"));

        let cross_allowed = CellTopology::from_groups(&groups, true);
        assert!(cross_allowed.allows_peer_hint("http://c1-w0:8000", "http://c0-w0:8000"));
        assert!(!cross_allowed.allows_peer_hint("http://c1-w0:8000", "http://c1-w0:8000"));
    }
}
