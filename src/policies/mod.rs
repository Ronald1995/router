//! Load balancing policies for VLLM router
//!
//! This module provides a unified abstraction for routing policies that work
//! across both regular and prefill-decode (PD) routing modes.

use crate::core::{Worker, WorkerLoadGuard};
use rand::Rng;
use std::fmt::Debug;
use std::sync::Arc;

mod cache_aware;
mod cell;
mod consistent_hash;
mod factory;
mod kv_aware;
mod least_load;
pub(crate) mod pd;
mod power_of_two;
mod random;
mod registry;
pub(crate) mod regular;
mod rendezvous_hash;
mod round_robin;
mod sticky_least_loaded;

pub(crate) use cache_aware::cache_aware_policy;
pub use cache_aware::PreparedCacheSelection;
pub use cache_aware::{CacheAwareCandidate, CacheAwarePlacement, CacheAwarePolicy};
pub use cell::CellTopology;
pub use consistent_hash::ConsistentHashPolicy;
pub use consistent_hash::VIRTUAL_NODES_PER_WORKER;
pub use factory::PolicyFactory;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
pub(crate) use kv_aware::kv_aware_policy;
#[doc(hidden)]
pub use kv_aware::PdWorkPrices;
pub use kv_aware::{
    cost_components, kv_aware_ops, AffinityKey, AffinityRecord, CandidateView, CostComponents,
    CostDecision, CostParams, DecodeWorkEstimate, InMemorySlotManager, KvAffinityTable, KvAwareOps,
    KvAwarePolicy, KvRequestSlot, KvRequestTokens, KvSelectionReceipt, LoadProvider, LoadSample,
    MultiplicativeScorer, Picker, PrefillWorkEstimate, PromptHashes, Scorer, SelectionError,
    SlotManager, StagePick, TemperaturePicker, TieredMatchProvider, TransferCredits,
    WorkerTokenInputs,
};
pub(crate) use kv_aware::{
    register_kv_target_for_policy, select_with_kv_observation, select_with_kv_observation_and_hint,
    select_with_kv_observation_and_history, CompletionHistoryRequest, HistoryObservation,
    HistoryPlugin, ObservedKvSelection, ObservedPrefillWork, QualifiedKvInput, SelectionIdentity,
    ValidatedWorkPrices,
};
pub use least_load::{least_by_load, LeastLoadPolicy};
pub use power_of_two::PowerOfTwoPolicy;
pub use random::RandomPolicy;
pub use registry::PolicyRegistry;
pub use rendezvous_hash::RendezvousHashPolicy;
pub use round_robin::RoundRobinPolicy;
pub use sticky_least_loaded::StickyLeastLoadedPolicy;

pub use crate::request_identity::RequestHeaders;

/// Coordinates selection and reservation for one worker pool.
///
/// Reuse the same context for admissions to the same pool. It belongs to the
/// caller, not the policy: one policy may be shared by separate P and D pools.
#[derive(Debug, Default)]
pub struct SelectionContext {
    lock: parking_lot::Mutex<()>,
}

/// Core trait for load balancing policies
///
/// This trait provides a unified interface for implementing routing algorithms
/// that can work with both regular single-worker selection and PD dual-worker selection.
pub trait LoadBalancingPolicy: Send + Sync + Debug {
    /// Select a single worker from the available workers
    ///
    /// This is used for regular routing mode where requests go to a single worker.
    /// Now uses Arc<dyn Worker> for better performance and to avoid unnecessary cloning.
    fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
    ) -> Option<usize> {
        // Default implementation delegates to select_worker_with_headers without headers
        self.select_worker_with_headers(workers, request_text, None)
    }

    /// Select a single worker with optional HTTP headers for routing decisions
    ///
    /// Policies like consistent_hash can use headers (e.g., X-Session-ID) for routing.
    /// Default implementation ignores headers and falls back to basic selection.
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<usize>;

    /// Select a worker and reserve its local load before another admission
    /// through this context can make a load-based decision.
    ///
    /// The caller owns the returned guard's lifetime. Policies with expensive
    /// preparation can override this hook, keeping only the final decision and
    /// reservation under the context lock. The default preserves existing policy
    /// behavior, including policies which maintain their own selection state.
    fn select_and_reserve<'a>(
        &self,
        context: &SelectionContext,
        workers: &'a [Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, WorkerLoadGuard<'a>)> {
        let _selection = context.lock.lock();
        let idx = self.select_worker_with_headers(workers, request_text, headers)?;
        Some((idx, WorkerLoadGuard::new(workers[idx].as_ref())))
    }

    /// Select a pair of workers (prefill and decode) for PD routing
    ///
    /// Returns indices of (prefill_worker, decode_worker) from their respective arrays.
    /// Default implementation uses select_worker for each array independently.
    fn select_worker_pair(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
    ) -> Option<(usize, usize)> {
        self.select_worker_pair_with_headers(prefill_workers, decode_workers, request_text, None)
    }

    /// Select a pair of workers with optional HTTP headers for routing decisions
    fn select_worker_pair_with_headers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, usize)> {
        // Default implementation: independently select from each pool
        let prefill_idx =
            self.select_worker_with_headers(prefill_workers, request_text, headers)?;
        let decode_idx = self.select_worker_with_headers(decode_workers, request_text, headers)?;
        Some((prefill_idx, decode_idx))
    }

    /// Whether this policy can rank workers by a load the caller supplies,
    /// through [`Self::select_by_loads`]. The session pin uses this to place a
    /// new session by live pin counts.
    fn ranks_by_load(&self) -> bool {
        false
    }

    /// Pick from `(worker index, load)` pairs the caller built from healthy,
    /// allowed workers. Called only when [`Self::ranks_by_load`] is true.
    fn select_by_loads(
        &self,
        _workers: &[Arc<dyn Worker>],
        _loads: &[(usize, usize)],
    ) -> Option<usize> {
        None
    }

    /// Update policy state after request completion
    ///
    /// This is called when a request completes (successfully or not) to allow
    /// policies to update their internal state.
    fn on_request_complete(&self, _worker_url: &str, _success: bool) {
        // Default: no-op for stateless policies
    }

    /// Mark a session (e.g. an RL trajectory) as finished.
    ///
    /// Session-aware policies (e.g. `sticky_least_loaded`) use this to
    /// release the replica capacity held by the session. Stateless policies, and
    /// policies that don't track sessions, ignore this.
    fn finish_session(&self, _session_id: &str) {
        // Default: no-op for policies that don't track sessions
    }

    /// Get policy name for metrics and debugging
    fn name(&self) -> &'static str;

    /// Check if this policy needs request text for routing decisions
    fn needs_request_text(&self) -> bool {
        false // Default: most policies don't need request text
    }

    /// Whether request text must use the content-preserving cache routing key.
    fn needs_cache_routing_key(&self) -> bool {
        false
    }

    /// Whether the router must track requests in flight for this policy.
    fn tracks_request_load(&self) -> bool {
        false
    }

    /// Check if this policy needs HTTP headers for routing decisions
    fn needs_headers(&self) -> bool {
        false // Default: most policies don't need headers
    }

    /// Whether the Decode decision can be re-run when the Decode request is
    /// dispatched, instead of at admission.
    ///
    /// True only when every input the policy scores with is still valid after
    /// a Prefill, or is carried into the commitment. Policies whose answer
    /// depends on admission-time request text or on a per-pool counter keep
    /// their admission decision.
    ///
    /// `decode_cache_ready` reports whether the caller carries the prefix
    /// selection prepared at admission, which `cache_aware` needs to score
    /// again without the request body.
    fn can_redecide_at_dispatch(&self, _decode_cache_ready: bool) -> bool {
        false
    }

    /// Prepare the prefix selection this policy scores with.
    ///
    /// Only policies that keep a prefix tree answer; the caller prepares it at
    /// admission and again at dispatch, so both sites ask the same question of
    /// the same boundary instead of downcasting to a concrete policy.
    fn prepare_cache_selection(
        &self,
        _workers: &[Arc<dyn Worker>],
        _tokens: &WorkerTokenInputs,
        _model_id: Option<&str>,
        _lora_name: Option<&str>,
        _cache_salt: Option<&str>,
    ) -> Option<PreparedCacheSelection> {
        None
    }

    /// Update worker load information
    ///
    /// This is called periodically with current load information for load-aware policies.
    fn update_loads(&self, _loads: &std::collections::HashMap<String, isize>) {
        // Default: no-op for policies that don't use load information
    }

    /// Reset any internal state
    ///
    /// This is useful for policies that maintain state (e.g., round-robin counters).
    fn reset(&self) {
        // Default: no-op for stateless policies
    }

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;

    /// Returns true if this policy requires init_workers() to be called before use.
    /// Override to return true for stateful policies like cache-aware routing.
    fn requires_initialization(&self) -> bool {
        false // Default: most policies don't need initialization
    }

    /// Initialize the policy with a set of workers.
    /// Override for stateful policies that need to set up internal data structures.
    /// Default is no-op for stateless policies like round-robin.
    fn init_workers(&self, _workers: &[Arc<dyn Worker>]) {
        // Default: no-op for policies that don't need initialization
    }
}

/// Configuration for cache-aware policy
#[derive(Debug, Clone)]
pub struct CacheAwareConfig {
    pub cache_threshold: f32,
    pub balance_abs_threshold: usize,
    pub balance_rel_threshold: f32,
    pub eviction_interval_secs: u64,
    /// Per-worker character budget in each model tree, enforced by periodic eviction.
    pub max_tree_size: usize,
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 30,
            max_tree_size: 1 << 25,
        }
    }
}

/// Ask the worker for live availability. P/D projections delegate this
/// check while isolating the mutable breaker handle.
pub(crate) fn get_healthy_worker_indices(workers: &[Arc<dyn Worker>]) -> Vec<usize> {
    workers
        .iter()
        .enumerate()
        .filter(|(_, w)| w.is_available())
        .map(|(idx, _)| idx)
        .collect()
}

/// Helper function to normalize model_id to a key for policy lookups.
///
/// Use "default" for unknown/empty model_ids for backward compatibility
#[inline]
pub(crate) fn normalize_model_key(model_id: &str) -> &str {
    if model_id.is_empty() || model_id == "unknown" {
        "default"
    } else {
        model_id
    }
}

/// Return the cell topology attached to a policy, if any.
pub(crate) fn policy_cell_topology(policy: &dyn LoadBalancingPolicy) -> Option<&CellTopology> {
    if let Some(cache) = cache_aware_policy(policy) {
        return Some(cache.cell_topology());
    }
    if let Some(kv) = kv_aware::kv_aware_policy(policy) {
        return Some(kv.cell_topology());
    }
    None
}

/// Return the Prefix-Home load slack attached to a policy, or the default slack.
pub(crate) fn policy_prefix_home_load_slack(policy: &dyn LoadBalancingPolicy) -> usize {
    if let Some(cache) = cache_aware_policy(policy) {
        return cache.prefix_home_load_slack();
    }
    if let Some(kv) = kv_aware::kv_aware_policy(policy) {
        return kv.prefix_home_load_slack();
    }
    crate::config::DEFAULT_PREFIX_HOME_LOAD_SLACK
}

/// Build the identity scope prefix shared by `cache_aware` and `kv_aware`
/// Prefix-Home keys so LoRA and cache-salt scopes hash independently.
pub(crate) fn prefix_home_scope_prefix(
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
) -> Option<String> {
    if lora_name.is_some() || cache_salt.is_some() {
        use sha2::{Digest, Sha256};
        let identity = serde_json::to_vec(&(lora_name, cache_salt)).ok()?;
        Some(format!("\0ca:s:{:x}:", Sha256::digest(identity)))
    } else {
        Some(String::new())
    }
}

/// Encode the leading `max_tokens` prompt tokens (plus any identity scope
/// prefix) into the canonical Prefix-Home key shared by `cache_aware` and
/// `kv_aware`.
pub(crate) fn prefix_home_token_key(
    tokens: &[u32],
    max_tokens: usize,
    lora_name: Option<&str>,
    cache_salt: Option<&str>,
) -> Option<Vec<u8>> {
    if max_tokens == 0 || tokens.is_empty() {
        return None;
    }
    let scope_prefix = prefix_home_scope_prefix(lora_name, cache_salt)?;
    let leading = &tokens[..tokens.len().min(max_tokens)];
    Some(
        crate::protocols::spec::cache_routing::token_ids_with_prefix(leading, &scope_prefix)
            .into_bytes(),
    )
}

/// Highest Random Weight (Rendezvous) hashing over candidate labels.
/// Returns the 0-based position of the winner; order-independent and remaps
/// only ~1/N keys on membership change.
pub(crate) fn rendezvous_hrw_position<'a>(
    items: impl IntoIterator<Item = &'a str>,
    prefix_key: &[u8],
) -> Option<usize> {
    use sha2::{Digest, Sha256};

    let mut best_pos: Option<usize> = None;
    let mut best_item: &str = "";
    let mut best_score = [0u8; 32];
    for (pos, item) in items.into_iter().enumerate() {
        let mut hasher = Sha256::new();
        hasher.update(prefix_key);
        hasher.update([0u8]);
        hasher.update(item.as_bytes());
        let score: [u8; 32] = hasher.finalize().into();
        let is_better = match best_pos {
            None => true,
            Some(_) => score > best_score || (score == best_score && item < best_item),
        };
        if is_better {
            best_score = score;
            best_item = item;
            best_pos = Some(pos);
        }
    }
    best_pos
}

/// Picks uniformly among tied candidates.
///
/// Equal scores carry no ranking evidence. Keeping the first candidate would
/// encode slice order as a preference: with an idle pool every cold request of
/// the same length has one cost, and all of them would land on the same worker.
pub(crate) fn pick_tied(candidates: &[usize]) -> Option<usize> {
    match candidates {
        [] => None,
        [only] => Some(*only),
        _ => Some(candidates[rand::rng().random_range(0..candidates.len())]),
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[test]
    fn test_get_healthy_worker_indices() {
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w3:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // All healthy initially
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 1, 2]);

        // Mark one unhealthy
        workers[1].set_healthy(false);
        let indices = get_healthy_worker_indices(&workers);
        assert_eq!(indices, vec![0, 2]);
    }
}
