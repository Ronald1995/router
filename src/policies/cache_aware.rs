/*
    Cache-Aware Load Balancing Router

    This router combines two strategies to optimize both cache utilization and request distribution:

    1. Cache-Aware Routing (Approximate Tree)
    2. Load Balancing (Shortest Queue with Balance Thresholds)

    The router dynamically switches between these strategies based on load conditions:
    - Uses load balancing when the system is imbalanced
    - Uses cache-aware routing when the system is balanced

    A system is considered imbalanced if both conditions are met:
    1. (max - min) > abs_threshold
    2. max > rel_threshold * min

    Strategy Details:

    1. Cache-Aware Routing (Approximate Tree)
    -------------------------------------------
    This strategy maintains an approximate radix tree from request history.
    Router paths use backend-effective token keys, shared with KV-aware input
    preparation, including every prompt in a batch. Legacy text-only callers
    can still supply text keys. This history is not an engine residency index.

    Process:
    a. For each request, find the worker with the highest prefix match
    b. If match rate > cache_threshold:
    Route to the worker with highest match (likely has relevant data cached)
    c. If match rate ≤ cache_threshold:
    Route to the worker with the lowest load
    d. Background maintenance:
    Periodically evict least recently used leaf nodes to prevent memory overflow

    2. Load Balancing (Shortest Queue)
    -------------------------------------------
    This strategy tracks pending request counts per worker and routes new requests
    to the least busy worker when the system is detected to be imbalanced.

    Configuration Parameters:
    ------------------------
    1. cache_threshold: (float, 0.0 to 1.0)
    Minimum prefix match ratio to use highest-match routing.
    Below this threshold, routes to the worker with the lowest load.

    2. balance_abs_threshold: (integer)
    Absolute difference threshold for load imbalance detection.
    System is potentially imbalanced if (max_load - min_load) > abs_threshold

    3. balance_rel_threshold: (float)
    Relative ratio threshold for load imbalance detection.
    System is potentially imbalanced if max_load > min_load * rel_threshold
    Used in conjunction with abs_threshold to determine final imbalance state.

    4. eviction_interval_secs: (integer)
    Interval between LRU eviction cycles for the approximate trees.

    5. max_tree_size: (integer)
    Maximum characters per worker in each model tree, shared across LoRA and
    cache-salt identities. When exceeded, LRU
    leaf entries are evicted during the next eviction cycle. This is not
    a hard process-memory limit.
*/

use super::{
    get_healthy_worker_indices, pick_tied, CacheAwareConfig, CellTopology, KvRequestTokens,
    LoadBalancingPolicy, RequestHeaders, SelectionContext, WorkerTokenInputs,
};
use crate::core::{Worker, WorkerLoadGuard};
use crate::metrics::RouterMetrics;
use crate::policies::normalize_model_key;
use crate::protocols::spec::cache_routing;
use crate::tree::{PrefixMatchResult, Tree};
use dashmap::DashMap;
use rand::Rng;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tracing::{debug, info};

/// Backend candidate for a side-effect-free cache-affinity query.
#[derive(Debug, Clone, Copy)]
pub struct CacheAwareCandidate<'a> {
    pub target_id: &'a str,
    pub kv_pressure: f64,
}

/// Cache-affinity result committed separately by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheAwarePlacement {
    pub target_id: String,
    pub match_rate: f32,
}

/// Prefix matching prepared before PD admission; selection samples fresh load.
pub struct PreparedCacheSelection {
    tree: Arc<Tree>,
    scope_prefix_len: usize,
    candidates: HashMap<String, (Vec<Arc<str>>, f64)>,
    /// Shared encoded prompt keys per normalized model key so healthy
    /// homogeneous peers missing from `candidates` still participate in
    /// Radix Tree / Prefix-Home selection instead of falling back to
    /// `missing_tokens`.
    model_keys: HashMap<String, Vec<Arc<str>>>,
}

/// Cache-aware routing policy
///
/// Routes requests based on cache affinity when load is balanced,
/// switches to shortest-queue routing when load is imbalanced.
/// Maintains separate trees per model for multi-model support.
#[derive(Debug)]
pub struct CacheAwarePolicy {
    config: CacheAwareConfig,
    prefix_home_tokens: usize,
    prefix_home_load_slack: usize,
    prefill_load_token_unit: u64,
    cell_topology: Arc<CellTopology>,
    trees: Arc<DashMap<String, Arc<Tree>>>, // model_id -> Arc<Tree>
    eviction_handle: Option<thread::JoinHandle<()>>,
}

impl CacheAwarePolicy {
    const TOKEN_HEADER_LEN: usize = 6; // "\0ca:i:"
    const TOKEN_HEX_WIDTH: usize = 8;

    pub fn new() -> Self {
        Self::with_config(CacheAwareConfig::default())
    }

    pub fn with_config(config: CacheAwareConfig) -> Self {
        let trees = Arc::new(DashMap::<String, Arc<Tree>>::new());

        // Start background eviction thread if configured
        let eviction_handle = if config.eviction_interval_secs > 0 {
            let trees_clone = Arc::clone(&trees);
            let max_tree_size = config.max_tree_size;
            let interval = config.eviction_interval_secs;

            Some(thread::spawn(move || loop {
                thread::sleep(Duration::from_secs(interval));

                // Evict for all model trees
                for entry in trees_clone.iter() {
                    let model_id = entry.key();
                    let tree = entry.value();
                    tree.evict_tenant_by_size(max_tree_size);
                    debug!(
                        "Cache eviction completed for model {}, max_size: {}",
                        model_id, max_tree_size
                    );
                }
            }))
        } else {
            None
        };

        Self {
            config,
            prefix_home_tokens: 0,
            prefix_home_load_slack: crate::config::DEFAULT_PREFIX_HOME_LOAD_SLACK,
            prefill_load_token_unit: 0,
            cell_topology: Arc::new(CellTopology::default()),
            trees,
            eviction_handle,
        }
    }

    /// Configure token-weighted Prefill load projection (`requests + active_tokens / unit`).
    /// Setting `0` preserves pure request-count load ranking.
    pub fn with_prefill_load_token_unit(mut self, unit: u64) -> Self {
        self.prefill_load_token_unit = unit;
        self
    }

    pub fn prefill_load_token_unit(&self) -> u64 {
        self.prefill_load_token_unit
    }

    /// Configure Rendezvous-hash Prefix-Home placement for cold misses.
    /// Setting `prefix_home_tokens` to `0` disables Prefix-Home and preserves
    /// least-loaded cold-miss placement.
    pub fn with_prefix_home(
        mut self,
        prefix_home_tokens: usize,
        prefix_home_load_slack: usize,
    ) -> Self {
        self.prefix_home_tokens = prefix_home_tokens;
        self.prefix_home_load_slack = prefix_home_load_slack;
        self
    }

    /// Attach a soft cell-affinity topology for two-level Rendezvous placement
    /// and cross-cell `X-Peer-L1-Hint` gating.
    pub fn with_cell_topology(mut self, cell_topology: Arc<CellTopology>) -> Self {
        self.cell_topology = cell_topology;
        self
    }

    pub fn prefix_home_tokens(&self) -> usize {
        self.prefix_home_tokens
    }

    pub fn prefix_home_load_slack(&self) -> usize {
        self.prefix_home_load_slack
    }

    pub fn cell_topology(&self) -> &CellTopology {
        &self.cell_topology
    }

    /// Select by the product of text-prefix affinity and current KV headroom.
    pub fn evaluate_initial_placement(
        &self,
        model_id: &str,
        request_text: &str,
        candidates: &[CacheAwareCandidate<'_>],
    ) -> Option<CacheAwarePlacement> {
        let tree = self.trees.get(normalize_model_key(model_id));
        let input_chars = request_text.chars().count();
        candidates
            .iter()
            .map(|candidate| {
                let matched_chars = tree.as_ref().map_or(0, |tree| {
                    tree.prefix_match_tenant_char_count(request_text, candidate.target_id)
                });
                let affinity =
                    cache_routing::match_rate(request_text, matched_chars, input_chars) as f64;
                let headroom = 1.0 - candidate.kv_pressure.clamp(0.0, 1.0);
                (candidate, affinity, headroom, (1.0 + affinity) * headroom)
            })
            .max_by(|left, right| {
                left.3
                    .total_cmp(&right.3)
                    .then_with(|| left.2.total_cmp(&right.2))
                    .then_with(|| left.1.total_cmp(&right.1))
                    .then_with(|| right.0.target_id.cmp(left.0.target_id))
            })
            .map(|(candidate, affinity, _, _)| CacheAwarePlacement {
                target_id: candidate.target_id.to_string(),
                match_rate: affinity as f32,
            })
    }

    /// Update the affinity tree after the selected target is committed.
    pub fn commit_placement(&self, model_id: &str, request_text: &str, target_id: &str) {
        if request_text.is_empty() {
            return;
        }
        self.trees
            .entry(normalize_model_key(model_id).to_string())
            .or_insert_with(|| Arc::new(Tree::new()))
            .insert(request_text, target_id);
    }

    /// Remove one unavailable target from a model's affinity tree.
    pub fn remove_placement_target(&self, model_id: &str, target_id: &str) {
        if let Some(tree) = self.trees.get(normalize_model_key(model_id)) {
            tree.remove_tenant(target_id);
        }
    }

    /// Add a single worker to the tree (incremental update)
    pub fn add_worker(&self, worker: &dyn Worker) {
        let tree_key = normalize_model_key(worker.model_id());
        let tree = self
            .trees
            .entry(tree_key.to_string())
            .or_insert_with(|| Arc::new(Tree::new()));
        tree.insert("", worker.url());
    }

    /// Add a worker by URL and model (for backward compatibility)
    pub fn add_worker_by_url(&self, url: &str, model_id: &str) {
        let tree = self
            .trees
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(Tree::new()));
        tree.insert("", url);
    }

    /// Remove a worker from the tree
    pub fn remove_worker(&self, worker: &dyn Worker) {
        let tree_key = normalize_model_key(worker.model_id());
        if let Some(tree) = self.trees.get(tree_key) {
            tree.remove_tenant(worker.url());
        }
    }

    /// Remove a worker by URL (removes from all model trees for backward compatibility)
    pub fn remove_worker_by_url(&self, url: &str) {
        // Remove from all trees since we don't know which model it belongs to
        for tree_ref in self.trees.iter() {
            tree_ref.value().remove_tenant(url);
        }
    }

    /// Test-only read of the affinity credit `tenant` holds for the chars of
    /// `request_text`, scanned across every model tree. Zero means the tenant
    /// holds no credit anywhere (evicted, or never inserted). Does not touch
    /// LRU state.
    #[cfg(test)]
    #[cfg_attr(coverage_nightly, coverage(off))]
    pub(crate) fn tenant_prefix_credit(&self, request_text: &str, tenant: &str) -> usize {
        self.trees
            .iter()
            .map(|tree| {
                tree.value()
                    .prefix_match_tenant_char_count(request_text, tenant)
            })
            .max()
            .unwrap_or(0)
    }

    /// Run cache eviction to prevent unbounded growth
    pub fn evict_cache(&self, max_size: usize) {
        for tree_ref in self.trees.iter() {
            let model_id = tree_ref.key();
            let tree = tree_ref.value();
            tree.evict_tenant_by_size(max_size);
            debug!(
                "Cache eviction for model {}, max_size: {}",
                model_id, max_size
            );
        }
    }

    /// Compare backend-effective prompts, scoped by the request's model.
    pub fn select_worker_with_inputs(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        stage: &'static str,
    ) -> Option<usize> {
        self.select_worker_with_inputs_and_hint(
            workers, tokens, model_id, lora_name, cache_salt, stage,
        )
        .map(|(index, _)| index)
    }

    /// Compare backend-effective prompts and return both the selected worker
    /// index and an optional Peer-L1 hint URL when load shedding overrides a
    /// warm cache or Prefix-Home owner.
    pub fn select_worker_with_inputs_and_hint(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
        stage: &'static str,
    ) -> Option<(usize, Option<String>)> {
        let prepared = self.prepare_selection(workers, tokens, model_id, lora_name, cache_salt);
        self.select_prepared_with_hint(workers, prepared.as_ref(), stage, false)
    }

    /// Record a prompt on a worker that was chosen without a cache decision,
    /// such as a session pin. Inserts the keys `select_prepared` would insert.
    pub fn record_prompt(
        &self,
        worker: &Arc<dyn Worker>,
        tokens: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) {
        let workers = std::slice::from_ref(worker);
        let Some(prepared) =
            self.prepare_selection(workers, tokens, model_id, lora_name, cache_salt)
        else {
            return;
        };
        if let Some((keys, _)) = prepared.candidates.get(worker.url()) {
            for key in keys {
                prepared.tree.insert(key, worker.url());
            }
        }
    }

    /// Record an already prepared prompt on `worker` (used when hard session
    /// affinity bypasses cache-aware selection on a sticky hit).
    pub(crate) fn record_prepared(&self, prepared: &PreparedCacheSelection, worker: &dyn Worker) {
        if let Some((keys, _)) = prepared.candidates.get(worker.url()) {
            for key in keys {
                prepared.tree.insert(key, worker.url());
            }
            return;
        }
        let model_key = normalize_model_key(worker.model_id());
        if let Some(keys) = prepared.model_keys.get(model_key).or_else(|| {
            (prepared.model_keys.len() == 1)
                .then(|| prepared.model_keys.values().next())
                .flatten()
        }) {
            for key in keys {
                prepared.tree.insert(key, worker.url());
            }
        }
    }

    fn match_rate_for_keys(
        tree: &Tree,
        worker_url: &str,
        keys: &[Arc<str>],
        scope_prefix_len: usize,
    ) -> f64 {
        let mut matched = 0usize;
        let mut input = 0usize;
        for key in keys {
            let hit = tree.prefix_match_tenant_char_count(key, worker_url);
            // The ASCII identity prefix isolates caches but earns no
            // token credit, including partial matches between digests.
            let (hit_tokens, input_tokens) = cache_routing::token_prefix_counts(
                &key[scope_prefix_len..],
                hit.saturating_sub(scope_prefix_len),
            );
            matched += hit_tokens;
            input += input_tokens;
        }
        if input == 0 {
            0.0
        } else {
            matched as f64 / input as f64
        }
    }

    pub(crate) fn prepare_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: KvRequestTokens<'_>,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Option<PreparedCacheSelection> {
        let healthy = get_healthy_worker_indices(workers);
        let first = workers.get(*healthy.first()?)?;
        // PD workers may have no model label. Request model/adapter names must
        // still isolate their cache history even when every label is unknown.
        let model = normalize_model_key(model_id.unwrap_or_else(|| first.model_id())).to_owned();
        // Keep cache identities in the keys so all scopes share the model's
        // per-worker eviction budget instead of allocating a tree per salt.
        let scope_prefix = if lora_name.is_some() || cache_salt.is_some() {
            use sha2::{Digest, Sha256};
            let identity = serde_json::to_vec(&(lora_name, cache_salt)).ok()?;
            format!("\0ca:s:{:x}:", Sha256::digest(identity))
        } else {
            String::new()
        };
        let tree = self
            .trees
            .entry(model)
            .or_insert_with(|| Arc::new(Tree::new()))
            .clone();
        // Token arrays and DP ranks commonly share prompts. Encode each
        // distinct prompt once rather than allocating eight bytes per token
        // for every candidate.
        let mut encoded: HashMap<&[u32], Arc<str>> = HashMap::new();
        let mut candidates = HashMap::new();
        let mut model_keys: HashMap<String, Vec<Arc<str>>> = HashMap::new();
        let scope_prefix_len = scope_prefix.len();
        for index in healthy {
            let worker = &workers[index];
            let prompts = tokens.prompts_for(worker.as_ref());
            if prompts.is_empty() || prompts.iter().any(|ids| ids.is_empty()) {
                continue;
            }
            let keys: Vec<_> = prompts
                .iter()
                .map(|ids| {
                    encoded
                        .entry(ids)
                        .or_insert_with(|| {
                            Arc::from(cache_routing::token_ids_with_prefix(ids, &scope_prefix))
                        })
                        .clone()
                })
                .collect();
            let rate = Self::match_rate_for_keys(&tree, worker.url(), &keys, scope_prefix_len);
            let worker_model = normalize_model_key(worker.model_id());
            model_keys
                .entry(worker_model.to_owned())
                .or_insert_with(|| keys.clone());
            candidates.insert(worker.url().to_owned(), (keys, rate));
        }
        Some(PreparedCacheSelection {
            tree,
            scope_prefix_len,
            candidates,
            model_keys,
        })
    }

    /// Slice the leading `max_tokens` encoded tokens (plus any identity scope
    /// prefix) from a `cache_routing::token_ids_with_prefix` key.
    ///
    /// For local-prefix-keyed chat requests (`--local-prefix-keying`), skips
    /// past leading shared `tools` digests and `system` messages to the first
    /// non-system message (`LOCAL_PREFIX_MSG_START_SENTINEL = 0xFFFF_FF03`,
    /// encoded as `"ffffff03"`), bounded by its `LOCAL_PREFIX_MSG_END_SENTINEL`
    /// (`"ffffff05"`) or `max_tokens`, so distinct multi-turn sessions sharing
    /// identical `tools` and `system` prompts hash uniformly across workers
    /// while preserving 100% identical Prefix-Home across Turn 1..N.
    fn token_home_prefix(key: &str, scope_prefix_len: usize, max_tokens: usize) -> Cow<'_, [u8]> {
        if max_tokens == 0 {
            return Cow::Borrowed(&[]);
        }
        let header_end = scope_prefix_len.saturating_add(Self::TOKEN_HEADER_LEN);
        if key.len() <= header_end {
            return Cow::Borrowed(&[]);
        }
        let bytes = key.as_bytes();
        let token_bytes = &bytes[header_end..];
        let max_span = max_tokens.saturating_mul(Self::TOKEN_HEX_WIDTH);

        // Scan token-aligned 8-byte hex words for LOCAL_PREFIX_MSG_START_SENTINEL ("ffffff03").
        let (token_words, _) = token_bytes.as_chunks::<{ Self::TOKEN_HEX_WIDTH }>();
        let msg_start_rel = token_words
            .iter()
            .position(|word| word == b"ffffff03")
            .map(|idx| idx * Self::TOKEN_HEX_WIDTH);
        if let Some(rel) = msg_start_rel {
            let start = header_end + rel;
            let limit = start.saturating_add(max_span).min(bytes.len());
            // Cap at the end of the first non-system message ("ffffff05") if it
            // ends before `max_tokens`, keeping Turn 1 and Turn 2..N identical
            // even when the first user prompt is shorter than `prefix_home_tokens`.
            let (msg_words, _) = bytes[start..limit].as_chunks::<{ Self::TOKEN_HEX_WIDTH }>();
            let end = msg_words
                .iter()
                .position(|word| word == b"ffffff05")
                .map_or(limit, |idx| start + (idx + 1) * Self::TOKEN_HEX_WIDTH);
            if scope_prefix_len == 0 {
                return Cow::Borrowed(&bytes[start..end]);
            }
            let mut scoped = Vec::with_capacity(scope_prefix_len + (end - start));
            scoped.extend_from_slice(&bytes[..scope_prefix_len]);
            scoped.extend_from_slice(&bytes[start..end]);
            return Cow::Owned(scoped);
        }

        let end = header_end.saturating_add(max_span).min(bytes.len());
        Cow::Borrowed(&bytes[..end])
    }

    /// Slice the leading `max_chars` UTF-8 characters from a legacy text key.
    fn text_home_prefix(text: &str, max_chars: usize) -> &[u8] {
        let content = text.strip_prefix("\0ca:t:").unwrap_or(text);
        if max_chars == 0 || content.is_empty() {
            return &[];
        }
        let byte_end = content
            .char_indices()
            .nth(max_chars)
            .map_or(content.len(), |(idx, _)| idx);
        &content.as_bytes()[..byte_end]
    }

    fn prefix_home_owner_with_cell(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        matches: &[(&[Arc<str>], f64)],
        scope_prefix_len: usize,
    ) -> Option<(usize, Option<Vec<usize>>)> {
        if self.prefix_home_tokens == 0 || healthy.is_empty() {
            return None;
        }
        let first_key = matches.first()?.0.first()?;
        let prefix = Self::token_home_prefix(first_key, scope_prefix_len, self.prefix_home_tokens);
        if prefix.is_empty() {
            return None;
        }
        self.cell_topology
            .two_level_prefix_home(workers, healthy, prefix.as_ref())
    }

    fn pick_best_rate_owner(
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        matches: &[(&[Arc<str>], f64)],
        best_rate: f64,
        selected_pos: usize,
    ) -> Option<usize> {
        if matches[selected_pos].1 == best_rate {
            return None;
        }
        (0..healthy.len())
            .filter(|&i| i != selected_pos && matches[i].1 == best_rate)
            .min_by(|&a, &b| {
                workers[healthy[a]]
                    .load()
                    .cmp(&workers[healthy[b]].load())
                    .then_with(|| workers[healthy[a]].url().cmp(workers[healthy[b]].url()))
            })
    }

    fn pick_best_rate_owner_any(
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        matches: &[(&[Arc<str>], f64)],
        best_rate: f64,
    ) -> Option<usize> {
        (0..healthy.len())
            .filter(|&i| matches[i].1 == best_rate)
            .min_by(|&a, &b| {
                workers[healthy[a]]
                    .load()
                    .cmp(&workers[healthy[b]].load())
                    .then_with(|| workers[healthy[a]].url().cmp(workers[healthy[b]].url()))
            })
    }

    fn select_text_prefix_home(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        text: &str,
    ) -> Option<usize> {
        if self.prefix_home_tokens == 0 || healthy.is_empty() {
            return None;
        }
        let prefix = Self::text_home_prefix(text, self.prefix_home_tokens.saturating_mul(4));
        if prefix.is_empty() {
            return None;
        }
        let (home_pos, _) = self
            .cell_topology
            .two_level_prefix_home(workers, healthy, prefix)?;
        let (min_load, _) = self.load_range(workers, healthy);
        let home_idx = healthy[home_pos];
        if workers[home_idx].load() <= min_load.saturating_add(self.prefix_home_load_slack) {
            Some(home_idx)
        } else {
            None
        }
    }

    pub(crate) fn select_prepared(
        &self,
        workers: &[Arc<dyn Worker>],
        prepared: Option<&PreparedCacheSelection>,
        stage: &'static str,
        probe: bool,
    ) -> Option<usize> {
        self.select_prepared_with_hint(workers, prepared, stage, probe)
            .map(|(index, _)| index)
    }

    /// Select a worker from prepared prefix matches and optionally return a
    /// peer-L1 hint URL when load shedding overrides a warm cache owner or
    /// Prefix-Home owner.
    pub(crate) fn select_prepared_with_hint(
        &self,
        workers: &[Arc<dyn Worker>],
        prepared: Option<&PreparedCacheSelection>,
        stage: &'static str,
        probe: bool,
    ) -> Option<(usize, Option<String>)> {
        let healthy = get_healthy_worker_indices(workers);
        // Allow partial candidate success: use prepared entries directly, fill
        // in homogeneous peers from shared model keys, and only fall back to
        // `missing_tokens` when ZERO healthy candidates have prepared tokens.
        let mut active_healthy = Vec::with_capacity(healthy.len());
        let mut matches: Vec<(&[Arc<str>], f64)> = Vec::with_capacity(healthy.len());
        if let Some(prepared) = prepared {
            for &worker_idx in &healthy {
                let worker = &workers[worker_idx];
                if let Some((keys, rate)) = prepared.candidates.get(worker.url()) {
                    active_healthy.push(worker_idx);
                    matches.push((keys.as_slice(), *rate));
                } else if let Some(shared_keys) = prepared
                    .model_keys
                    .get(normalize_model_key(worker.model_id()))
                {
                    let rate = Self::match_rate_for_keys(
                        &prepared.tree,
                        worker.url(),
                        shared_keys,
                        prepared.scope_prefix_len,
                    );
                    active_healthy.push(worker_idx);
                    matches.push((shared_keys.as_slice(), rate));
                }
            }
        }
        let Some(prepared) = prepared.filter(|_| !matches.is_empty()) else {
            let (min_load, max_load) = self.load_range(workers, &healthy);
            if self.is_imbalanced(min_load, max_load) && !probe {
                RouterMetrics::record_load_balancing_event();
                RouterMetrics::set_load_range(max_load, min_load);
            }
            if !probe {
                RouterMetrics::record_prefix_routing_decision(
                    "cache_aware",
                    stage,
                    "missing_tokens",
                );
            }
            let index = Self::least_loaded(workers, &healthy)?;
            Self::record_selection(workers, index);
            return Some((index, None));
        };
        let healthy = active_healthy;
        let (min_load, max_load) = self.load_range(workers, &healthy);
        let imbalanced = self.is_imbalanced(min_load, max_load);
        if imbalanced && !probe {
            RouterMetrics::record_load_balancing_event();
            RouterMetrics::set_load_range(max_load, min_load);
        }
        let best_rate = matches
            .iter()
            .map(|(_, rate)| *rate)
            .fold(0.0_f64, f64::max);
        let has_cache_hit = best_rate > self.config.cache_threshold as f64;
        let use_prefix = !imbalanced && has_cache_hit;

        let (position, peer_hint, outcome, prefix_home_outcome, hint_reason) = if imbalanced {
            let (home_owner, owner_cell_positions) = if has_cache_hit {
                let owner = Self::pick_best_rate_owner_any(workers, &healthy, &matches, best_rate);
                let cell_pos = owner.and_then(|pos| {
                    let cell = self.cell_topology.cell_of(workers[healthy[pos]].as_ref())?;
                    Some(self.cell_topology.cell_positions(workers, &healthy, cell))
                });
                (owner, cell_pos)
            } else {
                match self.prefix_home_owner_with_cell(
                    workers,
                    &healthy,
                    &matches,
                    prepared.scope_prefix_len,
                ) {
                    Some((home_pos, cell_pos)) => (Some(home_pos), cell_pos),
                    None => (None, None),
                }
            };
            // Prefer shedding within the owner's cell when an intra-cell peer
            // is within load-balance thresholds; spill over globally otherwise.
            let intra_cell_pos = owner_cell_positions.as_deref().and_then(|cell_pos| {
                let cell_min = cell_pos
                    .iter()
                    .map(|&i| workers[healthy[i]].load())
                    .min()?;
                if !self.is_imbalanced(min_load, cell_min) {
                    Self::pick_least_loaded(
                        cell_pos.iter().map(|&i| (i, workers[healthy[i]].load())),
                    )
                } else {
                    None
                }
            });
            let position = match intra_cell_pos {
                Some(pos) => pos,
                None => Self::pick_least_loaded(
                    (0..healthy.len()).map(|i| (i, workers[healthy[i]].load())),
                )?,
            };
            let raw_hint = if has_cache_hit {
                Self::pick_best_rate_owner(workers, &healthy, &matches, best_rate, position)
                    .map(|owner_pos| workers[healthy[owner_pos]].url().to_owned())
            } else {
                home_owner
                    .filter(|&home_pos| home_pos != position && matches[home_pos].1 > 0.0)
                    .map(|home_pos| workers[healthy[home_pos]].url().to_owned())
            };
            let peer_hint = self
                .cell_topology
                .filter_peer_hint(workers[healthy[position]].url(), raw_hint);
            let hint_reason = peer_hint.is_some().then_some("load_imbalance");
            (position, peer_hint, "load_imbalance", None, hint_reason)
        } else if use_prefix {
            let position = Self::pick_least_loaded(
                (0..healthy.len())
                    .filter(|&i| matches[i].1 == best_rate)
                    .map(|i| (i, workers[healthy[i]].load())),
            )?;
            (position, None, "prefix_hit", None, None)
        } else if let Some((home_pos, home_cell_positions)) = self.prefix_home_owner_with_cell(
            workers,
            &healthy,
            &matches,
            prepared.scope_prefix_len,
        ) {
            let home_load = workers[healthy[home_pos]].load();
            if home_load <= min_load.saturating_add(self.prefix_home_load_slack) {
                // If an earlier shed left a strictly warmer prefix on another peer,
                // attach a peer-L1 hint so the home worker pulls it over HCCS/RDMA.
                let raw_hint = if best_rate > matches[home_pos].1 && best_rate > 0.0 {
                    Self::pick_best_rate_owner(workers, &healthy, &matches, best_rate, home_pos)
                        .map(|owner_pos| workers[healthy[owner_pos]].url().to_owned())
                } else {
                    None
                };
                let peer_hint = self
                    .cell_topology
                    .filter_peer_hint(workers[healthy[home_pos]].url(), raw_hint);
                let hint_reason = peer_hint.is_some().then_some("prefix_home_warm_peer");
                (home_pos, peer_hint, "prefix_home", Some("pinned"), hint_reason)
            } else {
                // First try intra-cell shedding; if the entire home cell is
                // overloaded, spill over to the least-loaded healthy worker.
                let intra_cell_pos = home_cell_positions.as_deref().and_then(|cell_pos| {
                    let cell_min = cell_pos
                        .iter()
                        .map(|&i| workers[healthy[i]].load())
                        .min()?;
                    if cell_min <= min_load.saturating_add(self.prefix_home_load_slack) {
                        Self::pick_least_loaded(
                            cell_pos.iter().map(|&i| (i, workers[healthy[i]].load())),
                        )
                    } else {
                        None
                    }
                });
                let spilled_cell = home_cell_positions.is_some() && intra_cell_pos.is_none();
                let position = match intra_cell_pos {
                    Some(pos) => pos,
                    None => Self::pick_least_loaded(
                        (0..healthy.len()).map(|i| (i, workers[healthy[i]].load())),
                    )?,
                };
                // Emit X-Peer-L1-Hint pointing to the warmest non-self peer
                // (preferring the highest match-rate peer, falling back to
                // Prefix-Home if it has cached tokens); suppress cold-miss hints.
                let raw_hint = if best_rate > 0.0 {
                    Self::pick_best_rate_owner(workers, &healthy, &matches, best_rate, position)
                        .map(|owner_pos| workers[healthy[owner_pos]].url().to_owned())
                        .or_else(|| {
                            (position != home_pos && matches[home_pos].1 > 0.0)
                                .then(|| workers[healthy[home_pos]].url().to_owned())
                        })
                } else {
                    None
                };
                let peer_hint = self
                    .cell_topology
                    .filter_peer_hint(workers[healthy[position]].url(), raw_hint);
                let ph_outcome = if spilled_cell {
                    "cell_spillover"
                } else {
                    "overload_shed"
                };
                let hint_reason = peer_hint.is_some().then_some("prefix_home_overload");
                (
                    position,
                    peer_hint,
                    "prefix_home_overload",
                    Some(ph_outcome),
                    hint_reason,
                )
            }
        } else {
            let position = Self::pick_least_loaded(
                (0..healthy.len()).map(|i| (i, workers[healthy[i]].load())),
            )?;
            (position, None, "prefix_miss", None, None)
        };

        let index = healthy[position];
        for key in matches[position].0 {
            prepared.tree.insert(key, workers[index].url());
        }
        if !probe {
            RouterMetrics::record_prefix_routing_decision("cache_aware", stage, outcome);
            if let Some(ph_outcome) = prefix_home_outcome {
                RouterMetrics::record_prefix_home_decision(stage, ph_outcome);
            }
            if let Some(reason) = hint_reason {
                RouterMetrics::record_peer_l1_hint_emitted(stage, "cache_aware", reason);
            }
        }
        debug!(
            stage,
            selected = workers[index].url(),
            match_rate = matches[position].1,
            batch_prompts = matches[position].0.len(),
            outcome,
            peer_hint = peer_hint.as_deref(),
            "Cache prefix decision"
        );
        Self::record_selection(workers, index);
        Some((index, peer_hint))
    }

    fn select_worker_min_load(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        healthy_indices: &[usize],
        model_id: &str,
        max_load: usize,
        min_load: usize,
    ) -> Option<usize> {
        // Log load balancing trigger (only compute worker loads if debug enabled)
        if tracing::enabled!(tracing::Level::DEBUG) {
            let worker_loads: Vec<(&str, usize)> =
                workers.iter().map(|w| (w.url(), w.load())).collect();
            debug!(
                "Load balancing triggered | max: {} | min: {} | workers: {:?}",
                max_load, min_load, worker_loads
            );
        }

        RouterMetrics::record_load_balancing_event();
        RouterMetrics::set_load_range(max_load, min_load);

        let min_load_idx = Self::least_loaded(workers, healthy_indices)?;

        // Even in imbalanced mode, update the tree to maintain cache state
        if let Some(text) = request_text {
            self.trees
                .entry(model_id.to_owned())
                .or_insert_with(|| Arc::new(Tree::new()))
                .insert(text, workers[min_load_idx].url());
        }

        Self::record_selection(workers, min_load_idx);

        Some(min_load_idx)
    }

    fn load_range(&self, workers: &[Arc<dyn Worker>], healthy: &[usize]) -> (usize, usize) {
        // Use the same eligible workers for load statistics and selection.
        let (min, max) = healthy
            .iter()
            .fold((usize::MAX, 0usize), |(min, max), &idx| {
                let load = workers[idx].load();
                (min.min(load), max.max(load))
            });
        (if min == usize::MAX { 0 } else { min }, max)
    }

    fn is_imbalanced(&self, min: usize, max: usize) -> bool {
        max.saturating_sub(min) > self.config.balance_abs_threshold
            && (max as f32) > (min as f32 * self.config.balance_rel_threshold)
    }

    fn least_loaded(workers: &[Arc<dyn Worker>], healthy: &[usize]) -> Option<usize> {
        Self::pick_least_loaded(healthy.iter().map(|&idx| (idx, workers[idx].load())))
    }

    /// Picks uniformly among the `(id, load)` candidates with the lowest load
    /// and returns the `id` of the chosen candidate.
    ///
    /// The `id` is opaque here: `least_loaded()` passes worker indices, while
    /// `select_prepared()` passes indices into `healthy`.
    ///
    /// Each load is read once so that concurrent updates cannot change
    /// which candidates count as tied.
    fn pick_least_loaded(candidates: impl Iterator<Item = (usize, usize)>) -> Option<usize> {
        let mut min_load = usize::MAX;
        let mut tied = Vec::new();
        for (id, load) in candidates {
            if load < min_load {
                min_load = load;
                tied.clear();
            }
            if load == min_load {
                tied.push(id);
            }
        }
        pick_tied(&tied)
    }

    /// Recheck the observed affinity target's availability, including its
    /// circuit breaker. Refresh the eligible pool if the affinity target
    /// became unavailable after the original sample.
    /// Returns whether the observed cache target has become unavailable.
    fn choose_from_affinity(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy: &[usize],
        affinity: Option<&PrefixMatchResult>,
        text: &str,
    ) -> Option<(usize, bool)> {
        let Some(result) = affinity else {
            if let Some(idx) = self.select_text_prefix_home(workers, healthy, text) {
                return Some((idx, false));
            }
            let idx = *healthy.get(rand::rng().random_range(0..healthy.len()))?;
            return Some((idx, false));
        };
        let match_rate =
            cache_routing::match_rate(text, result.matched_char_count, result.input_char_count);
        if match_rate > self.config.cache_threshold {
            if let Some(idx) = workers
                .iter()
                .position(|worker| worker.url() == result.tenant.as_ref())
                .filter(|&idx| workers[idx].is_available())
            {
                return Some((idx, false));
            }
            return Self::least_loaded(workers, &get_healthy_worker_indices(workers))
                .map(|idx| (idx, true));
        }
        if let Some(idx) = self.select_text_prefix_home(workers, healthy, text) {
            return Some((idx, false));
        }
        Self::least_loaded(workers, healthy).map(|idx| (idx, false))
    }

    fn record_selection(workers: &[Arc<dyn Worker>], idx: usize) {
        workers[idx].increment_processed();
        workers[idx].record_processed_policy_decision("cache_aware");
    }

    /// Prepare cache affinity outside the admission lock, then recheck load and
    /// eligibility before committing. Legacy selection keeps its original
    /// single-pass flow and shares the policy decisions below.
    fn select_with_commit<T>(
        &self,
        context: &SelectionContext,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        commit: impl FnOnce(usize) -> T,
    ) -> Option<(usize, T)> {
        let selection = context.lock.lock();
        let healthy = get_healthy_worker_indices(workers);
        let model_id = normalize_model_key(workers[*healthy.first()?].model_id());
        let (min, max) = self.load_range(workers, &healthy);
        if self.is_imbalanced(min, max) {
            let idx = Self::least_loaded(workers, &healthy)?;
            let reservation = commit(idx);
            drop(selection);
            // Do not scan the prompt when load balancing already decides placement.
            if let Some(text) = request_text {
                let tree = self.trees.get(model_id).map(|entry| entry.value().clone());
                if let Some(tree) = tree {
                    tree.insert(text, workers[idx].url());
                }
            }
            RouterMetrics::record_load_balancing_event();
            RouterMetrics::set_load_range(max, min);
            Self::record_selection(workers, idx);
            return Some((idx, reservation));
        }
        drop(selection);

        let text = request_text.unwrap_or("");
        let tree = self.trees.get(model_id).map(|entry| entry.value().clone());
        // The tree is an approximate history of assignments, not an authoritative
        // KV directory. Concurrent requests can observe the same older affinity.
        let affinity = tree
            .as_ref()
            .map(|tree| tree.prefix_match_with_counts(text));

        let selection = context.lock.lock();
        let healthy = get_healthy_worker_indices(workers);
        healthy.first()?;
        let (min, max) = self.load_range(workers, &healthy);
        let imbalanced = self.is_imbalanced(min, max);
        let (idx, stale) = if imbalanced {
            (Self::least_loaded(workers, &healthy)?, false)
        } else {
            self.choose_from_affinity(workers, &healthy, affinity.as_ref(), text)?
        };
        let reservation = commit(idx);
        drop(selection);

        if let Some(tree) = tree {
            if stale {
                if let Some(result) = affinity {
                    tree.remove_tenant(result.tenant.as_ref());
                }
            } else if !imbalanced || request_text.is_some() {
                // Publish placement before returning, but do not serialize other
                // admissions behind a potentially long radix-tree insertion.
                tree.insert(text, workers[idx].url());
            }
        }
        if imbalanced {
            RouterMetrics::record_load_balancing_event();
            RouterMetrics::set_load_range(max, min);
        }
        Self::record_selection(workers, idx);
        Some((idx, reservation))
    }
}

impl LoadBalancingPolicy for CacheAwarePolicy {
    fn select_worker_with_headers(
        &self,
        workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<usize> {
        let healthy = get_healthy_worker_indices(workers);
        let model_id = normalize_model_key(workers[*healthy.first()?].model_id());
        let (min, max) = self.load_range(workers, &healthy);
        if self.is_imbalanced(min, max) {
            return self.select_worker_min_load(
                workers,
                request_text,
                &healthy,
                model_id,
                max,
                min,
            );
        }

        // Preserve legacy selection without adding a reservation or a second
        // load check. Only the atomic admission hook rechecks after preparation.
        let text = request_text.unwrap_or("");
        let tree = match self.trees.get(model_id) {
            Some(entry) => entry.value().clone(),
            None => self
                .trees
                .entry(model_id.to_owned())
                .or_insert_with(|| Arc::new(Tree::new()))
                .clone(),
        };
        let affinity = tree.prefix_match_with_counts(text);
        let (idx, stale) = self.choose_from_affinity(workers, &healthy, Some(&affinity), text)?;
        if stale {
            tree.remove_tenant(affinity.tenant.as_ref());
        } else {
            tree.insert(text, workers[idx].url());
        }
        Self::record_selection(workers, idx);
        Some(idx)
    }

    fn select_and_reserve<'a>(
        &self,
        context: &SelectionContext,
        workers: &'a [Arc<dyn Worker>],
        request_text: Option<&str>,
        _headers: Option<&RequestHeaders>,
    ) -> Option<(usize, WorkerLoadGuard<'a>)> {
        self.select_with_commit(context, workers, request_text, |idx| {
            WorkerLoadGuard::new(workers[idx].as_ref())
        })
    }

    fn tracks_request_load(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "cache_aware"
    }

    /// Re-running needs the prefix selection prepared at admission; without it
    /// the request body would have to be carried across the Prefill.
    fn can_redecide_at_dispatch(&self, decode_cache_ready: bool) -> bool {
        decode_cache_ready
    }

    fn prepare_cache_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: &WorkerTokenInputs,
        model_id: Option<&str>,
        lora_name: Option<&str>,
        cache_salt: Option<&str>,
    ) -> Option<PreparedCacheSelection> {
        self.prepare_selection(
            workers,
            KvRequestTokens::PerWorker(tokens),
            model_id,
            lora_name,
            cache_salt,
        )
    }

    fn needs_cache_routing_key(&self) -> bool {
        true
    }

    fn needs_request_text(&self) -> bool {
        true // Cache-aware policy needs request text for cache affinity
    }

    fn on_request_complete(&self, worker_url: &str, success: bool) {
        // Could track success rates per worker for more intelligent routing
        if !success {
            // Optionally reduce affinity for failed requests
            tracing::debug!(
                "Request to {} completed with success={}",
                worker_url,
                success
            );
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn select_worker_pair_with_headers(
        &self,
        prefill_workers: &[Arc<dyn Worker>],
        decode_workers: &[Arc<dyn Worker>],
        request_text: Option<&str>,
        headers: Option<&RequestHeaders>,
    ) -> Option<(usize, usize)> {
        // DEPRECATED: This method is no longer used when separate policies are configured.
        // The PD router now uses separate policies for prefill and decode selection.
        // This implementation remains for backward compatibility when a single policy is used.

        // In PD mode with single policy:
        // - Prefill: Use cache-aware routing for better cache utilization
        // - Decode: Use least-load routing for better load distribution

        // Select prefill worker using cache-aware logic
        let prefill_idx =
            self.select_worker_with_headers(prefill_workers, request_text, headers)?;

        // Select decode worker using least-load logic
        let healthy_decode = get_healthy_worker_indices(decode_workers);
        if healthy_decode.is_empty() {
            return None;
        }

        let decode_idx = healthy_decode
            .iter()
            .min_by_key(|&&idx| decode_workers[idx].load())
            .copied()?;

        Some((prefill_idx, decode_idx))
    }

    fn requires_initialization(&self) -> bool {
        true // Cache-aware policy requires init_workers() to set up trees
    }

    fn init_workers(&self, workers: &[Arc<dyn Worker>]) {
        // Group workers by model
        debug!(
            "Initializing workers for cache-aware policy: {}",
            workers
                .iter()
                .map(|w| w.url())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut model_workers: HashMap<String, Vec<&Arc<dyn Worker>>> = HashMap::new();
        for worker in workers {
            let tree_key = normalize_model_key(worker.model_id());
            model_workers
                .entry(tree_key.to_string())
                .or_default()
                .push(worker);
        }

        // Initialize tree for each model
        for (tree_key, model_workers) in model_workers {
            info!(
                "Creating tree for model key: '{}' with {} workers",
                tree_key,
                model_workers.len()
            );
            let tree = self
                .trees
                .entry(tree_key)
                .or_insert_with(|| Arc::new(Tree::new()))
                .clone();
            for worker in model_workers {
                tree.insert("", worker.url());
            }
        }
    }
}

impl Default for CacheAwarePolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for CacheAwarePolicy {
    fn drop(&mut self) {
        // Note: We can't properly stop the eviction thread since it's in an infinite loop
        // In a production system, we'd use a channel or atomic flag to signal shutdown
        if let Some(handle) = self.eviction_handle.take() {
            // The thread will continue running until the program exits
            // This is acceptable for now since the router typically runs for the lifetime of the program
            drop(handle);
        }
    }
}

/// Resolve the CacheAwarePolicy at the policy boundary, mirroring
/// `kv_aware_policy`. The downcast yields `None` for every other policy, so
/// call sites need no separate `name()` string check beside it.
pub(crate) fn cache_aware_policy(policy: &dyn LoadBalancingPolicy) -> Option<&CacheAwarePolicy> {
    policy.as_any().downcast_ref::<CacheAwarePolicy>()
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::protocols::spec::{CompletionRequest, GenerationRequest};

    fn cache_fixture(
        worker_count: usize,
        config: CacheAwareConfig,
    ) -> (CacheAwarePolicy, Vec<Arc<dyn Worker>>) {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..config
        });
        let workers: Vec<Arc<dyn Worker>> = (0..worker_count)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        policy.init_workers(&workers);
        (policy, workers)
    }

    #[test]
    fn cache_identity_scopes_share_budget_without_sharing_prefix_credit() {
        let config = CacheAwareConfig {
            cache_threshold: 0.4,
            max_tree_size: 256,
            eviction_interval_secs: 0,
            ..Default::default()
        };
        let policy = CacheAwarePolicy::with_config(config.clone());
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        workers[1].increment_load();
        let ids = [1, 2, 3, 4];
        for (lora, salt) in [
            (None, None),
            (Some("adapter"), None),
            (None, Some("salt")),
            (Some("adapter"), Some("salt")),
        ] {
            let fresh = policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(&ids)),
                    Some("model"),
                    lora,
                    salt,
                )
                .unwrap();
            assert_eq!(fresh.candidates[workers[1].url()].1, 0.0);
            policy.select_worker_with_inputs(
                std::slice::from_ref(&workers[1]),
                KvRequestTokens::Shared(Some(&ids)),
                Some("model"),
                lora,
                salt,
                "regular",
            );
            let partial = policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(&[1, 2, 9, 10])),
                    Some("model"),
                    lora,
                    salt,
                )
                .unwrap();
            // Namespace characters must not inflate either token count.
            assert_eq!(partial.candidates[workers[1].url()].1, 0.5);
            assert_eq!(
                policy.select_prepared(&workers, Some(&partial), "prefill", false),
                Some(1)
            );
        }
        // Each salted prompt fits the budget individually. Their combined
        // history must still be reclaimed, for every worker, on each cycle.
        for cycle in 0..2 {
            for session in 0..32 {
                let salt = format!("session-{cycle}-{session}");
                for worker in &workers {
                    policy.select_worker_with_inputs(
                        std::slice::from_ref(worker),
                        KvRequestTokens::Shared(Some(&ids)),
                        Some("model"),
                        None,
                        Some(&salt),
                        "prefill",
                    );
                }
            }
            assert_eq!(policy.trees.len(), 1);
            let tree = policy.trees.get("model").unwrap();
            for worker in &workers {
                assert!(tree.get_tenant_char_count()[worker.url()] > config.max_tree_size);
            }
            drop(tree);
            policy.evict_cache(config.max_tree_size);
            let tree = policy.trees.get("model").unwrap();
            for worker in &workers {
                assert!(tree.get_tenant_char_count()[worker.url()] <= config.max_tree_size);
            }
        }
    }

    #[test]
    fn discovered_pools_use_all_effective_batch_prompts_without_initialization() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let seed: Arc<[Vec<u32>]> = Arc::from(vec![vec![1], vec![7; 64]]);
        let seed_inputs = workers
            .iter()
            .map(|worker| (worker.base_url().to_owned(), seed.clone()))
            .collect();
        // Discovery can first expose only rank/worker 1. No init_workers call.
        assert_eq!(
            policy.select_worker_with_inputs(
                std::slice::from_ref(&workers[1]),
                KvRequestTokens::PerWorker(&seed_inputs),
                Some("model-a"),
                None,
                None,
                "prefill"
            ),
            Some(0)
        );
        workers[1].increment_load();
        let query: Arc<[Vec<u32>]> = Arc::from(vec![vec![999], vec![7; 64]]);
        let query_inputs = workers
            .iter()
            .map(|worker| (worker.base_url().to_owned(), query.clone()))
            .collect();
        // Prompt 0 misses. The long second prompt must still retain affinity.
        assert_eq!(
            policy.select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&query_inputs),
                Some("model-a"),
                None,
                None,
                "prefill"
            ),
            Some(1)
        );
        // Unlabeled PD workers must not share hints across request models.
        assert_eq!(
            policy.select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&query_inputs),
                Some("model-b"),
                None,
                None,
                "prefill",
            ),
            Some(0)
        );
        // A salt identifies a distinct engine cache and historical hint scope.
        assert_eq!(
            policy.select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&query_inputs),
                Some("model-a"),
                None,
                Some("another-cache"),
                "prefill"
            ),
            Some(0)
        );
    }

    #[test]
    fn incomplete_effective_inputs_do_not_claim_a_prefix_hit() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let ids = [1, 2, 3, 4];
        policy
            .select_worker_with_inputs(
                std::slice::from_ref(&workers[1]),
                KvRequestTokens::Shared(Some(&ids)),
                None,
                None,
                None,
                "regular",
            )
            .unwrap();
        workers[1].increment_load();
        let mut inputs = crate::policies::WorkerTokenInputs::new();
        inputs.insert(
            workers[1].base_url().to_owned(),
            Arc::from(vec![ids.to_vec()]),
        );
        // Partial candidate preparation reuses the available prepared token slice
        // across homogeneous peers rather than dropping the entire request to missing_tokens.
        assert_eq!(
            policy.select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                None,
                None,
                None,
                "regular"
            ),
            Some(1)
        );
        // Restoring the missing worker keeps the exact same prefix placement.
        inputs.insert(
            workers[0].base_url().to_owned(),
            Arc::from(vec![ids.to_vec()]),
        );
        assert_eq!(
            policy.select_worker_with_inputs(
                &workers,
                KvRequestTokens::PerWorker(&inputs),
                None,
                None,
                None,
                "regular"
            ),
            Some(1)
        );
    }

    #[test]
    fn content_keys_distinguish_misses_and_reusable_prefixes() {
        let key = |value| {
            serde_json::from_value::<CompletionRequest>(value)
                .unwrap()
                .extract_cache_routing_key()
        };
        let pairs = [
            (
                serde_json::json!({"prompt": [1,2,3,4]}),
                serde_json::json!({"prompt": [2,3,4,5]}),
                1,
            ),
            (
                serde_json::json!({"prompt": [1]}),
                serde_json::json!({"prompt": [2]}),
                1,
            ),
            (
                serde_json::json!({"prompt": [1,2,3,4]}),
                serde_json::json!({"prompt": [1,2,9,8]}),
                1,
            ),
            (
                serde_json::json!({"prompt": "a", "session_params": {"session_id": "sess-0001"}}),
                serde_json::json!({"prompt": "a", "session_params": {"session_id": "sess-0002"}}),
                1,
            ),
            (
                serde_json::json!({"prompt": [1,2,3,4]}),
                serde_json::json!({"prompt": [1,2,3,5]}),
                0,
            ),
        ];
        for (seed, query, expected) in pairs {
            let (policy, workers) = cache_fixture(2, CacheAwareConfig::default());
            let seed = key(seed);
            policy.commit_placement(workers[0].model_id(), &seed, workers[0].url());
            workers[0].increment_load();
            // The absolute imbalance guard does not fire at (1,0).
            // Only a prefix strictly above cache_threshold keeps worker 0.
            assert_eq!(
                policy.select_worker(&workers, Some(&key(query))),
                Some(expected)
            );
            // The original complete key still has affinity to worker 0.
            assert_eq!(policy.select_worker(&workers, Some(&seed)), Some(0));
        }
    }

    #[test]
    fn long_sessions_balance_shared_opening_and_reuse_their_full_history() {
        // Cover both a partial and a complete match in the old 2048-token window.
        for common_tokens in [1800, 8192] {
            // Use the default tree budget; the fixture disables periodic eviction.
            let (policy, workers) = cache_fixture(
                4,
                CacheAwareConfig {
                    cache_threshold: 0.3,
                    balance_abs_threshold: 64,
                    balance_rel_threshold: 1.5,
                    ..Default::default()
                },
            );
            let mut sessions = Vec::new();
            let mut counts = [0; 4];
            for session in 0..30 {
                let mut ids = vec![session + 100; 52_000];
                ids[..common_tokens].fill(42);
                let idx = policy
                    .select_worker(&workers, Some(&cache_routing::tokens(&ids)))
                    .unwrap();
                workers[idx].increment_load();
                counts[idx] += 1;
                sessions.push((ids, idx));
            }
            // Load ties pick a random worker, so only the balance is fixed.
            let mut sorted = counts;
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(sorted, [8, 8, 7, 7], "shared tokens: {common_tokens}");

            // A new turn must distinguish histories beyond the old 2048-token window.
            for (mut ids, owner) in sessions {
                ids.extend([300; 1024]);
                assert_eq!(
                    policy.select_worker(&workers, Some(&cache_routing::tokens(&ids))),
                    Some(owner),
                    "shared tokens: {common_tokens}"
                );
            }
        }
    }

    #[test]
    fn long_chat_text_does_not_treat_a_shared_opening_as_a_full_match() {
        let (policy, workers) = cache_fixture(
            2,
            CacheAwareConfig {
                cache_threshold: 0.3,
                ..Default::default()
            },
        );
        let chat_key = |suffix: &str| {
            cache_routing::for_route(
                &serde_json::json!({"messages": [{"role": "user", "content":
                    format!("{}{}", "界".repeat(18_000), suffix.repeat(82_000))}]}),
                "/v1/chat/completions",
            )
        };
        let first = chat_key("甲");
        let owner = policy.select_worker(&workers, Some(&first)).unwrap();
        workers[owner].increment_load();
        assert_eq!(
            policy.select_worker(&workers, Some(&chat_key("乙"))),
            Some(1 - owner)
        );
        assert_eq!(policy.select_worker(&workers, Some(&first)), Some(owner));
    }

    fn select_tokens(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>], ids: &[u32]) -> usize {
        policy
            .select_worker_with_inputs(
                workers,
                KvRequestTokens::Shared(Some(ids)),
                Some("model"),
                None,
                None,
                "regular",
            )
            .unwrap()
    }

    /// Selects 64 times and records which workers were chosen.
    /// A two-way tie misses a given candidate with probability 2^-64; the two
    /// events are disjoint, so this check fails with probability 2^-63.
    fn reached(worker_count: usize, mut select: impl FnMut(u32) -> usize) -> Vec<bool> {
        let mut seen = vec![false; worker_count];
        for round in 0..64 {
            seen[select(round)] = true;
        }
        seen
    }

    #[test]
    fn least_load_ties_spread_without_letting_a_busier_worker_win() {
        let imbalanced = CacheAwareConfig {
            balance_abs_threshold: 0,
            balance_rel_threshold: 1.0,
            ..Default::default()
        };
        for (path, config) in [
            ("prefix_miss", CacheAwareConfig::default()),
            ("missing_tokens", CacheAwareConfig::default()),
            ("load_imbalance", imbalanced),
        ] {
            let (policy, workers) = cache_fixture(3, config);
            workers[2].increment_load();
            if path == "load_imbalance" {
                // Only the imbalance guard may move this prompt off worker 2.
                select_tokens(&policy, std::slice::from_ref(&workers[2]), &[7; 8]);
            }
            let seen = reached(3, |round| match path {
                "prefix_miss" => select_tokens(&policy, &workers, &[round + 100; 8]),
                "missing_tokens" => policy
                    .select_prepared(&workers, None, "regular", false)
                    .unwrap(),
                _ => select_tokens(&policy, &workers, &[7; 8]),
            });
            assert_eq!(seen, [true, true, false], "{path}");
        }
    }

    #[test]
    fn equal_prefix_matches_spread_ties_and_keep_the_match() {
        let (policy, workers) = cache_fixture(3, CacheAwareConfig::default());
        let ids = [7; 8];
        // Worker 2 is idle but has no history, so it must never outrank a match.
        for worker in &workers[..2] {
            select_tokens(&policy, std::slice::from_ref(worker), &ids);
            worker.increment_load();
        }
        let seen = reached(3, |_| select_tokens(&policy, &workers, &ids));
        assert_eq!(seen, [true, true, false]);
    }

    #[test]
    fn unhealthy_worker_load_does_not_disable_cache_affinity() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            balance_abs_threshold: 0,
            balance_rel_threshold: 1.0,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        });
        let workers: Vec<Arc<dyn Worker>> = (0..3)
            .map(|index| {
                Arc::new(BasicWorker::new(
                    format!("http://worker-{index}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        workers[0].set_healthy(false);
        workers[2].set_healthy(false);
        policy.init_workers(&workers);
        for _ in 0..5 {
            workers[0].increment_load();
            workers[1].increment_load();
        }

        // Establish affinity while worker 1 is the only healthy worker.
        assert_eq!(policy.select_worker(&workers, Some("sticky")), Some(1));
        workers[0].set_healthy(true);

        // Both eligible workers have equal load, so the unhealthy zero-load
        // worker must not switch the policy into load-balancing mode.
        assert_eq!(policy.select_worker(&workers, Some("sticky")), Some(1));
    }

    #[test]
    fn unhealthy_worker_load_does_not_disable_reserved_cache_affinity() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            balance_abs_threshold: 0,
            balance_rel_threshold: 1.0,
            eviction_interval_secs: 0,
            max_tree_size: 100,
        });
        let workers: Vec<Arc<dyn Worker>> = (0..3)
            .map(|index| {
                Arc::new(BasicWorker::new(
                    format!("http://worker-{index}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        workers[0].set_healthy(false);
        workers[2].set_healthy(false);
        policy.init_workers(&workers);
        for _ in 0..5 {
            workers[0].increment_load();
            workers[1].increment_load();
        }

        // Establish affinity while worker 1 is the only healthy worker.
        assert_eq!(policy.select_worker(&workers, Some("sticky")), Some(1));
        workers[0].set_healthy(true);

        // Both eligible workers have equal load, so the unhealthy zero-load
        // worker must not switch the policy into load-balancing mode.
        let context = SelectionContext::default();
        let (idx, guard) = policy
            .select_and_reserve(&context, &workers, Some("sticky"), None)
            .unwrap();
        assert_eq!(idx, 1);
        assert_eq!(workers[1].load(), 6);
        drop(guard);
        assert_eq!(workers[1].load(), 5);
    }

    #[test]
    fn concurrent_cold_reservations_observe_each_other() {
        use std::sync::Barrier;
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..8)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://d-{i}"),
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        policy.init_workers(&workers);
        let context = SelectionContext::default();
        let start = Barrier::new(32);
        let selected = Barrier::new(32);
        std::thread::scope(|scope| {
            let tasks: Vec<_> = (0..32)
                .map(|i| {
                    let (policy, workers, context, start, selected) =
                        (&policy, &workers, &context, &start, &selected);
                    scope.spawn(move || {
                        let text = char::from_u32(0x400 + i).unwrap().to_string().repeat(8192);
                        start.wait();
                        let (_, guard) = policy
                            .select_and_reserve(context, workers, Some(&text), None)
                            .unwrap();
                        selected.wait();
                        guard
                    })
                })
                .collect();
            let guards: Vec<_> = tasks.into_iter().map(|task| task.join().unwrap()).collect();
            assert!(workers.iter().all(|w| w.load() == 4));
            drop(guards);
        });
        assert!(workers.iter().all(|w| w.load() == 0));
    }

    #[test]
    fn prepared_affinity_rechecks_worker_eligibility_and_cold_load() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://d-{i}"),
                    WorkerType::Decode,
                )) as Arc<dyn Worker>
            })
            .collect();
        let tree = Tree::new();
        tree.insert("warm conversation", workers[0].url());
        let warm = tree.prefix_match_with_counts("warm conversation");
        let cold = tree.prefix_match_with_counts("unrelated text");
        // Both observations precede the changed load and availability.
        let pending = WorkerLoadGuard::new(workers[0].as_ref());
        assert_eq!(
            policy.choose_from_affinity(&workers, &[0, 1], Some(&cold), "unrelated text"),
            Some((1, false))
        );
        let initially_healthy = get_healthy_worker_indices(&workers);
        drop(pending);
        let _busy = WorkerLoadGuard::new(workers[1].as_ref());
        workers[0].circuit_breaker().force_open();
        assert!(workers[0].is_healthy());
        assert_eq!(
            policy.choose_from_affinity(
                &workers,
                &initially_healthy,
                Some(&warm),
                "warm conversation"
            ),
            Some((1, true))
        );
    }

    #[test]
    fn reservation_commits_under_pool_lock_and_preserves_sentinel_load() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://d".into(),
            WorkerType::Decode,
        ))];
        policy.init_workers(&workers);
        let context = SelectionContext::default();
        let sentinel = WorkerLoadGuard::new(workers[0].as_ref());
        let (_, guard) = policy
            .select_with_commit(&context, &workers, Some("text"), |idx| {
                assert!(context.lock.try_lock().is_none());
                WorkerLoadGuard::new(workers[idx].as_ref())
            })
            .unwrap();
        assert!(context.lock.try_lock().is_some());
        assert_eq!(workers[0].load(), 2);
        drop(guard);
        assert_eq!(workers[0].load(), 1);
        drop(sentinel);
    }

    #[test]
    fn shared_policy_does_not_share_pool_admission_locks() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://d".into(),
            WorkerType::Decode,
        ))];
        policy.init_workers(&workers);
        let other_pool = SelectionContext::default();
        let context = SelectionContext::default();
        let _held = other_pool.lock.lock();
        let (_, guard) = policy
            .select_and_reserve(&context, &workers, Some("text"), None)
            .unwrap();
        assert_eq!(workers[0].load(), 1);
        drop(guard);
        assert_eq!(workers[0].load(), 0);
    }

    #[test]
    fn test_cache_aware_with_balanced_load() {
        // Create policy without eviction thread for testing
        let config = CacheAwareConfig {
            eviction_interval_secs: 0, // Disable eviction thread
            ..Default::default()
        };
        let policy = CacheAwarePolicy::with_config(config);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        // Initialize the policy with workers
        policy.init_workers(&workers);

        // First request should be distributed
        let idx1 = policy.select_worker(&workers, Some("hello world")).unwrap();

        // Same request should go to same worker (cache hit)
        let idx2 = policy.select_worker(&workers, Some("hello world")).unwrap();
        assert_eq!(idx1, idx2);

        // Similar request should also go to same worker
        let idx3 = policy.select_worker(&workers, Some("hello")).unwrap();
        assert_eq!(idx1, idx3);
    }

    #[test]
    fn uninitialized_model_without_routing_text_selects_and_builds_tree() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();

        for text in [None, Some("")] {
            for _ in 0..3 {
                let idx = policy.select_worker(&workers, text).unwrap();
                assert!(idx < workers.len());
            }
        }
        assert!(policy
            .trees
            .contains_key(normalize_model_key(workers[0].model_id())));
    }

    #[test]
    fn literal_token_ids_prefix_keeps_cache_affinity() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
        ];
        policy.init_workers(&workers);
        let key = "token_ids: explain this field";
        let model_id = normalize_model_key(workers[0].model_id());
        policy
            .trees
            .get(model_id)
            .expect("initialized model cache")
            .insert(key, workers[1].url());

        assert_eq!(policy.select_worker(&workers, Some(key)), Some(1));
    }

    #[test]
    fn test_cache_aware_with_imbalanced_load() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.5,
            balance_abs_threshold: 5,
            balance_rel_threshold: 2.0,
            eviction_interval_secs: 0, // Disable eviction thread
            max_tree_size: 10000,
        });

        let worker1 = BasicWorker::new("http://w1:8000".to_string(), WorkerType::Regular);
        let worker2 = BasicWorker::new("http://w2:8000".to_string(), WorkerType::Regular);

        // Create significant load imbalance
        for _ in 0..20 {
            worker1.increment_load();
        }
        // worker2 has load 0

        let workers: Vec<Arc<dyn Worker>> = vec![Arc::new(worker1), Arc::new(worker2)];
        policy.init_workers(&workers);

        // Should select worker2 (lower load) despite cache affinity
        for _ in 0..5 {
            let idx = policy.select_worker(&workers, Some("test")).unwrap();
            assert_eq!(idx, 1); // Should always pick worker2
        }
    }

    #[test]
    fn test_cache_aware_worker_removal() {
        let config = CacheAwareConfig {
            eviction_interval_secs: 0, // Disable eviction thread
            ..Default::default()
        };
        let policy = CacheAwarePolicy::with_config(config);
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://w1:8000".to_string(),
                WorkerType::Regular,
            )),
            Arc::new(BasicWorker::new(
                "http://w2:8000".to_string(),
                WorkerType::Regular,
            )),
        ];

        policy.init_workers(&workers);

        // Route some requests
        policy.select_worker(&workers, Some("test1"));
        policy.select_worker(&workers, Some("test2"));

        // Remove a worker
        policy.remove_worker_by_url("http://w1:8000");
        workers[0].set_healthy(false);

        // All requests should now go to worker2
        let idx = policy.select_worker(&workers, Some("test1")).unwrap();
        assert_eq!(idx, 1);
    }

    #[test]
    fn initial_placement_combines_affinity_and_headroom_without_mutation() {
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            ..Default::default()
        });
        let candidates = [
            CacheAwareCandidate {
                target_id: "rank-0",
                kv_pressure: 0.2,
            },
            CacheAwareCandidate {
                target_id: "rank-1",
                kv_pressure: 0.1,
            },
        ];
        assert_eq!(
            policy
                .evaluate_initial_placement("model", "shared suffix", &candidates)
                .unwrap()
                .target_id,
            "rank-1"
        );
        policy.commit_placement("model", "shared first", "rank-0");
        let equal_pressure = [
            CacheAwareCandidate {
                target_id: "rank-0",
                kv_pressure: 0.1,
            },
            CacheAwareCandidate {
                target_id: "rank-1",
                kv_pressure: 0.1,
            },
        ];
        assert_eq!(
            policy
                .evaluate_initial_placement("model", "shared second", &equal_pressure)
                .unwrap()
                .target_id,
            "rank-0"
        );
    }

    #[test]
    fn prefix_home_pins_cold_misses_deterministically_by_leading_tokens() {
        let (policy, workers) = cache_fixture(
            4,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 4);

        let prompt_a = [101u32, 202, 303, 404, 1, 2, 3, 4, 5, 6];
        let prompt_b = [101u32, 202, 303, 404, 9, 8, 7, 6, 5, 4];

        let prepared_a = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt_a)),
                None,
                None,
                None,
            )
            .unwrap();
        let (home_a, hint_a) = policy
            .select_prepared_with_hint(&workers, Some(&prepared_a), "prefill", false)
            .unwrap();
        assert!(hint_a.is_none());

        // Even when the home worker has 1 extra in-flight request (within slack=4),
        // a cold-miss prompt sharing the first 4 tokens pins to the same home.
        workers[home_a].increment_load();
        let prepared_b = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt_b)),
                None,
                None,
                None,
            )
            .unwrap();
        let (home_b, hint_b) = policy
            .select_prepared_with_hint(&workers, Some(&prepared_b), "prefill", false)
            .unwrap();
        assert_eq!(home_b, home_a);
        assert!(hint_b.is_none());
    }

    #[test]
    fn prefix_home_overload_sheds_to_least_loaded_and_emits_peer_hint() {
        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 2);

        let prompt = [11u32, 22, 33, 44, 55, 66, 77, 88];
        let prepared = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let (home, _) = policy
            .select_prepared_with_hint(&workers, Some(&prepared), "prefill", true)
            .unwrap();

        // Push home load above min_load + slack (3 > 0 + 2), while keeping
        // pool balanced (3 - 0 <= 32).
        for _ in 0..3 {
            workers[home].increment_load();
        }
        let other_a = (home + 1) % workers.len();
        let other_b = (home + 2) % workers.len();
        workers[other_a].increment_load(); // other_b is uniquely least-loaded (0)

        let prepared_shed = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&[11u32, 22, 33, 44, 999, 998, 997, 996])),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked, peer_hint) = policy
            .select_prepared_with_hint(&workers, Some(&prepared_shed), "prefill", false)
            .unwrap();
        assert_eq!(picked, other_b);
        assert_eq!(peer_hint.as_deref(), Some(workers[home].url()));
    }

    #[test]
    fn load_imbalance_sheds_from_cached_owner_and_emits_peer_hint() {
        let (policy, workers) = cache_fixture(
            2,
            CacheAwareConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 4,
                balance_rel_threshold: 1.5,
                ..Default::default()
            },
        );
        let prompt = [7u32, 8, 9, 10, 11, 12];
        // Warm worker 0 by giving worker 1 higher load on the initial cold miss.
        workers[1].increment_load();
        let warm = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let (owner, hint) = policy
            .select_prepared_with_hint(&workers, Some(&warm), "prefill", false)
            .unwrap();
        assert_eq!(owner, 0);
        assert!(hint.is_none());

        // Now overload worker 0 beyond imbalance thresholds so worker 1 takes over.
        workers[1].decrement_load();
        for _ in 0..10 {
            workers[0].increment_load();
        }
        let hot = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked, peer_hint) = policy
            .select_prepared_with_hint(&workers, Some(&hot), "prefill", false)
            .unwrap();
        assert_eq!(picked, 1);
        assert_eq!(peer_hint.as_deref(), Some(workers[0].url()));
    }

    #[test]
    fn prefix_home_disabled_by_default_uses_least_loaded_without_hint() {
        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        assert_eq!(policy.prefix_home_tokens(), 0);
        workers[0].increment_load();
        workers[1].increment_load();
        // Worker 2 is uniquely least-loaded.
        let prompt = [50u32, 60, 70, 80];
        let prepared = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked, peer_hint) = policy
            .select_prepared_with_hint(&workers, Some(&prepared), "prefill", false)
            .unwrap();
        assert_eq!(picked, 2);
        assert!(peer_hint.is_none());
    }

    #[test]
    fn prefix_home_rendezvous_preserves_other_homes_on_worker_removal() {
        let (policy, workers) = cache_fixture(
            4,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 4);

        let prompts: Vec<[u32; 4]> = (0..32u32).map(|i| [i, i + 100, i + 200, i + 300]).collect();
        let before: Vec<String> = prompts
            .iter()
            .map(|prompt| {
                let prepared = policy
                    .prepare_selection(
                        &workers,
                        KvRequestTokens::Shared(Some(prompt)),
                        None,
                        None,
                        None,
                    )
                    .unwrap();
                let (idx, _) = policy
                    .select_prepared_with_hint(&workers, Some(&prepared), "prefill", true)
                    .unwrap();
                workers[idx].url().to_owned()
            })
            .collect();

        // Mark worker 0 unhealthy on a fresh policy (empty radix tree so every
        // lookup exercises Prefix-Home HRW rather than a tree hit); every
        // prefix previously owned by w1..w3 must keep its exact home URL.
        let removed_url = workers[0].url().to_owned();
        workers[0].set_healthy(false);
        let fresh_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.9,
            balance_abs_threshold: 32,
            balance_rel_threshold: 4.0,
            eviction_interval_secs: 0,
            ..Default::default()
        })
        .with_prefix_home(4, 4);
        fresh_policy.init_workers(&workers);
        for (prompt, old_home) in prompts.iter().zip(before.iter()) {
            let prepared = fresh_policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(prompt)),
                    None,
                    None,
                    None,
                )
                .unwrap();
            let (idx, _) = fresh_policy
                .select_prepared_with_hint(&workers, Some(&prepared), "prefill", true)
                .unwrap();
            let new_home = workers[idx].url();
            assert_ne!(new_home, removed_url);
            if old_home != &removed_url {
                assert_eq!(new_home, old_home.as_str());
            }
        }
    }

    #[test]
    fn prefix_home_legacy_text_path_pins_and_respects_load_slack() {
        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 1);

        let home = policy
            .select_worker(&workers, Some("shared system prefix alpha"))
            .unwrap();
        // Within slack (1 <= 0 + 1), a different suffix still pins to home.
        workers[home].increment_load();
        assert_eq!(
            policy
                .select_worker(&workers, Some("shared system prefix beta"))
                .unwrap(),
            home
        );

        // Above slack (2 > 0 + 1), sheds away from home to least-loaded.
        workers[home].increment_load();
        let shed = policy
            .select_worker(&workers, Some("shared system prefix gamma"))
            .unwrap();
        assert_ne!(shed, home);
    }

    #[test]
    fn soft_cell_affinity_prefers_intra_cell_shedding_and_gates_cross_cell_hint() {
        let mut groups = HashMap::new();
        groups.insert(
            "cell0".to_owned(),
            vec!["http://w0:8000".to_owned(), "http://w1:8000".to_owned()],
        );
        groups.insert(
            "cell1".to_owned(),
            vec!["http://w2:8000".to_owned(), "http://w3:8000".to_owned()],
        );
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let make_policy = |cross_cell_hint: bool| {
            let topo = Arc::new(CellTopology::from_groups(&groups, cross_cell_hint));
            let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                eviction_interval_secs: 0,
                max_tree_size: 1000,
            })
            .with_prefix_home(4, 2)
            .with_cell_topology(topo);
            policy.init_workers(&workers);
            policy
        };

        let policy_intra = make_policy(false);
        let prompt = [42u32, 43, 44, 45, 1, 2, 3, 4];
        let prepared = policy_intra
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let (home, hint) = policy_intra
            .select_prepared_with_hint(&workers, Some(&prepared), "prefill", true)
            .unwrap();
        assert!(hint.is_none());

        let home_cell = policy_intra
            .cell_topology()
            .cell_of(workers[home].as_ref())
            .unwrap()
            .to_owned();
        let peer_in_cell = (0..workers.len())
            .find(|&i| {
                i != home
                    && policy_intra.cell_topology().cell_of(workers[i].as_ref())
                        == Some(home_cell.as_str())
            })
            .unwrap();
        let remote_workers: Vec<usize> = (0..workers.len())
            .filter(|&i| {
                policy_intra.cell_topology().cell_of(workers[i].as_ref())
                    != Some(home_cell.as_str())
            })
            .collect();

        // 1. Overload home (load=4 > 0+2), keep intra-cell peer lightly loaded (load=1 <= 0+2)
        // while remote workers are completely idle (load=0).
        // Soft cell affinity must shed to peer_in_cell (NOT remote!) and emit intra-cell hint.
        for _ in 0..4 {
            workers[home].increment_load();
        }
        workers[peer_in_cell].increment_load();
        let shed_prompt_1 = [42u32, 43, 44, 45, 9, 8, 7, 6];
        let prep_1 = policy_intra
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&shed_prompt_1)),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked_intra, hint_intra) = policy_intra
            .select_prepared_with_hint(&workers, Some(&prep_1), "prefill", false)
            .unwrap();
        assert_eq!(picked_intra, peer_in_cell);
        assert_eq!(hint_intra.as_deref(), Some(workers[home].url()));

        // 2. Now overload the ENTIRE home cell (peer_in_cell load=4 > 0+2 as well).
        // Must spill over to a remote cell worker; with cross_cell_peer_l1_hint=false,
        // hint must be suppressed (None).
        for _ in 0..3 {
            workers[peer_in_cell].increment_load();
        }
        workers[remote_workers[0]].increment_load(); // remote_workers[1] is uniquely least-loaded (0)
        let shed_prompt_2 = [42u32, 43, 44, 45, 19, 18, 17, 16];
        let prep_2 = policy_intra
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&shed_prompt_2)),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked_spill_gated, hint_spill_gated) = policy_intra
            .select_prepared_with_hint(&workers, Some(&prep_2), "prefill", false)
            .unwrap();
        assert_eq!(picked_spill_gated, remote_workers[1]);
        assert!(hint_spill_gated.is_none());

        // 3. Same cross-cell spillover with cross_cell_peer_l1_hint=true emits the hint
        // when `home` has cached the shared leading prefix in its Radix Tree.
        let policy_cross = make_policy(true);
        policy_cross.record_prompt(
            &workers[home],
            KvRequestTokens::Shared(Some(&prompt)),
            None,
            None,
            None,
        );
        let prep_3 = policy_cross
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&shed_prompt_2)),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked_spill_allowed, hint_spill_allowed) = policy_cross
            .select_prepared_with_hint(&workers, Some(&prep_3), "prefill", false)
            .unwrap();
        assert_eq!(picked_spill_allowed, remote_workers[1]);
        assert_eq!(hint_spill_allowed.as_deref(), Some(workers[home].url()));
    }

    #[test]
    fn prefix_home_and_peer_l1_hint_prometheus_metrics_increment_at_decision_points() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();

        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 4,
                balance_rel_threshold: 1.5,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 1);

        let prompt_a = [1u32, 2, 3, 4, 5, 6];
        // Shares the 4-token Prefix-Home key `[1,2,3,4]` with `prompt_a`, but
        // has length 16 (4/16 = 0.25 < cache_threshold 0.3) so it takes the
        // cold-miss Prefix-Home path instead of the warm prefix-hit path.
        let prompt_b = [
            1u32, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        ];
        metrics::with_local_recorder(&recorder, || {
            // 1. Cold miss pins to Prefix-Home -> prefix_home_decisions_total{outcome="pinned"}
            let prep = policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(&prompt_a)),
                    None,
                    None,
                    None,
                )
                .unwrap();
            let (home, hint) = policy
                .select_prepared_with_hint(&workers, Some(&prep), "prefill", false)
                .unwrap();
            assert!(hint.is_none());

            // 2. Overload home within balance threshold -> prefix_home_overload hint
            for _ in 0..3 {
                workers[home].increment_load();
            }
            let prep_shed = policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(&prompt_b)),
                    None,
                    None,
                    None,
                )
                .unwrap();
            let (_, shed_hint) = policy
                .select_prepared_with_hint(&workers, Some(&prep_shed), "prefill", false)
                .unwrap();
            assert!(shed_hint.is_some());

            // 3. Push past imbalance threshold on warm prompt_a -> load_imbalance hint
            for _ in 0..6 {
                workers[home].increment_load();
            }
            let prep_hot = policy
                .prepare_selection(
                    &workers,
                    KvRequestTokens::Shared(Some(&prompt_a)),
                    None,
                    None,
                    None,
                )
                .unwrap();
            let (_, imb_hint) = policy
                .select_prepared_with_hint(&workers, Some(&prep_hot), "prefill", false)
                .unwrap();
            assert!(imb_hint.is_some());
        });

        let rendered = handle.render();
        assert!(
            rendered.contains(
                "vllm_router_prefix_home_decisions_total{stage=\"prefill\",outcome=\"pinned\"} 1"
            ),
            "missing pinned metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "vllm_router_prefix_home_decisions_total{stage=\"prefill\",outcome=\"overload_shed\"} 1"
            ),
            "missing overload_shed metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "vllm_router_peer_l1_hint_emitted_total{stage=\"prefill\",policy=\"cache_aware\",reason=\"prefix_home_overload\"} 1"
            ),
            "missing prefix_home_overload hint metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "vllm_router_peer_l1_hint_emitted_total{stage=\"prefill\",policy=\"cache_aware\",reason=\"load_imbalance\"} 1"
            ),
            "missing load_imbalance hint metric in:\n{rendered}"
        );
    }

    #[test]
    fn partial_prepared_candidates_still_use_radix_tree_and_prefix_home() {
        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 2);
        let prompt = vec![10u32, 20, 30, 40, 50, 60];

        // Warm worker 1 directly in the tree.
        policy.record_prompt(
            &workers[1],
            KvRequestTokens::Shared(Some(&prompt)),
            None,
            None,
            None,
        );

        // Simulate partial render: only worker 0 got rendered tokens in PerWorker
        // (workers 1 and 2 failed/timed out). Homogeneous peer sharing must still
        // find worker 1's warm cache hit without falling back to `missing_tokens`!
        let mut partial_inputs = WorkerTokenInputs::new();
        partial_inputs.insert(
            workers[0].base_url().to_owned(),
            Arc::from(vec![prompt.clone()]),
        );
        let prepared = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::PerWorker(&partial_inputs),
                None,
                None,
                None,
            )
            .unwrap();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let (picked, hint) = metrics::with_local_recorder(&recorder, || {
            policy
                .select_prepared_with_hint(&workers, Some(&prepared), "prefill", false)
                .unwrap()
        });
        assert_eq!(picked, 1);
        assert!(hint.is_none());
        let rendered = handle.render();
        assert!(
            !rendered.contains("outcome=\"missing_tokens\""),
            "partial candidate success must not fall back to missing_tokens:\n{rendered}"
        );
        assert!(
            rendered.contains("outcome=\"prefix_hit\""),
            "expected prefix_hit on shared homogeneous keys:\n{rendered}"
        );
    }

    #[test]
    fn prefix_home_overload_suppresses_hint_on_true_cold_miss_and_emits_when_warm() {
        let (policy, workers) = cache_fixture(
            3,
            CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                ..Default::default()
            },
        );
        let policy = policy.with_prefix_home(4, 1);

        // Determine the Prefix-Home for `[71, 72, 73, 74]` without warming the tree.
        let cold_prompt = [71u32, 72, 73, 74, 1, 2, 3, 4];
        let probe_prep = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&cold_prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let home = policy
            .prefix_home_owner_with_cell(
                &workers,
                &[0, 1, 2],
                &[
                    (probe_prep.candidates[workers[0].url()].0.as_slice(), 0.0),
                    (probe_prep.candidates[workers[1].url()].0.as_slice(), 0.0),
                    (probe_prep.candidates[workers[2].url()].0.as_slice(), 0.0),
                ],
                probe_prep.scope_prefix_len,
            )
            .unwrap()
            .0;

        // Overload `home` on a TRUE cold miss (0 cached tokens in tree for `home`).
        for _ in 0..3 {
            workers[home].increment_load();
        }
        let other_a = (home + 1) % workers.len();
        let other_b = (home + 2) % workers.len();
        workers[other_a].increment_load(); // other_b is uniquely least-loaded (0)

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let (picked_cold, hint_cold) = metrics::with_local_recorder(&recorder, || {
            policy
                .select_prepared_with_hint(&workers, Some(&probe_prep), "prefill", false)
                .unwrap()
        });
        assert_eq!(picked_cold, other_b);
        assert!(
            hint_cold.is_none(),
            "true cold miss with 0 cached tokens on home must suppress X-Peer-L1-Hint"
        );
        let rendered = handle.render();
        assert!(
            !rendered.contains("vllm_router_peer_l1_hint_emitted_total"),
            "suppressed cold-miss hint must not increment peer_l1_hint_emitted_total:\n{rendered}"
        );

        // Now warm `home` with a prompt sharing the 4-token leading prefix, then
        // shed a second request -> `home` has >0 matched tokens -> hint IS emitted!
        policy.record_prompt(
            &workers[home],
            KvRequestTokens::Shared(Some(&[71u32, 72, 73, 74, 10, 20, 30, 40])),
            None,
            None,
            None,
        );
        let warm_shed_prep = policy
            .prepare_selection(
                &workers,
                KvRequestTokens::Shared(Some(&[71u32, 72, 73, 74, 99, 98, 97, 96])),
                None,
                None,
                None,
            )
            .unwrap();
        let (picked_warm, hint_warm) = policy
            .select_prepared_with_hint(&workers, Some(&warm_shed_prep), "prefill", false)
            .unwrap();
        assert_eq!(picked_warm, other_b);
        assert_eq!(hint_warm.as_deref(), Some(workers[home].url()));
    }
}
