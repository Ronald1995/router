//! P/D placement over borrowed candidate and load snapshots.
//!
//! Callers prepare protocol-specific inputs and own validation, reservation,
//! dispatch and rollback. Scoring may advance policy state and emit policy
//! metrics even for a stage pick that admission later discards. Run each
//! actual decision once.
mod stage;
mod types;
mod worker;

pub(crate) use types::{
    ObservedPdSelection, ObservedStageDecision, PdReadLoad, Stage, StageLoad, StagePricing,
};
pub use types::{PdEndpoint, PdPrefillInput, PdRequestContext, PdSelection, StageDecision};

use self::stage::{select_stage, select_stage_with_hint};
use self::worker::with_sampled_load;
use crate::core::Worker;
use crate::kv_decision::{KvDecisionStage, KvDecisionTrace};
use crate::policies::{
    cache_aware_policy, kv_aware_ops, policy_cell_topology, policy_prefix_home_load_slack,
    CellTopology, LoadBalancingPolicy, RequestHeaders,
};
use crate::session_affinity::{AffinityOutcome, SessionAffinity};
use std::collections::HashSet;
use std::sync::Arc;

/// Whether a decode policy can be re-run at dispatch and still produce a
/// meaningful answer.
///
/// The policy owns the answer — kv_aware reads live occupancy, KV events and
/// affinity; cache_aware re-runs from the prepared prefix selection the caller
/// carries into the commitment — so this helper only forwards the
/// one input the policy cannot see.
pub(crate) fn decode_policy_can_defer(
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> bool {
    context.worker_pairs.is_none()
        && policy.can_redecide_at_dispatch(context.decode_cache.is_some())
}

/// Stage eligibility shared by admission and the deferred commitment.
///
/// Admission must not switch an endpoint between aggregate and per-rank
/// accounting while requests are live, so existing granularities are indexed
/// once instead of rescanning every load key for every candidate. Both entry
/// points filter through this type, so the two cannot drift apart.
struct Eligibility<'a, 'b> {
    active_granularities: HashSet<(Stage, &'a str, bool)>,
    context: &'a PdRequestContext<'b>,
}

impl<'a, 'b> Eligibility<'a, 'b> {
    fn new(loads: &'a impl PdReadLoad, context: &'a PdRequestContext<'b>) -> Self {
        let active_granularities = loads
            .active_endpoints()
            .map(|(stage, endpoint)| {
                (
                    stage,
                    endpoint.http_url.as_str(),
                    endpoint.dp_rank.is_some(),
                )
            })
            .collect();
        Self {
            active_granularities,
            context,
        }
    }

    fn is_eligible(&self, stage: Stage, worker: &dyn Worker, endpoint: &PdEndpoint) -> bool {
        let granularity_matches = !self.active_granularities.contains(&(
            stage,
            endpoint.http_url.as_str(),
            endpoint.dp_rank.is_none(),
        ));
        worker.is_available()
            && granularity_matches
            && model_eligible(worker, self.context.model_id)
    }

    /// Eligible worker indices for `stage`, with their endpoints in pool order.
    fn pool(&self, stage: Stage, workers: &[Arc<dyn Worker>]) -> (Vec<PdEndpoint>, Vec<usize>) {
        let endpoints: Vec<_> = workers
            .iter()
            .map(|worker| PdEndpoint::for_worker(worker.as_ref()))
            .collect();
        let indices = workers
            .iter()
            .zip(&endpoints)
            .enumerate()
            .filter(|(_, (worker, endpoint))| self.is_eligible(stage, worker.as_ref(), endpoint))
            .map(|(index, _)| index)
            .collect();
        (endpoints, indices)
    }
}

/// Narrow eligible Decode indices to workers in `prefill_cell` when at least
/// one healthy Decode exists in that cell and its minimum occupancy stays
/// within `slack` of the global Decode minimum; otherwise spill over to all
/// eligible Decode workers.
fn narrow_decode_indices_to_cell(
    loads: &impl PdReadLoad,
    decode_workers: &[Arc<dyn Worker>],
    decode_endpoints: &[PdEndpoint],
    decode_indices: Vec<usize>,
    topology: &CellTopology,
    prefill_cell: &str,
    slack: usize,
) -> Vec<usize> {
    let same_cell: Vec<usize> = decode_indices
        .iter()
        .copied()
        .filter(|&d| topology.cell_of(decode_workers[d].as_ref()) == Some(prefill_cell))
        .collect();
    if same_cell.is_empty() || same_cell.len() == decode_indices.len() {
        return decode_indices;
    }
    let global_min = decode_indices
        .iter()
        .map(|&d| loads.sample(Stage::Decode, &decode_endpoints[d]).requests)
        .min()
        .unwrap_or(0);
    let cell_min = same_cell
        .iter()
        .map(|&d| loads.sample(Stage::Decode, &decode_endpoints[d]).requests)
        .min()
        .unwrap_or(usize::MAX);
    if cell_min <= global_min.saturating_add(slack) {
        same_cell
    } else {
        decode_indices
    }
}

/// Admission decision over the supplied load snapshot. Legacy policies
/// retain their own selection semantics and text/header inputs.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) fn select_pair(
    loads: &impl PdReadLoad,
    prefill_workers: &[Arc<dyn Worker>],
    decode_workers: &[Arc<dyn Worker>],
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
    bind_decode: bool,
) -> Option<ObservedPdSelection> {
    select_pair_with_session(
        loads,
        prefill_workers,
        decode_workers,
        prefill_policy,
        decode_policy,
        None,
        context,
        bind_decode,
        None,
    )
}

/// Admission decision over the supplied load snapshot with optional router-level
/// cell topology and hard session affinity for stateless Prefill policies.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_pair_with_session(
    loads: &impl PdReadLoad,
    prefill_workers: &[Arc<dyn Worker>],
    decode_workers: &[Arc<dyn Worker>],
    prefill_policy: &dyn LoadBalancingPolicy,
    decode_policy: &dyn LoadBalancingPolicy,
    cell_topology: Option<&CellTopology>,
    context: &PdRequestContext<'_>,
    bind_decode: bool,
    session_pin: Option<(&SessionAffinity, Option<&str>)>,
) -> Option<ObservedPdSelection> {
    let eligibility = Eligibility::new(loads, context);
    let (prefill_endpoints, mut prefill_indices) =
        eligibility.pool(Stage::Prefill, prefill_workers);
    let (decode_endpoints, mut decode_indices) = eligibility.pool(Stage::Decode, decode_workers);
    if let Some(pairs) = context.worker_pairs {
        prefill_indices.retain(|&p| {
            decode_indices.iter().any(|&d| {
                pairs.contains(&(prefill_endpoints[p].clone(), decode_endpoints[d].clone()))
            })
        });
    }
    if prefill_indices.is_empty() || decode_indices.is_empty() {
        return None;
    }
    let active_pin = session_pin.filter(|(pin, _)| {
        pin.is_enabled() && !context.probe && SessionAffinity::applies(prefill_policy.name())
    });
    let (prefill, prefill_receipt, prefill_peer_hint) =
        if let Some((pin, session_key)) = active_pin {
            let eligible_prefill: Vec<Arc<dyn Worker>> = prefill_indices
                .iter()
                .map(|&idx| prefill_workers[idx].clone())
                .collect();
            let mut picked_result = None;
            let (local_pos, outcome) = pin.route(
                session_key,
                &eligible_prefill,
                &[],
                prefill_policy.ranks_by_load(),
                |counts| {
                    if let Some(counts) = counts.filter(|_| prefill_policy.ranks_by_load()) {
                        let count_loads: Vec<_> = eligible_prefill
                            .iter()
                            .enumerate()
                            .map(|(pos, worker)| (pos, counts.get(worker.as_ref())))
                            .collect();
                        let pos =
                            prefill_policy.select_by_loads(&eligible_prefill, &count_loads)?;
                        let worker_index = prefill_indices[pos];
                        let decision = StageDecision {
                            fallback_reason: None,
                            credited_prefix_tokens: None,
                            worker_index,
                            endpoint: prefill_endpoints[worker_index].clone(),
                            score: None,
                            new_prefill_tokens: None,
                            affinity_outcome: None,
                            affinity: None,
                        };
                        picked_result = Some((decision, None, None));
                        return Some(pos);
                    }
                    let (decision, receipt, hint) = select_stage_with_hint(
                        loads,
                        Stage::Prefill,
                        prefill_workers,
                        &prefill_endpoints,
                        &prefill_indices,
                        prefill_policy,
                        context,
                    )?;
                    let pos = prefill_indices
                        .iter()
                        .position(|&idx| idx == decision.worker_index)?;
                    picked_result = Some((decision, receipt, hint));
                    Some(pos)
                },
            )?;
            if outcome == AffinityOutcome::StickyHit {
                let worker_index = prefill_indices[local_pos];
                let worker = &prefill_workers[worker_index];
                if let (Some(cache), Some(prepared)) =
                    (cache_aware_policy(prefill_policy), context.prefill_cache)
                {
                    cache.record_prepared(prepared, worker.as_ref());
                }
                worker.record_processed_policy_decision(prefill_policy.name());
                (
                    StageDecision {
                        fallback_reason: None,
                        credited_prefix_tokens: None,
                        worker_index,
                        endpoint: prefill_endpoints[worker_index].clone(),
                        score: None,
                        new_prefill_tokens: None,
                        affinity_outcome: Some("sticky_hit"),
                        affinity: None,
                    },
                    None,
                    None,
                )
            } else {
                let (mut decision, receipt, hint) = picked_result?;
                decision.affinity_outcome = match outcome {
                    AffinityOutcome::Bind => Some("bind"),
                    AffinityOutcome::Rebind => Some("rebind"),
                    AffinityOutcome::RetryBypass => Some("retry_bypass"),
                    AffinityOutcome::NoSession => None,
                    AffinityOutcome::StickyHit => unreachable!(),
                };
                (decision, receipt, hint)
            }
        } else {
            select_stage_with_hint(
                loads,
                Stage::Prefill,
                prefill_workers,
                &prefill_endpoints,
                &prefill_indices,
                prefill_policy,
                context,
            )?
        };
    // Prefill scoring runs after the pair filter and can race a Decode
    // breaker opening. Keep the same pool order, including for provisional D.
    decode_indices.retain(|&index| decode_workers[index].is_available());
    if let Some(pairs) = context.worker_pairs {
        decode_indices
            .retain(|&d| pairs.contains(&(prefill.endpoint.clone(), decode_endpoints[d].clone())));
    }
    if decode_indices.is_empty() {
        return None;
    }
    // Soft intra-cell P -> D affinity: when a cell topology is configured and
    // the chosen Prefill belongs to a cell that has healthy Decode workers
    // within load slack of the global Decode minimum, keep Decode inside the
    // same cell; otherwise spill over across all eligible Decode workers.
    if let Some(topology) = cell_topology
        .filter(|topo| !topo.is_empty())
        .or_else(|| policy_cell_topology(prefill_policy).filter(|topo| !topo.is_empty()))
        .or_else(|| policy_cell_topology(decode_policy).filter(|topo| !topo.is_empty()))
    {
        if let Some(prefill_cell) = topology.cell_of(prefill_workers[prefill.worker_index].as_ref())
        {
            let slack = policy_prefix_home_load_slack(prefill_policy);
            decode_indices = narrow_decode_indices_to_cell(
                loads,
                decode_workers,
                &decode_endpoints,
                decode_indices,
                topology,
                prefill_cell,
                slack,
            );
        }
    }
    let (decode, decode_receipt) = if bind_decode {
        select_stage(
            loads,
            Stage::Decode,
            decode_workers,
            &decode_endpoints,
            &decode_indices,
            decode_policy,
            context,
        )?
    } else {
        // The deferred pickup is provisional: it only seeds the request identity
        // and the Prefill KV parameters. Scoring it through the policy would
        // consume the decode tie cursor, so the commitment - which advances the
        // cursor itself - would start one tick late and break the tie rotation.
        (
            provisional_decode(loads, &decode_endpoints, &decode_indices)?,
            None,
        )
    };

    Some(ObservedPdSelection {
        prefill,
        decode,
        prefill_trace: prefill_receipt.map(KvDecisionTrace::new),
        decode_trace: decode_receipt.map(KvDecisionTrace::new),
        prefill_peer_hint,
    })
}

/// Deterministic stand-in for a decode decision that will be taken later.
///
/// Uses the lowest projected occupancy, first index on a tie, and consults no
/// policy state, so a pick that may be discarded cannot bias later decisions.
fn provisional_decode(
    loads: &impl PdReadLoad,
    endpoints: &[PdEndpoint],
    indices: &[usize],
) -> Option<StageDecision> {
    let (worker_index, endpoint) = indices
        .iter()
        .map(|&index| (index, endpoints[index].clone()))
        .min_by_key(|(_, endpoint)| loads.sample(Stage::Decode, endpoint).requests)?;
    Some(StageDecision {
        fallback_reason: None,
        credited_prefix_tokens: None,
        worker_index,
        endpoint,
        score: None,
        new_prefill_tokens: None,
        affinity_outcome: None,
        affinity: None,
    })
}

/// Re-select the decode stage against a live load snapshot.
///
/// Used by the deferred commitment: the request has already been admitted for
/// Prefill, and the decode target is chosen when the decode request is about to
/// be sent.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) fn select_decode(
    loads: &impl PdReadLoad,
    decode_workers: &[Arc<dyn Worker>],
    decode_policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<ObservedStageDecision> {
    select_decode_for_prefill(loads, decode_workers, decode_policy, None, None, None, context)
}

/// Re-select the decode stage against a live load snapshot while preserving
/// soft intra-cell P -> D affinity when `--cell-group` is configured.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_decode_for_prefill(
    loads: &impl PdReadLoad,
    decode_workers: &[Arc<dyn Worker>],
    decode_policy: &dyn LoadBalancingPolicy,
    prefill_policy: Option<&dyn LoadBalancingPolicy>,
    cell_topology: Option<&CellTopology>,
    prefill_url: Option<&str>,
    context: &PdRequestContext<'_>,
) -> Option<ObservedStageDecision> {
    let (endpoints, mut indices) =
        Eligibility::new(loads, context).pool(Stage::Decode, decode_workers);
    if indices.is_empty() {
        return None;
    }
    if let Some(topology) = cell_topology
        .filter(|topo| !topo.is_empty())
        .or_else(|| {
            prefill_policy
                .and_then(policy_cell_topology)
                .filter(|topo| !topo.is_empty())
        })
        .or_else(|| policy_cell_topology(decode_policy).filter(|topo| !topo.is_empty()))
    {
        if let Some(prefill_cell) = prefill_url.and_then(|url| topology.cell_of_url(url)) {
            let slack = prefill_policy
                .map(policy_prefix_home_load_slack)
                .unwrap_or_else(|| policy_prefix_home_load_slack(decode_policy));
            indices = narrow_decode_indices_to_cell(
                loads,
                decode_workers,
                &endpoints,
                indices,
                topology,
                prefill_cell,
                slack,
            );
        }
    }
    select_stage(
        loads,
        Stage::Decode,
        decode_workers,
        &endpoints,
        &indices,
        decode_policy,
        context,
    )
}

/// Whether a worker can serve this request model: the part of candidate eligibility that
/// does not depend on live load. Selection and pricing both use it, so a worker that cannot
/// be chosen cannot deny credit to the ones that can.
pub(crate) fn model_eligible(worker: &dyn Worker, model_id: Option<&str>) -> bool {
    model_id.is_none_or(|model| worker.model_id() == "unknown" || worker.model_id() == model)
}

/// Keep only workers the commitment may dispatch to: live, available,
/// serving the request model, and the push-pinned Decode when one exists.
pub(crate) fn retain_commit_candidates(
    candidates: &mut Vec<Arc<dyn Worker>>,
    model_id: Option<&str>,
    pin: Option<&PdEndpoint>,
) {
    candidates.retain(|worker| worker.is_available() && model_eligible(worker.as_ref(), model_id));
    if let Some(pin) = pin {
        candidates.retain(|worker| &PdEndpoint::for_worker(worker.as_ref()) == pin);
    }
}

/// Select P for a Program with an already bound D. Do not apply the Native
/// pair selector's pricing or affinity rules to this path. The index refers
/// to the original candidate slice, including discovery registration IDs.
pub(crate) fn select_prefill(
    policy: &dyn LoadBalancingPolicy,
    workers: &[Arc<dyn Worker>],
    loads: &[usize],
    request_text: Option<&str>,
    headers: Option<&RequestHeaders>,
) -> Option<(usize, Option<KvDecisionTrace>)> {
    if workers.is_empty() || workers.len() != loads.len() {
        return None;
    }
    let projected: Vec<_> = workers
        .iter()
        .zip(loads)
        .map(|(worker, &load)| with_sampled_load(worker.clone(), load, false))
        .collect();
    // Decorators can expose their inner KV-aware policy for observation.
    let kv = kv_aware_ops(policy);
    let started = kv.map(|_| std::time::Instant::now());
    let index = policy
        .select_worker_with_headers(&projected, request_text, headers)
        .filter(|&index| {
            projected
                .get(index)
                .is_some_and(|worker| worker.is_available())
        })?;
    let trace = kv.zip(started).and_then(|(kv, started)| {
        kv.observe_pure_selection(index, KvDecisionStage::Prefill, started)
    });
    Some((index, trace))
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::LeastLoadPolicy;

    fn worker(url: &str) -> Arc<dyn Worker> {
        Arc::new(BasicWorker::new(url.to_owned(), WorkerType::Regular))
    }

    #[test]
    fn program_uses_the_whole_sample_or_declines() {
        let workers = [worker("http://p0"), worker("http://p1")];
        let policy = LeastLoadPolicy::new();
        assert_eq!(
            select_prefill(&policy, &workers, &[2, 1], None, None).map(|pick| pick.0),
            Some(1)
        );
        assert!(select_prefill(&policy, &workers, &[1], None, None).is_none());
        assert!(select_prefill(&policy, &[], &[], None, None).is_none());
        assert!(workers.iter().all(|worker| worker.load() == 0));
    }

    #[test]
    fn program_prefill_skips_healthy_workers_with_an_open_breaker() {
        let workers = [worker("http://p0"), worker("http://p1")];
        let policy = LeastLoadPolicy::new();
        workers[0].circuit_breaker().force_open();
        assert!(workers[0].is_healthy());
        assert!(!workers[0].is_available());
        assert_eq!(
            select_prefill(&policy, &workers, &[0, 5], None, None).map(|pick| pick.0),
            Some(1)
        );
        assert!(select_prefill(&policy, &workers[..1], &[0], None, None).is_none());
        assert!(!workers[0].is_available());
    }

    #[test]
    fn a_missing_push_receiver_cannot_be_replaced_by_an_idle_decode() {
        let d0 = worker("http://d0");
        let d1 = worker("http://d1");
        let pin = PdEndpoint::for_worker(d0.as_ref());
        let mut live = vec![d1.clone(), d0.clone()];
        retain_commit_candidates(&mut live, None, Some(&pin));
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].url(), d0.url());

        d0.set_healthy(false);
        live.push(d1);
        retain_commit_candidates(&mut live, None, Some(&pin));
        assert!(live.is_empty());
    }

    #[test]
    fn select_pair_propagates_prefill_peer_hint_on_prefix_home_overload() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, KvRequestTokens};
        use std::collections::HashMap;

        struct MapLoads {
            loads: HashMap<PdEndpoint, usize>,
        }

        impl PdReadLoad for MapLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                StageLoad {
                    requests: self.loads.get(endpoint).copied().unwrap_or(0),
                    tokens: None,
                }
            }
        }

        let prefill = [
            worker("http://p0:8000"),
            worker("http://p1:8000"),
            worker("http://p2:8000"),
        ];
        let decode = [worker("http://d0:8001")];
        let prefill_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.9,
            balance_abs_threshold: 32,
            balance_rel_threshold: 4.0,
            eviction_interval_secs: 0,
            max_tree_size: 1000,
        })
        .with_prefix_home(4, 1);
        let decode_policy = LeastLoadPolicy::new();

        let prompt = [10u32, 20, 30, 40, 50, 60];
        let prepared = prefill_policy
            .prepare_selection(
                &prefill,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let empty_loads = MapLoads {
            loads: HashMap::new(),
        };
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: Some(&prepared),
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: true,
        };
        let initial = select_pair(
            &empty_loads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let home_idx = initial.prefill.worker_index;
        assert!(initial.prefill_peer_hint.is_none());

        // Overload home above slack (3 > 0 + 1) while another prefill is idle.
        let mut overloaded = HashMap::new();
        overloaded.insert(PdEndpoint::for_worker(prefill[home_idx].as_ref()), 3);
        let other = (home_idx + 1) % prefill.len();
        let idle = (home_idx + 2) % prefill.len();
        overloaded.insert(PdEndpoint::for_worker(prefill[other].as_ref()), 1);
        let loads = MapLoads { loads: overloaded };

        let prompt_shed = [10u32, 20, 30, 40, 99, 100];
        let prepared_shed = prefill_policy
            .prepare_selection(
                &prefill,
                KvRequestTokens::Shared(Some(&prompt_shed)),
                None,
                None,
                None,
            )
            .unwrap();
        let context_shed = PdRequestContext {
            prefill_cache: Some(&prepared_shed),
            probe: false,
            ..context
        };
        let shed = select_pair(
            &loads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            &context_shed,
            true,
        )
        .unwrap();
        assert_eq!(shed.prefill.worker_index, idle);
        assert_eq!(
            shed.prefill_peer_hint.as_deref(),
            Some(prefill[home_idx].url())
        );
    }

    #[test]
    fn kv_aware_prefill_congestion_shedding_emits_highest_credited_peer_hint() {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::{KvAwarePolicy, PromptHashes};
        use std::collections::HashMap;

        struct TokenLoads {
            loads: HashMap<PdEndpoint, StageLoad>,
        }

        impl PdReadLoad for TokenLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                self.loads.get(endpoint).copied().unwrap_or(StageLoad {
                    requests: 0,
                    tokens: Some(0),
                })
            }
        }

        let prefill = [
            worker("http://p0:8000"),
            worker("http://p1:8000"),
            worker("http://p2:8000"),
        ];
        let decode = [worker("http://d0:8001")];
        let prompt: Vec<u32> = (1..=33).collect();
        let policy = KvAwarePolicy::default();
        for (idx, w) in prefill.iter().enumerate() {
            let target = RoutableTarget {
                instance_id: Arc::from(w.base_url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            if idx == 0 || idx == 1 {
                warm_full(&binding, 0, &prompt[..32]);
            }
            policy.register_target_with_cache_identity(
                w.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }

        let prompts: Arc<[Vec<u32>]> = Arc::from([prompt]);
        let price_inputs: Vec<_> = prefill
            .iter()
            .map(|w| (w.as_ref(), prompts.as_ref(), true))
            .collect();
        let prices = kv_aware_ops(&policy)
            .unwrap()
            .prepare_prefill_prices(&price_inputs, &mut PromptHashes::new())
            .unwrap();
        let validated = prices.validate(&prefill);
        let prefill_inputs: HashMap<String, PdPrefillInput> = prefill
            .iter()
            .map(|w| {
                (
                    w.base_url().to_owned(),
                    PdPrefillInput {
                        prompts: Some(prompts.clone()),
                        image: None,
                        allow_credit: true,
                        fallback_reason: None,
                    },
                )
            })
            .collect();

        // Both p0 and p1 hold the full 32-token prefix but are backlogged; p2 is idle.
        // p1 has lower occupancy than p0 (2 < 4), so p1 must be chosen as peer hint.
        let mut map = HashMap::new();
        map.insert(
            PdEndpoint::for_worker(prefill[0].as_ref()),
            StageLoad {
                requests: 4,
                tokens: Some(500),
            },
        );
        map.insert(
            PdEndpoint::for_worker(prefill[1].as_ref()),
            StageLoad {
                requests: 2,
                tokens: Some(500),
            },
        );
        map.insert(
            PdEndpoint::for_worker(prefill[2].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(0),
            },
        );
        let loads = TokenLoads { loads: map };
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&prefill_inputs),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&validated)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let shed = select_pair(&loads, &prefill, &decode, &policy, &policy, &context, true)
            .unwrap();
        assert_eq!(shed.prefill.worker_index, 2);
        assert_eq!(shed.prefill.credited_prefix_tokens, Some(0));
        assert_eq!(shed.prefill_peer_hint.as_deref(), Some("http://p1:8000"));

        // When p1 is idle, cost selects p1 directly (highest credited) with no hint.
        let mut idle_p1 = HashMap::new();
        idle_p1.insert(
            PdEndpoint::for_worker(prefill[0].as_ref()),
            StageLoad {
                requests: 4,
                tokens: Some(500),
            },
        );
        idle_p1.insert(
            PdEndpoint::for_worker(prefill[1].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(0),
            },
        );
        idle_p1.insert(
            PdEndpoint::for_worker(prefill[2].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(0),
            },
        );
        let direct = select_pair(
            &TokenLoads { loads: idle_p1 },
            &prefill,
            &decode,
            &policy,
            &policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(direct.prefill.worker_index, 1);
        assert_eq!(direct.prefill.credited_prefix_tokens, Some(32));
        assert!(direct.prefill_peer_hint.is_none());
    }

    #[test]
    fn kv_aware_prefill_cold_miss_prefix_home_and_overload_shedding() {
        use crate::kv_index::source::test_support::full_binding;
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::{KvAwarePolicy, PromptHashes};
        use std::collections::HashMap;

        struct TokenLoads {
            loads: HashMap<PdEndpoint, StageLoad>,
        }

        impl PdReadLoad for TokenLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                self.loads.get(endpoint).copied().unwrap_or(StageLoad {
                    requests: 0,
                    tokens: Some(0),
                })
            }
        }

        let prefill = [
            worker("http://p0:8000"),
            worker("http://p1:8000"),
            worker("http://p2:8000"),
        ];
        let decode = [worker("http://d0:8001")];
        let policy = KvAwarePolicy::default().with_prefix_home(4, 1);
        for w in &prefill {
            let target = RoutableTarget {
                instance_id: Arc::from(w.base_url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            policy.register_target_with_cache_identity(
                w.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }

        let make_inputs = |prompt: Vec<u32>| {
            let prompts: Arc<[Vec<u32>]> = Arc::from([prompt]);
            let price_inputs: Vec<_> = prefill
                .iter()
                .map(|w| (w.as_ref(), prompts.as_ref(), true))
                .collect();
            let prices = kv_aware_ops(&policy)
                .unwrap()
                .prepare_prefill_prices(&price_inputs, &mut PromptHashes::new())
                .unwrap();
            let prefill_inputs: HashMap<String, PdPrefillInput> = prefill
                .iter()
                .map(|w| {
                    (
                        w.base_url().to_owned(),
                        PdPrefillInput {
                            prompts: Some(prompts.clone()),
                            image: None,
                            allow_credit: true,
                            fallback_reason: None,
                        },
                    )
                })
                .collect();
            (prefill_inputs, prices)
        };

        let (inputs_a, prices_a) = make_inputs(vec![10, 20, 30, 40, 1, 2, 3, 4]);
        let validated_a = prices_a.validate(&prefill);
        let base_context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&inputs_a),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&validated_a)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let empty = TokenLoads {
            loads: HashMap::new(),
        };
        let initial = select_pair(
            &empty,
            &prefill,
            &decode,
            &policy,
            &policy,
            &base_context,
            true,
        )
        .unwrap();
        let home_idx = initial.prefill.worker_index;
        assert!(initial.prefill_peer_hint.is_none());

        // Within slack (1 <= 0 + 1), a different cold-miss suffix with the same
        // 4 leading tokens pins to home_idx even if home has token backlog.
        let (inputs_b, prices_b) = make_inputs(vec![10, 20, 30, 40, 99, 98, 97, 96]);
        let validated_b = prices_b.validate(&prefill);
        let context_b = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&inputs_b),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&validated_b)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let mut within_slack = HashMap::new();
        within_slack.insert(
            PdEndpoint::for_worker(prefill[home_idx].as_ref()),
            StageLoad {
                requests: 1,
                tokens: Some(100),
            },
        );
        let pinned = select_pair(
            &TokenLoads {
                loads: within_slack,
            },
            &prefill,
            &decode,
            &policy,
            &policy,
            &context_b,
            true,
        )
        .unwrap();
        assert_eq!(pinned.prefill.worker_index, home_idx);
        assert!(pinned.prefill_peer_hint.is_none());

        // Above slack (3 > 0 + 1), routes normally by cost and returns home as hint.
        let other_busy = (home_idx + 1) % prefill.len();
        let other_idle = (home_idx + 2) % prefill.len();
        let mut overloaded = HashMap::new();
        overloaded.insert(
            PdEndpoint::for_worker(prefill[home_idx].as_ref()),
            StageLoad {
                requests: 3,
                tokens: Some(200),
            },
        );
        overloaded.insert(
            PdEndpoint::for_worker(prefill[other_busy].as_ref()),
            StageLoad {
                requests: 1,
                tokens: Some(50),
            },
        );
        overloaded.insert(
            PdEndpoint::for_worker(prefill[other_idle].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(0),
            },
        );
        let shed = select_pair(
            &TokenLoads { loads: overloaded },
            &prefill,
            &decode,
            &policy,
            &policy,
            &context_b,
            true,
        )
        .unwrap();
        assert_eq!(shed.prefill.worker_index, other_idle);
        assert_eq!(
            shed.prefill_peer_hint.as_deref(),
            Some(prefill[home_idx].url())
        );

        // Self-hint suppression: home exceeds request slack, but has lowest token
        // cost so pick_prefill still selects home -> hint must be None.
        let mut self_pick = HashMap::new();
        self_pick.insert(
            PdEndpoint::for_worker(prefill[home_idx].as_ref()),
            StageLoad {
                requests: 3,
                tokens: Some(0),
            },
        );
        self_pick.insert(
            PdEndpoint::for_worker(prefill[other_busy].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(500),
            },
        );
        self_pick.insert(
            PdEndpoint::for_worker(prefill[other_idle].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(500),
            },
        );
        let picked_self = select_pair(
            &TokenLoads { loads: self_pick },
            &prefill,
            &decode,
            &policy,
            &policy,
            &context_b,
            true,
        )
        .unwrap();
        assert_eq!(picked_self.prefill.worker_index, home_idx);
        assert!(picked_self.prefill_peer_hint.is_none());
    }

    #[test]
    fn kv_aware_prefill_prefix_home_disabled_preserves_cost_routing_without_hint() {
        use crate::kv_index::source::test_support::full_binding;
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::{KvAwarePolicy, PromptHashes};
        use std::collections::HashMap;

        struct TokenLoads {
            loads: HashMap<PdEndpoint, StageLoad>,
        }

        impl PdReadLoad for TokenLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                self.loads.get(endpoint).copied().unwrap_or(StageLoad {
                    requests: 0,
                    tokens: Some(0),
                })
            }
        }

        let prefill = [
            worker("http://p0:8000"),
            worker("http://p1:8000"),
            worker("http://p2:8000"),
        ];
        let decode = [worker("http://d0:8001")];
        let policy = KvAwarePolicy::default();
        assert_eq!(policy.prefix_home_tokens(), 0);
        for w in &prefill {
            let target = RoutableTarget {
                instance_id: Arc::from(w.base_url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            policy.register_target_with_cache_identity(
                w.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }

        let prompts: Arc<[Vec<u32>]> = Arc::from([vec![10, 20, 30, 40, 50, 60]]);
        let price_inputs: Vec<_> = prefill
            .iter()
            .map(|w| (w.as_ref(), prompts.as_ref(), true))
            .collect();
        let prices = kv_aware_ops(&policy)
            .unwrap()
            .prepare_prefill_prices(&price_inputs, &mut PromptHashes::new())
            .unwrap();
        let validated = prices.validate(&prefill);
        let prefill_inputs: HashMap<String, PdPrefillInput> = prefill
            .iter()
            .map(|w| {
                (
                    w.base_url().to_owned(),
                    PdPrefillInput {
                        prompts: Some(prompts.clone()),
                        image: None,
                        allow_credit: true,
                        fallback_reason: None,
                    },
                )
            })
            .collect();
        let mut map = HashMap::new();
        map.insert(
            PdEndpoint::for_worker(prefill[0].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(100),
            },
        );
        map.insert(
            PdEndpoint::for_worker(prefill[1].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(100),
            },
        );
        map.insert(
            PdEndpoint::for_worker(prefill[2].as_ref()),
            StageLoad {
                requests: 0,
                tokens: Some(0),
            },
        );
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&prefill_inputs),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&validated)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let picked = select_pair(
            &TokenLoads { loads: map },
            &prefill,
            &decode,
            &policy,
            &policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(picked.prefill.worker_index, 2);
        assert!(picked.prefill_peer_hint.is_none());
    }

    #[test]
    fn select_pair_enforces_soft_cell_affinity_and_cross_cell_spillover() {
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, CellTopology, KvRequestTokens};
        use std::collections::HashMap;

        struct MapLoads {
            loads: HashMap<(Stage, PdEndpoint), usize>,
        }

        impl PdReadLoad for MapLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                StageLoad {
                    requests: self
                        .loads
                        .get(&(stage, endpoint.clone()))
                        .copied()
                        .unwrap_or(0),
                    tokens: None,
                }
            }
        }

        let prefill = [
            worker("http://c0-p0:8000"),
            worker("http://c0-p1:8000"),
            worker("http://c1-p0:8000"),
            worker("http://c1-p1:8000"),
        ];
        let decode = [worker("http://c0-d0:8001"), worker("http://c1-d0:8001")];
        let mut groups = HashMap::new();
        groups.insert(
            "cell0".to_owned(),
            vec![
                "http://c0-p0:8000".to_owned(),
                "http://c0-p1:8000".to_owned(),
                "http://c0-d0:8001".to_owned(),
            ],
        );
        groups.insert(
            "cell1".to_owned(),
            vec![
                "http://c1-p0:8000".to_owned(),
                "http://c1-p1:8000".to_owned(),
                "http://c1-d0:8001".to_owned(),
            ],
        );
        let make_policy = |cross_cell_hint: bool| {
            let topo = Arc::new(CellTopology::from_groups(&groups, cross_cell_hint));
            CacheAwarePolicy::with_config(CacheAwareConfig {
                cache_threshold: 0.9,
                balance_abs_threshold: 32,
                balance_rel_threshold: 4.0,
                eviction_interval_secs: 0,
                max_tree_size: 1000,
            })
            .with_prefix_home(4, 1)
            .with_cell_topology(topo)
        };
        let prefill_policy = make_policy(false);
        let decode_policy = LeastLoadPolicy::new();

        let prompt = [100u32, 200, 300, 400, 1, 2];
        let prepared = prefill_policy
            .prepare_selection(
                &prefill,
                KvRequestTokens::Shared(Some(&prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let empty = MapLoads {
            loads: HashMap::new(),
        };
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: Some(&prepared),
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: true,
        };
        let initial = select_pair(
            &empty,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        let home_p = initial.prefill.worker_index;
        let home_cell = prefill_policy
            .cell_topology()
            .cell_of(prefill[home_p].as_ref())
            .unwrap()
            .to_owned();
        let expected_local_d = decode
            .iter()
            .position(|d| {
                prefill_policy.cell_topology().cell_of(d.as_ref()) == Some(home_cell.as_str())
            })
            .unwrap();
        let remote_d = 1 - expected_local_d;
        // Same-cell Decode is selected when idle (or within slack).
        assert_eq!(initial.decode.worker_index, expected_local_d);
        assert!(initial.prefill_peer_hint.is_none());

        // Overload home Prefill AND local cell peer Prefill, and also overload local Decode.
        // Prefill must spill to remote cell; with cross_cell_peer_l1_hint=false, hint is None.
        let peer_p = (0..prefill.len())
            .find(|&i| {
                i != home_p
                    && prefill_policy
                        .cell_topology()
                        .cell_of(prefill[i].as_ref())
                        == Some(home_cell.as_str())
            })
            .unwrap();
        let remote_p: Vec<usize> = (0..prefill.len())
            .filter(|&i| {
                prefill_policy
                    .cell_topology()
                    .cell_of(prefill[i].as_ref())
                    != Some(home_cell.as_str())
            })
            .collect();
        let mut overloaded = HashMap::new();
        overloaded.insert(
            (Stage::Prefill, PdEndpoint::for_worker(prefill[home_p].as_ref())),
            4,
        );
        overloaded.insert(
            (Stage::Prefill, PdEndpoint::for_worker(prefill[peer_p].as_ref())),
            4,
        );
        overloaded.insert(
            (
                Stage::Prefill,
                PdEndpoint::for_worker(prefill[remote_p[0]].as_ref()),
            ),
            1,
        );
        // Remote decode is idle, local decode is overloaded (3 > 0 + 1).
        overloaded.insert(
            (
                Stage::Decode,
                PdEndpoint::for_worker(decode[expected_local_d].as_ref()),
            ),
            3,
        );
        let loads = MapLoads { loads: overloaded };
        let shed_prompt = [100u32, 200, 300, 400, 9, 10];
        let prep_shed = prefill_policy
            .prepare_selection(
                &prefill,
                KvRequestTokens::Shared(Some(&shed_prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let context_shed = PdRequestContext {
            prefill_cache: Some(&prep_shed),
            probe: false,
            ..context.clone()
        };
        let spill_gated = select_pair(
            &loads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            &context_shed,
            true,
        )
        .unwrap();
        assert_eq!(spill_gated.prefill.worker_index, remote_p[1]);
        assert_eq!(spill_gated.decode.worker_index, remote_d);
        assert!(spill_gated.prefill_peer_hint.is_none());

        // With cross_cell_peer_l1_hint=true, cross-cell spillover emits the hint
        // when home_p holds the cached leading prefix in its Radix Tree.
        let cross_policy = make_policy(true);
        cross_policy.record_prompt(
            &prefill[home_p],
            KvRequestTokens::Shared(Some(&prompt)),
            None,
            None,
            None,
        );
        let prep_cross = cross_policy
            .prepare_selection(
                &prefill,
                KvRequestTokens::Shared(Some(&shed_prompt)),
                None,
                None,
                None,
            )
            .unwrap();
        let context_cross = PdRequestContext {
            prefill_cache: Some(&prep_cross),
            probe: false,
            ..context
        };
        let spill_allowed = select_pair(
            &loads,
            &prefill,
            &decode,
            &cross_policy,
            &decode_policy,
            &context_cross,
            true,
        )
        .unwrap();
        assert_eq!(spill_allowed.prefill.worker_index, remote_p[1]);
        assert_eq!(
            spill_allowed.prefill_peer_hint.as_deref(),
            Some(prefill[home_p].url())
        );
    }

    #[test]
    fn kv_aware_pd_prefill_emits_peer_hint_and_prefix_home_prometheus_metrics() {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::{KvAwarePolicy, PromptHashes};
        use std::collections::HashMap;

        struct TokenLoads {
            loads: HashMap<PdEndpoint, StageLoad>,
        }

        impl PdReadLoad for TokenLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                self.loads.get(endpoint).copied().unwrap_or(StageLoad {
                    requests: 0,
                    tokens: Some(0),
                })
            }
        }

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();

        let prefill = [worker("http://mp0:8000"), worker("http://mp1:8000")];
        let decode = [worker("http://md0:8001")];
        let warm_prompt: Vec<u32> = (1..=33).collect();
        let cold_prompt: Vec<u32> = (101..=133).collect();
        let policy = KvAwarePolicy::default().with_prefix_home(4, 1);
        for (idx, w) in prefill.iter().enumerate() {
            let target = RoutableTarget {
                instance_id: Arc::from(w.base_url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            if idx == 0 {
                warm_full(&binding, 0, &warm_prompt[..32]);
            }
            policy.register_target_with_cache_identity(
                w.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }

        let make_inputs = |prompt: Vec<u32>| {
            let prompts: Arc<[Vec<u32>]> = Arc::from([prompt]);
            let price_inputs: Vec<_> = prefill
                .iter()
                .map(|w| (w.as_ref(), prompts.as_ref(), true))
                .collect();
            let prices = kv_aware_ops(&policy)
                .unwrap()
                .prepare_prefill_prices(&price_inputs, &mut PromptHashes::new())
                .unwrap();
            let prefill_inputs: HashMap<String, PdPrefillInput> = prefill
                .iter()
                .map(|w| {
                    (
                        w.base_url().to_owned(),
                        PdPrefillInput {
                            prompts: Some(prompts.clone()),
                            image: None,
                            allow_credit: true,
                            fallback_reason: None,
                        },
                    )
                })
                .collect();
            (prefill_inputs, prices)
        };

        let (warm_inputs, warm_prices) = make_inputs(warm_prompt);
        let warm_validated = warm_prices.validate(&prefill);
        let warm_ctx = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&warm_inputs),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&warm_validated)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };
        let mut shed_loads = HashMap::new();
        shed_loads.insert(
            PdEndpoint::for_worker(prefill[0].as_ref()),
            StageLoad {
                requests: 3,
                tokens: Some(500),
            },
        );
        let (cold_inputs, cold_prices) = make_inputs(cold_prompt);
        let cold_validated = cold_prices.validate(&prefill);
        let cold_ctx = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: Some(&cold_inputs),
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: Some(StagePricing::Validated(&cold_validated)),
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };

        metrics::with_local_recorder(&recorder, || {
            // 1. High-hit kv_cost_shed emits peer_l1_hint_emitted_total{reason="kv_cost_shed"}
            let shed = select_pair(
                &TokenLoads { loads: shed_loads },
                &prefill,
                &decode,
                &policy,
                &policy,
                &warm_ctx,
                true,
            )
            .unwrap();
            assert_eq!(shed.prefill_peer_hint.as_deref(), Some("http://mp0:8000"));

            // 2. Cold miss pins to Prefix-Home -> prefix_home_decisions_total{outcome="pinned"}
            let pinned = select_pair(
                &TokenLoads {
                    loads: HashMap::new(),
                },
                &prefill,
                &decode,
                &policy,
                &policy,
                &cold_ctx,
                true,
            )
            .unwrap();
            assert!(pinned.prefill_peer_hint.is_none());
        });

        let rendered = handle.render();
        assert!(
            rendered.contains(
                "vllm_router_peer_l1_hint_emitted_total{stage=\"prefill\",policy=\"kv_aware\",reason=\"kv_cost_shed\"} 1"
            ),
            "missing kv_cost_shed metric in:\n{rendered}"
        );
        assert!(
            rendered.contains(
                "vllm_router_prefix_home_decisions_total{stage=\"prefill\",outcome=\"pinned\"} 1"
            ),
            "missing prefill pinned metric in:\n{rendered}"
        );
    }

    #[test]
    fn select_decode_for_prefill_keeps_decode_in_prefill_cell_and_spills_on_overload() {
        use crate::policies::CellTopology;
        use std::collections::HashMap;

        struct MapLoads {
            loads: HashMap<PdEndpoint, usize>,
        }

        impl PdReadLoad for MapLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                StageLoad {
                    requests: self.loads.get(endpoint).copied().unwrap_or(0),
                    tokens: None,
                }
            }
        }

        let mut groups = HashMap::new();
        groups.insert(
            "cell0".to_owned(),
            vec!["http://p0:8000".to_owned(), "http://d0:8001".to_owned()],
        );
        groups.insert(
            "cell1".to_owned(),
            vec!["http://p1:8000".to_owned(), "http://d1:8001".to_owned()],
        );
        let topo = CellTopology::from_groups(&groups, false);
        let prefill_policy = crate::policies::CacheAwarePolicy::new()
            .with_prefix_home(4, 1)
            .with_cell_topology(Arc::new(topo.clone()));
        let decode_policy = LeastLoadPolicy::new();
        let decode = [worker("http://d0:8001"), worker("http://d1:8001")];
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };

        // 1. Local cell Decode d0 has load 1 vs remote d1 load 0 (within slack=1):
        // deferred decode selection stays inside Prefill's cell0.
        let mut within_slack = HashMap::new();
        within_slack.insert(PdEndpoint::for_worker(decode[0].as_ref()), 1);
        let (local_pick, _) = select_decode_for_prefill(
            &MapLoads {
                loads: within_slack,
            },
            &decode,
            &decode_policy,
            Some(&prefill_policy),
            Some(&topo),
            Some("http://p0:8000"),
            &context,
        )
        .unwrap();
        assert_eq!(local_pick.worker_index, 0);

        // 2. Local cell Decode d0 overloaded (load 5 > global_min 0 + slack 1):
        // spills over to remote cell1 Decode d1.
        let mut overloaded = HashMap::new();
        overloaded.insert(PdEndpoint::for_worker(decode[0].as_ref()), 5);
        let (spill_pick, _) = select_decode_for_prefill(
            &MapLoads { loads: overloaded },
            &decode,
            &decode_policy,
            Some(&prefill_policy),
            Some(&topo),
            Some("http://p0:8000"),
            &context,
        )
        .unwrap();
        assert_eq!(spill_pick.worker_index, 1);

        // 3. Local cell Decode d0 unhealthy: spills cleanly to d1.
        decode[0].set_healthy(false);
        let (unhealthy_spill, _) = select_decode_for_prefill(
            &MapLoads {
                loads: HashMap::new(),
            },
            &decode,
            &decode_policy,
            Some(&prefill_policy),
            Some(&topo),
            Some("http://p0:8000"),
            &context,
        )
        .unwrap();
        assert_eq!(unhealthy_spill.worker_index, 1);
    }

    #[test]
    fn select_pair_with_session_pins_prefill_and_rebinds_on_unhealthy() {
        use crate::policies::RoundRobinPolicy;
        use crate::session_affinity::SessionAffinity;

        struct EmptyLoads;
        impl PdReadLoad for EmptyLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }

            fn sample(&self, _stage: Stage, _endpoint: &PdEndpoint) -> StageLoad {
                StageLoad {
                    requests: 0,
                    tokens: None,
                }
            }
        }

        let prefill = [worker("http://sp0:8000"), worker("http://sp1:8000")];
        let decode = [worker("http://sd0:8001")];
        let prefill_policy = RoundRobinPolicy::new();
        let decode_policy = LeastLoadPolicy::new();
        let pin = SessionAffinity::hard(60);
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: None,
            legacy_policy_input: None,
            prefill_cache: None,
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/completions",
            probe: false,
        };

        // 1. First request binds session "s1" to p0.
        let first = select_pair_with_session(
            &EmptyLoads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            None,
            &context,
            true,
            Some((&pin, Some("s1"))),
        )
        .unwrap();
        assert_eq!(first.prefill.worker_index, 0);
        assert_eq!(first.prefill.affinity_outcome, Some("bind"));

        // 2. Second request for "s1" sticks to p0 instead of round-robining to p1.
        let second = select_pair_with_session(
            &EmptyLoads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            None,
            &context,
            true,
            Some((&pin, Some("s1"))),
        )
        .unwrap();
        assert_eq!(second.prefill.worker_index, 0);
        assert_eq!(second.prefill.affinity_outcome, Some("sticky_hit"));

        // 3. Mark p0 unhealthy -> "s1" cleanly rebinds to p1.
        prefill[0].set_healthy(false);
        let rebound = select_pair_with_session(
            &EmptyLoads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            None,
            &context,
            true,
            Some((&pin, Some("s1"))),
        )
        .unwrap();
        assert_eq!(rebound.prefill.worker_index, 1);
        assert_eq!(rebound.prefill.affinity_outcome, Some("rebind"));

        // 4. Disabled session affinity leaves affinity_outcome as None.
        prefill[0].set_healthy(true);
        let off = SessionAffinity::off();
        let unpinned = select_pair_with_session(
            &EmptyLoads,
            &prefill,
            &decode,
            &prefill_policy,
            &decode_policy,
            None,
            &context,
            true,
            Some((&off, Some("s1"))),
        )
        .unwrap();
        assert_eq!(unpinned.prefill.affinity_outcome, None);
    }

    #[test]
    fn token_weighted_cache_aware_sheds_heavy_prompt_and_emits_peer_l1_hint() {
        use crate::policies::{
            CacheAwareConfig, CacheAwarePolicy, RoundRobinPolicy, WorkerTokenInputs,
        };
        use std::collections::HashMap;

        struct FixedTokenLoads(HashMap<PdEndpoint, StageLoad>);
        impl PdReadLoad for FixedTokenLoads {
            fn active_endpoints(&self) -> impl Iterator<Item = (Stage, &PdEndpoint)> {
                std::iter::empty()
            }
            fn sample(&self, stage: Stage, endpoint: &PdEndpoint) -> StageLoad {
                if stage == Stage::Prefill {
                    self.0.get(endpoint).copied().unwrap_or(StageLoad {
                        requests: 0,
                        tokens: Some(0),
                    })
                } else {
                    StageLoad {
                        requests: 0,
                        tokens: Some(0),
                    }
                }
            }
        }

        let prefill: Vec<Arc<dyn Worker>> = vec![
            Arc::new(BasicWorker::new(
                "http://p0:8000".to_owned(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )),
            Arc::new(BasicWorker::new(
                "http://p1:8000".to_owned(),
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            )),
        ];
        let decode: Vec<Arc<dyn Worker>> = vec![Arc::new(BasicWorker::new(
            "http://d0:8000".to_owned(),
            WorkerType::Decode,
        ))];

        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.3,
            balance_abs_threshold: 12,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 0,
            max_tree_size: 10_000,
        })
        .with_prefix_home(16, 4)
        .with_prefill_load_token_unit(16_384);
        let decode_policy = RoundRobinPolicy::new();

        // Warm prefix on p0: both workers have 1 active request, p0 has 500k tokens (~30 units), p1 has 4k tokens (0 units).
        let prompt: Vec<u32> = (1..=32).collect();
        let mut inputs = WorkerTokenInputs::new();
        inputs.insert("http://p0:8000".to_owned(), Arc::from([prompt.clone()]));
        inputs.insert("http://p1:8000".to_owned(), Arc::from([prompt.clone()]));

        // Seed p0 in the radix tree by running once with empty loads on [p0].
        let seed_prepared = policy
            .prepare_cache_selection(&prefill[..1], &inputs, Some("m"), None, None)
            .unwrap();
        let _ = policy.select_prepared(&prefill[..1], Some(&seed_prepared), "prefill", true);

        let prepared = policy
            .prepare_cache_selection(&prefill, &inputs, Some("m"), None, None)
            .unwrap();

        let mut map = HashMap::new();
        map.insert(
            PdEndpoint::for_worker(prefill[0].as_ref()),
            StageLoad {
                requests: 1,
                tokens: Some(500_000),
            },
        );
        map.insert(
            PdEndpoint::for_worker(prefill[1].as_ref()),
            StageLoad {
                requests: 1,
                tokens: Some(4_000),
            },
        );
        let loads = FixedTokenLoads(map);
        let context = PdRequestContext {
            worker_pairs: None,
            prefill_inputs: None,
            model_id: Some("m"),
            legacy_policy_input: None,
            prefill_cache: Some(&prepared),
            decode_cache: None,
            headers: None,
            affinity_key: None,
            lora_name: None,
            cache_salt: None,
            prefill_pricing: None,
            decode_pricing: None,
            route: "/v1/chat/completions",
            probe: false,
        };

        // Effective loads: p0 = 1 + 500_000/16_384 = 31, p1 = 1 + 0 = 1 -> imbalanced (31-1 > 12 and 31 > 1.5)!
        // Must shed to p1 and emit X-Peer-L1-Hint pointing to warm owner p0.
        let decision = select_pair(
            &loads,
            &prefill,
            &decode,
            &policy,
            &decode_policy,
            &context,
            true,
        )
        .unwrap();
        assert_eq!(decision.prefill.worker_index, 1);
        assert_eq!(
            decision.prefill_peer_hint.as_deref(),
            Some("http://p0:8000")
        );
    }
}
