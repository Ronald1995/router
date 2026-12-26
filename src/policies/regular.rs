//! Placement for colocated workers. Input preparation and reservation
//! lifetimes stay with the caller, including across retries.
use super::{
    cache_aware_policy, get_healthy_worker_indices, kv_aware_ops, select_with_kv_observation,
    select_with_kv_observation_and_hint, AffinityKey, CompletionHistoryRequest, HistoryObservation,
    KvRequestTokens, LoadBalancingPolicy, ObservedKvSelection, QualifiedKvInput, RequestHeaders,
    SelectionIdentity,
};
use crate::core::Worker;
use crate::session_affinity::{AffinityOutcome, SessionAffinity, SessionCounts};
use std::borrow::Cow;
use std::sync::Arc;

pub(crate) struct SelectedWorker {
    pub worker: Arc<dyn Worker>,
    pub kv_receipt: Option<ObservedKvSelection>,
    pub history: Option<HistoryObservation>,
    pub peer_hint: Option<String>,
}

/// The transparent proxy can defer building the cache key until a plain pick.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LegacyText {
    Request,
    CacheKey,
}

pub(crate) struct RegularRequest<'a> {
    pub policy: &'a dyn LoadBalancingPolicy,
    pub history: Option<&'a CompletionHistoryRequest>,
    pub model_id: Option<&'a str>,
    pub tokens: KvRequestTokens<'a>,
    pub lora_name: Option<&'a str>,
    pub cache_salt: Option<&'a str>,
    pub affinity_key: Option<&'a AffinityKey>,
    pub cache_read_fallback: Option<&'static str>,
}

impl RegularRequest<'_> {
    fn input<'a>(&'a self, eligibility: Option<&'a [bool]>) -> QualifiedKvInput<'a> {
        QualifiedKvInput {
            tokens: self.tokens,
            eligibility,
            cache_read_fallback: self.cache_read_fallback,
        }
    }

    /// Program admission already chose the target. A missing KV receipt is
    /// not a reason to consult a pin or route to a different worker.
    pub fn bound(&self, worker: Arc<dyn Worker>, eligibility: Option<&[bool]>) -> SelectedWorker {
        let kv_receipt = kv_aware_ops(self.policy).and_then(|_| {
            select_with_kv_observation(
                self.policy,
                std::slice::from_ref(&worker),
                self.input(eligibility),
                self.lora_name,
                self.cache_salt,
                self.affinity_key,
                &[],
            )
        });
        SelectedWorker {
            worker,
            kv_receipt,
            history: None,
            peer_hint: None,
        }
    }

    pub fn select<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        eligibility: Option<&[bool]>,
        excluded: &[String],
        pin: Option<&SessionAffinity>,
        session_key: Option<&str>,
        legacy_input: impl FnOnce(LegacyText) -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<SelectedWorker> {
        if available.is_empty() {
            return None;
        }

        let (index, peer_hint) = if let Some(affinity) = pin {
            let mut pin_peer_hint = None;
            let (index, outcome) = affinity.route(
                session_key,
                available,
                excluded,
                self.policy.ranks_by_load(),
                |counts| {
                    let (idx, hint) = self.first_pick(available, excluded, counts, || {
                        legacy_input(LegacyText::Request)
                    })?;
                    pin_peer_hint = hint;
                    Some(idx)
                },
            )?;
            if outcome == AffinityOutcome::StickyHit {
                let worker = available.get(index)?;
                // A sticky hit skips policy selection. Record the prompt
                // on the pinned worker and account for that decision once.
                if let Some(cache) = cache_aware_policy(self.policy) {
                    cache.record_prompt(
                        worker,
                        self.tokens,
                        self.model_id,
                        self.lora_name,
                        self.cache_salt,
                    );
                }
                worker.record_processed_policy_decision(self.policy.name());
                pin_peer_hint = None;
            }
            (index, pin_peer_hint)
        } else if kv_aware_ops(self.policy).is_some() {
            // A retry exclusion must not rewrite a still-valid binding.
            let (receipt, prediction, history, trace, peer_hint) =
                select_with_kv_observation_and_hint(
                    self.policy,
                    available,
                    self.input(eligibility),
                    SelectionIdentity {
                        lora_name: self.lora_name,
                        cache_salt: self.cache_salt,
                        affinity_key: self.affinity_key,
                    },
                    excluded,
                    self.history,
                )?;
            return Some(SelectedWorker {
                worker: available.get(receipt.worker_index)?.clone(),
                kv_receipt: Some((receipt, prediction, trace)),
                history,
                peer_hint,
            });
        } else {
            self.pick_with_hint(available, || {
                legacy_input(if self.policy.needs_cache_routing_key() {
                    LegacyText::CacheKey
                } else {
                    LegacyText::Request
                })
            })?
        };
        Some(SelectedWorker {
            worker: available.get(index)?.clone(),
            kv_receipt: None,
            history: None,
            peer_hint,
        })
    }

    fn pick_with_hint<'a>(
        &self,
        workers: &[Arc<dyn Worker>],
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<(usize, Option<String>)> {
        if let Some(cache) = cache_aware_policy(self.policy) {
            cache.select_worker_with_inputs_and_hint(
                workers,
                self.tokens,
                self.model_id,
                self.lora_name,
                self.cache_salt,
                "regular",
            )
        } else {
            let (text, headers) = legacy_input();
            let idx = self
                .policy
                .select_worker_with_headers(workers, text.as_deref(), headers.as_ref())?;
            Some((idx, None))
        }
    }

    fn first_pick<'a>(
        &self,
        available: &[Arc<dyn Worker>],
        excluded: &[String],
        counts: Option<&SessionCounts>,
        legacy_input: impl FnOnce() -> (Option<Cow<'a, str>>, Option<RequestHeaders>),
    ) -> Option<(usize, Option<String>)> {
        // Once every healthy worker has failed this request, retry them all.
        let healthy = get_healthy_worker_indices(available);
        let every_healthy_failed = healthy
            .iter()
            .all(|&idx| excluded.iter().any(|item| item == available[idx].url()));
        let excluded = if every_healthy_failed { &[] } else { excluded };
        let allowed = |url: &str| !excluded.iter().any(|item| item == url);
        if let Some(counts) = counts.filter(|_| self.policy.ranks_by_load()) {
            let loads: Vec<_> = healthy
                .into_iter()
                .filter(|&idx| allowed(available[idx].url()))
                .map(|idx| (idx, counts.get(available[idx].as_ref())))
                .collect();
            return self
                .policy
                .select_by_loads(available, &loads)
                .map(|idx| (idx, None));
        }
        if excluded.is_empty() {
            return self.pick_with_hint(available, legacy_input);
        }
        let candidates: Vec<_> = available
            .iter()
            .enumerate()
            .filter(|(_, worker)| allowed(worker.url()))
            .map(|(idx, _)| idx)
            .collect();
        if candidates.is_empty() {
            return None;
        }
        let subset: Vec<_> = candidates
            .iter()
            .map(|&idx| Arc::clone(&available[idx]))
            .collect();
        let (chosen, hint) = self.pick_with_hint(&subset, legacy_input)?;
        candidates.get(chosen).copied().map(|idx| (idx, hint))
    }
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};
    use crate::policies::RoundRobinPolicy;

    #[test]
    fn plain_and_session_picks_request_only_their_own_legacy_text() {
        // The built-in cache-aware policy consumes tokens and bypasses legacy text.
        #[derive(Debug)]
        struct TextPolicy;
        impl LoadBalancingPolicy for TextPolicy {
            fn name(&self) -> &'static str {
                "text"
            }
            fn needs_cache_routing_key(&self) -> bool {
                true
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn select_worker_with_headers(
                &self,
                _: &[Arc<dyn Worker>],
                text: Option<&str>,
                _: Option<&RequestHeaders>,
            ) -> Option<usize> {
                match text? {
                    "cache" => Some(0),
                    "request" => Some(1),
                    _ => None,
                }
            }
        }
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let request = RegularRequest {
            history: None,
            policy: &TextPolicy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let pin = SessionAffinity::hard(60);
        let pick = |pin, key| {
            request
                .select(&workers, None, &[], pin, key, |kind| {
                    let text = match kind {
                        LegacyText::CacheKey => "cache",
                        LegacyText::Request => "request",
                    };
                    (Some(Cow::Borrowed(text)), None)
                })
                .unwrap()
                .worker
        };
        assert_eq!(pick(None, None).url(), workers[0].url());
        assert_eq!(pick(Some(&pin), None).url(), workers[1].url());
        assert_eq!(pick(Some(&pin), Some("turn")).url(), workers[1].url());
        let hit = request
            .select(&workers, None, &[], Some(&pin), Some("turn"), |_| {
                panic!("a sticky hit must not materialize either text")
            })
            .unwrap();
        assert_eq!(hit.worker.url(), workers[1].url());
    }

    #[test]
    fn bound_worker_and_retry_leave_the_session_pin_intact() {
        let workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://w{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let affinity = SessionAffinity::hard(60);
        let policy = RoundRobinPolicy::new();
        let request = RegularRequest {
            history: None,
            policy: &policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(None),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let pick = |excluded: &[String]| {
            request
                .select(
                    &workers,
                    None,
                    excluded,
                    Some(&affinity),
                    Some("turn"),
                    |_| (None, None),
                )
                .unwrap()
                .worker
        };

        let first = pick(&[]);
        assert_eq!(first.url(), workers[0].url());
        let bound = request.bound(workers[1].clone(), None);
        assert_eq!(bound.worker.url(), workers[1].url());
        assert!(bound.kv_receipt.is_none());
        assert_eq!(pick(&[first.url().to_owned()]).url(), workers[1].url());
        assert_eq!(pick(&[]).url(), first.url());
        assert_eq!(affinity.active_sessions(&*workers[0]), 1);
        assert_eq!(affinity.active_sessions(&*workers[1]), 0);
        assert_eq!(policy.select_worker(&workers, None), Some(0));
    }

    #[test]
    fn regular_selection_populates_peer_hint_for_cache_aware_and_kv_aware() {
        use crate::kv_index::source::test_support::{full_binding, warm_full};
        use crate::kv_index::{CacheKey, RoutableTarget};
        use crate::policies::{CacheAwareConfig, CacheAwarePolicy, KvAwarePolicy};

        // 1. CacheAwarePrefixHome overload shedding populates SelectedWorker.peer_hint.
        let workers: Vec<Arc<dyn Worker>> = (0..3)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://ca{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let cache_policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            cache_threshold: 0.9,
            balance_abs_threshold: 32,
            balance_rel_threshold: 4.0,
            eviction_interval_secs: 0,
            max_tree_size: 1000,
        })
        .with_prefix_home(4, 1);
        let prompt = [10u32, 20, 30, 40, 50, 60];
        let request = RegularRequest {
            history: None,
            policy: &cache_policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(Some(&prompt)),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let initial = request
            .select(&workers, None, &[], None, None, |_| (None, None))
            .unwrap();
        assert!(initial.peer_hint.is_none());
        let home_url = initial.worker.url().to_owned();
        let home_idx = workers.iter().position(|w| w.url() == home_url).unwrap();
        let busy_idx = (home_idx + 1) % workers.len();
        let idle_idx = (home_idx + 2) % workers.len();
        for _ in 0..3 {
            workers[home_idx].increment_load();
        }
        workers[busy_idx].increment_load();
        let shed_prompt = [10u32, 20, 30, 40, 99, 100];
        let shed_req = RegularRequest {
            tokens: KvRequestTokens::Shared(Some(&shed_prompt)),
            ..request
        };
        let shed = shed_req
            .select(&workers, None, &[], None, None, |_| (None, None))
            .unwrap();
        assert_eq!(shed.worker.url(), workers[idle_idx].url());
        assert_eq!(shed.peer_hint.as_deref(), Some(home_url.as_str()));

        // 2. KvAware congestion shedding populates SelectedWorker.peer_hint.
        let kv_workers: Vec<Arc<dyn Worker>> = (0..2)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://kv{i}:8000"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect();
        let kv_prompt: Vec<u32> = (1..=33).collect();
        let kv_policy = KvAwarePolicy::default();
        for (idx, w) in kv_workers.iter().enumerate() {
            let target = RoutableTarget {
                instance_id: Arc::from(w.base_url()),
                dp_rank: 0,
            };
            let binding = Arc::new(full_binding(target.clone(), 16));
            binding.begin_empty(0);
            if idx == 0 {
                warm_full(&binding, 0, &kv_prompt[..32]);
            }
            kv_policy.register_target_with_cache_identity(
                w.url(),
                target,
                CacheKey {
                    model: Arc::from("model"),
                    block_size: 16,
                },
                binding,
            );
        }
        // Overload warm worker 0 so cost favors cold worker 1.
        let slots = kv_policy.slot_manager().unwrap();
        slots.begin_prefill(&kv_policy.target_for_worker(kv_workers[0].as_ref()), 500);
        for _ in 0..4 {
            kv_workers[0].increment_load();
        }
        let kv_request = RegularRequest {
            history: None,
            policy: &kv_policy,
            model_id: None,
            tokens: KvRequestTokens::Shared(Some(&kv_prompt)),
            lora_name: None,
            cache_salt: None,
            affinity_key: None,
            cache_read_fallback: None,
        };
        let kv_selected = kv_request
            .select(&kv_workers, None, &[], None, None, |_| (None, None))
            .unwrap();
        assert_eq!(kv_selected.worker.url(), kv_workers[1].url());
        assert_eq!(kv_selected.peer_hint.as_deref(), Some(kv_workers[0].url()));
        if let Some((receipt, _, _)) = kv_selected.kv_receipt {
            if let Some(slot) = receipt.slot {
                slot.release();
            }
        }
    }
}
