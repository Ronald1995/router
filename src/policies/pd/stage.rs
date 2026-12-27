use super::types::{
    ObservedStageDecision, PdEndpoint, PdReadLoad, PdRequestContext, Stage, StageDecision,
};
use super::worker::with_sampled_load;
use crate::core::Worker;
use crate::kv_decision::{KvDecisionOutcome, KvDecisionReceipt, KvDecisionStage};
use crate::policies::{kv_aware_ops, LoadBalancingPolicy};
use std::sync::Arc;
use tracing::debug;

pub(super) fn select_stage(
    loads: &impl PdReadLoad,
    stage: Stage,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    indices: &[usize],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<ObservedStageDecision> {
    select_stage_with_hint(loads, stage, workers, endpoints, indices, policy, context)
        .map(|(decision, receipt, _)| (decision, receipt))
}

pub(super) fn select_stage_with_hint(
    loads: &impl PdReadLoad,
    stage: Stage,
    workers: &[Arc<dyn Worker>],
    endpoints: &[PdEndpoint],
    indices: &[usize],
    policy: &dyn LoadBalancingPolicy,
    context: &PdRequestContext<'_>,
) -> Option<(StageDecision, Option<KvDecisionReceipt>, Option<String>)> {
    let policy_input = context.legacy_policy_input;
    let kv_aware = kv_aware_ops(policy).is_some();
    let decision_started = (kv_aware && !context.probe).then(std::time::Instant::now);
    // Keep the caller slice order. Static pools pass registry registration
    // order, which is the --prefill / --decode order. Sorting by endpoint URL
    // made round-robin follow port text instead of that order.
    let samples: Vec<_> = indices
        .iter()
        .map(|&index| loads.sample(stage, &endpoints[index]))
        .collect();
    // The pool must compare like units, even if only one candidate has
    // unknown work. Sample once for both the fallback and token paths.
    let unknown_work = samples.iter().any(|sample| sample.tokens.is_none());
    let decode_tokens_known = stage == Stage::Decode && kv_aware && !unknown_work;
    let prefill_token_unit = if stage == Stage::Prefill && !unknown_work {
        policy
            .as_any()
            .downcast_ref::<crate::policies::CacheAwarePolicy>()
            .map(|cache| cache.prefill_load_token_unit())
            .unwrap_or(0)
    } else {
        0
    };
    let projected: Vec<_> = indices
        .iter()
        .zip(&samples)
        .map(|(&index, sample)| {
            let load = if decode_tokens_known {
                sample.tokens.unwrap_or_default() as usize
            } else if prefill_token_unit > 0 {
                let token_units = (sample.tokens.unwrap_or_default() / prefill_token_unit) as usize;
                sample.requests.saturating_add(token_units)
            } else {
                sample.requests
            };
            with_sampled_load(workers[index].clone(), load, context.probe)
        })
        .collect();
    let unknown_backlog = stage == Stage::Prefill && unknown_work;
    let mut prefill_fallback = "pool_estimate_unavailable";
    if let (Stage::Prefill, Some(kv), false) = (stage, kv_aware_ops(policy), unknown_backlog) {
        let inputs: Option<Vec<_>> = projected
            .iter()
            .map(|worker| {
                let input = context.prefill_inputs?.get(worker.base_url())?;
                Some((
                    input,
                    input.prompts.as_deref()?,
                    context.prefill_work(worker.url())?,
                ))
            })
            .collect();
        // Token costs and request counts have different units. If any
        // eligible P has unknown work, compare the whole pool by occupancy.
        if let Some(inputs) = inputs {
            let work: Vec<_> = inputs.iter().map(|(_, _, work)| work).collect();
            let costs: Vec<_> = samples
                .iter()
                .zip(&work)
                .map(|(sample, work)| {
                    sample
                        .tokens
                        .unwrap_or_default()
                        .saturating_add(work.new_prefill_tokens) as f64
                })
                .collect();
            let occupancy: Vec<_> = projected.iter().map(|worker| worker.load()).collect();
            let credited_per_candidate: Vec<u64> = inputs
                .iter()
                .zip(&work)
                .map(|((_, tokens, _), estimate)| {
                    tokens
                        .iter()
                        .map(|ids| ids.len() as u64)
                        .sum::<u64>()
                        .saturating_sub(estimate.new_prefill_tokens)
                })
                .collect();
            let max_credited = credited_per_candidate.iter().copied().max().unwrap_or(0);
            debug!(version = 1, stage = "prefill", endpoints = ?indices.iter()
                .map(|&index| &endpoints[index]).collect::<Vec<_>>(), ?costs, ?occupancy,
                remaining_work = ?work, "P/D token-cost candidates");
            // P follows actual token work across the full eligible pool;
            // decode session affinity must never filter or pin prefill.
            let costs_valid =
                costs.len() == occupancy.len() && costs.iter().all(|cost| cost.is_finite());
            let topology = kv.cell_topology();
            let filter_hint = |picked_url: &str, raw_hint: Option<String>| match topology {
                Some(topo) => topo.filter_peer_hint(picked_url, raw_hint),
                None => raw_hint.filter(|hint| !hint.is_empty() && hint != picked_url),
            };
            let selection = if !costs_valid {
                None
            } else if max_credited == 0 && kv.prefix_home_tokens() > 0 {
                let prefix_key = inputs
                    .iter()
                    .find_map(|(_, prompts, _)| prompts.iter().find(|ids| !ids.is_empty()))
                    .and_then(|ids| {
                        crate::policies::prefix_home_token_key(
                            ids,
                            kv.prefix_home_tokens(),
                            context.lora_name,
                            context.cache_salt,
                        )
                    });
                let all_positions: Vec<usize> = (0..projected.len()).collect();
                let home_with_cell = prefix_key.as_deref().and_then(|key| match topology {
                    Some(topo) => topo.two_level_prefix_home(&projected, &all_positions, key),
                    None => crate::policies::rendezvous_hrw_position(
                        projected.iter().map(|worker| worker.url()),
                        key,
                    )
                    .map(|pos| (pos, None)),
                });
                if let Some((home, cell_positions)) = home_with_cell {
                    let min_occupancy = occupancy.iter().copied().min().unwrap_or(0);
                    if occupancy[home] <= min_occupancy.saturating_add(kv.prefix_home_load_slack())
                    {
                        Some((home, None, Some("pinned"), None))
                    } else {
                        let intra_cell_pick = cell_positions.as_deref().and_then(|cell_pos| {
                            let cell_min = cell_pos.iter().map(|&i| occupancy[i]).min()?;
                            if cell_min <= min_occupancy.saturating_add(kv.prefix_home_load_slack())
                            {
                                let cell_costs: Vec<f64> =
                                    cell_pos.iter().map(|&i| costs[i]).collect();
                                let cell_occ: Vec<usize> =
                                    cell_pos.iter().map(|&i| occupancy[i]).collect();
                                kv.pick_prefill(&cell_costs, &cell_occ)
                                    .map(|offset| cell_pos[offset])
                            } else {
                                None
                            }
                        });
                        let spilled_cell = cell_positions.is_some() && intra_cell_pick.is_none();
                        let picked = match intra_cell_pick {
                            Some(pos) => Some(pos),
                            None => kv.pick_prefill(&costs, &occupancy),
                        };
                        picked.map(|picked| {
                            let raw_hint =
                                (picked != home).then(|| projected[home].url().to_owned());
                            let hint = filter_hint(projected[picked].url(), raw_hint);
                            let ph_outcome = if spilled_cell {
                                "cell_spillover"
                            } else {
                                "overload_shed"
                            };
                            let hint_reason = hint.is_some().then_some("prefix_home_overload");
                            (picked, hint, Some(ph_outcome), hint_reason)
                        })
                    }
                } else {
                    kv.pick_prefill(&costs, &occupancy)
                        .map(|picked| (picked, None, None, None))
                }
            } else {
                kv.pick_prefill(&costs, &occupancy).map(|picked| {
                    let raw_hint =
                        if max_credited > 0 && credited_per_candidate[picked] < max_credited {
                            let picked_cell = topology
                                .and_then(|topo| topo.cell_of(projected[picked].as_ref()));
                            (0..projected.len())
                                .filter(|&i| i != picked && credited_per_candidate[i] == max_credited)
                                .min_by(|&a, &b| {
                                    let a_remote = u8::from(
                                        picked_cell.is_some()
                                            && topology.and_then(|topo| {
                                                topo.cell_of(projected[a].as_ref())
                                            }) != picked_cell,
                                    );
                                    let b_remote = u8::from(
                                        picked_cell.is_some()
                                            && topology.and_then(|topo| {
                                                topo.cell_of(projected[b].as_ref())
                                            }) != picked_cell,
                                    );
                                    a_remote
                                        .cmp(&b_remote)
                                        .then_with(|| occupancy[a].cmp(&occupancy[b]))
                                        .then_with(|| projected[a].url().cmp(projected[b].url()))
                                })
                                .map(|owner| projected[owner].url().to_owned())
                        } else {
                            None
                        };
                    let hint = filter_hint(projected[picked].url(), raw_hint);
                    let hint_reason = hint.is_some().then_some("kv_cost_shed");
                    (picked, hint, None, hint_reason)
                })
            };
            if let Some((picked, prefill_peer_hint, prefix_home_outcome, hint_reason)) = selection {
                let (input, _, _) = &inputs[picked];
                let estimate = work[picked];
                let new_tokens = estimate.new_prefill_tokens;
                let credited_tokens = credited_per_candidate[picked];
                let outcome = if !estimate.placement_verified {
                    "unverified_identity"
                } else {
                    "prefix_cost"
                };
                if !context.probe {
                    crate::metrics::RouterMetrics::record_prefix_routing_decision(
                        "kv_aware", "prefill", outcome,
                    );
                    if let Some(ph_outcome) = prefix_home_outcome {
                        crate::metrics::RouterMetrics::record_prefix_home_decision(
                            "prefill", ph_outcome,
                        );
                    }
                    if let Some(reason) = hint_reason {
                        crate::metrics::RouterMetrics::record_peer_l1_hint_emitted(
                            "prefill", "kv_aware", reason,
                        );
                    }
                }
                projected[picked].record_policy_decision(policy.name());
                return Some((
                    StageDecision {
                        worker_index: indices[picked],
                        endpoint: endpoints[indices[picked]].clone(),
                        score: Some(costs[picked]),
                        new_prefill_tokens: Some(new_tokens),
                        credited_prefix_tokens: Some(credited_tokens),
                        fallback_reason: input
                            .fallback_reason
                            .or((!estimate.placement_verified).then_some("unverified_placement")),
                        affinity_outcome: None,
                        affinity: None,
                    },
                    decision_started.map(|started| {
                        KvDecisionReceipt::new(
                            KvDecisionStage::Prefill,
                            KvDecisionOutcome::from_reason(input.fallback_reason.unwrap_or(
                                if estimate.placement_verified && !estimate.lookup_available {
                                    "placement_unavailable"
                                } else {
                                    outcome
                                },
                            ))
                            .with_prefix_match(estimate.has_prefix),
                            indices[picked],
                            (estimate.placement_verified && estimate.lookup_available)
                                .then_some(credited_tokens),
                            Some(new_tokens),
                            started,
                        )
                    }),
                    prefill_peer_hint,
                ));
            }
            // pick_prefill refused the candidates (non-finite or misaligned
            // costs): degrade to policy selection, never fail the request.
            debug!(
                stage = "prefill",
                "pick_prefill refused candidates; using policy selection"
            );
            prefill_fallback = "invalid_prefill_costs";
        }
    }
    let mut decode_prices_used = false;
    let (picked, affinity_outcome, affinity_binding, peer_hint) = if stage == Stage::Decode
        && kv_aware
    {
        // Decode never queries placement or applies the P temperature:
        // deterministic minimum occupancy with rotating equal-load ties, and
        // the optional decode session binding on top.
        let kv = kv_aware_ops(policy)?;
        // `select_decode` itself discards a table that misses any eligible
        // candidate; this mirror exists so `decode_prices_used` reports what the
        // selector actually acted on.
        //
        // The table is keyed by `Worker::url()`, not `base_url()`: DP ranks of
        // one engine have independent KV caches, so rank `@0` must not consume
        // rank `@1`'s price.
        let decode_prices = if !decode_tokens_known {
            None
        } else {
            context.validated_decode_prices().filter(|prices| {
                projected
                    .iter()
                    .all(|worker| prices.tokens().contains_key(worker.url()))
            })
        };
        decode_prices_used = decode_prices.is_some();
        let pick = kv.select_decode_with_pool(
            &projected,
            context.affinity_key.as_ref(),
            context.lora_name,
            context.cache_salt,
            decode_prices.map(|prices| prices.tokens()),
            decode_prices.and_then(|prices| prices.decode_pool_credits()),
        )?;
        (
            pick.index,
            context.affinity_key.is_some().then_some(pick.outcome),
            pick.binding,
            None,
        )
    } else if stage == Stage::Prefill && kv_aware {
        // Unknown token work or refused costs use projected occupancy,
        // without session binding or a request-count affinity limit on P.
        // PD admission owns the candidate lifecycle and load snapshot here;
        // the colocated selector's registration filter can otherwise discard
        // fresh discovery workers before their background KV binding exists.
        let picked = projected
            .iter()
            .enumerate()
            .min_by_key(|(_, worker)| worker.load())
            .map(|(index, _)| index)?;
        (picked, None, None, None)
    } else if let Some(cache) = policy
        .as_any()
        .downcast_ref::<crate::policies::CacheAwarePolicy>()
    {
        let prepared = if stage == Stage::Prefill {
            context.prefill_cache
        } else {
            context.decode_cache
        };
        let (picked, peer_hint) = if stage == Stage::Prefill {
            cache.select_prepared_with_hint(&projected, prepared, "prefill", context.probe)?
        } else {
            (
                cache.select_prepared(&projected, prepared, "decode", context.probe)?,
                None,
            )
        };
        (picked, None, None, peer_hint)
    } else {
        let picked =
            policy.select_worker_with_headers(&projected, policy_input, context.headers)?;
        (picked, None, None, None)
    };
    let decision_outcome = if affinity_outcome == Some("sticky_hit") {
        "sticky_hit"
    } else if stage == Stage::Prefill {
        "load_fallback"
    } else {
        match (decode_tokens_known, decode_prices_used) {
            (true, true) => "context_tokens_marginal",
            (true, false) => "context_tokens",
            (false, _) => "occupancy_unknown_tokens",
        }
    };
    if kv_aware {
        let phase = if stage == Stage::Prefill {
            "prefill"
        } else {
            "decode"
        };
        // Recorded once, here, for every KV-aware decision: what a Decode
        // decision ranked by is part of the answer, not a debugging detail.
        // Health probes exercise selection without counting as user traffic.
        if !context.probe {
            crate::metrics::RouterMetrics::record_prefix_routing_decision(
                "kv_aware",
                phase,
                decision_outcome,
            );
        }
    }
    // A held binding reference must never leak on a late selection failure:
    // release it before any bail-out below.
    let Some((&worker_index, worker)) = indices.get(picked).zip(projected.get(picked)) else {
        if let Some(record) = &affinity_binding {
            record.release_ref();
        }
        return None;
    };
    if kv_aware {
        worker.record_policy_decision(policy.name());
    }
    let selected_input = if stage == Stage::Prefill {
        context
            .prefill_inputs
            .and_then(|inputs| inputs.get(worker.base_url()))
    } else {
        None
    };
    let selected_tokens = selected_input
        .and_then(|input| input.prompts.as_ref())
        .map(|prompts| prompts.iter().map(|ids| ids.len() as u64).sum());
    // Preserve the existing StageDecision/metric fallback vocabulary. Receipts
    // separately describe why a complete pool estimate could not be used.
    let fallback_reason = if stage == Stage::Prefill && kv_aware {
        Some(if unknown_backlog {
            "unknown_prefill_backlog"
        } else {
            projected
                .iter()
                .find_map(|worker| {
                    context
                        .prefill_inputs
                        .and_then(|inputs| inputs.get(worker.base_url()))
                        .and_then(|input| input.fallback_reason)
                })
                .unwrap_or("unverified_effective_tokens")
        })
    } else {
        None
    };
    let receipt_fallback = if stage == Stage::Prefill && kv_aware {
        Some(if unknown_backlog {
            "unknown_prefill_backlog"
        } else {
            prefill_fallback
        })
    } else {
        None
    };
    Some((
        StageDecision {
            fallback_reason,
            credited_prefix_tokens: selected_tokens.map(|_| 0),
            worker_index,
            endpoint: endpoints[worker_index].clone(),
            // Unknown P token work falls back to occupancy; Decode records the
            // occupancy plus the same marginal context the selector compared.
            score: kv_aware.then_some(match stage {
                Stage::Prefill => worker.load() as f64,
                Stage::Decode => {
                    let additional = if decode_prices_used {
                        context
                            .validated_decode_prices()
                            .and_then(|prices| prices.tokens().get(worker.url()))
                            .copied()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    (worker.load() as u64).saturating_add(additional) as f64
                }
            }),
            new_prefill_tokens: selected_tokens,
            affinity_outcome,
            affinity: affinity_binding,
        },
        decision_started.map(|started| {
            KvDecisionReceipt::new(
                if stage == Stage::Prefill {
                    KvDecisionStage::Prefill
                } else {
                    KvDecisionStage::Decode
                },
                KvDecisionOutcome::from_reason(receipt_fallback.unwrap_or(decision_outcome)),
                worker_index,
                None,
                selected_tokens,
                started,
            )
        }),
        peer_hint,
    ))
}
