"""Refit rewrites on a growing prefix with unchanged attributes."""

import copy
import logging
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_structure.annotation_sampling import (
    AnnotationSelection,
    AnnotationStratumSample,
)
from data_structure.coreset import CoresetStore, update_sigma_after_labeling
from data_structure.ldb_data import LdbData
from data_structure.sigma_satisfied_data import SigmaSatisfiedData, _row_keys
from workloads.ldb_workload import LiteDBXRuntimeSnapshot
from workloads.utils import apply_rules, encode_features

logger = logging.getLogger(__name__)


@dataclass
class _Scope:
    frame: pd.DataFrame
    labels: pd.Series
    streams: np.ndarray
    observed: int



def _reuse_initial_labels(workload) -> bool:
    """Refresh without new labels (12-25 caliber, user + collaborator): every branch gets its b_lab
    labels at the initial build and no update adds labels.  The check set is then the initial
    validation draw (rows n..b_lab of the scope, already labelled), so the refresh re-fits on the
    same labelled rows and ``new_labels`` is 0.  Config ``refresh_labels`` in {reuse, none, 0} or
    env LDB_REFRESH_LABELS=reuse; the default keeps drawing a fresh validation set."""
    mode = str(workload.config.get("refresh_labels", os.environ.get("LDB_REFRESH_LABELS", "draw"))).lower()
    return mode in ("reuse", "none", "0")

def _refresh_label_budget(workload) -> int:
    """Total per-branch label budget the refresh may use (user 2026-12-27, E9 batch release).

    Config ``b_lab_refresh`` (default = ``b_lab``).  The refresh trains on the first
    ``7 * budget // 10`` observed rows and draws the rest as its validation set, so an
    initial build of 14 labels with ``b_lab_refresh = 20`` trains on all 14 and draws 6
    new validation labels (20 in total, the same supervision as a full rebuild)."""
    return int(workload.config.get("b_lab_refresh", workload.b_lab) or workload.b_lab)


def _champion_gate_enabled(workload) -> bool:
    """Refresh champion gate (user 2026-12-27, E9): publish a refreshed rule only when it
    makes strictly fewer errors than the incumbent on the released labelled rows (T + V).
    Config ``refresh_champion_gate`` or env LDB_CHAMPION_GATE=1."""
    flag = workload.config.get("refresh_champion_gate")
    if flag is None:
        flag = os.environ.get("LDB_CHAMPION_GATE", "0") == "1"
    return bool(flag)


def _rule_labels_on_scope(qe, ldb_data, rule, eligible_base_features):
    """Apply one deployed rewrite the way ``_evaluate_prefix`` does under reuse
    (select -> encode -> apply_rules); returns a 0/1 Series aligned with the frame."""
    features = qe._select_candidate_features(
        ldb_data, rule["active_external_features"], rule["candidate"], eligible_base_features
    )
    frame = encode_features(features, rule.get("category_maps"))
    return apply_rules(rule["ucq"], frame) if len(frame) else pd.Series(dtype=int)


def _scope(manager, branch, step):
    """Restore earlier annotations, excluding propagated coreset examples."""
    old = manager.coresets[branch]
    count = old["observed_size"]
    records = [r[branch] for r in manager.sigma_satisfied_data[: step + 1]]
    frames = [old["ldb_data"].df.iloc[:count]]
    labels = [old["labels"].iloc[:count]]
    streams = [old.get("observed_streams", np.zeros(count, dtype=int))]
    for i, record in enumerate(records):
        data = record["ldb_data"].df
        if len(data):
            frames.append(data)
            labels.append(record["labels"])
            streams.append(np.full(len(data), i))
    if sum(map(len, frames)) != sum(r["candidate_size"] for r in records):
        raise ValueError(f"Cannot reconstruct candidate scope for {branch}")
    return _Scope(
        pd.concat(frames, ignore_index=True),
        pd.concat(labels, ignore_index=True).astype(bool),
        np.concatenate(streams),
        count,
    )


async def _fit(workload, scopes, annotations, suffix):
    """Run the existing coreset and rewrite pipeline on a private prefix."""
    manager = copy.copy(workload.data_manager)
    manager.queries = {b: workload.queries[b] for b in scopes}
    manager.rewrite_rules = {}
    manager.coresets = CoresetStore()
    manager.sigma_satisfied_data = SigmaSatisfiedData([{}])
    for b, scope in scopes.items():
        data = LdbData(df=scope.frame, config=manager.complete_dataset.config)
        record = SigmaSatisfiedData.new_record(data)
        record["labels"] = scope.labels
        record["candidate_size"] = len(scope.frame)
        manager.sigma_satisfied_data[0][b] = record
    await manager.init_coreset(
        annotation_selections=annotations,
        use_hitl=True,
        enable_cache=False,
    )
    pipeline, maintainer, execution = workload._build_runtime_components(
        manager, False
    )
    execution.queries = manager.queries
    execution.matrix_name_suffix = suffix
    if workload.enable_coreset_expansion:
        maintainer.expand_coresets(inc_round=0)
    retrieved, _, _ = await execution.execute_queries(
        enable_rewrite=True, enable_enrich=True
    )
    return (
        LiteDBXRuntimeSnapshot(
            manager, annotations, pipeline, maintainer, execution
        ),
        retrieved,
    )


def _partition(manager, b, step, scope, selected):
    """Return the new direct-answer buckets in the original stream layout."""
    records = SigmaSatisfiedData()
    for i in range(step + 1):
        original = manager.sigma_satisfied_data[i][b]
        record = dict(original)
        records.append({b: record})
        data = scope.frame.loc[scope.streams == i]
        labels = scope.labels.loc[data.index]
        # update_sigma_after_labeling appends the annotated negatives
        # after prefilter discards. Preserve only those original discards.
        observed = int((scope.streams[: scope.observed] == i).sum())
        negatives = observed - len(original["selected_data"])
        keep = len(original["discarded_data"]) - negatives
        if keep != original.get("prefilter_discards", keep):
            raise ValueError(
                f"Prefilter discard count changed in {b}, stream {i}"
            )
        if negatives < 0 or keep < 0 or len(data) != record["candidate_size"]:
            raise ValueError(
                f"Invalid annotation accounting in {b}, stream {i}"
            )
        for key in ("discarded_data", "discarded_labels"):
            record[key] = original[key].iloc[:keep].copy()
        record["prefilter_discards"] = keep
        for key in ("selected_data", "selected_labels"):
            record[key] = original[key].iloc[:0].copy()
        record["ldb_data"] = copy.copy(original["ldb_data"])
        record["propagated_labels"] = None
        direct = selected[scope.streams[selected] == i]
        update_sigma_after_labeling(
            records, b, i, data, labels, direct, data.index.difference(direct)
        )
    return records


async def refresh_rewrites(workload, step, targets):
    """Freeze all T-only probes, sample V, refit on O, then publish together."""
    if not workload.enable_hitl:
        raise ValueError("Refresh certification requires human supervision")
    manager = workload.data_manager
    scopes = {
        b: _scope(manager, b, step) for b in workload.queries if b in targets
    }
    # The observed prefix holds T followed by the preceding validation draw.
    # Old V is eligible again, including cached labels that can be reused.
    training = {}
    for b, scope in scopes.items():
        n = min(scope.observed, 7 * _refresh_label_budget(workload) // 10)
        if n < 1:
            raise ValueError(f"No usable training split for refresh of {b}")
        training[b] = AnnotationSelection(pd.RangeIndex(n), "uniform")
    probe, auxiliary = await _fit(workload, scopes, training, f"_probe_{step}")
    selections = {}
    for index, b in enumerate(workload.queries):
        if b not in scopes:
            continue
        train = training[b].indices
        n = len(train)
        scope = scopes[b]
        total = len(scope.frame)
        rng = np.random.default_rng([workload.random_seed, 0xE7, step, index])
        if _reuse_initial_labels(workload):
            # rows n..b_lab of the initial build only; a scope that grew past the
            # observed prefix (Sigma smaller than b_lab) contributes no new row
            draw = np.arange(n, min(_refresh_label_budget(workload), scope.observed))
        else:
            draw = (
                rng.choice(
                    total - n, size=min(_refresh_label_budget(workload), total) - n, replace=False
                )
                + n
            )
        check = pd.Index(draw)
        indices = train.append(check)
        # The native coreset stores a selectivity estimate only for the
        # two-stratum design. Preserve the census-T and sampled complement
        # used by _freeze_and_verify without changing uniform branches.
        if (
            len(check)
            and manager.coresets[b]["estimated_selectivity"] is not None
        ):
            selections[b] = AnnotationSelection(
                indices,
                "stratified_random",
                (
                    AnnotationStratumSample(n, train, train[:0]),
                    AnnotationStratumSample(total - n, check[:0], check),
                ),
            )
        else:
            selections[b] = AnnotationSelection(indices, "uniform")
        keys = scope.frame[workload.queries[b].selected]
        shared = int(keys.duplicated(keep=False).sum())
        if shared:
            # Duplicate keys are allowed, as in the initial build since the LIMIT
            # removal (2026-12-20): the certificate counts rows, the deployed set
            # counts keys, and rows sharing a key share the prediction ``key in frozen``.
            logger.info(
                "Query %s: %d rows in the refresh scope share certificate keys",
                b, shared,
            )
        # The probe answers every T row directly from its known label.
        probe.calibration[b] = {
            "frozen": auxiliary[b],
            "e_init": 0,
            "x": sum(
                (key in auxiliary[b]) != bool(label)
                for key, label in zip(
                    keys.loc[draw].itertuples(index=False, name=None),
                    scope.labels.loc[draw],
                    strict=True,
                )
            ),
            "M": total - n,
            "h": len(draw),
        }
    fitted, deployed = await _fit(
        workload, scopes, selections, f"_refresh_{step}"
    )
    # Champion gate (user 2026-12-27): keep the incumbent rule unless the refreshed rule is
    # strictly better on the released labelled rows (T + V).  Both rules are applied exactly as
    # _evaluate_prefix applies them under reuse, so the comparison matches the downstream
    # evaluation.  The released labels / coreset state are kept either way; only the deployed
    # rule (and the key set the certificate is recomputed on) may stay the incumbent's.
    gate_log: dict = {}
    if _champion_gate_enabled(workload):
        qe = workload._query_execution
        final_dm = fitted.data_manager
        for b, scope in scopes.items():
            if not workload.queries[b].Ps:
                continue
            old_rule = manager.rewrite_rules[b]
            new_rule = final_dm.rewrite_rules[b]
            eligible = manager.relevant_base_features.get(b)
            # Evaluate both rules on the full scope frame (same construction as _fit).  The fitted
            # manager's sigma record has had its labelled rows moved into the coreset by init_coreset,
            # so it is shorter than scope.frame and must not be used for row-aligned labels/keys.
            eval_data = LdbData(df=scope.frame, config=final_dm.complete_dataset.config)
            old_labels = _rule_labels_on_scope(qe, eval_data, old_rule, eligible).to_numpy().astype(bool)
            new_labels = _rule_labels_on_scope(qe, eval_data, new_rule, eligible).to_numpy().astype(bool)
            if len(old_labels) != len(scope.frame) or len(new_labels) != len(scope.frame):
                raise ValueError(
                    f"Champion gate rule labels for {b} are not aligned with the scope frame"
                )
            sel = np.asarray(selections[b].indices)
            y = scope.labels.iloc[sel].to_numpy().astype(bool)
            old_err = int((old_labels[sel] != y).sum())
            new_err = int((new_labels[sel] != y).sum())
            keep_old = not (new_err < old_err)
            gate_log[b] = {"kept": "old" if keep_old else "new", "old_err": old_err,
                           "new_err": new_err, "n_released": int(len(sel))}
            if keep_old:
                final_dm.rewrite_rules[b] = old_rule
                # Same key set _evaluate_prefix -> eval_query_quality produces for the published rule: the
                # rule's hits on the rows that remain in the stream records (the released/annotated rows
                # move to the coreset) plus the annotated positives, which bypass retrieval and are
                # returned directly (sigma_satisfied_data._stream_quality_sets).  Keys via _row_keys.
                sel_idx = np.asarray(selections[b].indices, dtype=int)
                released = np.zeros(len(scope.frame), dtype=bool)
                released[sel_idx] = True
                released_pos = np.zeros(len(scope.frame), dtype=bool)
                released_pos[sel_idx[scope.labels.iloc[sel_idx].to_numpy().astype(bool)]] = True
                deployed[b] = _row_keys(
                    scope.frame.iloc[(old_labels & ~released) | released_pos],
                    list(workload.queries[b].selected),
                )
            logger.info("Champion gate %s: kept %s (old_err %d / new_err %d on %d released rows)",
                        b, gate_log[b]["kept"], old_err, new_err, int(len(sel)))
            print(f"[CHAMPION-GATE] {b}: kept {gate_log[b]['kept']} old_err={old_err} new_err={new_err} "
                  f"released={int(len(sel))} old_pos={int(old_labels.sum())} new_pos={int(new_labels.sum())}", flush=True)
    # Keep the initial report separate from the current recertification.
    reporter = copy.copy(workload)
    await reporter.estimate_error_certificates(probe, deployed)
    final = fitted.data_manager
    partitions = {}
    for b, scope in scopes.items():
        # A previous validation label stays cached even after it leaves O.
        keys = scope.frame[workload.queries[b].selected]
        known = manager.coresets[b].get("known_keys")
        if known is None:
            known = set(
                keys.iloc[: scope.observed].itertuples(index=False, name=None)
            )
        selected = selections[b].indices
        released = set(keys.loc[selected].itertuples(index=False, name=None))
        reporter.certificate_details[b].update(
            refresh_level=("rewrite_kept_old" if gate_log.get(b, {}).get("kept") == "old" else "rewrite"),
            champion_gate=(gate_log[b]["kept"] if b in gate_log else None),
            champion_gate_detail=gate_log.get(b),
            certified_keys=deployed[b],
            new_labels=len(released - known),
            affected_tuples=len(scope.frame),
        )
        final.coresets[b]["known_keys"] = known | released
        final.coresets[b]["observed_streams"] = scope.streams[selected]
        partitions[b] = _partition(manager, b, step, scope, selected)

    for b, records in partitions.items():
        for i, batch in enumerate(records):
            manager.sigma_satisfied_data[i][b] = batch[b]
        manager.coresets[b] = final.coresets[b]
        manager.rewrite_rules[b] = final.rewrite_rules[b]
    return reporter.certificate_details
