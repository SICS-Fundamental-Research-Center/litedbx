# pylint: disable=too-few-public-methods,duplicate-code
"""LiteDBX engine orchestration."""

import logging
from typing import Any

from workloads.core.dynamic import initial_query_evidence, static_calibration
from workloads.ldb_workload import LdbWorkload

logger = logging.getLogger(__name__)


class LdbEngine:
    """Coordinate evaluation for one workload."""

    def __init__(self, workload: LdbWorkload) -> None:
        """Initialize the engine with a workload instance."""
        self.workload = workload
        self.dynamic_setting = workload.dynamic_setting

    def _log_launch(self) -> None:
        """Log the initial workload execution context."""
        logger.info(
            "Launching LiteDBX Engine for queries: %s in scenario: %s "
            "with dynamic setting: %s.",
            list(self.workload.queries.keys()),
            self.workload.scenario,
            self.dynamic_setting,
        )
        logger.info(
            "Start PEval with %s%%-data partition.",
            self.dynamic_setting[0] * 100,
        )

    @staticmethod
    def _log_phase_durations(durations: dict[str, Any]) -> None:
        """Log measured phase durations."""
        phases = [
            "preprocessing",
            "coreset_feature_space",
            "coreset_annotation",
            "coreset_sync",
            "feature_dedup",
            "coreset_expand",
            "coreset_total",
            "query_trim",
            "query_rewrite",
            "query_total",
        ]
        for phase in phases:
            if phase not in durations:
                logger.warning("Duration for phase '%s' is missing.", phase)
                continue
            logger.info(
                "Duration for phase '%s': %.2f seconds",
                phase,
                durations[phase],
            )
        # serving-swap accounting keys (auto_swap): net/overlap/probe
        for key in sorted(durations):
            if key in phases or not isinstance(durations[key], (int, float)):
                continue
            if "swap" in key or "net_s" in key or "probe" in key:
                logger.info(
                    "Duration for %s: %.2f seconds", key, durations[key]
                )

    async def execute(
        self,
        debug: bool = False,
        certificate: bool = False
    ) -> dict[str, Any]:
        """Run the workload and return all engine result payloads."""
        self._log_launch()
        # An evolving workload needs a certificate for its initial snapshot,
        # even if the caller did not request static calibration output.
        # A static workload certifies only on request; without the flag its
        # build is the plain b_lab build.
        certificate = certificate or len(self.dynamic_setting) > 1
        if certificate and not (
            self.workload.enable_hitl
            and self.workload.enable_rewrite
            and self.workload.enable_enrich
        ):
            raise ValueError(
                "Certification needs supervision and rewriting with enrichment."
            )
        (
            execution_trace,
            phase_durations,
            probe_snapshot,
            retrieved_results,
            retrieved_tables,
        ) = await self.workload.run_partial_evaluation(
            debug=debug, certificate=certificate
        )
        self._log_phase_durations(phase_durations)

        error_certificates = {}
        error_bounds = {}
        query_certificates = {}
        if certificate and not retrieved_results:
            raise ValueError("No query results to certify")
        if certificate:
            # A bound belongs to this exact fitted rule, split and scope.
            # A scenario/query cache cannot establish that identity.
            error_certificates = (
                await self.workload.estimate_error_certificates(
                    probe_snapshot=probe_snapshot,
                    final_retrieved_data=retrieved_results,
                    selection_ratio=0.7,
                )
            )
            logger.info(
                "Estimated error certificates for queries: %s",
                error_certificates,
            )
            for q_name, B in error_certificates.items():
                error_bounds[q_name] = self.workload.compute_error_bound(
                    q_name=q_name,
                    stream_idx=0,
                    B=B,
                )
            best = execution_trace[len(execution_trace) - 1]
            query_certificates = initial_query_evidence(
                self.workload.data_manager,
                self.workload.ucqs,
                best["trans_eval"],
                error_certificates,
            )
            static_calibration(
                query_certificates,
                self.workload,
                probe_snapshot.calibration,
                retrieved_tables,
            )
            logger.info("Static query certificates: %s", query_certificates)
            avg_bound = sum(
                info["psi"] for info in query_certificates.values()
            ) / len(query_certificates)
            logger.info(
                "Computed error bounds for queries: %s",
                error_bounds,
            )
            logger.info(
                "Mean certified F1 bound across queries: %.4f", avg_bound
            )

        (
            rerun,
            incremental_results,
        ) = await self.workload.run_incremental_evaluation(
            error_certificates=error_certificates
        )
        self.workload.report_results(execution_trace, incremental_results)

        # Score after all maintenance decisions. Never use future labels
        # for a partial answer, or feed answer metrics back into refresh.
        initial_tables = retrieved_tables
        retrieved_tables = self.workload.final_retrieved_tables(
            retrieved_tables=retrieved_tables,
            rerun=rerun,
            incremental_results=incremental_results,
        )
        ucq_results = self.workload.evaluate_ucqs(retrieved_tables)
        if incremental_results:
            initial = self.workload.evaluate_ucqs(initial_tables, step=0)
            for name, item in initial.items():
                incremental_results[0]["initial"][name]["answer_f1"] = item[
                    "metrics"
                ].get("f1")
            for index, event in enumerate(incremental_results, start=1):
                for phase, key in (
                    ("post_refresh", "trans_eval"),
                    ("pre_refresh", "pre_refresh_eval"),
                ):
                    if (
                        phase == "pre_refresh"
                        and not event["refreshed_queries"]
                    ):
                        continue  # Both keys refer to the same frozen metrics.
                    answers = ucq_results
                    if (
                        index != len(incremental_results)
                        or phase == "pre_refresh"
                    ):
                        tables = {
                            b: result[key]["retrieved_frame"]
                            for b, result in event["eval_results"].items()
                        }
                        answers = self.workload.evaluate_ucqs(
                            tables, step=index
                        )
                    for name, item in answers.items():
                        event[phase][name]["answer_f1"] = item["metrics"].get(
                            "f1"
                        )

                logger.info(
                    "Step %s refreshed %s, pre %s, post %s",
                    index, event["refreshed_queries"],
                    event["pre_refresh"], event["post_refresh"],
                )

        # Report the basic info for the first step.
        for q_name in self.workload.queries:
            best_trace = execution_trace[len(execution_trace) - 1]
            trans_eval_results = best_trace["trans_eval"][q_name]
            logger.info(
                "Query: %s, F1-score: %s, 0-1-Error Err: %s",
                q_name,
                trans_eval_results["f1"],
                trans_eval_results["Err"],
            )
            if error_certificates:
                logger.info(
                    "Query: %s, Error certificate B: %s",
                    q_name,
                    error_certificates[q_name],
                )
            if error_bounds:
                logger.info(
                    "Query: %s, Error bound: %s",
                    q_name,
                    error_bounds[q_name],
                )

        for name, res in ucq_results.items():
            metrics = res["metrics"]
            logger.info(
                "SemUCQ: %s, answer kind: %s, quality: %s",
                name,
                metrics.get("kind"),
                metrics.get("f1", metrics.get("quality")),
            )

        payload = self.workload.build_result_payload(
            execution_trace=execution_trace,
            phase_durations=phase_durations,
            incremental_results=incremental_results,
            retrieved_tables=retrieved_tables,
            ucq_results=ucq_results,
        )
        if certificate:
            payload["query_certificates"] = query_certificates
            payload["error_certificates"] = error_certificates
            payload["error_bounds"] = error_bounds
            payload["certificate_details"] = self.workload.certificate_details
        return payload
