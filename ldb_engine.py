# pylint: disable=too-few-public-methods,duplicate-code
"""LiteDBX engine orchestration."""

import logging
from pathlib import Path
from typing import Any

import yaml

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
        (
            execution_trace,
            phase_durations,
            probe_snapshot,
            retrieved_results,
            retrieved_tables,
        ) = await self.workload.run_partial_evaluation(debug=debug)
        self._log_phase_durations(phase_durations)

        error_certificates = {}
        error_bounds = {}
        if certificate and retrieved_results:
            error_certificates_path = (
                Path(__file__).parent / ".data_ckpt" / "error_certificates.yaml"
            )
            error_certificates_log = self.load_error_certificates_log(
                path=error_certificates_path
            )
            scenario = self.workload.scenario
            first_fraction = self.dynamic_setting[0]
            query_key = f"[{', '.join(self.workload.queries)}]@{first_fraction}"
            error_certificates = error_certificates_log.get(scenario, {}).get(
                query_key, {}
            )
            if not error_certificates:
                error_certificates = (
                    await self.workload.estimate_error_certificates(
                        probe_snapshot=probe_snapshot,
                        final_retrieved_data=retrieved_results,
                        selection_ratio=0.7,
                    )
                )
                error_certificates_log.setdefault(scenario, {})[query_key] = (
                    error_certificates
                )
                with error_certificates_path.open(
                    "w", encoding="utf-8"
                ) as cache_file:
                    yaml.safe_dump(
                        error_certificates_log, cache_file, sort_keys=False
                    )
            logger.info(
                "Estimated error certificates for queries: %s",
                error_certificates,
            )

        if certificate and error_certificates:
            for q_name, B in error_certificates.items():
                error_bounds[q_name] = self.workload.compute_error_bound(
                    q_name=q_name,
                    stream_idx=0,
                    B=B,
                )
            avg_bound = sum(error_bounds.values()) / len(error_bounds)
            logger.info(
                "Computed error bounds for queries: %s",
                error_bounds,
            )
            logger.info(
                "Average error bound across queries: %.4f", avg_bound
            )

        (
            rerun,
            incremental_results,
        ) = await self.workload.run_incremental_evaluation(
            error_certificates=error_certificates
        )
        self.workload.report_results(execution_trace, incremental_results)

        # Unified answer layer (user order 2026-11-19): the engine owns
        # assemble + evaluate. Tables come from partial eval, updated to
        # the final accumulated retrieval state when inc eval ran
        # (rerun=True leaves the partial tables -- inc returned no valid
        # results); SemUCQ answers are assembled and scored once, at the
        # end, over that final state.
        retrieved_tables = self.workload.final_retrieved_tables(
            retrieved_tables=retrieved_tables,
            rerun=rerun,
            incremental_results=incremental_results,
        )
        ucq_results = self.workload.evaluate_ucqs(retrieved_tables)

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

        return self.workload.build_result_payload(
            execution_trace=execution_trace,
            phase_durations=phase_durations,
            incremental_results=incremental_results,
            retrieved_tables=retrieved_tables,
            ucq_results=ucq_results,
        )

    def load_error_certificates_log(
        self, path: Path
    ) -> dict[str, dict[str, dict[str, float]]]:
        """Load error certificates from the cache if available."""

        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists():
            with path.open(encoding="utf-8") as cache_file:
                return yaml.safe_load(cache_file) or {}
        return {}
