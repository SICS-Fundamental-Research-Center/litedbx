"""Data stream container for LiteDBX data managers."""

import logging
import random

from .ldb_data import LdbData

logger = logging.getLogger(__name__)


class DataStream(list[LdbData]):
    """
    Ordered stream of raw LiteDBX input data batches.
    
    Basic schema: [ LdbData, ...<streams> ]
    """

    def init(
        self,
        complete_dataset: LdbData,
        dynamic_steps: list[float],
        seed: int,
        order: list[int] | None = None,
    ) -> None:
        """Initialize stream partitions from a complete dataset."""
        if len(self) > 0:
            raise RuntimeError("Data stream has already been initialized.")

        logger.info("Start data stream construction.")
        partitions = self._build(complete_dataset, dynamic_steps, seed, order)
        self.extend(partitions)
        logger.info("Data stream construction completed.")

    @staticmethod
    def _build(
        complete_dataset: LdbData,
        dynamic_steps: list[float],
        seed: int,
        order: list[int] | None = None,
    ) -> list[LdbData]:
        """Build data stream partitions without mutating this container."""
        total_rows = len(complete_dataset.df)
        indices = list(range(total_rows))
        if order is None:
            random.Random(seed).shuffle(indices)
        else:
            # External experiment scripts can supply a stratified or paired
            # row order. Never reshuffle it across thresholds or checkpoints.
            if sorted(order) != indices or any(
                type(i) is not int for i in order
            ):
                raise ValueError("Expected a permutation of all row positions")
            indices = order

        steps = [0] + dynamic_steps
        data_ladder = [int(total_rows * step) for step in steps]

        for i in range(1, len(data_ladder)):
            if data_ladder[i] <= data_ladder[i - 1]:
                data_ladder[i] = data_ladder[i - 1] + 1
        if data_ladder[-1] > total_rows:
            raise ValueError(
                f"Dynamic steps {dynamic_steps} exceed total rows {total_rows}."
            )

        data_stream = []
        for i in range(1, len(data_ladder)):
            selected_indices = indices[data_ladder[i - 1] : data_ladder[i]]
            df = (
                complete_dataset.df.iloc[selected_indices]
                .copy()
                .reset_index(drop=True)
            )
            data_stream.append(LdbData(df=df, config=complete_dataset.config))

        logger.info(
            "Built %s data stream partitions from %s rows.",
            len(data_stream),
            total_rows,
        )
        return data_stream
