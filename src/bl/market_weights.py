import numpy as np
import pandas as pd

from src.utils.checks import require_columns


def prepare_bl_market_inputs(
    df_final_score: pd.DataFrame,
    top_n: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare Black-Litterman market-cap-based inputs from the final score table.

    Parameters
    ----------
    df_final_score : pd.DataFrame
        Final composite score dataframe from earlier notebook cells.
    top_n : int
        Number of top-ranked securities to keep.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Placeholder return to be filled from Cell 14 logic.
    """
    raise NotImplementedError("Implement from notebook Cell 14")