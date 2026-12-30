"""pandas helpers shared by the pandas engine's operators."""

from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


def _with_arrow_chunks(df: pd.DataFrame) -> pd.DataFrame:
    """Give every chunkless Arrow-backed column of an empty frame its one empty chunk."""
    fixed = df
    for name in df.columns:
        column = df[name]
        pa_array = getattr(column.array, "_pa_array", None)
        if pa_array is not None and pa_array.num_chunks == 0:
            if fixed is df:
                fixed = df.copy()
            fixed[name] = column.astype(object).astype(column.dtype)
    return fixed


def merge_frames(left: pd.DataFrame, right: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """``pd.merge`` that also works when both operands are empty on pandas 3.

    Casting an empty Arrow-backed column (``astype`` on the empty result of a filter,
    of a data load...) leaves it without any chunk. When such a column is one of
    several keys of an outer merge and both operands are empty, pandas 3 concatenates
    the key chunks of both sides (``pa.chunked_array(lk.chunks + rk.chunks)``) and
    pyarrow refuses an empty list with no type: "cannot construct ChunkedArray from
    empty vector and omitted type". pandas 2 factorizes those keys another way.
    Rebuilding the chunkless columns of two empty operands restores the single empty
    chunk pyarrow needs; nothing else changes.
    """
    if len(left) == 0 and len(right) == 0:
        left = _with_arrow_chunks(left)
        right = _with_arrow_chunks(right)
    return pd.merge(left, right, **kwargs)


def concat_frames(frames: Iterable[Optional[pd.DataFrame]], **kwargs: Any) -> pd.DataFrame:
    """``pd.concat`` of frames, each column in the type it has in the frames where it has values.

    The type of a column of the result does not depend on the frames where the column is
    empty or only has nulls: pandas 2 leaves them out of it with a FutureWarning, and pandas
    3 takes them into account, so that a column of nulls of type object turns a typed column
    into an object one. Such columns take the type of the column where it has values, which
    gives the result of pandas 2 on every version, with no warning. A type that cannot hold
    nulls, such as the NumPy int64, is not given to them. A ``None`` frame is left out, as
    ``pd.concat`` does.
    """
    present: List[pd.DataFrame] = [frame for frame in frames if frame is not None]
    filled = [frame.notna().any().to_numpy() for frame in present]
    dtypes: Dict[Any, Any] = {}
    for frame, has_values in zip(present, filled):
        for name in frame.columns[has_values]:
            dtypes.setdefault(name, frame[name].dtype)
    for i, (frame, has_values) in enumerate(zip(present, filled)):
        nulls = [
            name
            for name in frame.columns[~has_values]
            if name in dtypes
            and frame[name].dtype != dtypes[name]
            and not (isinstance(dtypes[name], np.dtype) and dtypes[name].kind in "iub")
        ]
        if nulls:
            present[i] = frame = frame.copy()
            for name in nulls:
                frame[name] = pd.Series(index=frame.index, dtype=dtypes[name])
    return pd.concat(present, **kwargs)
