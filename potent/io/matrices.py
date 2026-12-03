"""Label-strict loaders. Rows are stimulation sites; columns are receivers."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Matrix:
    values: np.ndarray
    sources: tuple
    receivers: tuple

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        if self.values.shape != (len(self.sources), len(self.receivers)):
            raise ValueError("Matrix shape does not match atlas labels")
        if len(set(self.sources)) != len(self.sources) or len(set(self.receivers)) != len(
            self.receivers
        ):
            raise ValueError("Duplicate atlas labels")

    def aligned(self, sources, receivers):
        if set(sources) != set(self.sources) or set(receivers) != set(self.receivers):
            raise ValueError("Atlas sets differ; explicit mapping required, no silent intersection")
        si = [self.sources.index(x) for x in sources]
        ri = [self.receivers.index(x) for x in receivers]
        return Matrix(self.values[np.ix_(si, ri)], tuple(sources), tuple(receivers))


def read_ftract(file):
    df = pd.read_csv(file, comment="#", index_col=0)
    return Matrix(df.to_numpy(float), tuple(df.index), tuple(df.columns))
