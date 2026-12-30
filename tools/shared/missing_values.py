import warnings
from contextlib import contextmanager

import numpy as np


@contextmanager
def missing_values_allowed():
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
