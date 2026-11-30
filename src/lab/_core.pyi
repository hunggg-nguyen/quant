"""Type stubs for lab._core (C++ extension)."""

import numpy as np
from numpy.typing import NDArray

version: str

def set_num_threads(n: int) -> None: ...
def get_num_threads() -> int: ...

def bsm(
    S: float, K: float, T: float, r: float, sigma: float,
    call: bool = True, q: float = 0.0,
) -> tuple[float, float, float, float, float, float]: ...

def bsm_price_vec(
    S: NDArray[np.float64], K: float, T: float, r: float, sigma: float,
    call: bool = True, q: float = 0.0,
) -> NDArray[np.float64]: ...

def implied_vol(
    price: float, S: float, K: float, T: float, r: float,
    call: bool = True, q: float = 0.0,
) -> float: ...

def implied_vol_batch(
    price: NDArray[np.float64],
    S: NDArray[np.float64],
    K: NDArray[np.float64],
    T: NDArray[np.float64],
    r: NDArray[np.float64],
    call: NDArray[np.uint8],
    q: NDArray[np.float64],
) -> NDArray[np.float64]: ...

def hist_var_es(
    pnl: NDArray[np.float64], conf: float = 0.99,
) -> tuple[float, float]: ...

def mc_var_es(
    mu: NDArray[np.float64],
    L: NDArray[np.float64],
    w: NDArray[np.float64],
    gw: NDArray[np.float64] | None,
    paths: int,
    seed: int,
    h: float,
    conf: float = 0.99,
) -> tuple[float, float]: ...

def options_reval(
    R: NDArray[np.float64],
    S: NDArray[np.float64],
    K: NDArray[np.float64],
    Tm: NDArray[np.float64],
    r: NDArray[np.float64],
    vol: NDArray[np.float64],
    q: NDArray[np.float64],
    call_flag: NDArray[np.uint8],
    mult: NDArray[np.float64],
    und: NDArray[np.int64],
    horizon: float = ...,
) -> tuple[
    NDArray[np.float64],  # pnl_s [T]
    NDArray[np.float64],  # price0 [M]
    NDArray[np.float64],  # delta [M]
    NDArray[np.float64],  # gamma [M]
    NDArray[np.float64],  # vega [M]
    NDArray[np.float64],  # theta [M]
    NDArray[np.float64],  # rho [M]
]: ...

def batch_hist_var(
    pnl_mat: NDArray[np.float64], conf: float = 0.99,
) -> NDArray[np.float64]: ...

def american_crr(
    S: float, K: float, T: float, r: float, sigma: float,
    call: bool = False, q: float = 0.0, steps: int = 400,
) -> float: ...

class Normalizer:
    def __init__(self, band: float = 0.25, dedupe_size: int = 50_000) -> None: ...
    def process(
        self, instrument: str, price: float, size: float, exchange_ts: float,
        source: str, seq: int = 0, trade_id: str = "", epoch: int = 0,
    ) -> int: ...  # 0=ok 1=bad 2=dup 3=band 4=stale_seq 5=fenced
    def get_stats(self) -> tuple[int, int, int, int, int, int]: ...
    def reset_stats(self) -> None: ...
    def reset_state(self) -> None: ...

class BarAggregator:
    dropped_late: int
    def __init__(
        self, freq_s: int = 1, lateness_s: float = 2.0,
        retain_windows: int = 10, fill_gaps: bool = False,
    ) -> None: ...
    def process(
        self, instrument: str, price: float, size: float,
        exchange_ts: float, seq: int = 0,
    ) -> list[tuple[str, int, float, float, float, float, float, float, int, int, bool]]: ...
    def flush(
        self,
    ) -> list[tuple[str, int, float, float, float, float, float, float, int, int, bool]]: ...

class TickRing:
    def __init__(self) -> None: ...
    def push(
        self, instrument: str, price: float, size: float,
        exchange_ts: float, recv_ts: float = 0.0,
        source: str = "", seq: int = 0, epoch: int = 0, trade_id: str = "",
    ) -> bool: ...
    def pop(self) -> tuple[str, float, float, float, float, str, int, int, str] | None: ...
    def size(self) -> int: ...
    def empty(self) -> bool: ...
