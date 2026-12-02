"""Synthetic corporate banking transactions with injected, labelled fraud scenarios.

Everything here is invented for a portfolio demonstration. The behaviours are generic patterns
described in public fraud-awareness material (payment diversion, account takeover, mule
layering); the parameters are arbitrary and are NOT any bank's monitoring rules or thresholds.

Legitimate "hard negatives" are generated on purpose (new suppliers paid large amounts,
night-time host-to-host payroll batches) so that no single feature separates the classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CHANNELS, DATA_END, HISTORY_START, MODEL_START, N_CUSTOMERS, SEED

# industry: (median payment in MYR, (min, max) payments per month)
INDUSTRIES: dict[str, tuple[float, tuple[int, int]]] = {
    "manufacturing": (42_000, (20, 70)),
    "wholesale_trade": (28_000, (25, 80)),
    "retail": (9_000, (25, 80)),
    "construction": (65_000, (8, 40)),
    "logistics": (18_000, (15, 60)),
    "food_and_beverage": (6_000, (20, 70)),
    "professional_services": (12_000, (6, 30)),
    "technology": (15_000, (8, 40)),
    "agriculture": (22_000, (6, 30)),
    "healthcare": (14_000, (10, 45)),
}
BANKS = tuple(f"BANK-{c}" for c in "ABCDEFGHJK")
COLUMNS = [
    "transaction_id", "timestamp", "customer_id", "industry", "customer_account_age_days",
    "amount_myr", "channel", "beneficiary_id", "beneficiary_bank", "beneficiary_account_age_days",
    "is_fraud", "fraud_scenario",
]


@dataclass
class _Beneficiaries:
    rng: np.random.Generator
    ids: list[str] = field(default_factory=list)
    banks: list[str] = field(default_factory=list)
    opened: list[pd.Timestamp] = field(default_factory=list)

    def new(self, opened: pd.Timestamp) -> int:
        self.ids.append(f"BEN-{len(self.ids) + 1:06d}")
        self.banks.append(str(self.rng.choice(BANKS)))
        self.opened.append(opened)
        return len(self.ids) - 1


@dataclass
class _Customer:
    customer_id: str
    industry: str
    opened: pd.Timestamp
    median_amount: float
    sigma: float
    daily_rate: float
    channel_p: np.ndarray
    night_batch: bool
    payees: list[int]
    payee_w: list[float]


def _business_hours(rng: np.random.Generator, n: int) -> np.ndarray:
    hours = np.clip(np.round(rng.normal(12.5, 2.6, n)), 7, 19)
    evening = rng.random(n) < 0.04
    hours[evening] = rng.integers(19, 23, evening.sum())
    return hours.astype(int)


def _ts(day: pd.Timestamp, hour: int, rng: np.random.Generator) -> pd.Timestamp:
    return day + pd.Timedelta(hours=int(hour), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))


def _round_some(amounts: np.ndarray, rng: np.random.Generator, share: float) -> np.ndarray:
    mask = rng.random(len(amounts)) < share
    amounts = amounts.copy()
    amounts[mask] = np.maximum(1000, np.round(amounts[mask] / 1000) * 1000)
    return np.round(amounts, 2)


def _make_customers(rng: np.random.Generator, bens: _Beneficiaries, n: int) -> list[_Customer]:
    start, model_start = pd.Timestamp(HISTORY_START), pd.Timestamp(MODEL_START)
    customers = []
    for i in range(n):
        industry = str(rng.choice(list(INDUSTRIES)))
        median, (lo, hi) = INDUSTRIES[industry]
        if rng.random() < 0.10:  # opened during the simulated period: short history, young account
            opened = model_start + pd.Timedelta(days=int(rng.integers(-60, 120)))
        else:
            opened = start - pd.Timedelta(days=int(rng.integers(365, 365 * 15)))
        night_batch = rng.random() < 0.2
        alpha = np.array([3.0, 2.0, 4.0 if night_batch else 0.6, 0.5])
        n_payees = int(rng.integers(5, 40))
        payees = [bens.new(start - pd.Timedelta(days=int(rng.integers(365, 365 * 20)))) for _ in range(n_payees)]
        weights = list(1 / np.arange(1, n_payees + 1) ** 1.1)
        customers.append(
            _Customer(
                customer_id=f"CUST-{i + 1:05d}",
                industry=industry,
                opened=opened,
                median_amount=float(median * rng.lognormal(0, 0.5)),
                sigma=float(rng.uniform(0.5, 0.9)),
                daily_rate=float(rng.uniform(lo, hi)) / 30,
                channel_p=rng.dirichlet(alpha),
                night_batch=night_batch,
                payees=payees,
                payee_w=weights,
            )
        )
    return customers


def _legit(rng: np.random.Generator, c: _Customer, bens: _Beneficiaries, days: pd.DatetimeIndex) -> list[dict]:
    rows: list[dict] = []
    days = days[days >= c.opened.normalize()]
    weekend = days.dayofweek >= 5
    counts = rng.poisson(c.daily_rate * np.where(weekend, 0.15, 1.25))
    for day, k in zip(days, counts, strict=False):
        if k == 0:
            continue
        channels = rng.choice(CHANNELS, size=k, p=c.channel_p)
        hours = _business_hours(rng, k)
        if c.night_batch:
            night = (channels == "host_to_host") & (rng.random(k) < 0.6)
            hours[night] = rng.integers(1, 5, night.sum())
        amounts = _round_some(rng.lognormal(np.log(c.median_amount), c.sigma, k), rng, 0.07)
        for j in range(k):
            amount = amounts[j]
            if rng.random() < 0.04:  # legitimate new supplier, sometimes paid a large first invoice
                young = rng.random() < 0.15
                age = int(rng.integers(30, 400)) if young else int(rng.integers(365, 365 * 15))
                payee = bens.new(day - pd.Timedelta(days=age))
                c.payees.append(payee)
                c.payee_w.append(0.05)
                if rng.random() < 0.3:
                    amount *= rng.uniform(1.0, 3.0)
            else:
                w = np.asarray(c.payee_w)
                payee = c.payees[int(rng.choice(len(w), p=w / w.sum()))]
            rows.append(dict(timestamp=_ts(day, hours[j], rng), amount_myr=amount, channel=channels[j],
                             payee=payee, is_fraud=0, fraud_scenario="none"))
    # monthly payroll / ERP batch for host-to-host customers: a legitimate burst at night
    if c.night_batch:
        for month_start in pd.date_range(days.min(), days.max(), freq="MS"):
            day = month_start + pd.Timedelta(days=int(rng.integers(24, 27)))
            if day < c.opened or day > days.max():
                continue
            n = int(rng.integers(8, 30))
            base = _ts(day, int(rng.integers(1, 4)), rng)
            for _ in range(n):
                w = np.asarray(c.payee_w)
                rows.append(dict(timestamp=base + pd.Timedelta(seconds=int(rng.integers(0, 3000))),
                                 amount_myr=rng.lognormal(np.log(c.median_amount * 0.3), 0.4),
                                 channel="host_to_host", payee=c.payees[int(rng.choice(len(w), p=w / w.sum()))],
                                 is_fraud=0, fraud_scenario="none"))
    for r in rows:
        r["customer"] = c
    return rows


def _fraud(rng: np.random.Generator, customers: list[_Customer], bens: _Beneficiaries) -> list[dict]:
    rows: list[dict] = []
    start, end = pd.Timestamp(MODEL_START), pd.Timestamp(DATA_END)
    span = (end - start).days

    def random_day(c: _Customer, min_age: int = 30) -> pd.Timestamp:
        earliest = max(start, c.opened.normalize() + pd.Timedelta(days=min_age))
        return earliest + pd.Timedelta(days=int(rng.integers(0, max(1, (end - earliest).days))))

    established = [c for c in customers if c.opened < pd.Timestamp(HISTORY_START)]
    young = [c for c in customers if c.opened >= pd.Timestamp(HISTORY_START) - pd.Timedelta(days=60)]

    def online(c: _Customer) -> str:
        p = c.channel_p[:2] / c.channel_p[:2].sum()
        return str(rng.choice(CHANNELS[:2], p=p))

    # A. payment diversion (business email compromise): one large payment to a new beneficiary
    for _ in range(260):
        c = established[int(rng.integers(len(established)))]
        day = random_day(c)
        age = int(rng.integers(3, 120)) if rng.random() < 0.7 else int(rng.integers(200, 3000))
        payee = bens.new(day - pd.Timedelta(days=age))
        factor = rng.uniform(1.5, 7.0) if rng.random() < 0.75 else rng.uniform(0.6, 1.5)
        hour = _business_hours(rng, 1)[0] if rng.random() < 0.85 else int(rng.integers(20, 24))
        amount = _round_some(np.array([c.median_amount * factor]), rng, 0.3)[0]
        rows.append(dict(customer=c, timestamp=_ts(day, hour, rng), amount_myr=amount, channel=online(c),
                         payee=payee, is_fraud=1, fraud_scenario="payment_diversion"))

    # B. account takeover: a burst of payments to several newly opened beneficiary accounts
    for _ in range(60):
        c = established[int(rng.integers(len(established)))]
        day = random_day(c)
        k = int(rng.integers(3, 9))
        payees = [bens.new(day - pd.Timedelta(days=int(rng.integers(3, 60)))) for _ in range(int(rng.integers(2, k + 1)))]
        night = rng.random() < 0.55
        base = _ts(day, int(rng.choice([21, 22, 23, 0, 1, 2, 3, 4])) if night else _business_hours(rng, 1)[0], rng)
        window_s = int(rng.uniform(0.5, 6) * 3600)
        amounts = c.median_amount * rng.uniform(0.4, 2.0, k)
        just_below = rng.random(k) < 0.4
        amounts[just_below] = np.floor(amounts[just_below] / 1000) * 1000 - rng.integers(1, 10, just_below.sum()) * 10
        channel = "mobile_app" if rng.random() < 0.7 else "online_banking"
        for j in range(k):
            rows.append(dict(customer=c, timestamp=base + pd.Timedelta(seconds=int(rng.integers(0, window_s))),
                             amount_myr=round(float(max(amounts[j], 500)), 2), channel=channel,
                             payee=payees[j % len(payees)], is_fraud=1, fraud_scenario="account_takeover"))

    # C. layering through a newly opened corporate account
    for c in rng.choice(young, size=min(12, len(young)), replace=False):
        day = random_day(c, min_age=10)
        k = int(rng.integers(6, 15))
        payees = [bens.new(day - pd.Timedelta(days=int(rng.integers(5, 90)))) for _ in range(int(rng.integers(3, 7)))]
        for j in range(k):
            t = _ts(day + pd.Timedelta(days=int(rng.integers(0, 5))), int(rng.integers(0, 24)), rng)
            amount = float(np.round(c.median_amount * rng.uniform(1.0, 5.0) / 1000) * 1000) or 1000.0
            rows.append(dict(customer=c, timestamp=t, amount_myr=amount, channel=online(c),
                             payee=payees[j % len(payees)], is_fraud=1, fraud_scenario="new_account_layering"))

    # D. low-and-slow: ordinary-looking payment to a new, older beneficiary account (hard to detect)
    for _ in range(70):
        c = established[int(rng.integers(len(established)))]
        day = random_day(c)
        payee = bens.new(day - pd.Timedelta(days=int(rng.integers(400, 4000))))
        amount = round(float(rng.lognormal(np.log(c.median_amount), c.sigma)), 2)
        rows.append(dict(customer=c, timestamp=_ts(day, _business_hours(rng, 1)[0], rng), amount_myr=amount,
                         channel=str(rng.choice(CHANNELS, p=c.channel_p)), payee=payee, is_fraud=1,
                         fraud_scenario="low_and_slow"))
    assert span > 0
    return rows


def generate(seed: int = SEED, n_customers: int = N_CUSTOMERS) -> pd.DataFrame:
    """Return the full synthetic dataset (warm-up history plus labelled modelling period)."""
    rng = np.random.default_rng(seed)
    bens = _Beneficiaries(rng)
    customers = _make_customers(rng, bens, n_customers)
    days = pd.date_range(HISTORY_START, pd.Timestamp(DATA_END) - pd.Timedelta(days=1), freq="D")
    rows: list[dict] = []
    for c in customers:
        rows.extend(_legit(rng, c, bens, days))
    rows.extend(_fraud(rng, customers, bens))

    df = pd.DataFrame(rows)
    df = df[(df["timestamp"] >= pd.Timestamp(HISTORY_START)) & (df["timestamp"] < pd.Timestamp(DATA_END))]
    df = df[df["timestamp"] >= df["customer"].map(lambda c: c.opened)]
    cust = df.pop("customer")
    df["customer_id"] = cust.map(lambda c: c.customer_id)
    df["industry"] = cust.map(lambda c: c.industry)
    df["customer_account_age_days"] = (df["timestamp"] - cust.map(lambda c: c.opened)).dt.days
    payee = df.pop("payee")
    df["beneficiary_id"] = payee.map(lambda i: bens.ids[i])
    df["beneficiary_bank"] = payee.map(lambda i: bens.banks[i])
    opened = pd.to_datetime(payee.map(lambda i: bens.opened[i]))
    df["beneficiary_account_age_days"] = (df["timestamp"] - opened).dt.days.clip(lower=0)
    df["amount_myr"] = df["amount_myr"].astype(float).round(2)
    df = df.sort_values(["timestamp", "customer_id"], kind="mergesort").reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{i + 1:07d}" for i in range(len(df))]
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df[COLUMNS]


def load_or_generate(path=None) -> pd.DataFrame:
    from .config import DATASET_PATH

    path = path or DATASET_PATH
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    return pd.read_csv(path)
