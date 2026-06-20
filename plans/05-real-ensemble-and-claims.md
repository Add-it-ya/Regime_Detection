# Plan 05 — Make the Ensemble Real & Tighten Claims (API + service + docs)

> **Why this matters.** The README/MANIFEST advertise a "multi-model ensemble (HMM + GMM + change-point)",
> but the serving path (`src/api/service.py`) uses **HMM only** — GMM is trained and stored in the
> bundle but never read at inference, and PELT/BOCPD are computed during training and thrown away. An
> interviewer who opens the code will catch the gap between the README and reality, and that costs you
> credibility. We fix it the honest way: **surface the other models so the claim becomes true**, and
> simultaneously **correct the overstated marketing language**. Low risk, high signal — especially
> because it puts your from-scratch BOCPD into the actual product surface.

---

## 0. Scope decision (what we add, what we don't)

Two genuinely useful, low-risk additions plus language fixes:

1. **HMM↔GMM agreement** on `/regime/{ticker}` — GMM is already in the bundle; compute its latest
   label and return an agreement flag. Agreement = higher-confidence regime call. Nearly free.
2. **BOCPD change-point alert** on `/regime/{ticker}` + a new `/regime/{ticker}/changepoints` endpoint —
   runs the from-scratch BOCPD over recent returns and surfaces `change_point_probability` and a boolean
   alert. This is the impressive, product-visible use of your hand-rolled algorithm.

Out of scope for v1 (mention as future work): a PELT `/segments` endpoint; weighting/voting that
*overrides* the HMM label. We do **not** let GMM/BOCPD change the primary label — HMM stays primary;
the others are corroborating signals. Keep changes backward-compatible.

---

## 1. Files to modify / create

- **Modify** `src/models/gmm_detector.py` — add `predict_latest(features) -> dict` mirroring HMM's
  (returns `{date, state, label, probabilities}`). Currently GMM has only `predict`.
- **Modify** `src/api/service.py` — extend `classify_current` with GMM agreement + BOCPD alert; add a
  `change_points(ticker, days)` method.
- **Modify** `src/api/schemas.py` — extend `RegimeResponse` with **optional, defaulted** fields
  (backward compatible); add a `ChangePointResponse`.
- **Modify** `src/api/main.py` — add `GET /regime/{ticker}/changepoints`; wire new response fields.
- **Modify** `src/api/metrics.py` — add two gauges (`regime_agreement`, `regime_change_point_probability`).
- **Modify** `configs/config.yaml` — add an `ensemble:` block.
- **Modify** `README.md` + `MANIFEST.md` — correct claims (see §6).
- **Modify** `tests/test_api.py` and `tests/test_models.py` — cover new fields / `predict_latest`.

> Before editing the API tests, **read `tests/test_api.py` and `tests/conftest.py`**: the API tests use
> `MagicMock` services via `app.dependency_overrides[get_service]`, so adding fields to the service
> return dict won't break them unless schema validation rejects missing keys — which is why all new
> schema fields MUST have defaults. Update the mock return dicts to include the new keys so the happy-path
> tests also assert them.

---

## 2. Detailed design

### 2.1 `GMMRegimeDetector.predict_latest` (`src/models/gmm_detector.py`)

Mirror `HMMRegimeDetector.predict_latest` exactly (same dict shape) so the service can treat them
uniformly:

```python
def predict_latest(self, features: pd.DataFrame) -> dict[str, Any]:
    preds = self.predict(features)
    last = preds.iloc[-1]
    return {
        "date": str(preds.index[-1].date()) if hasattr(preds.index[-1], "date") else str(preds.index[-1]),
        "state": int(last["state"]),
        "label": last["label"],
        "probabilities": {k.replace("prob_", ""): float(last[k])
                          for k in preds.columns if k.startswith("prob_")},
    }
```

### 2.2 Service: agreement + change-point alert (`src/api/service.py`)

In `classify_current`, after the existing HMM block, add:

```python
# --- GMM cross-check (ensemble agreement) ---
gmm = bundle.get("gmm")
secondary_regime, agreement, agreement_score = None, None, None
if gmm is not None:
    try:
        gmm_latest = gmm.predict_latest(normalized)     # SAME normalized features as HMM
        secondary_regime = gmm_latest["label"]
        agreement = bool(secondary_regime == result["label"])
        # agreement_score: GMM's posterior on the HMM-chosen label (how much GMM corroborates)
        agreement_score = float(gmm_latest["probabilities"].get(result["label"], 0.0))
    except Exception as e:  # noqa: BLE001
        log.warning("gmm_crosscheck_failed", ticker=ticker, error=str(e))

# --- BOCPD change-point alert on recent returns ---
cp_prob, cp_alert = None, None
try:
    price_col = "adj_close" if "adj_close" in <prices>.columns else "close"
    recent_ret = log_returns(<prices>[price_col]).dropna().tail(cfg("ensemble.bocpd_window", 500))
    det = BOCPDetector()                                 # config-driven hazard/prior
    cp_series = det.run_series(recent_ret)
    cp_prob = float(cp_series.iloc[-1])
    cp_alert = bool(cp_prob > cfg("ensemble.change_point_alert_threshold", 0.3))
except Exception as e:  # noqa: BLE001
    log.warning("bocpd_failed", ticker=ticker, error=str(e))
```

Notes:
- `_fetch_recent_features` already returns `(prices, features)` — use that `prices` for returns; don't
  refetch. (Adjust the existing call so `prices` is captured: it currently does `_, features = ...`.)
- GMM uses the **same `normalized`** matrix already prepared for the HMM — labels are comparable because
  both label by the same semantic heuristic. Cheap (no extra fetch/fit).
- BOCPD over ~500 points is O(n²) in run-length but n=500 is fine (<~50ms). Keep `tail(window)` to bound it.
- Update Prometheus: `m.REGIME_AGREEMENT.labels(ticker=ticker).set(1.0 if agreement else 0.0)` and
  `m.CHANGE_POINT_PROB.labels(ticker=ticker).set(cp_prob)` (guard `None`).
- Extend the returned dict with: `secondary_regime`, `secondary_source="gmm"`, `agreement`,
  `agreement_score`, `change_point_probability`, `regime_change_alert`.

Add a new service method:

```python
def change_points(self, ticker: str, days: int = 365) -> dict:
    """Recent BOCPD change-point probabilities + flagged dates (prob > threshold)."""
    # fetch prices, compute log returns over `days`, run BOCPDetector().run_series,
    # return {ticker, threshold, points: [{date, probability}], flagged: [dates > threshold]}
```

### 2.3 Schemas (`src/api/schemas.py`) — backward compatible

Extend `RegimeResponse` with optional fields (defaults so old clients/mocks don't break):

```python
class RegimeResponse(BaseModel):
    ... # existing fields unchanged
    secondary_regime: str | None = None
    secondary_source: str | None = None
    agreement: bool | None = None
    agreement_score: float | None = None
    change_point_probability: float | None = None
    regime_change_alert: bool | None = None
```

Add:

```python
class ChangePoint(BaseModel):
    date: str
    probability: float

class ChangePointResponse(BaseModel):
    ticker: str
    threshold: float
    flagged: list[str]
    points: list[ChangePoint]
```

### 2.4 Endpoint (`src/api/main.py`)

```python
@app.get("/regime/{ticker}/changepoints", response_model=ChangePointResponse, tags=["regime"])
def get_change_points(ticker, service=Depends(get_service), days: Query(ge=30, le=3650)=365):
    # try/except mirroring get_regime_history: FileNotFoundError->404, ValueError->400, else 500
    return ChangePointResponse(**service.change_points(ticker, days=days))
```

### 2.5 Metrics (`src/api/metrics.py`)

Add (match the existing gauge declaration style in that file):

```python
REGIME_AGREEMENT = Gauge("regime_hmm_gmm_agreement", "1 if HMM and GMM agree on regime", ["ticker"])
CHANGE_POINT_PROB = Gauge("regime_change_point_probability", "Latest BOCPD change-point probability", ["ticker"])
```

---

## 3. Config to add (`configs/config.yaml`)

```yaml
ensemble:
  bocpd_window: 500                  # recent returns fed to BOCPD for the live alert
  change_point_alert_threshold: 0.3  # cp_prob above this => regime_change_alert = true
```

(The BOCPD prior/hazard already live under `models.change_point.bocpd`; `BOCPDetector()` reads them.)

---

## 4. Tests

- **`tests/test_models.py`**: add `test_gmm_predict_latest_structure` — fit GMM on `model_input`, assert
  `predict_latest` returns the 4 keys and a label in the 4-regime set; probabilities sum ≈ 1.
- **`tests/test_api.py`**:
  - Extend `test_regime_endpoint_happy_path`'s mock return to include the six new keys and assert they
    round-trip (e.g. `agreement is True`, `change_point_probability` present).
  - Add `test_changepoints_endpoint_happy_path` — mock `service.change_points` to return a valid dict;
    assert 200 + shape. Add a 404 test (`FileNotFoundError`).
- Confirm all existing API tests still pass (they will, because new schema fields are optional).

---

## 5. Definition of done

- `/regime/SPY` returns the new ensemble fields populated (when a real bundle exists).
- `/regime/SPY/changepoints` returns BOCPD probabilities and flagged dates.
- Two new Prometheus metrics appear at `/metrics`.
- `ruff check`, `ruff format --check`, `pytest -q` all green; existing 36 tests unbroken.

---

## 6. Claim corrections (do these edits — they're part of this plan)

In `README.md` and `MANIFEST.md`:

1. **Remove the unsupported authority claim.** Delete/replace:
   > "Used by quant funds for dynamic strategy switching."
   with something honest, e.g.:
   > "Implements the regime-detection and risk techniques used in systematic/quant strategies for
   > regime-aware allocation (see `scripts/eval.py` for an out-of-sample evaluation)."
2. **Make 'ensemble' accurate.** Where the README says "multi-model ensemble (HMM primary, GMM baseline,
   change-point)", clarify the actual roles now that they're wired in:
   > "HMM is the primary classifier. GMM serves as an independent cross-check (agreement raises
   > confidence). BOCPD provides an online change-point alert. PELT is used offline during training for
   > structural-break diagnostics."
3. **Sync the endpoint table** in README to include `GET /regime/{ticker}/changepoints`.
4. Update `MANIFEST.md`'s "FastAPI Service" section to list the new endpoint and the new fields, and move
   "make the ensemble real" out of the gaps list.

Keep the tone factual. The goal is that **every claim in the README is now backed by code an
interviewer can open and verify.**

---

## 7. Interview payoff

> "HMM is my primary regime classifier, but I cross-check it against a GMM fit on the same features —
> when they disagree I surface lower confidence. For regime *transitions* I run my own
> implementation of Bayesian Online Change-Point Detection (Adams & MacKay) over recent returns and
> expose a change-point probability and alert through the API and Prometheus. So the 'ensemble' isn't
> three models in a README — each one has a distinct, visible job in the serving path."
