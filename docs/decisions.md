# Architecture Decision Records (ADRs) and Risk Register

## ADR-01: Embed `build_features` Inside `FunctionTransformer` as Pipeline Step 0
- **Context:** Offline training scripts and the FastAPI serving layer both require joining `data/restaurants.csv`, deriving cyclical hour features, looking up training-set restaurant order frequencies (`freq_counts`), and constructing `distance_x_rain` and `distance_band`. Re-implementing feature logic in `app/main.py` risks silent training-serving skew.
- **Decision:** Mount `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0 of both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`, and pass validated 1-row raw DataFrames straight into `.predict()` / `.predict_proba()` at serving time.
- **Consequence:** Online API predictions match offline pipeline predictions within `< 1e-9` (asserted in `tests/api_checks.py`), and `freq_counts` are frozen inside the serialized artifact so they are never recomputed on live request batches. Trade-off: `data/restaurants.csv` must be packaged alongside the model in the container image.

## ADR-02: Serve Stage 2 XGBoost Classifier Over Stage 3 PyTorch MLP Challenger
- **Context:** Both a class-weighted `XGBClassifier` (Stage 2) and a two-hidden-layer PyTorch MLP with BatchNorm and He initialization (Stage 3) were trained and cost-tuned on the same split.
- **Decision:** Serve `models/cancel_pipeline.joblib` (XGBoost) as the production cancellation-risk model while archiving `models/cancel_mlp.pt` as an offline benchmark.
- **Consequence:** Production serving gets higher held-out PR-AUC (`0.3534` vs. `0.2582`), lower expected business cost (`INR 5,380.43` vs. `INR 6,101.59` per 1,000 orders), exact TreeSHAP local explanations for operations managers, and a single `0.045 MB` scikit-learn/XGBoost artifact.

## ADR-03: Cost-Based Thresholding Over Default 0.50 Cutoff
- **Context:** Cancellation prevalence is only `6.5%`, and business costs are asymmetric: a missed cancellation wastes a rider dispatch (`INR 120`), whereas a false positive costs a confirmation check (`INR 15`).
- **Decision:** Sweep thresholds `0.05..0.95` strictly on training out-of-fold probabilities and persist the cost-minimizing threshold (`0.61`) in `models/cancel_threshold.json`, alongside a higher escalation cut (`0.76`) for three-band human oversight.
- **Consequence:** Cuts held-out test cost from `INR 5574.83` to `INR 5380.43` per 1,000 orders and separates automated SMS prompts from expensive human calls. Trade-off: threshold must be recalibrated whenever unit dispatch or call costs change.

## ADR-04: Local Open-Source RAG with Two-Level Input Guardrails and Cosine Similarity Refusal
- **Context:** Support queries must be answered strictly from the 18-document help-centre policy corpus without paid API dependencies, hallucinations on out-of-scope questions, prompt-injection compromise, or PII leakage.
- **Decision:** Run local open-source models (`Qwen/Qwen2.5-0.5B-Instruct`, `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) backed by a local cosine ChromaDB store, fronted by a harmful-content policy + two-level injection check (`guardrails/input_guard.py`), a tuned cosine similarity refusal gate, and regex PII/URL sanitization (`guardrails/output_guard.py`).
- **Consequence:** Zero external API keys or recurring inference bills, reproducible offline execution, deterministic refusal on unsupported questions, and graceful refusal fallback inside slim containers without preloaded vector indices. Trade-off: CPU generation latency for `/support/ask` is higher than tabular endpoints (`~1–3s` vs. `~5ms`).

---

## System Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation & Owner |
| :--- | :--- | :--- | :--- | :--- |
| R-01 | **Covariate drift during monsoon or city expansion** (`distance_km` or `weather` PSI > 0.20) degrades ETA accuracy and cancellation calibration. | High | High | Daily KS/PSI monitoring (`mlops/drift.py`); automatic retraining trigger after two consecutive significant-drift windows gated by `mlops/pipeline_gates.py`. |
| R-02 | **Missing GPS distance at checkout** forces median imputation, more than doubling ETA RMSE (~10+ min). | Medium | Medium | Surface wider uncertainty ranges in the UI when GPS is unavailable and monitor missing-feature rates in data-quality gates. |
| R-03 | **Prompt-injection rephrasings or subtle policy hallucinations** bypass Level-1 keyword checks or invent unsupported refund terms. | Medium | High | Layered Level-2 LLM security classifier, dense cosine refusal gate, strict grounding prompt, and output PII/domain allow-list sanitization (`guardrails/`). |
| R-04 | **Unfair friction on COD or specific city cohorts** due to higher cancellation flag rates. | Medium | Medium | Monitor per-city DPD, EOD, and selection ratio; keep mid-band outreach lightweight (automated message) and require human review before any order cancellation. |
| R-05 | **Untrusted serialized model loading** (`.joblib` pickle code execution risk). | Low | Critical | Verify SHA-256 checksums before loading artifacts, restrict write permissions to `models/`, and never deserialize artifacts from external sources. |
