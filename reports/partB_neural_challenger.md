# Part B, Stage 3 — PyTorch Neural-Network Challenger

## 1. Architecture, Initialization, and Parameter Count

- **Preprocessing:** Reused the exact Stage 2 preprocessing (`for_linear=False`, dense `float32` array, `36` features) fitted strictly on the 80% neural training split (`7,654` rows; validation split `1,914` rows, stratified, seed 42).
- **Architecture (`CancelMLP`, subclassing `nn.Module`):** `Linear(36, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (no BatchNorm and no activation after the output linear layer).
- **Initialization:** All linear layers initialized with He (Kaiming normal) initialization (`nonlinearity='relu'`) and zero biases.
- **Parameter count verification:**
  - By formula: `(36*64 + 64) + (2*64) + (64*32 + 32) + (2*32) + (32*1 + 1)` = **`4,673`**
  - By `sum(p.numel() for p in model.parameters())`: **`4,673`**
  - Equality assertion: **PASSED**.

## 2. Training Configuration, Learning-Rate Schedule, and Early Stopping

- **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight=14.2774)` with `Adam(lr=0.001, weight_decay=1e-3)`.
- **Batching & Loop:** `DataLoader(batch_size=256, shuffle=True)` executing the five standard steps per batch (zero grad, forward, loss, backward, step); validation runs under `torch.no_grad()`.
- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` monitoring validation PR-AUC; early stopping with `patience=8` and a cap of `60` epochs triggered at **epoch 14** (best checkpoint at **epoch 6**, validation PR-AUC = **`0.2878`**).
- **Checkpoint verification (`models/cancel_mlp.pt`, `0.024` MB):** Reloaded weights into a freshly constructed `CancelMLP(36)`; maximum absolute logit difference on validation set = **`0.00e+00`** (`< 1e-6`, assertion passed).

### Per-Epoch Training Log

| Epoch | Train Loss | Val PR-AUC | Learning Rate | Best? |
| ---: | ---: | ---: | ---: | :---: |
| 1 | 1.3003 | 0.1863 | 0.001000 | yes |
| 2 | 1.1462 | 0.2460 | 0.001000 | yes |
| 3 | 1.0927 | 0.2685 | 0.001000 | yes |
| 4 | 1.0600 | 0.2790 | 0.001000 | yes |
| 5 | 1.0319 | 0.2798 | 0.001000 | yes |
| 6 | 1.0084 | 0.2878 | 0.001000 | yes |
| 7 | 0.9902 | 0.2801 | 0.001000 |  |
| 8 | 0.9686 | 0.2788 | 0.001000 |  |
| 9 | 0.9509 | 0.2789 | 0.001000 |  |
| 10 | 0.9404 | 0.2802 | 0.001000 |  |
| 11 | 0.9320 | 0.2800 | 0.000500 |  |
| 12 | 0.9171 | 0.2714 | 0.000500 |  |
| 13 | 0.9095 | 0.2749 | 0.000500 |  |
| 14 | 0.9047 | 0.2652 | 0.000500 |  |

## 3. Test-Set Comparison: Stage 2 Champion vs. PyTorch MLP Challenger

The MLP threshold (`0.59`) was selected strictly by minimizing expected business cost on the validation split (`INR 5188.09` per 1,000 orders), matching Stage 2's training-only threshold protocol (`0.61`). Both models are evaluated on the exact same held-out `data/test.csv` (`2,392` orders).

| Model | Chosen Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 2 Champion: (e) XGBoost (scale_pos_weight) | 0.61 | 0.3534 | 0.5541 | 0.2260 | 5380.43 |
| Stage 3 Challenger: PyTorch `CancelMLP` | 0.59 | 0.2582 | 0.5096 | 0.1831 | 6101.59 |

## 4. Serving Recommendation (111 words)

We recommend serving the Stage 2 champion ((e) XGBoost (scale_pos_weight)) rather than the PyTorch MLP. On the held-out test set, the Stage 2 model achieves a PR-AUC of 0.3534 and an operating cost of INR 5380.43 per 1,000 orders (recall 0.5541, precision 0.2260), compared to the MLP's PR-AUC of 0.2582 and cost of INR 6101.59 per 1,000 orders (recall 0.5096, precision 0.1831). Beyond equal or lower operating cost, the Stage 2 pipeline is directly interpretable via linear weights or TreeSHAP explanations, packages feature engineering and preprocessing inside a single lightweight joblib pipeline, and avoids the extra runtime dependency and calibration drift overhead of serving a neural network on small tabular data.
