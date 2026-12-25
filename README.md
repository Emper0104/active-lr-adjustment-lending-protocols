# Điều chỉnh chủ động Tỷ lệ Thanh lý (LR) cho Giao thức Cho vay DeFi bằng Monte Carlo & PPO

**Ngôn ngữ / Language:** [Tiếng Việt](#tiếng-việt) | [English](#english)

---

## Tiếng Việt

### 1. Tổng quan dự án

Các giao thức cho vay thế chấp bằng Ethereum (lấy cảm hứng từ **Sky / MakerDAO** và **Aave**) thường dựa vào các tham số rủi ro tĩnh (như LTV, Health Factor hay Tỷ lệ Thanh lý $\text{LR}$ cố định). Cách tiếp cận tĩnh tạo ra sự đánh đổi tốn kém: đặt $\text{LR}$ quá cao sẽ kìm hãm hiệu quả sử dụng vốn khi thị trường êm đềm, còn đặt quá thấp sẽ dẫn tới thanh lý dây chuyền và nợ xấu (*bad debt*) khi giá ETH sụp đổ đột ngột.

Dự án này xây dựng một khung **Quản trị Rủi ro Định lượng (QRM)** mô hình đơn tài sản (ETH) ở tần suất dữ liệu ngày, tách bạch hoàn toàn hai lớp:
1. **Mô phỏng thị trường ngoại sinh (Monte Carlo):** Sinh 10.000 kịch bản giá và độ biến động ETH có điều kiện theo mô hình **GJR-GARCH(1,1)** nhằm khắc phục hạn chế thiếu sự kiện sụp đổ cực đoan trong dữ liệu lịch sử.
2. **Điều khiển tuần tự nội sinh (Reinforcement Learning — PPO):** Huấn luyện tác tử **PPO** liên tục trong môi trường Gymnasium tùy chỉnh (`SkyLendingEnv`) để tự động điều chỉnh tỷ lệ thanh lý $\text{LR}_t$ theo từng ngày, cân bằng giữa doanh thu phí ổn định (*stability fee*), chi phí thanh lý, nợ xấu và độ ổn định quỹ dự phòng (*Surplus Buffer*).

*(Lưu ý phạm vi: Đây là dự án học thuật/portfolio tập trung vào kiến trúc QRM + MC + RL ở tần suất ngày, không nhằm mô phỏng thực thi theo tick/block thực tế của DeFi.)*

---

### 2. Kiến trúc hệ thống & Quy trình

1. **Dữ liệu (`data/` + `src/data_eth.py`):** Thu thập và làm sạch chuỗi giá ETH-USD theo lịch UTC liên tục, phân chia tập huấn luyện/kiểm định theo trình tự thời gian nghiêm ngặt để chống rò rỉ dữ liệu tương lai (*look-ahead leakage*).
2. **Động cơ Mô phỏng Monte Carlo (`src/gjr_garch.py`, `src/simulation.py`, `src/risk.py`):**
   * Chuẩn hóa theo **365 ngày/năm** cho crypto, sử dụng giả định không xu hướng (`zero_drift=True`) để tác tử học phòng thủ rủi ro đuôi thay vì đầu cơ theo xu hướng tăng lịch sử của ETH.
   * **`gbm_normal`:** Mô hình GBM phương sai cố định làm mốc so sánh ban đầu.
   * **`gjr_skewt`:** GJR-GARCH(1,1) với nhiễu phân phối Skewed-$t$.
   * **`gjr_fhs` (tập huấn luyện chính):** GJR-GARCH(1,1) (`mean="Zero"`, scale lợi suất $\times 100$) kết hợp *Filtered Historical Simulation* (bootstrap phần dư chuẩn hóa thực nghiệm, Barone-Adesi et al., 1999).
   * **`gjr_jump` (tập kiểm định áp lực / stress test):** GJR-GARCH(1,1) chuẩn kết hợp bước nhảy Poisson kép kiểu Merton (`z_threshold=3.5`, `feed_jumps_into_vol=False` tránh đếm trùng phương sai).
   * Cấu hình chuẩn: `days=365`, `paths=10_000`, `seed=42`, kích thước mảng `(10_000, 366)` (Ngày 0 là $s_0$, tối đa 365 bước).
3. **Môi trường Cho vay & Tác tử PPO (`src/RL_model_V2.py`, `notebooks/3_RL_V2.ipynb`):**
   * **Không gian trạng thái ($s_t$):** 6 chỉ báo thô (`log_ret_1d`, `sigma_t`, `min_margin`, `sys_leverage`, `buffer_ratio`, `lr_prev`), chuẩn hóa bằng `VecNormalize`.
   * **Không gian hành động ($a_t$):** Liên tục $a_t \in [-1, 1]$, ánh xạ sang $\text{LR}_t \in [1.30, 2.00]$ với giới hạn tốc độ điều chỉnh mỗi ngày $\pm 0.03$:
     $$\text{LR}_t = \text{clip}\!\left(1.65 + 0.35\,a_t,\; \text{LR}_{t-1} \pm 0.03\right)$$
   * **Cơ chế giao thức:** 3 nhóm người vay (*cohorts*) với hệ số đệm $k_i$, nợ mục tiêu $D_{i,t}^{\text{target}} = \frac{C_{i,t} P_t}{k_i \cdot \text{LR}_t}$, tốc độ điều chỉnh nợ $\alpha = 0.25$, lãi suất ổn định $r_b = 5\%$/năm, trượt giá đấu giá DEX và kiểm tra thanh khoản quỹ dự phòng $B_{t+1} < 0$ (chấm dứt tập sớm với hình phạt `-10.0`).
   * **Thiết lập mô hình chuẩn V2 (`ppo_lbd5`):** `SEED = 42`, `TOTAL_TIMESTEPS = 200_000`, trọng số phạt nợ xấu $\lambda_{\text{bd}} = 5.0$, $\text{LR}_0 = \text{LR}_{\text{ref}} = 1.50$.

---

### 3. Kết quả tiêu biểu (`results/ppo/v2_gjr_fhs/`)

Số liệu tóm tắt giữa chính sách **PPO (`ppo_lbd5`)** và mốc cơ sở tĩnh **`Static_1.50`** (xem chi tiết đầy đủ trong các file `.csv` tương ứng):

| Kịch bản đánh giá | Chỉ số | `Static_1.50` | `PPO (ppo_lbd5)` | Nhận xét |
| :--- | :--- | :---: | :---: | :--- |
| **`gjr_fhs`** (`summary_gjr_fhs.csv`) | Tỷ lệ vỡ nợ (*Insolvency*) | 7.25% | **6.00%** | Giảm 1.25 điểm phần trăm |
| | Nợ xấu trung bình (*Mean Bad Debt*) | $435.5k | **$286.2k** | Giảm ~34.3% |
| | Dòng tiền ròng (*Net Cash*) | $218.4k | **$329.9k** | Tăng ~51.1% |
| | Hiệu suất sử dụng vốn (*Utilization*) | 77.98% | 72.55% | Đánh đổi nhẹ để tăng an toàn |
| **`gjr_jump`** — Stress Test (`summary_gjr_jump.csv`) | Tỷ lệ vỡ nợ (*Insolvency*) | 17.35% | **13.40%** | Giảm 3.95 điểm phần trăm |
| | Lỗ ròng trung bình (*Net Loss*) | −$652.7k | **−$261.8k** | Giảm gần 60% mức lỗ |
| **ETH thực tế OOS** (`summary_real_eth.csv`) | Nợ xấu / Doanh thu phí | — | **$0 / $461.8k** | Không phát sinh nợ xấu trên dữ liệu thực |

#### Biểu đồ minh họa

| Mô phỏng GJR-GARCH + FHS | Kiểm định áp lực GJR-GARCH + Jump |
| :---: | :---: |
| ![Fan chart GJR-FHS](results/simulation/fan_gjr_fhs.png) | ![Fan chart GJR-Jump](results/simulation/fan_gjr_jump.png) |

| Đường biên rủi ro — `gjr_fhs` | Đường biên rủi ro — `gjr_jump` (Stress) |
| :---: | :---: |
| ![Frontier GJR-FHS](results/ppo/v2_gjr_fhs/frontier_gjr_fhs.png) | ![Frontier GJR-Jump](results/ppo/v2_gjr_fhs/frontier_gjr_jump_stress.png) |

![Biểu đồ điều chỉnh LR động theo thời gian](results/ppo/v2_gjr_fhs/dynamic_lr_traces.png)

---

### 4. Cấu trúc thư mục

```text
.
├── config.py                                  # Quản lý đường dẫn gốc (ROOT) tương đối
├── requirements.txt                           # Thư viện Python đa nền tảng
├── data/
│   ├── raw/                                   # Dữ liệu ETH gốc (parquet)
│   └── processed/                             # eth_train.parquet, eth_test.parquet, split_stats.json
├── src/                                       # Các module logic thuần (không code chạy ở top-level)
│   ├── data_eth.py                            # Tải, làm sạch & tách chuỗi ETH-USD
│   ├── gjr_garch.py                           # Mô hình GJR-GARCH(1,1) (FHS / Skew-t / Jump)
│   ├── simulation.py                          # Động cơ mô phỏng vector hóa (nền tảng GBM)
│   ├── risk.py                                # Hàm tính VaR, CVaR/ES và kiểm định đuôi
│   ├── chart.py                               # Hàm vẽ biểu đồ fan chart & chẩn đoán
│   └── RL_model_V2.py                         # Môi trường SkyLendingEnv & hàm huấn luyện PPO V2
├── notebooks/                                 # Các notebook điều phối & kiểm tra từng giai đoạn
│   ├── 1_Data.ipynb                           # Giai đoạn 1: Dữ liệu & tách train/test
│   ├── 2_MC_simulation_sandbox.ipynb          # Giai đoạn 2: Mô phỏng Monte Carlo & biểu đồ
│   └── 3_RL_V2.ipynb                          # Giai đoạn 3: Huấn luyện, kiểm định & benchmark PPO V2
├── results/
│   ├── simulation/                            # Biểu đồ MC, metadata JSON & real_eth_test_gjr.npz
│   └── ppo/
│       ├── ppo_model/                         # Mốc PPO V1 (PPO_model.zip, PPO_norm.pkl)
│       └── v2_gjr_fhs/                        # Kết quả chuẩn V2 (ppo_lbd5/, CSV, PNG)
├── test/                                      # Kịch bản kiểm thử tự động & notebook thử nghiệm
├── sandbox/                                   # Bản nháp / mô hình đối chiếu cũ

```
### 5. Hướng dẫn cài đặt & chạy nhanh

```bash
# 1. Clone repo
git clone https://github.com/Emper0104/active-lr-adjustment-lending-protocols.git
cd active-lr-adjustment-lending-protocols

# 2. Tạo môi trường ảo (khuyến nghị Python 3.11; dự án phát triển trên Python 3.11.0)
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 4. Mở Jupyter để chạy tuần tự 1_Data -> 2_MC_simulation_sandbox -> 3_RL_V2
jupyter notebook
```

*Lưu ý khi chỉ muốn kiểm tra kết quả PPO đã lưu:* Bạn có thể tải trực tiếp các trọng số `results/ppo/v2_gjr_fhs/ppo_lbd5/best_model.zip` kèm `best_norm.pkl` (luôn đi theo cặp để đồng bộ chuẩn hóa `VecNormalize`).

---

### 6. Hướng phát triển & Tài liệu tham khảo

* **Hướng mở rộng (Roadmap):** Tích hợp script keeper bằng `Web3.py` để đẩy tham số $\text{LR}_t$ từ mô hình PPO đã huấn luyện lên smart contract Solidity trên testnet (Sepolia), bổ sung đa tài sản thế chấp (như wstETH, USDC/RWAs) và mô hình hóa thanh khoản DEX biến động theo thời gian thực khi thị trường sụp đổ.
* **Tài liệu & mã nguồn tham khảo:**
  * Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). *On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks*. Journal of Finance.
  * Barone-Adesi, G., Giannopoulos, K., & Vosper, L. (1999). *VaR without correlations for portfolios of derivative securities* (Filtered Historical Simulation).
  * Merton, R. C. (1976). *Option pricing when underlying stock returns are discontinuous* (Jump-Diffusion).
  * MIT OCW 6.0002 — *Introduction to Computational Thinking and Data Science*.
  * Một phần cấu trúc vector hóa GBM & rủi ro đuôi cơ bản (`src/simulation.py`, `src/risk.py`) được phát triển từ nền tảng mã nguồn mở `jovanshernandez/monte-carlo-stock-sim` và điều chỉnh sang chuẩn 365 ngày cho tiền mã hóa.

-----------------


## English

### 1. Project Overview

Ethereum-collateralized DeFi lending protocols (inspired by **Sky / MakerDAO** and **Aave**) typically rely on static risk parameters such as fixed Loan-to-Value (LTV), Health Factor thresholds, or Liquidation Ratios ($\text{LR}$). Static parameters impose a rigid trade-off: overly conservative $\text{LR}$ traps idle capital during calm markets, while overly aggressive $\text{LR}$ exposes pools to liquidation cascades and bad debt during sharp drawdowns.

This project implements a single-asset (ETH) **Quantitative Risk Management (QRM)** control architecture at daily granularity by strictly decoupling two components:
1. **Exogenous Stochastic Market Simulator (Monte Carlo):** Generates 10,000 synthetic daily ETH price and conditional volatility paths via **GJR-GARCH(1,1)** to overcome the scarcity of severe crash episodes in historical records.
2. **Endogenous Sequential Control (RL — Continuous PPO):** Trains a **Proximal Policy Optimization (PPO)** agent inside a custom Gymnasium environment (`SkyLendingEnv`) to dynamically adjust the Liquidation Ratio $\text{LR}_t$, balancing stability fee yield against liquidation penalties, bad debt, and Surplus Buffer solvency.

*(Scope note: This is an academic and portfolio project prioritizing modular QRM + MC + RL architecture at daily resolution rather than tick/block-level DeFi execution.)*

---

### 2. Architecture & Methodology

1. **Data Pipeline (`data/` + `src/data_eth.py`):** Fetches and cleans daily ETH-USD series onto a gap-free UTC calendar with strict chronological train/test partitioning to eliminate look-ahead leakage. Exact split dates and summary stats are frozen in `data/processed/split_stats.json`.
2. **Monte Carlo Engines (`src/gjr_garch.py`, `src/simulation.py`, `src/risk.py`):**
   * Uses **365-day crypto annualization** and a **zero-drift martingale assumption** (`zero_drift=True`) so the policy learns downside risk control rather than relying on historical ETH upward drift.
   * **`gbm_normal`:** Constant-volatility GBM baseline.
   * **`gjr_skewt`:** GJR-GARCH(1,1) with Skewed-$t$ innovations.
   * **`gjr_fhs` (primary training engine):** GJR-GARCH(1,1) (`mean="Zero"`, returns scaled by 100 for numerical stability) paired with **Filtered Historical Simulation** (empirical standardized residual bootstrap, Barone-Adesi et al., 1999).
   * **`gjr_jump` (stress-test engine):** GJR-GARCH(1,1) Normal diffusion plus Merton compound Poisson jumps (`z_threshold=3.5`, `feed_jumps_into_vol=False` to avoid double-counting jump shocks into conditional variance).
   * Standard array contract: `days=365`, `paths=10_000`, `seed=42`, shape `(10_000, 366)` (Day 0 = $s_0$, `max_steps = 365`).
3. **Lending Environment & PPO Agent (`src/RL_model_V2.py`, `notebooks/3_RL_V2.ipynb`):**
   * **State vector ($s_t$):** 6 raw gauges (`log_ret_1d`, `sigma_t`, `min_margin`, `sys_leverage`, `buffer_ratio`, `lr_prev`), normalized via `VecNormalize`.
   * **Action space ($a_t$):** Continuous $a_t \in [-1, 1]$ mapped to $\text{LR}_t \in [1.30, 2.00]$ with a daily speed limit of $\pm 0.03$:
     $$\text{LR}_t = \text{clip}\!\left(1.65 + 0.35\,a_t,\; \text{LR}_{t-1} \pm 0.03\right)$$
   * **Protocol accounting:** Three borrower cohorts with safety cushions $k_i$, target debt $D_{i,t}^{\text{target}} = \frac{C_{i,t} P_t}{k_i \cdot \text{LR}_t}$, debt adjustment rate $\alpha = 0.25$, stability fee $r_b = 5\%$/year, DEX liquidation slippage, and Surplus Buffer insolvency termination ($B_{t+1} < 0$, terminal penalty `-10.0`).
   * **Canonical V2 run (`ppo_lbd5`):** `SEED = 42`, `TOTAL_TIMESTEPS = 200_000`, bad-debt penalty weight $\lambda_{\text{bd}} = 5.0$, $\text{LR}_0 = \text{LR}_{\text{ref}} = 1.50$.

---

### 3. Headline Results (`results/ppo/v2_gjr_fhs/`)

Comparison between **PPO (`ppo_lbd5`)** and the **`Static_1.50`** baseline (see the tracked CSV files for full metrics across policies):

| Evaluation Regime | Metric | `Static_1.50` | `PPO (ppo_lbd5)` | Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **`gjr_fhs`** (`summary_gjr_fhs.csv`) | Insolvency Rate | 7.25% | **6.00%** | −1.25 pp reduction |
| | Mean Bad Debt | $435.5k | **$286.2k** | ~34.3% reduction |
| | Net Cash | $218.4k | **$329.9k** | ~51.1% increase |
| | Capital Utilization | 77.98% | 72.55% | Modest trade-off for solvency |
| **`gjr_jump`** Stress (`summary_gjr_jump.csv`) | Insolvency Rate | 17.35% | **13.40%** | −3.95 pp reduction |
| | Mean Net Loss | −$652.7k | **−$261.8k** | Nearly 60% smaller loss |
| **Real ETH OOS** (`summary_real_eth.csv`) | Bad Debt / Fee Income | — | **$0 / $461.8k** | Zero bad debt on real test replay |

#### Key Visualizations

| GJR-GARCH + FHS Fan Chart | GJR-GARCH + Jump Stress Fan Chart |
| :---: | :---: |
| ![GJR-FHS fan chart](results/simulation/fan_gjr_fhs.png) | ![GJR-Jump fan chart](results/simulation/fan_gjr_jump.png) |

| Risk-Return Frontier — `gjr_fhs` | Risk-Return Frontier — `gjr_jump` (Stress) |
| :---: | :---: |
| ![GJR-FHS frontier](results/ppo/v2_gjr_fhs/frontier_gjr_fhs.png) | ![GJR-Jump frontier](results/ppo/v2_gjr_fhs/frontier_gjr_jump_stress.png) |

![Dynamic LR trajectories across OOS and real ETH paths](results/ppo/v2_gjr_fhs/dynamic_lr_traces.png)

---

### 4. Repository Structure

```text
.
├── config.py                                  # Relative path configuration anchored at ROOT
├── requirements.txt                           # Cross-platform Python dependencies
├── data/
│   ├── raw/                                   # Raw ETH parquet snapshots
│   └── processed/                             # eth_train.parquet, eth_test.parquet, split_stats.json
├── src/                                       # Pure importable logic (no top-level scripts)
│   ├── data_eth.py                            # ETH-USD loader, cleaning & chronological split
│   ├── gjr_garch.py                           # GJR-GARCH(1,1) engines (FHS / Skew-t / Jump)
│   ├── simulation.py                          # Vectorized baseline GBM simulation engine
│   ├── risk.py                                # VaR, CVaR/ES & tail-risk utilities
│   ├── chart.py                               # Fan chart & diagnostic plotting helpers
│   └── RL_model_V2.py                         # SkyLendingEnv & PPO V2 utilities
├── notebooks/                                 # Sequential pipeline runners & audits
│   ├── 1_Data.ipynb                           # Phase 1: Data ingestion & train/test split
│   ├── 2_MC_simulation_sandbox.ipynb          # Phase 2: MC engine generation & diagnostics
│   └── 3_RL_V2.ipynb                          # Phase 3: PPO V2 training, stress test & replay
├── results/
│   ├── simulation/                            # Fan charts, JSON metadata & real_eth_test_gjr.npz
│   └── ppo/
│       ├── ppo_model/                         # V1 baseline artifacts (PPO_model.zip, PPO_norm.pkl)
│       └── v2_gjr_fhs/                        # Canonical V2 artifacts (ppo_lbd5/, CSVs, plots)
├── test/                                      # Verification scripts & scratch notebooks
├── sandbox/                                   # Earlier drafts & feature-engineering prototype
└── docs/                                      # Reference papers (GJR-GARCH 1993 & application)
```

*(Note: Large `.npz` simulation banks such as `mc_gbm_normal.npz`, `mc_gjr_fhs.npz`, `mc_gjr_jump.npz`, `mc_gjr_skewt.npz`, and `*_sample.parquet` files are excluded via `.gitignore`. Regenerate them via Phase 2 or attach them to a **GitHub Release**.)*

---

### 5. Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/Emper0104/active-lr-adjustment-lending-protocols.git
cd active-lr-adjustment-lending-protocols

# 2. Create a virtual environment (developed on Python 3.11.0)
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run notebooks sequentially: 1_Data -> 2_MC_simulation_sandbox -> 3_RL_V2
jupyter notebook
```

*Evaluation note:* When running inference with saved Stable-Baselines3 policies, always load the matched normalization file alongside the weights (e.g., `best_model.zip` + `best_norm.pkl`).

---

### 6. Roadmap & References

* **Future Work:** Add a `Web3.py` keeper script to push $\text{LR}_t$ updates from the trained PPO policy to a Solidity risk-oracle contract on a local/Sepolia testnet, extend to multi-asset collateral pools (e.g., wstETH, WBTC), and model dynamic DEX liquidity stress.
* **References:**
  * Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). *On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks*. Journal of Finance.
  * Barone-Adesi, G., Giannopoulos, K., & Vosper, L. (1999). *VaR without correlations for portfolios of derivative securities* (Filtered Historical Simulation).
  * Merton, R. C. (1976). *Option pricing when underlying stock returns are discontinuous* (Jump-Diffusion).
  * MIT OCW 6.0002 — *Introduction to Computational Thinking and Data Science*.
  * Baseline vectorized GBM simulation and tail-risk conventions in `src/simulation.py` and `src/risk.py` are adapted from `jovanshernandez/monte-carlo-stock-sim` with 365-day crypto annualization.
