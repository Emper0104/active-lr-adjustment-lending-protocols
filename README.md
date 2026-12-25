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
