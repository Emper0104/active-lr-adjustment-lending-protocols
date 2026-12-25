# Đặc tả Module & Lưu đồ Môi trường Học tăng cường (RL) — Giao thức Sky

Tài liệu này quy định cả logic chuyển đổi trạng thái theo ngày ($t \to t+1$) của môi trường điều khiển Tỷ lệ Thanh lý ($\text{LR}_t$) cho giao thức Sky **và** cấu trúc tạo file Python độc lập (`.py`), không tạo notebook hoàn chỉnh.

---

## 1. Sản phẩm đầu ra & Quy tắc tạo file (Dành cho AI Agent)

Chỉ tạo **đúng các file Python độc lập** sau (tuyệt đối **không** tạo Jupyter notebook, script vẽ biểu đồ hay code mô phỏng Monte Carlo):

1. **`src/sky_env.py`**: Chứa lớp môi trường Gymnasium tùy chỉnh `SkyLendingEnv(gym.Env)` cài đặt đầy đủ logic của lưu đồ bên dưới.
2. **`src/rl_agent.py`**: Chứa các hàm tiện ích để huấn luyện, lưu/tải và đánh giá tác nhân PPO (`stable-baselines3`) với `SkyLendingEnv`.
3. **`sandbox_sky_rl.py`** *(tùy chọn kiểm thử)*: Script chạy thử độc lập kiểm tra `reset()`, `step()` và kịch bản sập giá ETH giả lập mà không cần nạp đủ 10.000 đường giá.

### Giao diện kết nối với Notebook có sẵn (File nén `.npz`)
* **Dữ liệu đầu vào:** File nén NumPy (ví dụ: `mc_gbm_normal.npz` hoặc `mc_gjr_fhs.npz`) gồm:
  * **`price_paths`**: kích thước `(10000, 366)`, `float32` — cột `0` là **`s0` (Ngày 0)**, các cột `1..365` là **365 ngày giá ETH mô phỏng** giai đoạn **19-12-2025 đến 19-12-2026**.
  * **`vol_paths`** *(tùy chọn nhưng khuyến nghị)*: kích thước `(10000, 366)`, `float32` — độ biến động trượt năm hóa ($\sigma_{10\text{d}}$) đã được tính nhân quả bằng chuỗi burn-in lịch sử trước `s0`.
* **Số bước mỗi tập:** Do `price_paths` có `366` cột (bao gồm `s0`), đặt **`max_steps = price_paths.shape[1] - 1` (`365`)** để bước `t` chuyển từ `t` sang `t + 1` (`t = 0 -> 1`, ..., `t = 364 -> 365`) không bao giờ bị lỗi `IndexError`.
* **Quy tắc độ chính xác:** Lưu trữ trên đĩa bằng `float32`, nhưng ép kiểu sang `float` / `np.float64` bên trong `SkyLendingEnv` khi cộng dồn lãi suất và quỹ dự phòng hằng ngày.
* **Ghi log:** Trả về dictionary `info` ở mỗi bước `step()` gồm `lr`, `fee_inc`, `liq_pen`, `e_pen`, `bad_d_pen`, `buffer`, `total_debt`, `liquidated_debt`, `penalty_captured` và `bad_debt`.

---

## 2. Đặc tả logic theo lưu đồ

### 2.1 Trạng thái đầu vào ($s_t$)

Tại đầu ngày $t$, môi trường trả về vector trạng thái cho chính sách PPO $\pi(a_t \mid s_t)$:
* Lợi suất log 1 ngày của ETH $\ln(P_t / P_{t-1})$ (`0.0` tại $t = 0$).
* $\sigma_t$: Độ biến động trượt của giá ETH (lấy từ `vol_paths[ep, t]` nếu được truyền vào).
* Biên độ an toàn nhỏ nhất giữa các nhóm vay còn hoạt động: $\min_i \left(\frac{\text{CR}_{i,t}}{\text{LR}_{t-1}} - 1\right)$.
* Tỷ lệ đòn bẩy toàn hệ thống: $\frac{\sum D_{i,t-1}}{\sum C_{i,t} P_t}$.
* Tỷ lệ Quỹ dự phòng thặng dư: $\frac{B_t}{\text{TVL}_0}$.
* $\text{LR}_{t-1}$: Tỷ lệ thanh lý đang áp dụng từ ngày hôm trước.

### 2.2 Hành động điều khiển & Động lực nợ của người vay

1. **Hành động điều khiển RL ($\text{LR}_t$):**
   Tác nhân PPO xuất hành động liên tục $a_t \in [-1, 1]$, quy đổi về dải $[1.30, 2.00]$ và giới hạn bước thay đổi tối đa $\pm 0.03$/ngày:
   $$\text{LR}_t = \text{clip}\!\left(1.65 + 0.35\,a_t,\; \text{LR}_{t-1} - 0.03,\; \text{LR}_{t-1} + 0.03\right)$$

2. **Nợ mục tiêu của người vay ($D_{i,t}^{\text{target}}$):**
   $$D_{i,t}^{\text{target}} = \frac{C_{i,t} \cdot P_t}{k_i \cdot \text{LR}_t}$$

3. **Cập nhật nợ thực tế ($D_{i,t}$):**
   $$D_{i,t} = (1 - \alpha)\,D_{i,t-1} + \alpha\,D_{i,t}^{\text{target}}, \qquad \alpha = 0.25$$

### 2.3 Hai nhánh xử lý song song ($1\text{ ngày}: P_t \to P_{t+1}$)

#### Nhánh A: Doanh thu phí giao thức & Thưởng lợi suất
1. **Doanh thu phí ổn định ($\text{Fee\_inc}$):**
   $$\text{Fee\_inc} = \sum_{i} D_{i,t} \cdot \frac{r_b}{365}$$
2. **Thưởng lợi suất ($\text{yield\_rew}$):**
   $$\text{yield\_rew} = 100 \cdot \frac{\text{Fee\_inc}}{\text{TVL}_0}$$

#### Nhánh B: Trôi nợ & Chuỗi kiểm tra thanh lý
1. **Trôi nợ (Tích lũy lãi suất):**
   $$D_{i,t+1}^- = D_{i,t}\!\left(1 + \frac{r_b}{365}\right)$$

2. **Kiểm tra điều kiện thanh lý:**
   $$\frac{C_{i,t} \cdot P_{t+1}}{D_{i,t+1}^-} < \text{LR}_t \text{ ?}$$
   * **Sai (An toàn):** $D_{i,t+1} = D_{i,t+1}^-$ và chuyển thẳng xuống Quyết toán cuối ngày.
   * **Đúng (Bị thanh lý):**
     Tính trượt giá đấu giá DEX $\delta_{\text{slip}} = \min\!\left(0.50,\; \frac{\Delta C_{\text{liq}} \cdot P_{t+1}}{L_{\text{DEX}}}\right)$ và giá trị USD thu hồi:
     $$V_{\text{rec}} = C_{i,t} \cdot P_{t+1} \cdot (1 - \delta_{\text{slip}})$$

3. **Phân loại 3 kết quả thanh lý:**
   * **Kiểm tra 1:** $V_{\text{rec}} \ge (1 + \lambda_{\text{liq}})\,D_{i,t+1}^-$ ?
     * **Đúng — Thanh lý toàn vẹn:**
       $$\Pi_{i,t+1} = \lambda_{\text{liq}}\,D_{i,t+1}^-, \qquad \text{liq\_pen} = 5 \cdot \frac{D_{i,t+1}^-}{\text{TVL}_0}$$
     * **Sai:** Chuyển sang Kiểm tra 2.
   * **Kiểm tra 2:** $V_{\text{rec}} \ge D_{i,t+1}^-$ ?
     * **Đúng — Xói mòn phí phạt:**
       $$\Pi_{i,t+1} = V_{\text{rec}} - D_{i,t+1}^-, \qquad \text{E\_pen} = 10 \cdot \frac{D_{i,t+1}^-}{\text{TVL}_0}$$
     * **Sai — Phát sinh Nợ xấu:**
       $$\text{BD}_{i,t+1} = D_{i,t+1}^- - V_{\text{rec}}, \qquad \text{bad\_D\_pen} = 50 \cdot \frac{\text{BD}_{i,t+1}}{\text{TVL}_0}$$

4. **Bổ sung lại thanh khoản sau thanh lý (Tùy chọn bảo vệ mô hình):**
   Nhóm bị thanh lý về $C_{i,t+1} = 0,\; D_{i,t+1} = 0$. Để tránh pool bị rỗng hoàn toàn sau một cú sập sớm, có thể cho nhóm này hồi phục chậm mỗi ngày (ví dụ `refill_rate = 0.05`):
   $$C_{i,t+1} = C_{i,t} + \text{refill\_rate} \cdot (C_{i,0} - C_{i,t})$$

### 2.4 Quyết toán cuối ngày & Kiểm tra khả năng thanh toán

1. **Điểm bước RL ($r_t$):**
   $$r_t = \text{yield\_rew} - (\text{liq\_pen} + \text{E\_pen} + \text{bad\_D\_pen}) - 0.05\,|\text{LR}_t - \text{LR}_{t-1}|$$

2. **Cập nhật Quỹ dự phòng thặng dư ($B_{t+1}$):**
   $$B_{t+1} = B_t + \text{Fee\_inc} + \sum \Pi_{i,t+1} - \sum \max\!\left(0,\; D_{i,t+1}^- - V_{\text{rec}}\right)$$

3. **Kiểm tra khả năng thanh toán ($B_{t+1} < 0$ ?):**
   * **Đúng (Mất thanh khoản — Kết thúc tập):** Trừ thêm phạt phá sản ($r_t \leftarrow r_t - 10.0$), đặt `terminated = True`, lưu điểm tập và gọi `env.reset()` cho tập mới.
   * **Sai (Đủ thanh khoản — Tiếp tục):** Cập nhật trạng thái sang ngày $t+1$ (đặt `truncated = True` khi `t + 1 == max_steps`).

---

## 3. Giao diện các file Python cần tạo

### File 1: `src/sky_env.py`
```python
class SkyLendingEnv(gym.Env):
    def __init__(
        self,
        price_paths: np.ndarray,                # kích thước (N, 366), cột 0 = s0
        vol_paths: np.ndarray | None = None,    # kích thước (N, 366), sigma_10d trượt
        lr_min: float = 1.30,
        lr_max: float = 2.00,
        lr_0: float = 1.50,
        lr_step_max: float = 0.03,
        r_b: float = 0.05,                      # Phí ổn định năm (5%)
        lambda_liq: float = 0.13,               # Phí phạt thanh lý (13%)
        alpha: float = 0.25,                    # Tốc độ điều chỉnh nợ mỗi ngày
        initial_buffer_ratio: float = 0.02,
        dex_liquidity_ratio: float = 0.80,
        refill_rate: float = 0.05,              # Tốc độ hồi phục ETH sau thanh lý
        seed: int | None = None,
    ): ...

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]: ...
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]: ...
```

### File 2: `src/rl_agent.py`
```python
def make_env(
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    **env_kwargs,
) -> SkyLendingEnv: ...

def train_ppo(
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    total_timesteps: int = 200_000,
    save_path: str | None = "models/ppo_sky_lr",
    ppo_kwargs: dict | None = None,
    env_kwargs: dict | None = None,
): ...

def evaluate_policy(
    model,
    price_paths: np.ndarray,
    vol_paths: np.ndarray | None = None,
    n_episodes: int = 50,
    env_kwargs: dict | None = None,
) -> dict: ...
```

### Ví dụ gọi hàm trong Notebook (Chỉ minh họa — Không tạo notebook)
```python
import numpy as np
from src.rl_agent import train_ppo, evaluate_policy

with np.load("simulation_results/mc_gbm_normal.npz", allow_pickle=False) as data:
    price_paths = data["price_paths"]  # (10000, 366), float32
    vol_paths = data["vol_paths"]      # (10000, 366), float32

train_P, eval_P = price_paths[:8000], price_paths[8000:]
train_V, eval_V = vol_paths[:8000], vol_paths[8000:]

model = train_ppo(train_P, vol_paths=train_V, total_timesteps=200_000)
metrics = evaluate_policy(model, eval_P, vol_paths=eval_V, n_episodes=100)
```