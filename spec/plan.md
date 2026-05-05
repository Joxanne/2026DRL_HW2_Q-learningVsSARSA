# HW2 實作規劃：Q-learning vs SARSA

## 一、專案結構

```
HW2_Q-learning_vs_SARSA/
├── spec/
│   └── plan.md          ← 本文件
├── env/
│   └── cliff_walking.py ← Cliff Walking 環境
├── agents/
│   ├── q_learning.py    ← Q-learning agent
│   └── sarsa.py         ← SARSA agent
├── utils/
│   └── plot.py          ← 繪圖工具
├── main.py              ← 訓練入口
└── report/
    └── analysis.md      ← 結果分析與討論
```

---

## 二、環境設計（cliff_walking.py）

### 網格規格
- 大小：4 × 12（rows × cols）
- 起點 S：(3, 0)（左下角）
- 終點 G：(3, 11)（右下角）
- 懸崖 C：(3, 1) ~ (3, 10)（底部中間區域）

### 狀態表示
- 狀態 = (row, col)，以 `row * 12 + col` 壓縮成整數索引
- 狀態空間大小：48

### 動作空間
| 動作 | 代號 | 方向     |
|------|------|----------|
| 0    | UP   | 上（row-1）|
| 1    | DOWN | 下（row+1）|
| 2    | LEFT | 左（col-1）|
| 3    | RIGHT| 右（col+1）|

邊界限制：不允許移出網格，超出邊界則停在原位。

### 獎勵機制
- 每步移動：`-1`
- 掉入懸崖：`-100`，並重置回起點（回合不結束）
- 到達終點 G：`-1`（最後一步仍計），回合結束

### 介面方法
```python
class CliffWalking:
    def reset() -> state
    def step(action) -> (next_state, reward, done)
    def render()          # 可選，視覺化當前位置
```

---

## 三、演算法設計

### 共用超參數
| 參數 | 符號 | 預設值 |
|------|------|--------|
| 學習率 | α | 0.1 |
| 折扣因子 | γ | 0.9 |
| 探索率 | ε | 0.1 |
| 訓練回合數 | N | 500 |

### 3-1 Q-learning（Off-policy）

**更新公式：**
```
Q(s, a) ← Q(s, a) + α * [r + γ * max_a' Q(s', a') - Q(s, a)]
```

- 更新目標使用下一狀態的**最大 Q 值**，與實際採取的動作無關。
- 動作選擇：ε-greedy。
- Q 表初始化：全零（48 × 4）。

**虛擬碼：**
```
for episode in range(N):
    s = env.reset()
    while not done:
        a = epsilon_greedy(Q, s)
        s', r, done = env.step(a)
        Q[s,a] += α * (r + γ * max(Q[s']) - Q[s,a])
        s = s'
```

### 3-2 SARSA（On-policy）

**更新公式：**
```
Q(s, a) ← Q(s, a) + α * [r + γ * Q(s', a') - Q(s, a)]
```

- 更新目標使用下一狀態**實際採取的動作** a'（同樣由 ε-greedy 決定）。
- 動作選擇：ε-greedy。
- Q 表初始化：全零（48 × 4）。

**虛擬碼：**
```
for episode in range(N):
    s = env.reset()
    a = epsilon_greedy(Q, s)
    while not done:
        s', r, done = env.step(a)
        a' = epsilon_greedy(Q, s')
        Q[s,a] += α * (r + γ * Q[s',a'] - Q[s,a])
        s, a = s', a'
```

---

## 四、訓練流程（main.py）

1. 初始化兩個 agent（Q-learning、SARSA）及共用環境
2. 各自獨立訓練 500 回合
3. 每回合記錄 **累積獎勵（total reward）**
4. 訓練結束後：
   - 擷取貪婪策略（greedy policy，ε=0 執行一次）
   - 記錄最優路徑

---

## 五、結果分析（plot.py & report）

### 5-1 學習曲線
- X 軸：回合數（Episode）
- Y 軸：每回合累積獎勵
- 同圖繪製 Q-learning（藍）與 SARSA（橘）
- 加上 moving average（window=10）平滑曲線

### 5-2 策略路徑視覺化
- 以 4×12 網格顯示箭頭方向（greedy policy）
- 標示 S、G、C 區域
- 分別輸出 Q-learning 與 SARSA 的最終路徑

### 5-3 討論重點
| 面向 | Q-learning | SARSA |
|------|-----------|-------|
| 更新方式 | Off-policy，max Q | On-policy，實際 a' |
| 預期路徑 | 貼近懸崖（最短路徑最優） | 遠離懸崖（保守安全路徑） |
| 訓練波動 | 較大（偶爾探索掉落懸崖） | 較小（策略反映探索代價） |
| 收斂速度 | 較快（直接逼近最優） | 較慢（受探索影響） |

---

## 六、實作順序

1. [ ] 實作 `env/cliff_walking.py`
2. [ ] 實作 `agents/q_learning.py`
3. [ ] 實作 `agents/sarsa.py`
4. [ ] 實作 `utils/plot.py`
5. [ ] 實作 `main.py` 並執行訓練
6. [ ] 生成圖表並撰寫 `report/analysis.md`

---

## 七、預期結論

- **Q-learning** 最終學到的路徑會沿懸崖邊緣行走（理論最優但風險高），訓練過程中因偶爾探索掉落懸崖而使每回合獎勵波動較大。
- **SARSA** 因更新時納入 ε-greedy 的探索成本，會學到遠離懸崖的保守路徑，訓練過程較穩定，但最終策略的路徑長度略長。
- 此差異是 Off-policy vs On-policy 的經典體現，與 Sutton & Barto 教科書第 6 章的分析結果一致。
