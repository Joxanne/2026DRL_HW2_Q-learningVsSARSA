# Q-learning vs SARSA — Cliff Walking

比較兩種經典表格式強化學習演算法在 **Cliff Walking** 環境中的學習行為，對應 Sutton & Barto (2018) 第 6.5 章內容。

---

## 實驗結果

### 獎勵曲線（50 次 run 平均）

![Reward Curve](report/rewards_comparison.png)

| 指標 | Q-learning | SARSA |
| --- | --- | --- |
| 最後 100 回合平均獎勵 | ≈ −51 | ≈ −27 |
| Sutton & Barto 教科書參考值 | ≈ −47 | ≈ −25 |
| 訓練穩定性 | 波動大 | 穩定 |

### 貪婪策略路徑 — Q-learning

![Q-learning Policy](report/ql_policy.gif)

學到**最短路徑（緊貼懸崖邊緣）**——純貪婪部署時最優，但 ε-greedy 訓練時風險較高。

### 貪婪策略路徑 — SARSA

![SARSA Policy](report/sarsa_policy.gif)

學到**遠離懸崖的保守路徑**——路徑較長，但 ε-greedy 訓練時幾乎不掉落懸崖。

---

## 環境說明

**Cliff Walking**：4 × 12 的格子世界。

```
[ row 0 ]  . . . . . . . . . . . .
[ row 1 ]  . . . . . . . . . . . .
[ row 2 ]  . . . . . . . . . . . .
[ row 3 ]  S C C C C C C C C C C G
```

| 符號 | 意義 |
| --- | --- |
| S | 起點 (3, 0) |
| G | 終點 (3, 11) |
| C | 懸崖 (3, 1)–(3, 10) |

**獎勵機制：** 每步 `−1`・掉入懸崖 `−100`（重置回起點）・到達終點時回合結束。

**動作空間：** 上 / 下 / 左 / 右（邊界限制不超出網格）。

---

## 演算法

### Q-learning（Off-policy，離策略）

$$Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\bigr]$$

TD 目標使用**下一狀態的最大 Q 值**，與實際採取的動作無關。  
結果：收斂至純貪婪策略下的最優路徑（沿懸崖邊）。

### SARSA（On-policy，同策略）

$$Q(s,a) \leftarrow Q(s,a) + \alpha\bigl[r + \gamma\, Q(s',a') - Q(s,a)\bigr]$$

TD 目標使用**實際採取的下一動作** a'（由 ε-greedy 決定）。  
結果：收斂至 ε-greedy 探索策略下的最優路徑（保守繞路）。

---

## 超參數

| 參數 | 值 |
| --- | --- |
| 學習率 α | 0.5 |
| 折扣因子 γ | 1.0 |
| 探索率 ε | 0.1 |
| 每次訓練回合數 | 500 |
| 獨立實驗次數 | 50 |

---

## 專案結構

```
.
├── main.py                 # 訓練入口
├── src/
│   ├── cliff_walking.py    # 環境
│   ├── agents.py           # BaseAgent / QLearningAgent / SarsaAgent
│   ├── train.py            # 多次實驗與平均
│   ├── analyze.py          # 獎勵曲線繪圖 + 策略列印
│   └── visualize.py        # GIF 動畫生成
├── report/
│   ├── rewards_comparison.png
│   ├── ql_policy.gif
│   ├── sarsa_policy.gif
│   └── analysis.md
└── spec/
    └── plan.md
```

---

## 執行方式

```bash
pip install numpy matplotlib pillow
python main.py
```

所有輸出圖表與 GIF 儲存於 `report/`。

---

## 核心結論

| 使用情境 | 建議演算法 |
| --- | --- |
| 部署時採用純貪婪策略（ε = 0） | **Q-learning** |
| 訓練即部署或需要安全保證（ε > 0） | **SARSA** |

當 ε → 0 時，兩種演算法的表現差距會消失，SARSA 同樣收斂至最優貪婪策略。

---

## 參考資料

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. §6.5 — Sarsa: On-policy TD Control.
