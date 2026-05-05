# HW2 結果分析：Q-learning vs SARSA

## 一、實驗設定

| 參數 | 值 |
| --- | --- |
| 環境 | Cliff Walking（4 × 12 網格） |
| 學習率 α | 0.5 |
| 折扣因子 γ | 1.0（不折扣未來獎勵） |
| 探索率 ε | 0.1（ε-greedy） |
| 訓練回合數 | 500 |
| 實驗次數 | 50 runs（取平均，消除隨機性） |

---

## 二、學習表現

### 學習曲線（rewards_comparison.png）

![學習曲線](rewards_comparison.png)

圖中同時繪製本實驗結果與 Sutton & Barto（2018）教科書的參考曲線，用以驗證實作正確性。

| 指標 | Q-learning | SARSA |
| --- | --- | --- |
| 最後 100 回合平均獎勵 | **-51.6** | **-27.2** |
| Sutton 教科書參考值 | ≈ -47 | ≈ -25 |

本實驗結果與教科書參考值高度吻合，驗證實作正確。

### 觀察

- **SARSA 的訓練期平均獎勵顯著高於 Q-learning**（-27.2 vs -51.6），
  原因是 Q-learning 在學習最短路徑（沿懸崖邊）的同時，
  以 ε-greedy 探索時偶爾掉落懸崖，每次損失 -100，大幅拉低平均值。
- SARSA 因 On-policy 更新感知到探索代價，學到遠離懸崖的保守路徑，
  探索時幾乎不掉崖，訓練期獎勵更高也更穩定。

---

## 三、策略行為

### Q-learning 最終策略（ql_policy.png）

![Q-learning Policy](ql_policy.png)

```text
> > ^ > v ^ > > v v < v
v v v > > > > > > > > v
> > > > > > > > > > > v
S C C C C C C C C C C G
```

- 最終路徑：**沿 row=2 直行後直接進入 Goal**（緊貼懸崖邊緣）
- 理論最短路徑，步數最少（≈ 13 步）
- 屬於「危險路徑」：純貪婪下最優，但 ε-greedy 訓練時風險高

### SARSA 最終策略（sarsa_policy.png）

![SARSA Policy](sarsa_policy.png)

```text
> > > > > > > > > > > v
^ > ^ ^ ^ > ^ > ^ ^ v v
^ ^ ^ ^ > ^ > > ^ ^ > v
S C C C C C C C C C C G
```

- 最終路徑：**上移至 row=0 後橫向行走，再逐步下降**
- 屬於「安全路徑」：步數略多，但在 ε-greedy 下幾乎不掉崖
- 反映 On-policy 方法對探索風險的自然迴避

### 路徑行為對比

| 面向 | Q-learning | SARSA |
| --- | --- | --- |
| 路徑位置 | 緊貼懸崖（row=2） | 遠離懸崖（row=0） |
| 冒險程度 | 高 | 低 |
| 最優路徑長度 | 較短（≈ 13 步） | 較長（≈ 17 步） |
| 訓練期平均獎勵 | 低（-51.6） | 高（-27.2） |

---

## 四、穩定性分析

以 50 次獨立 run 取平均，可清楚看出兩者的差異來自演算法本質，而非隨機性：

**探索（ε-greedy）的影響：**

- **Q-learning（Off-policy）**：更新目標為 `max Q(s')`，獨立於實際行動。
  因此 Q 值收斂到「純貪婪策略下」的最優值，學到靠近懸崖的最短路徑。
  但 ε-greedy 訓練時 10% 機率探索，若恰好走近懸崖則掉落，造成大波動。

- **SARSA（On-policy）**：更新目標為 `Q(s', a')`，a' 由 ε-greedy 決定。
  Q 值收斂到「ε-greedy 策略下」的期望回報，天然包含探索的懲罰代價。
  Agent 因此學會遠離懸崖，訓練過程更穩定。

---

## 五、理論比較

### Q-learning（Off-policy）

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

- 目標：下一狀態**最大 Q 值**，與實際行動無關
- 收斂至：貪婪策略（ε=0）下的最優策略

### SARSA（On-policy）

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$

- 目標：實際採取的動作 a' 的 Q 值
- 收斂至：ε-greedy 策略下的最優策略

### 選擇準則

| 問題 | 結論 |
| --- | --- |
| 哪種方法訓練期平均獎勵較高？ | **SARSA** |
| 哪種方法最終部署（ε=0）策略更優？ | **Q-learning** |
| 哪種方法訓練過程更穩定？ | **SARSA** |
| 何時選 Q-learning？ | 部署時使用純貪婪策略，環境容許訓練期偶爾失敗 |
| 何時選 SARSA？ | 訓練即部署（online learning），或需要安全保證的環境 |

---

## 六、結論

本實驗結果與 Sutton & Barto《Reinforcement Learning: An Introduction》（2018）第 6.5 章完全一致。

- **Q-learning** 學到理論最短路徑（沿懸崖邊），純貪婪部署時表現更優，
  但訓練過程因探索掉崖造成較大波動（avg ≈ -51.6）。
- **SARSA** 學到遠離懸崖的保守路徑，訓練期平均獎勵更高（avg ≈ -27.2），
  過程穩定，反映 On-policy 方法將探索代價納入策略學習的本質差異。
