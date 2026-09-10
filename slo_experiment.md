# SLO / Goodput 实验说明

## 目标

测 Vena 与 LightX2V baseline 在不同负载下的 SLO 达成率(SLO attainment),
得出两个系统在 90% attainment 目标下能支撑的最大负载(max goodput)。
产出论文图:attainment vs 到达率(可加 P95 延迟 vs 到达率)。

## 实验配置

- **Workload**: Wan2.2 I2V 4-step,832x480,81 帧(与 Fig 13b 完全一致的配置)
- **硬件**: 8 x A10(两系统 GPU 总数严格相同)
- **系统 A**: Vena(动态调度开启,初始配比按默认)
- **系统 B**: LightX2V 单体部署(TP 多卡 + weight prefetch 开启,与论文 baseline 配置一致)
- **SLO 定义**: 请求端到端延迟 <= 150 s(从提交到拿到最终视频)
  - 该值待第一个速率点跑完后可校准:取 Vena 零负载延迟的 ~1.5 倍取整;
    两个系统必须用同一个绝对 SLO,不要各自相对定义

## 负载扫描

参考容量(Fig 13b 实测):LightX2V ~1.35 QPM ≈ 0.022 req/s;Vena ~4.6 QPM ≈ 0.077 req/s。

| 点 | 到达率 (req/s) | 说明 |
|----|---------------|------|
| 1  | 0.010         | 两系统均轻载 |
| 2  | 0.018         | baseline 接近饱和 |
| 3  | 0.028         | baseline 过载区 |
| 4  | 0.045         | |
| 5  | 0.065         | Vena 接近饱和 |
| 6  | 0.085         | Vena 过载区 |

每个速率点 x 每个系统 = 一次独立运行,共 12 次。
baseline 在点 4-6 预计 attainment 接近 0,每点完成 ~30 个请求确认即可提前中止。

## 每次运行的要求

1. **到达过程必须是泊松**:请求间隔从指数分布采样
   `interval = random.expovariate(rate)`,不要用固定间隔
2. **请求数**:每个点至少完成 **65 个**请求(前 5 个为 warm-up,统计时剔除,
   有效样本 >= 60);点 1-2 速率低、耗时长(65 个约 60-110 分钟),可放宽到
   **完成 45 个**(有效 40)
3. **每次运行前重置系统**:清空队列、恢复初始实例配比(Vena)或
   重启服务(baseline),避免上一个速率点的积压污染本次
4. **超时截断**:单请求超过 600 s 未完成,取消并记 `finish_ts` 为空(算 SLO violation),
   防止 baseline 高速率点跑不完
5. 所有请求用同一组 prompt 轮换即可,seed 固定与否不影响本实验

## 需要记录的数据(唯一交付物)

每个请求一行,汇总成一个 CSV(或每次运行一个文件,命名见下):

```csv
scheme,arrival_rate,req_id,arrival_ts,finish_ts
disagfusion,0.03,1,1721800000.123,1721800095.456
disagfusion,0.03,2,1721800031.789,1721800128.001
lightx2v,0.08,17,1721803210.555,
```

- `scheme`: `disagfusion` / `lightx2v`
- `arrival_rate`: 本次运行的目标到达率 (req/s)
- `arrival_ts` / `finish_ts`: Unix 时间戳(秒,保留毫秒);超时/失败的请求
  `finish_ts` 留空
- 文件命名:`slo_<scheme>_<rate>.csv`,或全部合并为 `slo_results.csv` 均可

**不需要**记录 GPU 利用率、队列长度等其他指标;有请求级时间戳即可算出
attainment、P50/P95、goodput 全部指标。

## 可选加测(数据可复用,不加跑)

- attainment vs SLO scale 图:同一批数据换 SLO 阈值重算即可,无需额外实验
- 若时间充裕,可在 0.018 与 0.028 之间补一个 0.022 点,让 baseline 的拐点更平滑

## 跑完后

把 CSV 发回即可,画图和论文文字由本地处理。
若某个速率点两系统 attainment 都是 100% 或都接近 0%,可以提前中止该点后续
请求,注明即可。
