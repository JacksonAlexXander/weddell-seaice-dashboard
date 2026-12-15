# 威德尔海 24 小时海冰漂移实验

在线版顶部的「ConvLSTM 回测」可选择年、日期和格点。区域曲线取共同格点速率大小的算术平均。表格先逐格求预测矢量与参考矢量之差的长度，再求均值（矢量 MAE）或均方根（矢量 RMSE）。两者的单位都是 cm/s。轨迹按日均速度直线积分，1 cm/s 对应 0.864 km/天。轨迹中间点没有逐小时观测含义。

## 数据与时间

- 目标为 [NASA NSIDC-0116 v4](https://doi.org/10.5067/INAWUWO7QH7B) 南极 EASE 网格日漂移 u、v。取威德尔海区域 116 × 158 网格。训练使用 1993–2020 年，与既有多因子实验的起始年份一致。
- 辅助输入为 [Copernicus Marine SAR 海冰漂移](https://doi.org/10.48670/mds-00328) 南半球 10 km 原生投影日合成，版本 cmems_obs-si_glo_phy-drift-south_my_l4_P1D-m_202311。使用 2014 年起的可用记录。截至 2025 年末有两套数据可联合回测。未用 2026 年 SAR 填补早期空缺。
- 根据参考日给记录编号。预测日期 D 的输入仅使用 D−6 到 D−1。SAR 的时间窗结束于其参考日，time_last 也须不晚于该日截止时间。两种日产品的采样时间和发布延迟不同，该试验评估归档日序列上的次日预测。不能据此声称业务现场能提前整整 24 小时获取相同输入。
- 用经纬度把 SAR 中心点投影至 EPSG:3409，按最近 25 km 网格中心汇集，保留分量配对且样本数为正、状态正常或低质量、各轴绝对值不超过 80 km 的记录。以同格有效 SAR 网格的均值表示当地日位移。南极投影中央经线由东经 45° 变为 0°，对应近似换算为 u = (dX + dY)/(√2 × 0.864)，v = (dY − dX)/(√2 × 0.864)。采用投影分量和名义距离，未另做局部投影尺度订正。
- 以每隔 5 个 NSIDC 格点的 24 × 32 空间序列训练。每个中心保留该 25 km 格点的原始分量，另加 5 × 5 邻域分量均值、覆盖比例和有效标记。循环层中心的间距约 125 km。2014 年以前及没有 SAR 时，数值与标记均为 0。整日缺失的 NSIDC 历史窗口不用于训练。页面中的 SAR 六日条只描述所选中心附近的覆盖，卷积核还会利用更远的格点。

## 训练与比较

每帧 16 个通道含两套漂移特征、年周期正余弦和相对位置。ConvLSTM 的四组门由空间卷积计算，隐藏层宽度 16，卷积读出与当前帧的线性通道相加。用 AdamW 最小化有观测格点上的平方矢量误差与平滑矢量距离的加权和。双源训练以 30% 概率对整段历史屏蔽 SAR。只在缺测位置及遮蔽试验中将对应输入标记为缺失。

比较 3 × 3 和 5 × 5 门卷积以及两者等权平均。2021 年验证集用于各网络选轮次、按单源及双源 MAE 和 RMSE 之和选择同一网络配置，以及估计组合权重。以逐格矢量平方误差最小化，限制双源权重在 0 到 1 之间。冻结选择后再计分。原版 SimVP 使用其已有的 10 日历史预测，ConvLSTM 使用 6 日。各模型的输入长度和架构有别，解读 SAR 增量时应单独比较同权重开关。

| 阶段 | 解读 |
|---|---|
| 原版 SimVP | 沿用原始 24 小时模型的归档预测 |
| ConvLSTM · NSIDC | 同一训练方案，仅使用 NSIDC 漂移及日历、位置 |
| 双源网络 · 隐去 SAR | 用双源权重推理时隐藏全部 SAR 输入 |
| ConvLSTM · NSIDC + SAR | 与上一行使用完全相同的权重并输入可用的历史 SAR |
| SimVP + 双源 ConvLSTM | 按 2021 年固定系数对两组预测矢量做加权平均 |

2022–2025 年测试沿用既有 SimVP 多因子比较的日期和格点集合，计 73,869 个共同有效样本。该集合受原实验风、流、冰况可用性约束。新网络不使用风、流和冰浓度作为输入。比较范围限于候选点中的共同样本，不代表全海域。原项目曾使用此测试期，因而这属于历史对照，不能代替未来独立样本检验。之前的 Antigravity 评审只涉及旧版实验。

公开表格取未舍入预测计算，下载的逐格矢量保留四位小数。按年份分层、每 14 个日历日成块，将同一块内所有格点共同重采样 2,000 次，报告误差差值的 2.5% 和 97.5% 分位数。区间刻画这批样本的波动，不涵盖参考产品系统偏差、模型重训差异或跨产品迁移误差。

## 结果与限制

2021 年的 20,083 个验证样本选中了两个窗口等权平均。组合权重为双源 ConvLSTM 70.4983% 和 SimVP 29.5017%。测试期共 9,573 个样本在前一日附近 5 × 5 个格点内有 SAR，约占 13.0%。其余样本在更早几日或较远邻域仍可能有 SAR。

| 年份 | 共同样本 | SimVP MAE | 组合 MAE | SimVP RMSE | 组合 RMSE |
|---|---:|---:|---:|---:|---:|
| 2022 | 19,014 | 8.8508 | 8.5575 | 10.5508 | 10.1834 |
| 2023 | 17,666 | 8.7500 | 8.2499 | 10.5186 | 9.8980 |
| 2024 | 17,365 | 9.0936 | 8.7972 | 10.8744 | 10.5024 |
| 2025 | 19,824 | 7.9868 | 7.6965 | 9.7228 | 9.3609 |
| 全期 | 73,869 | 8.6519 | 8.3092 | 10.4059 | 9.9784 |

组合相对原版的 RMSE 差值 95% 区间为 [−0.5020, −0.3464] cm/s。相同双源网络开启 SAR 相对遮蔽时的区间为 [+0.0033, +0.0192] cm/s。当前处理方式没有显示额外的 SAR 收益。不能由此推断 SAR 产品本身不准确。2023 年单源 ConvLSTM 的 MAE 和 RMSE 均低于组合结果。

## 近期试验

近期模式仍按 EUMETSAT OSI SAF 观测结束时刻起报。使用最近 6 帧投影至训练网格的 48 小时平均漂移，SAR 输入保持缺测。对 25 组错开的行列起点共享网络，逐点恢复 116 × 158 输出。首日直接预测，第二和第三日使用前一天预测递推，固定最近观测掩膜。近期组合选项逐日按上述系数加权 ConvLSTM 和 SimVP 预报场。该模式没有按近期 OSI SAF 独立评分。保留原有默认模型，若试验权重不可用则不提供额外选项。

## 复核

在仓库根目录安装 requirements.txt 中的模型依赖。核对网站发布的日期、格点、观测、原始 SimVP 和五组指标可直接执行

```sh
python3 scripts/convlstm/verify.py dashboard/public/snapshots dashboard/public/snapshots
```

重训需要本机科研归档。DATA 含 NSIDC0116_Weddell_Sea_Ice_Motion 与 Copernicus_SAR_威德尔海海冰漂移_10km 两个年度 NetCDF 子目录。PREV 指向此前 SimVP 实验目录，含 base/2021.npz 与 predictions/2022.npz 至 2025.npz。GRID 指向同一实验 inputs/grid.npz。WORK 为输出目录。

```sh
python3 scripts/convlstm/prepare.py "$DATA" "$WORK" nsidc
python3 scripts/convlstm/prepare.py "$DATA" "$WORK" sar
python3 scripts/convlstm/train.py "$WORK" --epochs 14 --name ns --no-sar
python3 scripts/convlstm/train.py "$WORK" --epochs 14 --name dual
python3 scripts/convlstm/train.py "$WORK" --kernel 5 --seed 9287 --epochs 18 --name ns5 --no-sar
python3 scripts/convlstm/train.py "$WORK" --kernel 5 --seed 9287 --epochs 18 --name dual5
python3 scripts/convlstm/evaluate.py --compare-kernels --work "$WORK" --simvp "$PREV" --grid "$GRID" --out "$WORK/snapshots"
python3 scripts/convlstm/verify.py "$WORK/snapshots" dashboard/public/snapshots
```

不同硬件和数值库可能造成训练结果变化。发布权重与 SHA-256 清单位于 scripts/convlstm/weights。导出器在写入近期批次前核对权重、日期及观测场。
