# 南极威德尔海海冰运动轨迹预测大屏

基于 NSIDC-0116 v4 海冰漂移数据的交互式预测大屏。下载完整运行包后，可在自己的电脑上进行预测与历史回测，无需云服务器或 API 密钥。

## 在线预报大屏

[直接打开 GitHub Pages](https://jacksonalexxander.github.io/weddell-seaice-dashboard/)

在线版显示已训练的 SimVP、Ridge、Random Forest 和试验性 ConvLSTM、SimVP + ConvLSTM 生成的 24、48、72 小时漂移场和轨迹，可下载像元预报 JSON。起报时间以 OSI SAF 观测结束时刻为准。历史回测面板提供 2025 年上半年固定像元的观测与预测对比。自选归档日期与像元的回测、FastAPI 推理接口可通过完整运行包使用。

漂移场地图可切换 **48 年平均密集度**、**漂移速度**和**卫星底图**。白色箭头表示当前所选观测或预测场，金色线段表示选中像元的预测轨迹。地图从 75°W 至 20°E，60°S 至 83°S，采用以 30°W 为中央经线的南极等面积投影。运动图层沿用 NSIDC-0116 的 25 km 网格。

- 卫星底图取自 [PGC Antarctic Composite Basemap](https://overlord.pgc.umn.edu/arcgis/rest/services/imagery/ant_pgc_composite_mosaic/MapServer)，由 USGS、BAS、NASA 和 PGC 提供的 Landsat LIMA 及 MODIS 镶嵌影像，经区域裁切、重投影和冰盖、冰架色调区分后发布。
- 陆地、冰盖和冰架掩膜派生自 [SCAR Antarctic Digital Database v7.13](https://doi.org/10.5285/96ffb7ba-69a9-4ec3-aede-07e746f1555a)，Gerrish 等（2026），[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 平均密集度采用作者 MATLAB 成果 `weddell_48yr_mean_fields_1978_2025.mat` 中的原始 `concMean`，来源为 [NOAA/NSIDC Sea Ice Index v4](https://doi.org/10.7265/a98x-0f50)（Fetterer 等，2025）。覆盖 1978-10-26 至 2025-12-30，使用月均资料按日数加权。按参考图的 15% 门槛着色。网页发布裁切后的地图图层。输入说明和处理程序见 `scripts/build_weddell_map.py --help`。

GitHub Pages 构建设置 `VITE_GITHUB_PAGES=1`，使用 `scripts/export_pages.py` 生成预报数据。带 `--refresh` 时从 OSI SAF 读取近期观测，带 `--snapshot` 时读取经验证的本地观测批次。

在线版打开时及打开后每 5 分钟检查最新发布批次，也可在页面点击「检查新批次」。预报有效期从观测结束时刻计。独立运行 `scripts/publish_pages_forecast.py` 可以使用已授权 GitHub CLI 将更新的 OSI SAF 观测推理结果发布到 `gh-pages`；相同观测时间的批次会跳过。运行依赖为 `requirements.txt` 和 `certifi`，完整参数见 `--help`。

## ConvLSTM 回测与近期试验

[在线版](https://jacksonalexxander.github.io/weddell-seaice-dashboard/) 顶部的「ConvLSTM 回测」提供 2022–2025 年共同样本对比，可选择日期与格点，查看前 6 日邻域 SAR 覆盖、24 小时轨迹、按年和全期的矢量误差，并下载 CSV。[训练、评分及复现说明](docs/ConvLSTM回测.md)

在原版 SimVP 的 73,869 个共同有效日格点上，以 NSIDC-0116 为参考，单位为 cm/s。

| 24 小时历史预测 | 矢量 MAE | 矢量 RMSE |
|---|---:|---:|
| 原版 SimVP | 8.6519 | 10.4059 |
| ConvLSTM 单源 | 8.3329 | 10.0079 |
| 双源网络遮蔽 SAR | 8.3479 | 10.0155 |
| 双源网络加入 SAR | 8.3636 | 10.0271 |
| SimVP 与双源 ConvLSTM 组合 | **8.3092** | **9.9784** |

组合模型四年均优于原版 SimVP，但同一网络接入 SAR 后的总体误差略升。页面同时保留遮蔽对照。近期预报保持原有的 Random Forest 默认选项，SimVP 是历史回测基线。近期试验以 OSI SAF 为输入，缺少同期 SAR，历史回测没有检验近期预报精度。

## 多因子逐年回测

在线大屏的「多因子逐年回测」可以选择岭回归多因子实验或 Antigravity 评审的 SimVP 实验。选择日期和格点可从同一起点对比 NSIDC 实测与模型预测的 24 小时漂移轨迹，并查看该格点在当年所有有效日期上的矢量 MAE 和 RMSE。轨迹由当日的日均漂移矢量线性积分。

### 岭回归多因子（1998–2025）

验证年份可查看区域日平均漂移速率、区域逐格矢量 RMSE / MAE、分组贡献，以及同样本上的五种基准或模型配置。每日输入包含前一至两日的状态，实时发布延迟需另行验证。

模型以 NSIDC-0116 的 25 km 南极 EASE-Grid 漂移为验证目标。为匹配 GLORYS 覆盖和缩小输入下载范围，从原网格每隔 10 行、10 列取候选格点，并要求 1993 年该点至少有 5% 的日记录有效。各阶段统一使用漂移观测和全部驱动数据均有效的日格点。矢量 RMSE 按样本计算 `sqrt(mean((u_pred-u_obs)^2 + (v_pred-v_obs)^2))`，对比曲线则显示共同样本的日平均速率。观测缺测的日期和格点不参与评分。

- **历史漂移基线**使用前两日漂移、位置和季节项。
- **加入风场**使用 NOAA NCEP/NCAR Reanalysis 1 的前一日 10 米日均风，双线性插值至候选格点。[NOAA PSL](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
- **加入表层流**使用 GLORYS12V1 离海面约 0.49 米的前一日东西向、南北向流速，取最近格点。[Copernicus Marine GLORYS12V1](https://doi.org/10.48670/moi-00021)
- **加入逐日冰况**使用 GLORYS12V1 前一日冰浓度、两日浓度变化及其与风、流、漂移的交互项。[Copernicus Marine 产品说明](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description)

风和流均旋转到 NSIDC 南极网格坐标并转换为 cm/s。[NSIDC 矢量转换说明](https://nsidc.org/data/user-resources/help-center/how-convert-horizontal-and-vertical-components-east-and-north)

1993–1997 年用于启动训练和校准。验证年的特征标准化、系数和正则化强度均用此前年度确定。每年评分完成后，将该年实测和回测误差纳入下一年度校准。预测贡献是各特征组对拟合矢量的均方根幅度占比，交互项计入冰况组。组间相关性会影响比例，其增量表现可从相同样本的逐组回测误差判断。

复现需要 Python 及 `numpy`、`scipy`、`netCDF4`、`numcodecs`。将 `NSIDC_ROOT` 指向包含各年份 NetCDF 的数据目录，在仓库根目录运行以下命令。

```sh
for part in motion wind current ice; do
  python3 scripts/prepare_daily_factors.py --nsidc-root "$NSIDC_ROOT" \
    --work-dir .cache/factor-inputs --part "$part" || exit
done
python3 scripts/run_factor_backtest.py --inputs .cache/factor-inputs \
  --snapshot dashboard/public/snapshots/factor-backtest.json --local-output .cache/factor-predictions
python3 scripts/export_factor_trajectories.py --predictions .cache/factor-predictions \
  --grid .cache/factor-inputs/grid.npz --snapshot dashboard/public/snapshots/factor-backtest.json \
  --out-dir dashboard/public/snapshots/factor-trajectories
```

同一目录的 `factor-weights.json` 保存 1993–2025 年重训后的四组模型参数。`src/factor_model.py` 的 `design_matrix` 和 `DriftFit.from_dict(...).predict(...)` 用于同口径推理。逐格点回测记录由复现命令保存到本地。当前在线 24–72 小时预报依赖近期 OSI SAF 观测，多因子结果适用于已匹配重分析输入的历史日期。

### SimVP（2022–2025，Antigravity 评审）

五个阶段使用同一批 73,869 组有效日格点。原版 SimVP 使用固定权重输出次日漂移，后续阶段先进行历史残差校准，再依次加入前一日 NOAA 10 米风、DUACS DT2024 海表绝对地转流速和前两日 GLORYS 逐日冰浓度。每个测试年只用此前数据拟合校准。页面可叠加五阶段轨迹，并查看共用样本的格点年度误差和区域年度误差。

发布文件 `simvp-backtest.json` 和 `simvp-trajectories/YYYY.json` 由 `scripts/export_simvp_backtest.py` 从独立评审使用的 `audit-protocol.json`、`predictions/YYYY.npz` 及抽样格点 `grid.npz` 导出。误差在日均 `u`、`v` 矢量上计算，单位为 cm/s。

## 下载前请阅读

© 2026 JacksonAlexXander。完整包可公开下载，用于个人学习、非商业教学和非商业科研。引用时请注明作者、项目链接、版本和数据来源。商用、转载、镜像、再分发及对外部署须事先取得作者书面许可。分享请发送官方链接。

[使用许可与知识产权声明](LICENSE.md) · [下载与使用隐私说明](PRIVACY.md)

**[查看最新完整安装包与校验文件](https://github.com/JacksonAlexXander/weddell-seaice-dashboard/releases/latest)**

完整 ZIP 包含历史数据、已训练权重、近期观测缓存、启动脚本和已构建的大屏。请在 Releases 中选择带
`-full.zip` 的文件。GitHub 自动生成的 `Source code (zip)` 仅供查看源码。
模型选择、训练过程、独立测试结果和论文见[训练与回测记录](docs/训练与回测.md)。

作者可从本机开放临时浏览器演示，也可将完整包部署到支持 Python 的长期托管服务。见[浏览器演示与部署](docs/浏览器演示与部署.md)。

## 快速开始

1. 安装 **Python 3.13（64 位）**：[官方下载](https://www.python.org/downloads/)。Windows 安装时勾选 Python Launcher 与 Add Python to PATH。
2. 将完整安装包解压到本地文件夹，然后进入解压出的 `weddell-seaice-dashboard` 目录。
3. 按系统启动：

| 系统 | 启动方式 |
| --- | --- |
| Windows 10/11（64 位） | 双击 `start-windows.bat` |
| macOS | 在终端进入解压目录，执行 `bash start-macos.command` |
| Linux（64 位） | 在终端进入解压目录，执行 `bash start-linux.sh` |

首次启动会自动创建项目内的 `.venv` 并联网安装依赖，可能需要数分钟。之后会启动本地服务并打开浏览器：**http://127.0.0.1:8000/**。使用时保持启动窗口打开，按 `Ctrl+C` 停止服务。

建议至少 8 GB 内存、预留 6 GB 磁盘空间。无需独立显卡；CPU 可运行。安装依赖后可用本地观测缓存预测和回测。更新近期观测需要联网访问 MET Norway 数据服务。此版本已在 macOS Apple Silicon + Python 3.13 上验证；Windows/Linux 提供启动入口，尚未进行实机验证。

如果 8000 端口已被占用，可选择 8765：

```bash
# macOS / Linux
python3 start.py --port 8765
# Windows
py -3.13 start.py --port 8765
```

## 近期预报

1. 进入「近期预报」，点击「更新近期观测」获取 EUMETSAT OSI SAF 最新的连续 10 日观测。
2. 选 SimVP、Ridge 或 Random Forest，再选 24、48 或 72 小时。通过地图选有近期观测的像元。
3. 点击「一键运行预测」。查看轨迹、每日 u/v 和预报有效截止时刻，或下载 JSON。
4. 切到地图「预测」查看所选时效的区域漂移场。切到「归档回测」可继续用 1978–2025 年历史数据对比。

时效从**实际观测结束时刻**算起。卫星数据有发布时间差，界面会说明所选轨迹是否延伸到当前时刻之后。
SimVP 直接输出多日预测，Ridge 与 Random Forest 使用首日预测递推。点击预测只运行已训练权重。
[近期数据、接口与预报口径](docs/近期预报.md)

## 数据与结果口径

- 数据：NSIDC-0116 v4，威德尔海子集，1978–2025 年，116 × 158 网格。
- 来源为 Tschudi、Meier 和 Stewart（2019）的 NSIDC-0116 v4，由 NASA NSIDC DAAC 分发。包内数据为 60°W–20°E、60°S–83°S 的威德尔海子集。[数据 DOI](https://doi.org/10.5067/INAWUWO7QH7B) · [NSIDC 数据引用指南](https://nsidc.org/data/data-programs/nsidc-daac/citing-nsidc-daac)
- NSIDC 归档覆盖 1978-10-25 至 2025-12-30。近期模式使用独立的 OSI SAF 缓存，更新观测需要联网。
- 轨迹由日平均预测矢量在 EPSG:3409 网格上分段积分，再反投影到经纬度。
- 模型误差、不确定性和历史评估指标在界面中展示。

## 文件结构

```text
start.py / start-*.bat / start-*.command / start-*.sh  启动入口
requirements.txt                                    Python 推理依赖
backend/                                            FastAPI 服务及测试
src/                                                数据处理、模型与推理源代码
dashboard/src/                                      Vue + ECharts 前端源代码
dashboard/dist/                                     已构建前端，无需安装 Node.js
data/processed/                                     历史海冰数据与评估产物（完整包）
models/                                             已训练模型（完整包）
docs/                                               API 契约与设计说明
```

## 开发与排错

前端开发见 `dashboard/README.md`。服务启动后，API 文档位于 `http://127.0.0.1:8000/docs`。

- “Missing runtime assets”：检查 `models/`、`data/processed/` 和 `dashboard/dist/` 是否齐全。
- 安装依赖失败：确认 Python 为 3.13 64 位、网络可连接 PyPI，重试启动即可。不要复制其他电脑的 `.venv`。
- 无效像元：在地图上选有观测数据的海冰像元，或恢复默认行列号。
- 停止后页面不能预测：重新运行启动脚本。
- `127.0.0.1` 指当前电脑。可将本目录复制到其他电脑并在本机启动。

开发者可在已安装运行依赖后，额外安装 `httpx` 与 `pytest`，运行 `scripts/qa/smoke_api.py` 和 `backend/tests`。
