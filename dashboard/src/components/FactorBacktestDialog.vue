<script setup>
import { saveIceCsv } from '../utils/iceCsv.js'
import { computed, onBeforeUnmount, reactive, ref, shallowRef, watch } from 'vue'
import { useEChart } from '../composables/useEChart.js'
import { baseGrid, baseTooltip, C, catAxis, legendStyle, valAxis } from '../charts/theme.js'
import FactorTrajectoryPanel from './FactorTrajectoryPanel.vue'

const dialog = ref(null)
const chartEl = ref(null)
const dataset = ref('factor')
const snapshots = shallowRef({})
const selections = reactive({
  factor: { year: null, stage: 'ice' },
  simvp: { year: null, stage: 'original' },
  convlstm: { year: null, stage: 'blend' },
})
const pooled = ref(true)
const loading = ref(false)
const error = ref('')
const groupNames = { history: '历史漂移、季节与位置', wind: '风场', current: '表层流', ice: '逐日冰况及交互' }
let request

const simvp = computed(() => dataset.value === 'simvp')
const convlstm = computed(() => dataset.value === 'convlstm')
const compareModels = computed(() => simvp.value || convlstm.value)
const snapshot = computed(() => snapshots.value[dataset.value])
const selection = computed(() => selections[dataset.value])
const year = computed(() => selection.value.year)
const stage = computed(() => selection.value.stage)
const record = computed(() => snapshot.value?.years.find((entry) => entry.year === year.value))
const scoringStage = computed(() => stage.value === 'rolling' ? record.value?.rolling_stage : stage.value)
const shares = computed(() => record.value?.weights?.[scoringStage.value])
const scoreDigits = computed(() => compareModels.value ? 4 : 3)
const observation = computed(() => convlstm.value ? 'NSIDC 参考' : 'NSIDC 实测')
const validationNotes = computed(() => {
  const data = snapshot.value
  if (!convlstm.value || !record.value || !data?.paired_delta_ci95) return null
  const shown = pooled.value ? data : record.value
  const count = pooled.value ? data.samples : record.value.n
  const difference = (key, from, to) => {
    const score = id => pooled.value ? data['pooled_' + key][id] : record.value.scores[id][key]
    return (score(to) - score(from)).toFixed(4)
  }
  const interval = (pair, key) => {
    const [lo, hi] = data.paired_delta_ci95[pair][key]
    return '[' + lo.toFixed(4) + ', ' + hi.toFixed(4) + ']'
  }
  return {
    n: shown.sar_context_n.toLocaleString(),
    percent: (100 * shown.sar_context_n / count).toFixed(1),
    alpha: (data.calibration.alpha * 100).toFixed(1),
    mae: difference('mae', 'masked', 'fusion'), rmse: difference('rmse', 'masked', 'fusion'),
    sarCI: interval('masked->fusion', 'rmse'), blendCI: interval('original->blend', 'rmse'),
  }
})
const comparisons = computed(() => {
  if (!convlstm.value || !record.value) return []
  return ['mae', 'rmse'].map((key) => {
    const score = (id) => pooled.value ? snapshot.value[`pooled_${key}`][id] : record.value.scores[id][key]
    const baseline = score('original')
    const value = score(stage.value)
    const change = Number((value - baseline).toFixed(4))
    return {
      metric: key.toUpperCase(), value, baseline,
      direction: change < 0 ? 'lower' : change > 0 ? 'higher' : '',
      label: change ? `${change < 0 ? '降低' : '增加'} ${Math.abs(change).toFixed(4)}` : '持平',
    }
  })
})

function saveScores() {
  const data = snapshot.value
  const rows = [['验证年份', '模型', '样本数', '前一日邻域有SAR的样本数', '矢量MAE(cm/s)', '矢量RMSE(cm/s)']]
  for (const id of data.stages) {
    for (const y of data.years) {
      rows.push([y.year, data.labels[id], y.n, y.sar_context_n, y.scores[id].mae, y.scores[id].rmse])
    }
    rows.push(['全期', data.labels[id], data.samples, data.sar_context_n, data.pooled_mae[id], data.pooled_rmse[id]])
  }
  saveIceCsv('Weddell_ConvLSTM_' + data.first_scored_year + '_' + data.last_scored_year + '.csv', rows)
}

async function load() {
  request?.abort()
  const key = dataset.value
  error.value = ''
  loading.value = !snapshots.value[key]
  if (!loading.value) return
  const controller = new AbortController()
  request = controller
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}snapshots/${key}-backtest.json`, {
      signal: controller.signal,
    })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const data = await response.json()
    if (controller.signal.aborted) return
    if (data.version !== 1 || !data.years?.length) throw new Error('回测数据格式不匹配')
    if (key === 'convlstm' && !data.stages.includes('original')) throw new Error('缺少原版 SimVP 基线')
    if (!data.stages.includes(selections[key].stage)) selections[key].stage = data.stages.at(-1)
    selections[key].year = data.last_scored_year
    snapshots.value = { ...snapshots.value, [key]: data }
  } catch (failure) {
    if (!controller.signal.aborted) error.value = failure instanceof Error ? failure.message : '回测数据读取失败'
  } finally {
    if (!controller.signal.aborted) loading.value = false
  }
}

watch(dataset, load)
onBeforeUnmount(() => request?.abort())

function open(key = 'factor') {
  if (dataset.value === key) load()
  else dataset.value = key
  dialog.value?.showModal()
  dialog.value.scrollTop = 0
}

defineExpose({ open })

const chartOption = computed(() => {
  if (!record.value) return {}
  const entry = record.value
  const position = new Map(entry.daily.dates.map((date, index) => [date, index]))
  const dates = []
  for (let t = Date.UTC(entry.year, 0, 1); t < Date.UTC(entry.year + 1, 0, 1); t += 86400000) {
    dates.push(new Date(t).toISOString().slice(0, 10))
  }
  const series = [
    ['observed', observation.value, C.sky],
    [stage.value, convlstm.value ? snapshot.value.labels[stage.value] : '模型预测', C.amber],
  ].map(([id, name, color]) => ({
    type: 'line', name, showSymbol: false, connectNulls: false,
    lineStyle: { color, width: 1.6 }, itemStyle: { color },
    data: dates.map((date) => entry.daily[id][position.get(date)] ?? null),
  }))
  return {
    animation: false,
    grid: baseGrid({ top: 42, left: 18, right: 18, bottom: 12 }),
    tooltip: baseTooltip({ valueFormatter: (value) => Number.isFinite(value) ? `${value.toFixed(2)} cm/s` : '缺测' }),
    legend: legendStyle({ top: 1 }),
    xAxis: catAxis(dates, { boundaryGap: false, axisLabel: {
      color: C.muted, formatter: (date) => date.slice(5), hideOverlap: true,
    } }),
    yAxis: valAxis({ name: 'cm/s' }),
    series,
  }
})

useEChart(chartEl, chartOption)
</script>

<template>
  <dialog ref="dialog" class="factor-dialog" aria-labelledby="factor-heading">
    <div class="factor-header">
      <div>
        <h2 id="factor-heading">{{ convlstm ? 'ConvLSTM 逐年回测' : '多因子逐年回测' }}</h2>
        <p>比较 24 小时漂移预测与 NSIDC {{ convlstm ? '参考矢量' : '实测' }}。</p>
      </div>
      <button type="button" class="mini-btn" @click="dialog.close()">关闭</button>
    </div>
    <div class="factor-controls">
      <label>回测实验
        <select v-model="dataset" class="ctl-select">
          <option value="factor">岭回归多因子</option>
          <option value="simvp">SimVP（Antigravity 评审）</option>
          <option value="convlstm">ConvLSTM 双源实验</option>
        </select>
      </label>
      <label v-if="record">验证年份
        <select v-model="selection.year" class="ctl-select" @change="pooled = false">
          <option v-for="item in [...snapshot.years].reverse()" :key="item.year" :value="item.year">{{ item.year }}</option>
        </select>
      </label>
      <label v-if="record">对比模型
        <select v-model="selection.stage" class="ctl-select">
          <option v-for="id in snapshot.stages" :key="id" :value="id">{{ snapshot.labels[id] }}</option>
        </select>
      </label>
    </div>
    <p v-if="loading" role="status">正在加载回测数据…</p>
    <p v-if="error" role="alert">回测读取失败（{{ error }}）<button type="button" class="mini-btn" @click="load">重试</button></p>
    <section v-if="convlstm && record" class="comparison" aria-label="与原版 SimVP 的误差对比">
      <div class="comparison-header">
        <div role="group" aria-label="误差统计范围">
          <button v-for="scope in [true, false]" :key="String(scope)" type="button" class="mini-btn"
            :class="{ active: pooled === scope }" :aria-pressed="pooled === scope" @click="pooled = scope">
            {{ scope ? snapshot.first_scored_year + '–' + snapshot.last_scored_year : year + ' 年' }}
          </button>
        </div>
        <span>{{ (pooled ? snapshot.samples : record.n).toLocaleString() }} 组共同有效样本 · cm/s</span>
      </div>
      <p>{{ snapshot.labels[stage] }}{{ stage === 'original' ? ' · 基线' : ' 对比原版 SimVP' }}</p>
      <div class="comparison-values" aria-live="polite">
        <div v-for="item in comparisons" :key="item.metric">
          <strong>{{ item.metric }}</strong>
          <b :title="String(item.value)">{{ item.value.toFixed(4) }}</b>
          <template v-if="stage !== 'original'">
            <span :title="String(item.baseline)">原版 {{ item.baseline.toFixed(4) }}</span>
            <span :class="item.direction">{{ item.label }}</span>
          </template>
        </div>
      </div>
    </section>
    <details v-if="validationNotes" class="validation-notes">
      <summary>SAR 对误差的影响 · {{ pooled ? '全期' : year + ' 年' }}前一日邻域有 SAR 的样本占 {{ validationNotes.percent }}%</summary>
      <p>共同样本中有 {{ validationNotes.n }} 组在前一日的 5 × 5 格点邻域内有 SAR 记录。网络使用连续 6 天的历史，缺测通过掩膜标记。覆盖率只描述前一日。</p>
      <p>双源网络开启 SAR 后，相对同权重遮蔽实验，矢量 MAE 变化 {{ validationNotes.mae }}，RMSE 变化 {{ validationNotes.rmse }} cm/s。负值表示误差降低。</p>
      <p>组合预测中双源 ConvLSTM 占 {{ validationNotes.alpha }}%，其余为原版 SimVP。该权重按 2021 年误差确定。</p>
      <p v-if="pooled">按年份分层，以 14 天为块进行 2,000 次配对重采样。RMSE 差值的 95% 区间（cm/s）为 SAR 开启相对遮蔽 {{ validationNotes.sarCI }}，组合相对原版 {{ validationNotes.blendCI }}。区间包含 0 时，不能确认差异稳定。</p>
    </details>
    <p v-if="convlstm && record">ConvLSTM 以 1993–2020 年数据训练，{{ record.train_through }} 年选择训练轮次并校准融合权重，测试期间固定参数。双源模型将历史 Copernicus SAR 10 km 漂移旋转、聚合至 NSIDC 25 km 网格，并标记缺测。遮蔽实验使用相同权重，隐藏 SAR 输入。各模型均以 NSIDC 为评分参考。</p>
    <p v-else-if="record">{{ simvp ? '残差校准训练' : '训练' }}截至 {{ record.train_through }} 年 · {{ record.cells }} 个格点 · {{ record.n.toLocaleString() }} 组共同有效样本</p>
    <h3 v-if="record">区域日平均漂移速率</h3>
    <p v-if="record">{{ convlstm ? year + ' 年 · ' + record.cells + ' 个格点 · ' + record.n.toLocaleString() + ' 组共同样本。' : '' }}曲线按日平均共同格点的速率大小，误差按格点计算并包含方向差异。</p>
    <div ref="chartEl" class="factor-chart" :class="{ 'factor-chart-loading': !record }"
      role="img" aria-label="区域日平均漂移速率，比较同一批有效格点的 NSIDC 参考值和模型预测" />
    <template v-if="record">
      <FactorTrajectoryPanel :key="dataset" :dataset="dataset" :year="year" :stage="scoringStage"
        :model-label="snapshot.labels[scoringStage]" :all-models="compareModels ? snapshot.labels : null"
        :observation-label="observation"
        @select-stage="selection.stage = $event" />
      <h3 class="factor-regional-heading">区域逐格矢量误差
        <button v-if="convlstm" class="mini-btn" type="button" @click="saveScores">下载各年误差 CSV</button>
      </h3>
      <div class="factor-table-wrap">
        <table class="factor-table">
          <thead>
            <tr><th scope="col">模型</th><th scope="col">{{ year }} 矢量 RMSE</th><th scope="col">{{ year }} 矢量 MAE</th>
              <th scope="col">{{ snapshot.first_scored_year }}–{{ snapshot.last_scored_year }} RMSE</th>
              <th v-if="compareModels" scope="col">{{ snapshot.first_scored_year }}–{{ snapshot.last_scored_year }} MAE</th></tr>
          </thead>
          <tbody>
            <tr v-for="id in snapshot.stages" :key="id" :class="{ active: id === stage }">
              <th scope="row">{{ snapshot.labels[id] }}<small v-if="id === 'rolling'">（{{ snapshot.labels[record.rolling_stage] }}）</small></th>
              <td>{{ record.scores[id].rmse.toFixed(scoreDigits) }}</td><td>{{ record.scores[id].mae.toFixed(scoreDigits) }}</td>
              <td>{{ snapshot.pooled_rmse[id].toFixed(4) }}</td>
              <td v-if="compareModels">{{ snapshot.pooled_mae[id].toFixed(4) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="shares" class="factor-weights">
        <strong>预测贡献</strong>
        <span v-for="(value, id) in shares" :key="id">{{ groupNames[id] }} {{ value.toFixed(1) }}%</span>
      </p>
      <p>误差单位为 cm/s，数值越小越好。图中缺口为无共同有效样本的日期。</p>
      <p v-if="convlstm">全期统计合并所有共同样本，差值按表中精度计算。MAE 为预测与参考矢量间距离的均值，RMSE 为该距离的均方根。</p>
      <p v-else-if="simvp">五阶段使用相同日格点，由 Antigravity 独立复核。原版主干权重固定，依次校准历史残差并加入 NOAA 10 米风、DUACS 海表地转流速和 GLORYS 逐日冰浓度。</p>
      <p v-else>回测使用 NOAA 10 米风及 GLORYS 表层总流、逐日冰浓度。预测贡献按各组对拟合矢量的均方根幅度归一化，受变量相关性影响。</p>
    </template>
  </dialog>
</template>

<style scoped>
.validation-notes {
  margin-top: 10px;
  color: #b8cde0;
  font-size: 13px;
  line-height: 1.7;
}
.validation-notes summary { cursor: pointer; color: #7dd3fc; }
.validation-notes summary:hover { text-decoration: underline; }

.factor-dialog {
  width: min(920px, calc(100% - 20px));
  max-height: calc(100dvh - 24px);
  margin: auto;
  padding: clamp(14px, 3vw, 26px);
  overflow: auto;
  color: #dbe7f5;
  background: #0b1628;
  border: 1px solid #2b506a;
  border-radius: 8px;
}
.factor-dialog::backdrop { background: rgb(3 9 19 / 78%); }
.factor-header, .factor-controls, .factor-weights { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.factor-header { justify-content: space-between; gap: 6px; }
.factor-header h2 { margin: 0; color: #e5f4ff; font-size: 19px; }
.factor-dialog p { margin: 8px 0; font-size: 12px; color: #aabdd1; }
.factor-dialog h3 { margin: 8px 0 4px; font-size: 14px; }
.factor-dialog .factor-regional-heading { margin-top: 18px; }
.factor-controls { padding: 8px 0; font-size: 12px; }
.factor-controls label { display: flex; align-items: center; gap: 6px; }
.factor-chart { width: 100%; height: 235px; }
.factor-chart-loading { height: 0; }
.factor-table-wrap { overflow-x: auto; }
.factor-table { width: 100%; min-width: 490px; border-collapse: collapse; font-size: 12px; }
.factor-table th, .factor-table td { border-bottom: 1px solid #254057; padding: 6px 8px; text-align: right; }
.factor-table th:first-child { text-align: left; }
.factor-table thead { color: #aabdd1; }
.factor-table tr.active { background: #122f44; }
.factor-table small { color: #aabdd1; }
.factor-weights { padding-top: 7px; }
.factor-weights strong { color: #dbe7f5; }
.comparison { padding: 12px; border: 1px solid #25465c; border-radius: 6px; background: #0d2034; font-size: 12px; }
.comparison-header, .comparison-values > div { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; color: #aabdd1; }
.comparison-header { justify-content: space-between; }
.comparison-header button + button { margin-left: 6px; }
.comparison p { color: #e5f4ff; }
.comparison-values { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; font-variant-numeric: tabular-nums; }
.comparison-values b { font-size: 20px; color: #e5f4ff; }
.comparison-values .lower { color: #6ee7b7; }
.comparison-values .higher { color: #fda4af; }
@media (max-width: 760px) {
  .comparison-values > div { flex-direction: column; align-items: start; gap: 2px; }
  .comparison-header button, .factor-header .mini-btn { min-height: 32px; }
  .factor-controls label { width: 100%; }
  .factor-controls .ctl-select { flex: 1; min-width: 0; height: 36px; }
}
@media (max-width: 360px) { .factor-header h2 { font-size: 16px; } }
</style>
