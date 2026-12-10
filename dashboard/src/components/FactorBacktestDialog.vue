<script setup>
import { computed, ref, shallowRef } from 'vue'
import { useEChart } from '../composables/useEChart.js'
import { baseGrid, baseTooltip, C, catAxis, legendStyle, valAxis } from '../charts/theme.js'
import FactorTrajectoryPanel from './FactorTrajectoryPanel.vue'

const dialog = ref(null)
const chartEl = ref(null)
const snapshot = shallowRef(null)
const year = ref(null)
const stage = ref('ice')
const loading = ref(false)
const error = ref('')
const groupNames = { history: '历史漂移、季节与位置', wind: '风场', current: '表层流', ice: '逐日冰况及交互' }

const record = computed(() => snapshot.value?.years.find((entry) => entry.year === year.value))
const scoringStage = computed(() => stage.value === 'rolling' ? record.value?.rolling_stage : stage.value)
const shares = computed(() => record.value?.weights[scoringStage.value])

async function load() {
  if (snapshot.value || loading.value) return
  loading.value = true
  error.value = ''
  try {
    const response = await fetch(import.meta.env.BASE_URL + 'snapshots/factor-backtest.json')
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const data = await response.json()
    if (data.version !== 1 || !data.years.length) throw new Error('回测数据格式不匹配')
    snapshot.value = data
    year.value = data.last_scored_year
  } catch (failure) {
    error.value = failure instanceof Error ? failure.message : '回测数据读取失败'
  } finally {
    loading.value = false
  }
}

function open() {
  dialog.value?.showModal()
  load()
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
    ['observed', 'NSIDC 实测', C.sky],
    [stage.value, '模型预测', C.amber],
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
        <h2 id="factor-heading">多因子逐年回测</h2>
        <p>逐日提前 24 小时预测漂移，每年用此前数据训练，再与当年 NSIDC 实测核对。</p>
      </div>
      <button type="button" class="mini-btn" @click="dialog.close()">关闭</button>
    </div>
    <p v-if="loading" role="status">正在加载回测数据…</p>
    <p v-if="error" role="alert">回测读取失败（{{ error }}）<button type="button" class="mini-btn" @click="load">重试</button></p>
    <div v-if="record" class="factor-controls">
      <label>验证年份
        <select v-model="year" class="ctl-select">
          <option v-for="item in [...snapshot.years].reverse()" :key="item.year" :value="item.year">{{ item.year }}</option>
        </select>
      </label>
      <label>对比模型
        <select v-model="stage" class="ctl-select">
          <option v-for="id in snapshot.stages" :key="id" :value="id">{{ snapshot.labels[id] }}</option>
        </select>
      </label>
      <span>训练截至 {{ record.train_through }} 年 · {{ record.cells }} 个格点 · {{ record.n.toLocaleString() }} 个有效日格点</span>
    </div>
    <h3 v-if="record">区域日平均漂移速率</h3>
    <p v-if="record">每天在共同有效格点上分别平均实测和预测的速率大小。</p>
    <div ref="chartEl" class="factor-chart" :class="{ 'factor-chart-loading': !record }"
      role="img" aria-label="区域日平均漂移速率，比较同一批有效格点的 NSIDC 实测和模型预测" />
    <template v-if="record">
      <FactorTrajectoryPanel :year="year" :stage="scoringStage" :model-label="snapshot.labels[scoringStage]" />
      <h3 class="factor-regional-heading">区域逐格矢量误差</h3>
      <div class="factor-table-wrap">
        <table class="factor-table">
          <thead>
            <tr><th scope="col">模型</th><th scope="col">{{ year }} 矢量 RMSE</th><th scope="col">{{ year }} 矢量 MAE</th>
              <th scope="col">{{ snapshot.first_scored_year }}–{{ snapshot.last_scored_year }} RMSE</th></tr>
          </thead>
          <tbody>
            <tr v-for="id in snapshot.stages" :key="id" :class="{ active: id === stage }">
              <th scope="row">{{ snapshot.labels[id] }}<small v-if="id === 'rolling'">（{{ snapshot.labels[record.rolling_stage] }}）</small></th>
              <td>{{ record.scores[id].rmse.toFixed(3) }}</td><td>{{ record.scores[id].mae.toFixed(3) }}</td>
              <td>{{ snapshot.pooled_rmse[id].toFixed(4) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="shares" class="factor-weights">
        <strong>预测贡献</strong>
        <span v-for="(value, id) in shares" :key="id">{{ groupNames[id] }} {{ value.toFixed(1) }}%</span>
      </p>
      <p>误差单位为 cm/s，数值越小越好。预测贡献按各组对拟合矢量的均方根幅度归一化，受变量相关性影响。</p>
      <p>回测使用 NOAA 10 米风及 GLORYS 表层流、逐日冰浓度。图中缺口为无共同有效样本的日期。</p>
    </template>
  </dialog>
</template>

<style scoped>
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
</style>
