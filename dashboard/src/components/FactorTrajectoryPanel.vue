<script setup>
import { saveIceCsv } from '../utils/iceCsv.js'
import { computed, ref, shallowRef, watch } from 'vue'
import { C } from '../charts/theme.js'
import DriftTrackChart from './DriftTrackChart.vue'

const props = defineProps({
  dataset: { type: String, required: true },
  year: { type: Number, required: true },
  stage: { type: String, required: true },
  modelLabel: { type: String, required: true },
  observationLabel: { type: String, default: 'NSIDC 实测' },
  allModels: { type: Object, default: null },
})
const emit = defineEmits(['select-stage'])

const KM_PER_CM_S_DAY = 0.864
const cells = shallowRef([])
const selectedCell = ref('')
const date = ref('')
const loading = ref(false)
const error = ref('')
const reload = ref(0)
const convlstm = computed(() => props.dataset === 'convlstm')
const overlay = ref(convlstm.value)

const cellKey = ({ row, col }) => `${row}/${col}`
const cell = computed(() => cells.value.find((entry) => cellKey(entry) === selectedCell.value))
const score = computed(() => cell.value?.scores[props.stage])
const sarWindow = computed(() => {
  const index = cell.value?.dates.indexOf(date.value)
  const mask = cell.value?.sar_windows?.[index]
  if (!convlstm.value || !Number.isInteger(mask)) return []
  return [6, 5, 4, 3, 2, 1].map(lag => ({
    date: new Date(Date.parse(date.value) - lag * 86400000).toISOString().slice(0, 10),
    present: Boolean(mask & (1 << (lag - 1))),
  }))
})
const previousDay = computed(() => cell.value?.dates.findLast((day) => day < date.value))
const nextDay = computed(() => cell.value?.dates.find((day) => day > date.value))

watch([() => props.dataset, () => props.year, reload], async ([dataset, year], previous, onCleanup) => {
  const controller = new AbortController()
  onCleanup(() => controller.abort())
  const previousDate = date.value
  cells.value = []
  loading.value = true
  error.value = ''
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}snapshots/${dataset}-trajectories/${year}.json`, {
      signal: controller.signal,
    })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    const data = await response.json()
    if (controller.signal.aborted) return
    if (data.version !== 1 || data.year !== year || !data.cells?.length) throw new Error('轨迹数据格式不匹配')
    cells.value = data.cells
    if (!cell.value) selectedCell.value = cellKey(data.cells.reduce((best, entry) =>
      entry.dates.length > best.dates.length ? entry : best))
    const sameDay = `${year}${previousDate.slice(4)}`
    date.value = cell.value.dates.includes(sameDay) ? sameDay : cell.value.dates.at(-1)
  } catch (failure) {
    if (!controller.signal.aborted) error.value = failure.message
  } finally {
    if (!controller.signal.aborted) loading.value = false
  }
}, { immediate: true })

function saveCell() {
  const point = cell.value
  const rows = [['日期', '行', '列', '纬度', '经度', '邻域SAR(前6日至前1日)', '模型', 'EASE_u(cm/s)', 'EASE_v(cm/s)', '矢量误差(cm/s)']]
  const names = { observed: 'NSIDC', ...props.allModels }
  point.dates.forEach((day, index) => {
    const flag = point.sar_windows[index]
    const history = [5, 4, 3, 2, 1, 0].map(k => flag & (1 << k) ? '有' : '缺').join('')
    const offset = 2 * index
    for (const [key, name] of Object.entries(names)) {
      const u = point.vectors[key][offset]
      const v = point.vectors[key][offset + 1]
      const obs = point.vectors.observed
      const err = key === 'observed' ? '' : Math.hypot(u - obs[offset], v - obs[offset + 1]).toFixed(4)
      rows.push([day, point.row, point.col, point.lat, point.lon, history, name, u, v, err])
    }
  })
  saveIceCsv('Weddell_' + props.year + '_r' + point.row + '_c' + point.col + '.csv', rows)
}

function gridLabel({ row, col, lat, lon }) {
  const latitude = `${Math.abs(lat).toFixed(2)}°${lat < 0 ? 'S' : 'N'}`
  const longitude = `${Math.abs(lon).toFixed(2)}°${lon < 0 ? 'W' : 'E'}`
  return `行 ${row} / 列 ${col} · ${latitude} ${longitude}`
}

const trajectory = computed(() => {
  if (!cell.value) return null
  const index = cell.value.dates.indexOf(date.value)
  if (index < 0) return null
  const endpoint = (key) => cell.value.vectors[key].slice(2 * index, 2 * index + 2)
    .map((velocity) => velocity * KM_PER_CM_S_DAY)
  const observed = endpoint('observed')
  const predicted = endpoint(props.stage)
  const models = props.allModels ? Object.entries(props.allModels) : [[props.stage, '模型预测']]
  const colors = [C.amber, C.purple, C.green, C.red, '#f472b6']
  const symbols = ['diamond', 'rect', 'triangle', 'circle', 'roundRect']
  const tracks = models.map(([id, name], index) => ({
    id, name, endpoint: endpoint(id), color: colors[index], symbol: symbols[index],
    selected: id === props.stage, visible: overlay.value || id === props.stage,
  }))
  tracks.unshift({
    id: 'observed', name: props.observationLabel, endpoint: observed, color: C.sky,
    symbol: 'circle', visible: true, selected: true,
  })
  return {
    observed, predicted, tracks,
    separation: Math.hypot(predicted[0] - observed[0], predicted[1] - observed[1]),
  }
})
</script>

<template>
  <section class="factor-track" aria-labelledby="factor-track-heading">
    <h3 id="factor-track-heading">格点 24 小时漂移轨迹</h3>
    <p>轨迹从同一格点出发，按日均漂移矢量线性积分。轴向为南极 EASE 网格的 X、Y 方向。</p>
    <p v-if="loading" role="status">正在读取 {{ year }} 年逐格回测数据…</p>
    <p v-else-if="error" role="alert">轨迹读取失败（{{ error }}） <button class="mini-btn" type="button" @click="reload++">重试</button></p>
    <template v-else-if="cell">
      <div class="track-controls">
        <label>格点
          <select v-model="selectedCell" class="ctl-select">
            <option v-for="entry in cells" :key="cellKey(entry)" :value="cellKey(entry)">{{ gridLabel(entry) }}</option>
          </select>
        </label>
        <label>对比日期
          <input v-model="date" class="ctl-select" type="date" :min="`${year}-01-01`" :max="`${year}-12-31`">
        </label>
        <div v-if="convlstm" class="day-nav">
          <button type="button" class="mini-btn" :disabled="!previousDay" @click="date = previousDay">上一有效日</button>
          <button type="button" class="mini-btn" :disabled="!nextDay" @click="date = nextDay">下一有效日</button>
        </div>
        <button v-if="convlstm" class="mini-btn" type="button" @click="saveCell">下载格点全年 CSV</button>
        <label v-if="allModels"><input v-model="overlay" type="checkbox">叠加全部{{ convlstm ? '模型' : '阶段' }}</label>
      </div>
      <div v-if="sarWindow.length" class="sar-window">
        <span>预测前 6 日 · 邻域 SAR</span>
        <span v-for="day in sarWindow" :key="day.date" :class="{ present: day.present }"
          :title="day.date + (day.present ? ' 邻域有记录' : ' 邻域缺测')">
          {{ day.date.slice(5) }} {{ day.present ? '有' : '缺' }}
        </span>
        <small>按所选格点周围 5 × 5 网格统计</small>
      </div>
      <div class="track-details">
        <div v-if="trajectory" class="track-figure">
          <div class="track-legend">
            <template v-for="track in trajectory.tracks" :key="track.id">
              <span v-if="track.visible" :class="{ observation: track.id === 'observed' }" :style="{ '--track-color': track.color }">{{ track.name }}</span>
            </template>
          </div>
          <DriftTrackChart :tracks="trajectory.tracks" />
        </div>
        <p v-else class="track-empty" role="status">该格点在所选日期没有共同有效的实测与预测。
          <button class="mini-btn" type="button" @click="date = cell.dates.at(-1)">查看最近有效日</button>
        </p>
        <div class="track-summary">
          <h4>{{ year }} 年所选格点矢量误差</h4>
          <p v-if="allModels">各{{ convlstm ? '模型' : '阶段' }}共用 {{ cell.dates.length }} 个有效日 · 单位 cm/s</p>
          <p v-else>{{ modelLabel }} · {{ cell.dates.length }} 个有效日</p>
          <table v-if="allModels" class="track-endpoints track-models">
            <thead><tr><th scope="col">{{ convlstm ? '模型' : '阶段' }}</th><th scope="col">MAE</th><th scope="col">RMSE</th></tr></thead>
            <tbody>
              <tr v-for="(label, id) in allModels" :key="id" :class="{ active: id === stage }">
                <th scope="row"><button type="button" :aria-pressed="id === stage" @click="emit('select-stage', id)">{{ label }}</button></th>
                <td>{{ cell.scores[id].mae.toFixed(4) }}</td>
                <td>{{ cell.scores[id].rmse.toFixed(4) }}</td>
              </tr>
            </tbody>
          </table>
          <dl v-else-if="score" class="track-metrics">
            <div><dt>MAE</dt><dd>{{ score.mae.toFixed(3) }} <small>cm/s</small></dd></div>
            <div><dt>RMSE</dt><dd>{{ score.rmse.toFixed(3) }} <small>cm/s</small></dd></div>
          </dl>
          <template v-if="trajectory">
            <h4>{{ date }} 的 24 小时终点</h4>
            <table class="track-endpoints">
              <thead><tr><th scope="col">轨迹</th><th scope="col">X（km）</th><th scope="col">Y（km）</th></tr></thead>
              <tbody>
                <tr><th scope="row">{{ observationLabel }}</th><td v-for="(value, i) in trajectory.observed" :key="i">{{ value.toFixed(2) }}</td></tr>
                <tr><th scope="row">{{ allModels ? modelLabel : '模型预测' }}</th><td v-for="(value, i) in trajectory.predicted" :key="i">{{ value.toFixed(2) }}</td></tr>
              </tbody>
            </table>
            <p>终点间距 {{ trajectory.separation.toFixed(2) }} km</p>
          </template>
        </div>
      </div>
    </template>
  </section>
</template>

<style scoped>
.sar-window {
  display: flex; flex-wrap: wrap; align-items: center; gap: 5px;
  font-size: 12px; margin: 7px 0 12px; color: #aac1d5;
}
.sar-window span:not(:first-child) {
  padding: 3px 6px; background: #182839; border-radius: 4px;
  font-variant-numeric: tabular-nums;
}
.sar-window span.present { background: #123b40; color: #7df7dd; }
.sar-window small { font-size: 11px; }

.factor-track { border-top: 1px solid #254057; margin-top: 12px; padding-top: 12px; }
.factor-track h3, .factor-track h4 { margin: 0 0 4px; font-size: 14px; }
.factor-track p { margin: 6px 0; font-size: 12px; color: #aabdd1; }
.track-controls, .track-controls label { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.track-controls { gap: 12px; margin: 12px 0 8px; }
.track-controls input { color-scheme: dark; }
.day-nav { display: flex; gap: 6px; }
.track-details { display: grid; grid-template-columns: minmax(0, 320px) minmax(0, 1fr); gap: 16px; align-items: start; }
.track-legend { display: flex; flex-wrap: wrap; gap: 14px; padding-top: 6px; font-size: 12px; }
.track-legend span::before { content: ''; display: inline-block; width: 15px; margin-right: 5px; vertical-align: middle; border-top: 2px dashed var(--track-color); }
.track-legend .observation::before { border-top-style: solid; }
.track-summary { border: 1px solid #254057; border-radius: 6px; padding: 12px; }
.track-metrics { display: flex; flex-wrap: wrap; gap: 12px 26px; margin: 10px 0 14px; }
.track-metrics dt { font-size: 11px; color: #aabdd1; }
.track-metrics dd { margin: 3px 0; font-size: 20px; font-variant-numeric: tabular-nums; }
.track-metrics small { font-size: 11px; color: #aabdd1; }
.track-endpoints { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.track-endpoints th, .track-endpoints td { border-bottom: 1px solid #254057; padding: 5px 6px; text-align: right; }
.track-endpoints th:first-child { text-align: left; }
.track-models { margin: 6px 0 14px; }
.track-models tr.active { background: #122f44; }
.track-models button { border: 0; background: none; padding: 2px 0; color: #9bdff6; cursor: pointer; text-align: left; font: inherit; }
.track-models button:hover, .track-models button:focus-visible { text-decoration: underline; }
.track-empty .mini-btn { margin-top: 6px; }
@media (max-width: 660px) {
  .track-details { grid-template-columns: minmax(0, 1fr); }
  .track-controls label:first-child { width: 100%; display: grid; grid-template-columns: auto minmax(0, 1fr); }
  .track-controls .ctl-select { min-width: 0; height: 36px; }
  .track-controls .mini-btn { min-height: 32px; }
  .track-models button { padding: 6px 0; }
}
</style>
