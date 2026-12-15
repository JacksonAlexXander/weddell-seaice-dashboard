<script setup>
import { onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'
import AppHeader from './components/AppHeader.vue'
import AppFooter from './components/AppFooter.vue'
import KpiPanel from './components/KpiPanel.vue'
import AnnualTrendPanel from './components/AnnualTrendPanel.vue'
import MonthlyClimatePanel from './components/MonthlyClimatePanel.vue'
import CoveragePanel from './components/CoveragePanel.vue'
import ControlBar from './components/ControlBar.vue'
import IceFieldPanel from './components/IceFieldPanel.vue'
import Forecast24hPanel from './components/Forecast24hPanel.vue'
import PredictionCard from './components/PredictionCard.vue'
import MetricsComparePanel from './components/MetricsComparePanel.vue'
import BacktestPanel from './components/BacktestPanel.vue'
import FactorBacktestDialog from './components/FactorBacktestDialog.vue'
import StatusPanel from './components/StatusPanel.vue'
import { api, describeError, pagesMode } from './api/client.js'
import { useDashboard } from './state/useDashboard.js'

const {
  state,
  usingMock,
  dataTime,
  activeDataTime,
  recentExpired,
  recentValidUntil,
  recentHorizonExpired,
  modelsList,
  selectedModel,
  currentFieldLoading,
  currentFieldError,
  mapPredictionPath,
  warnings,
  banner,
  predictStatusText,
  actions,
} = useDashboard()

const generatedAt = new Date()
const factorBacktest = ref(null)
const publicBacktest = shallowRef(null)
const publicBacktestModel = ref('ridge')
const publicBacktestLoading = ref(false)
const publicBacktestError = ref('')
const publicBacktestCell = { row: 65, col: 60 }

async function loadPublicBacktest() {
  publicBacktestLoading.value = true
  publicBacktestError.value = ''
  try {
    publicBacktest.value = await api.backtest({ model: publicBacktestModel.value })
  } catch (error) {
    publicBacktestError.value = describeError(error)
  } finally {
    publicBacktestLoading.value = false
  }
}

onMounted(() => {
  actions.bootstrap()
  if (pagesMode) loadPublicBacktest()
})
onBeforeUnmount(() => {
  actions.dispose()
})

function onRowChange(v) {
  actions.setCell(v, state.selection.col)
}
function onColChange(v) {
  actions.setCell(state.selection.row, v)
}
function onSelectCell(cell) {
  actions.setCell(cell.row, cell.col)
}
function onFieldRetry() {
  if (state.mapMode === 'predicted') actions.loadPredictedField(true)
  else actions.loadField()
}

const retryOverview = () => actions.loadOverview()
const retryMetrics = () => actions.loadMetrics()
const retryBacktest = () => actions.loadBacktest()
</script>

<template>
  <div class="app-shell">
    <AppHeader
      :data-time="activeDataTime"
      :recent="state.mode === 'recent'"
      :health="state.health"
      :clock="state.clock"
      :predict-status="state.predictStatus"
      :predict-status-text="predictStatusText"
    />

    <div v-if="banner" class="global-alert" :class="banner.level">
      <span class="ga-badge">{{ banner.level === 'info' ? 'DEV' : '连接异常' }}</span>
      <span class="ga-text" :title="banner.text">{{ banner.text }}</span>
      <button class="mini-btn" @click="actions.retryConnection">重新连接</button>
    </div>

    <div v-if="pagesMode" class="global-alert info public-actions">
      <span class="ga-text">公开预报 · 基于 OSI SAF 观测和已训练模型发布。页面显示观测结束时间及预报有效期。</span>
      <button type="button" class="mini-btn" @click="factorBacktest.open('convlstm')">ConvLSTM 回测</button>
      <button type="button" class="mini-btn" @click="factorBacktest.open('factor')">多因子逐年回测</button>
      <a class="mini-btn" href="https://github.com/JacksonAlexXander/weddell-seaice-dashboard/releases/latest"
        target="_blank" rel="noopener noreferrer">下载完整版与历史回测</a>
    </div>

    <FactorBacktestDialog v-if="pagesMode" ref="factorBacktest" />

    <main class="screen-grid">
      <!-- 左栏：数据总览 / 48 年趋势 / 月度气候态 / 覆盖与缺失 -->
      <div class="col-left">
        <KpiPanel
          :overview="state.overview"
          :loading="state.overviewLoading"
          :error="state.overviewError || ''"
          @retry="retryOverview"
        />
        <AnnualTrendPanel
          :annual="state.overview?.annual"
          :loading="state.overviewLoading"
          :error="state.overviewError || ''"
          @retry="retryOverview"
        />
        <MonthlyClimatePanel
          :monthly="state.overview?.monthly"
          :loading="state.overviewLoading"
          :error="state.overviewError || ''"
          @retry="retryOverview"
        />
        <CoveragePanel
          :overview="state.overview"
          :data-time="dataTime"
          :loading="state.overviewLoading"
          :error="state.overviewError || ''"
          @retry="retryOverview"
        />
      </div>

      <!-- 中栏：控制条 / 漂移场 / 24h 预测曲线 -->
      <div class="col-center">
        <ControlBar
          :models="modelsList"
          :mode="state.mode"
          :lead-days="state.leadDays"
          :recent-batch="state.recentBatch"
          :recent-loading="state.recentLoading"
          :recent-error="state.recentError || ''"
          :recent-notice="state.recentNotice"
          @mode-change="actions.setMode"
          @lead-change="actions.setLeadDays"
          @refresh-recent="actions.refreshRecent"
          :selection="state.selection"
          :data-time="dataTime"
          :predict-status="state.predictStatus"
          :predict-error="state.predictError || ''"
          :predict-elapsed-ms="state.predictElapsedMs"
          :predict-at="state.predictAt"
          :models-error="state.modelsError || ''"
          @model-change="actions.setModel"
          @date-change="actions.setDate"
          @row-change="onRowChange"
          @col-change="onColChange"
          @run="actions.runPredict"
        />
        <IceFieldPanel
          :mode="state.mapMode"
          :observed-field="state.observedField"
          :predicted-field="state.predictedField"
          :selected-cell="state.selection"
          :path="mapPredictionPath"
          :selected-model="selectedModel"
          :loading="currentFieldLoading"
          :error="currentFieldError || ''"
          @mode-change="actions.setMapMode"
          @select-cell="onSelectCell"
          @retry="onFieldRetry"
        />
        <Forecast24hPanel :prediction="state.prediction" :running="state.predictStatus === 'running'" />
      </div>

      <!-- 右栏：预测结果 / 指标对比 / 历史回测 / 异常与数据时间 -->
      <div class="col-right">
        <PredictionCard
          :prediction="state.prediction"
          :status="state.predictStatus"
          :error="state.predictError || ''"
          :elapsed-ms="state.predictElapsedMs"
          :predict-at="state.predictAt"
          :selected-model="selectedModel"
          @run="actions.runPredict"
        />
        <MetricsComparePanel
          :metrics="state.metrics"
          :loading="state.metricsLoading"
          :error="state.metricsError || ''"
          @retry="retryMetrics"
        />
        <BacktestPanel v-if="pagesMode"
          snapshot
          :backtest="publicBacktest"
          :loading="publicBacktestLoading"
          :error="publicBacktestError"
          :cell="publicBacktestCell"
          @retry="loadPublicBacktest"
        >
          <template #snapshot-controls>
            <select v-model="publicBacktestModel" class="ctl-select" aria-label="回测模型"
              :disabled="publicBacktestLoading" @change="loadPublicBacktest">
              <option value="ridge">Ridge</option>
              <option value="random_forest">Random Forest</option>
            </select>
          </template>
        </BacktestPanel>
        <BacktestPanel v-else-if="state.mode === 'archive'"
          :backtest="state.backtest"
          :loading="state.backtestLoading"
          :error="state.backtestError || ''"
          :range="state.backtestRange"
          :model="selectedModel"
          :cell="{ row: state.selection.row, col: state.selection.col }"
          @range-change="actions.setRange"
          @refresh="actions.loadBacktest"
          @retry="retryBacktest"
        />
        <StatusPanel
          :warnings="warnings"
          :batch-expired="recentExpired"
          :valid-until="recentValidUntil"
          :horizon-expired="recentHorizonExpired"
          :lead-days="state.leadDays"
          :data-time="activeDataTime"
          :recent="state.mode === 'recent'"
          :prediction="state.prediction"
          :backtest-at="state.backtestAt"
          :predict-at="state.predictAt"
          :selection="state.selection"
        />
      </div>
    </main>

    <AppFooter :data-time="activeDataTime" :recent="state.mode === 'recent'" :generated-at="pagesMode && state.recentBatch?.published_at ? new Date(state.recentBatch.published_at) : generatedAt" />
  </div>
</template>

<style scoped>
@media (max-width: 640px) {
  .public-actions { flex-wrap: wrap; gap: 6px; margin-inline: 8px; padding-inline: 6px; }
  .public-actions .ga-text { flex-basis: 100%; }
  .public-actions .mini-btn { flex-grow: 1; text-align: center; min-height: 32px; align-content: center; }
}
</style>
