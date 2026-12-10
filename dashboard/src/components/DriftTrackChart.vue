<script setup>
import { computed, ref } from 'vue'
import { useEChart } from '../composables/useEChart.js'
import { baseTooltip, C, tipRow, valAxis } from '../charts/theme.js'

const props = defineProps({
  observed: { type: Array, required: true },
  predicted: { type: Array, required: true },
})

const element = ref(null)
const option = computed(() => {
  const maxDisplacement = Math.max(...[...props.observed, ...props.predicted].map(Math.abs))
  const limit = 2 * Math.max(1, Math.ceil(maxDisplacement * 1.15 / 2))
  const axis = (name, nameGap) => valAxis({
    name, nameGap, nameLocation: 'middle', min: -limit, max: limit, interval: limit / 2,
    axisLine: { show: true, lineStyle: { color: C.axisLine } },
  })
  const series = [
    { name: 'NSIDC 实测', endpoint: props.observed, color: C.sky, symbol: 'circle', type: 'solid' },
    { name: '模型预测', endpoint: props.predicted, color: C.amber, symbol: 'diamond', type: 'dashed' },
  ].map(({ name, endpoint, color, symbol, type }) => ({
    name, type: 'line', symbol,
    data: [0, 6, 12, 18, 24].map((hour) => [...endpoint.map((km) => km * hour / 24), hour]),
    symbolSize: (point) => point[2] === 24 ? 10 : 5,
    lineStyle: { color, width: 2.5, type },
    itemStyle: { color },
  }))
  return {
    animation: false,
    grid: { left: 46, right: 46, top: 46, bottom: 46 },
    xAxis: axis('X（km）', 27),
    yAxis: axis('Y（km）', 29),
    tooltip: baseTooltip({ trigger: 'item', formatter: ({ seriesName, value: [x, y, hour], color }) =>
      tipRow(seriesName, `${hour} 小时`, color) + tipRow('X / Y', `${x.toFixed(2)} / ${y.toFixed(2)} km`) }),
    series,
  }
})

useEChart(element, option)
</script>

<template>
  <div ref="element" class="drift-track-chart" role="img" aria-label="从同一起点出发的实测和预测 24 小时漂移轨迹，以千米显示南极 EASE 网格位移" />
</template>

<style scoped>
.drift-track-chart { width: 100%; max-width: 320px; aspect-ratio: 1; }
</style>
