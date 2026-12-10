<script setup>
import { computed, ref } from 'vue'
import { useEChart } from '../composables/useEChart.js'
import { baseTooltip, C, tipRow, valAxis } from '../charts/theme.js'

const props = defineProps({
  tracks: { type: Array, required: true },
})

const element = ref(null)
const option = computed(() => {
  const maxDisplacement = Math.max(...props.tracks.flatMap((track) => track.endpoint.map(Math.abs)))
  const limit = 2 * Math.max(1, Math.ceil(maxDisplacement * 1.15 / 2))
  const axis = (name, nameGap) => valAxis({
    name, nameGap, nameLocation: 'middle', min: -limit, max: limit, interval: limit / 2,
    axisLine: { show: true, lineStyle: { color: C.axisLine } },
  })
  const series = props.tracks.filter((track) => track.visible).map(({ name, endpoint, color, symbol, id, selected }) => ({
    name, type: 'line', symbol,
    data: [0, 6, 12, 18, 24].map((hour) => [...endpoint.map((km) => km * hour / 24), hour]),
    symbolSize: (point) => point[2] === 24 ? (selected ? 10 : 7) : (selected ? 5 : 0),
    lineStyle: { color, width: selected ? 2.5 : 1.5, type: id === 'observed' ? 'solid' : 'dashed' },
    itemStyle: { color, opacity: selected ? 1 : 0.78 },
    z: selected ? 3 : 2,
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
