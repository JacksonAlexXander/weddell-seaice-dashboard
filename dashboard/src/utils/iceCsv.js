// All fields are constants, ISO dates, model labels or finite numeric values.
export function saveIceCsv(filename, rows) {
  const csv = rows.map(row => row.map(value =>
    '"' + String(value).replaceAll('"', '""') + '"'
  ).join(',')).join('\r\n')
  const url = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}
