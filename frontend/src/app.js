const API_BASE = 'http://localhost:8000/api/v1'

async function getFeatures() {
  try {
    const response = await fetch(`${API_BASE}/features`)
    const data = await response.json()
    return data.features || []
  } catch (error) {
    console.error('Error fetching features:', error)
    return ['agg', 'col', 'nb_usagers', 'nb_vehicules', 'v1', 'plan', 'situ', 'vma']
  }
}

function buildForm(features) {
  const container = document.getElementById('features')
  container.innerHTML = ''
  
  features.forEach(feature => {
    const div = document.createElement('div')
    div.className = 'field'
    
    const label = document.createElement('label')
    label.textContent = feature
    label.setAttribute('for', `f-${feature}`)
    
    const input = document.createElement('input')
    input.type = 'number'
    input.step = 'any'
    input.name = feature
    input.id = `f-${feature}`
    input.required = true
    
    div.appendChild(label)
    div.appendChild(input)
    container.appendChild(div)
  })
}

function showResult(data) {
  const severityMap = {
    0: '✅ Not Severe',
    1: '⚠️ Severe'
  }
  
  document.getElementById('severity').textContent = severityMap[data.prediction] || 'Unknown'
  // Posterior probability: P(class|features)
  document.getElementById('probability').textContent = `${(data.probability * 100).toFixed(2)}%`
  
  // Model certainty: distance from decision boundary (0.5)
  const confidence = Math.abs(data.probability - 0.5) * 200
  document.getElementById('confidence').textContent = `${confidence.toFixed(0)}%`
  
  // Add color coding
  const resultArea = document.getElementById('result-area')
  resultArea.className = data.prediction === 1 ? 'severe' : 'not-severe'
}

function fillSample(features) {
  const sample = {
    agg: 2,
    col: 1,
    nb_usagers: 2,
    nb_vehicules: 1,
    v1: 50,
    plan: 1,
    situ: 1,
    vma: 50
  }
  
  features.forEach(f => {
    const el = document.getElementById(`f-${f}`)
    if (el) el.value = sample[f] !== undefined ? sample[f] : 0
  })
}

function resetForm(features) {
  features.forEach(f => {
    const el = document.getElementById(`f-${f}`)
    if (el) el.value = ''
  })
  
  document.getElementById('severity').textContent = '—'
  document.getElementById('probability').textContent = '—'
  document.getElementById('confidence').textContent = '—'
  
  const resultArea = document.getElementById('result-area')
  resultArea.className = ''
}

async function predict(features) {
  const payload = { features: {} }
  
  features.forEach(f => {
    const val = parseFloat(document.getElementById(`f-${f}`).value)
    payload.features[f] = isNaN(val) ? null : val
  })
  
  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    })
    
    const data = await response.json()
    
    if (response.ok) {
      showResult(data)
    } else {
      alert(`Error: ${data.detail || 'Unknown error occurred'}`)
    }
  } catch (error) {
    alert(`Network error: ${error.message}`)
  }
}

async function init() {
  const features = await getFeatures()
  buildForm(features)
  
  const featList = document.getElementById('feat-list')
  featList.innerHTML = ''
  features.forEach(f => {
    const li = document.createElement('li')
    li.textContent = f
    featList.appendChild(li)
  })
  
  document.getElementById('predict-form').addEventListener('submit', async (e) => {
    e.preventDefault()
    await predict(features)
  })
  
  document.getElementById('use-sample').addEventListener('click', () => fillSample(features))
  document.getElementById('reset').addEventListener('click', () => resetForm(features))
}

init()
