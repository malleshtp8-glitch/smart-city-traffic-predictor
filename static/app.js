let cityAreaData = {};
let trafficMap;
let areaMarkerLayer;
let routeLineLayer;
let dashboardInitialized = false;
let currentTrafficRows = [];
let trafficRequestId = 0;
let currentPeakData;
let allCityPredictionRequestId = 0;
let routeInsightRequestId = 0;
let routeRequestId = 0;
let predictionRequestId = 0;
let routeRefreshRequestId = 0;
let liveTrafficFetchRequestId = 0;
let liveTrafficEnabled = false;
let liveTrafficFetchError = '';
let currentLiveTrafficByRoadId = new Map();
let liveTrafficLastFetchedAt;
let liveTrafficRefreshTimer;
const junctionEstimateRequests = new Map();

async function getJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || 'Request failed.');
  }
  return data;
}

function getJunctionEstimate(origin, destination) {
  const coordinates = {
    origin_lat: Number(origin.dataset.latitude),
    origin_lon: Number(origin.dataset.longitude),
    destination_lat: Number(destination.dataset.latitude),
    destination_lon: Number(destination.dataset.longitude)
  };
  const key = Object.values(coordinates).join(',');
  if (!junctionEstimateRequests.has(key)) {
    const request = getJson('/api/junction-count', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(coordinates)
    }).catch((error) => {
      junctionEstimateRequests.delete(key);
      throw error;
    });
    junctionEstimateRequests.set(key, request);
  }
  return junctionEstimateRequests.get(key);
}

function syncPredictionClock() {
  const parts = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'Asia/Kolkata',
    weekday: 'long',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23'
  }).formatToParts(new Date());
  const current = Object.fromEntries(parts.map((part) => [part.type, part.value]));
  const weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
  const dayIndex = weekdays.indexOf(current.weekday);
  const hour = Number(current.hour);
  document.getElementById('hourName').value = current.hour + ':' + current.minute + ' IST';
  document.getElementById('hour').value = hour;
  document.getElementById('dayName').value = current.weekday;
  document.getElementById('day').value = dayIndex;
  document.getElementById('prediction-clock').textContent =
    'Current city time: ' + current.weekday + ', ' + current.hour + ':' +
    current.minute + ' IST (Asia/Kolkata)';
}

function renderRouteSpeedChart(origin, destination, originTraffic, destinationTraffic,
  originLiveTraffic, destinationLiveTraffic) {
  const chart = document.getElementById('live-speed-chart');
  const records = [
    { name: origin.textContent, sample: originTraffic, live: originLiveTraffic },
    { name: destination.textContent, sample: destinationTraffic, live: destinationLiveTraffic }
  ].map((record) => {
    const hasLive = record.live &&
      Number.isFinite(Number(record.live.current_speed_kmph)) &&
      Number.isFinite(Number(record.live.free_flow_speed_kmph_reference));
    return {
      name: record.name,
      source: hasLive ? 'TomTom live' : 'Included sample',
      speed: Number(hasLive ? record.live.current_speed_kmph : record.sample.avg_speed_kmph),
      freeFlowSpeed: Number(hasLive
        ? record.live.free_flow_speed_kmph_reference
        : record.sample.free_flow_speed_kmph_reference)
    };
  });
  const scale = Math.max(1, ...records.flatMap((record) => [
    record.speed,
    record.freeFlowSpeed
  ]));
  const averageSpeed = records.reduce((total, record) => total + record.speed, 0) / records.length;
  const averageFreeFlow =
    records.reduce((total, record) => total + record.freeFlowSpeed, 0) / records.length;
  const speedDifference = Math.abs(records[0].speed - records[1].speed);
  let areaComparison = 'Both selected areas have similar reported speeds.';
  if (speedDifference >= 0.1) {
    const slower = records[0].speed < records[1].speed ? records[0] : records[1];
    areaComparison = slower.name + ' has the lower reported speed by ' +
      speedDifference.toFixed(1) + ' km/h.';
  }
  let freeFlowComparison = 'Free-flow reference is unavailable.';
  if (averageFreeFlow > 0) {
    const differencePercent = (averageSpeed - averageFreeFlow) / averageFreeFlow * 100;
    freeFlowComparison = Math.abs(differencePercent) < 0.1
      ? 'Average speed is at the free-flow reference.'
      : 'Average speed is ' + Math.abs(differencePercent).toFixed(1) + '% ' +
        (differencePercent < 0 ? 'below' : 'above') + ' the free-flow reference.';
  }
  const sources = records.map((record) => record.name + ': ' + record.source).join('; ');
  document.getElementById('live-speed-analysis').textContent =
    'Analysis: selected-area average is ' + averageSpeed.toFixed(1) +
    ' km/h versus ' + averageFreeFlow.toFixed(1) + ' km/h free-flow. ' +
    freeFlowComparison + ' ' + areaComparison + ' Sources: ' + sources +
    '. This compares the selected areas, not the full route.';
  chart.replaceChildren();
  records.forEach((record) => {
    const area = document.createElement('div');
    area.className = 'speed-chart-area';
    const heading = document.createElement('div');
    heading.className = 'speed-chart-heading';
    const name = document.createElement('span');
    name.textContent = record.name + ' · ' + record.source;
    heading.appendChild(name);
    area.appendChild(heading);
    [
      { label: 'Current', value: record.speed, className: 'current' },
      { label: 'Free-flow', value: record.freeFlowSpeed, className: 'reference' }
    ].forEach((item) => {
      const row = document.createElement('div');
      row.className = 'speed-chart-row';
      const label = document.createElement('span');
      label.textContent = item.label;
      const track = document.createElement('div');
      track.className = 'speed-chart-track';
      const bar = document.createElement('span');
      bar.className = 'speed-chart-fill ' + item.className;
      bar.style.width = Math.min(100, Math.max(0, item.value / scale * 100)) + '%';
      track.appendChild(bar);
      const value = document.createElement('strong');
      value.textContent = item.value.toFixed(1) + ' km/h';
      row.append(label, track, value);
      area.appendChild(row);
    });
    chart.appendChild(area);
  });
  const note = document.createElement('p');
  note.className = 'speed-chart-note';
  note.textContent = 'Live speeds are shown when available; otherwise bars use the latest included sample.';
  chart.appendChild(note);
}

function syncPredictionToRoute() {
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  const context = document.getElementById('prediction-context');
  const originTraffic = origin && currentTrafficRows.find((row) => row.road_id === origin.value);
  const destinationTraffic = destination &&
    currentTrafficRows.find((row) => row.road_id === destination.value);
  if (!origin || !destination || !originTraffic || !destinationTraffic) {
    context.textContent = 'Waiting for traffic data for both selected areas.';
    return false;
  }

  const originLiveTraffic = currentLiveTrafficByRoadId.get(origin.value);
  const destinationLiveTraffic = currentLiveTrafficByRoadId.get(destination.value);
  renderRouteSpeedChart(
    origin,
    destination,
    originTraffic,
    destinationTraffic,
    originLiveTraffic,
    destinationLiveTraffic
  );
  const average = (sampleField, liveField) => {
    const originValue = originLiveTraffic &&
      Number.isFinite(Number(originLiveTraffic[liveField]))
      ? originLiveTraffic[liveField] : originTraffic[sampleField];
    const destinationValue = destinationLiveTraffic &&
      Number.isFinite(Number(destinationLiveTraffic[liveField]))
      ? destinationLiveTraffic[liveField] : destinationTraffic[sampleField];
    return (Number(originValue) + Number(destinationValue)) / 2;
  };
  document.getElementById('speed').value =
    average('avg_speed_kmph', 'current_speed_kmph').toFixed(1);
  document.getElementById('free').value =
    average('free_flow_speed_kmph_reference', 'free_flow_speed_kmph_reference').toFixed(1);
  document.getElementById('vehicleCount').value =
    Math.round(average('vehicle_count_estimated', 'vehicle_count_estimated'));
  document.getElementById('rain').value =
    average('rainfall_mm_synthetic', 'rainfall_mm_synthetic').toFixed(2);
  document.getElementById('vehicles').value =
    Math.round(Number(originTraffic.vehicle_count_estimated));
  syncPredictionClock();
  if (originLiveTraffic && destinationLiveTraffic) {
    const updatedAt = liveTrafficLastFetchedAt
      ? ' Last fetched at ' + liveTrafficLastFetchedAt.toLocaleTimeString() + '.'
      : '';
    context.textContent = 'Live TomTom speeds loaded for ' + origin.textContent + ' and ' +
      destination.textContent +
      '. Vehicle counts and rainfall use the latest included demo samples; time uses the current city clock (IST).' +
      updatedAt;
  } else if (liveTrafficFetchError) {
    context.textContent = 'Live speeds could not be fetched (' + liveTrafficFetchError +
      '). Using the latest included sample speeds, vehicle counts, and rainfall for ' +
      origin.textContent + ' and ' + destination.textContent +
      '; time uses the current city clock (IST).';
  } else {
    context.textContent = 'Using the latest included sample speeds, vehicle counts, and rainfall for ' +
      origin.textContent + ' and ' + destination.textContent +
      '; time uses the current city clock (IST).';
  }
  return true;
}

async function fetchLiveTrafficForRoute(origin, destination) {
  const requestId = ++liveTrafficFetchRequestId;
  const city = document.getElementById('city').value;
  const selectionKey = city + '|' + origin.value + '|' + destination.value;
  currentLiveTrafficByRoadId = new Map();
  liveTrafficFetchError = '';
  renderCityAreas(currentTrafficRows, false);
  if (!liveTrafficEnabled) {
    return;
  }

  document.getElementById('prediction-context').textContent =
    'Fetching live TomTom speed data for the selected areas...';
  try {
    const data = await getJson('/api/traffic/live', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        city,
        road_ids: [origin.value, destination.value]
      })
    });
    const currentOrigin = document.getElementById('routeOrigin').selectedOptions[0];
    const currentDestination = document.getElementById('routeDestination').selectedOptions[0];
    const currentSelectionKey = document.getElementById('city').value + '|' +
      (currentOrigin ? currentOrigin.value : '') + '|' +
      (currentDestination ? currentDestination.value : '');
    if (requestId !== liveTrafficFetchRequestId || selectionKey !== currentSelectionKey) {
      return;
    }
    currentLiveTrafficByRoadId = new Map(Object.entries(data.areas || {}));
    liveTrafficLastFetchedAt = new Date();
    renderCityAreas(currentTrafficRows, false);
  } catch (error) {
    if (requestId === liveTrafficFetchRequestId) {
      liveTrafficFetchError = error.message;
    }
  }
}

async function refreshSelectedRoute() {
  const requestId = ++routeRefreshRequestId;
  if (!syncPredictionToRoute()) {
    ++routeInsightRequestId;
    document.getElementById('route-insight').textContent =
      'Refreshing all area traffic for the selected city...';
    const loaded = await loadTraffic();
    if (requestId !== routeRefreshRequestId) {
      return;
    }
    if (!loaded || !syncPredictionToRoute()) {
      document.getElementById('route-insight').textContent =
        'Could not load traffic for the selected areas. Use Refresh area data to try again.';
      return;
    }
  }
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  await fetchLiveTrafficForRoute(origin, destination);
  if (requestId !== routeRefreshRequestId) {
    return;
  }
  syncPredictionToRoute();
  updateRouteInsight();
  loadPeakHours();
  predict();
  simulate();
  findRoutes();
}

async function refreshLiveTrafficAutomatically() {
  if (!liveTrafficEnabled || document.visibilityState === 'hidden') {
    return;
  }
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  if (!origin || !destination || !syncPredictionToRoute()) {
    return;
  }
  await fetchLiveTrafficForRoute(origin, destination);
  syncPredictionToRoute();
  updateRouteInsight();
  predict();
}

function startLiveTrafficAutoRefresh() {
  if (!liveTrafficEnabled || liveTrafficRefreshTimer) {
    return;
  }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      refreshLiveTrafficAutomatically();
    }
  });
  liveTrafficRefreshTimer = window.setInterval(
    refreshLiveTrafficAutomatically,
    5 * 60 * 1000
  );
}

async function updateRouteInsight() {
  const requestId = ++routeInsightRequestId;
  const output = document.getElementById('route-insight');
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  const originTraffic = origin && currentTrafficRows.find((row) => row.road_id === origin.value);
  const destinationTraffic = destination &&
    currentTrafficRows.find((row) => row.road_id === destination.value);
  if (!origin || !destination || !originTraffic || !destinationTraffic) {
    output.textContent = 'Area traffic details will appear when the selected city data is loaded.';
    return;
  }
  if (origin.value === destination.value) {
    output.textContent = 'Choose a different destination to compare two areas.';
    return;
  }
  const originLiveTraffic = currentLiveTrafficByRoadId.get(origin.value);
  const destinationLiveTraffic = currentLiveTrafficByRoadId.get(destination.value);
  const originSpeed = originLiveTraffic
    ? Number(originLiveTraffic.current_speed_kmph) : Number(originTraffic.avg_speed_kmph);
  const destinationSpeed = destinationLiveTraffic
    ? Number(destinationLiveTraffic.current_speed_kmph) : Number(destinationTraffic.avg_speed_kmph);
  const speedDifference = destinationSpeed - originSpeed;
  const movement = Math.abs(speedDifference) < 0.1
    ? 'Both areas have similar reported speeds.'
    : destination.textContent + ' is moving ' + Math.abs(speedDifference).toFixed(1) +
      ' km/h ' + (speedDifference < 0 ? 'slower' : 'faster') + ' than ' + origin.textContent + '.';
  const title = document.createElement('strong');
  title.textContent = origin.textContent + ' → ' + destination.textContent + ' · corridor pulse';
  const details = document.createElement('p');
  details.textContent = 'Start: ' + originTraffic.vehicle_count_estimated + ' vehicles · ' +
    Number(originTraffic.avg_speed_kmph).toFixed(1) + ' km/h · ' + originTraffic.congestion_level +
    ' congestion. Destination: ' + destinationTraffic.vehicle_count_estimated + ' vehicles · ' +
    Number(destinationTraffic.avg_speed_kmph).toFixed(1) + ' km/h · ' +
    destinationTraffic.congestion_level + ' congestion.';
  const comparison = document.createElement('p');
  comparison.textContent = movement +
    ' This compares synthetic area samples, not traffic measured along the entire route.';
  const junctions = document.createElement('p');
  junctions.textContent = 'Estimating mapped road junctions...';
  output.replaceChildren(title, details, comparison, junctions);
  try {
    const estimate = await getJunctionEstimate(origin, destination);
    if (requestId !== routeInsightRequestId) {
      return;
    }
    junctions.textContent = 'Approximate junctions on this selected path: ' +
      estimate.junction_count + '. ' + estimate.note;
  } catch (error) {
    if (requestId === routeInsightRequestId) {
      junctions.textContent = 'Junction estimate unavailable: ' + error.message;
    }
  }
}

function addTomTomTrafficLayer() {
  const liveTrafficLayer = L.tileLayer(
    '/api/traffic/tiles/flow/{z}/{x}/{y}.png',
    {
      attribution: 'Traffic flow &copy; TomTom',
      maxZoom: 19,
      opacity: 0.7
    }
  ).addTo(trafficMap);
  L.control.layers(null, { 'TomTom live traffic': liveTrafficLayer }).addTo(trafficMap);
}

function initializeMap() {
  const mapElement = document.getElementById('traffic-map');
  if (!window.L) {
    mapElement.textContent = 'Map tiles are unavailable. Check your internet connection and reload.';
    return;
  }
  trafficMap = L.map(mapElement).setView([12.9716, 77.5946], 11);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap contributors',
    maxZoom: 19
  }).addTo(trafficMap);
  areaMarkerLayer = L.layerGroup().addTo(trafficMap);
  routeLineLayer = L.layerGroup().addTo(trafficMap);
}

function renderCityAreas(trafficRows, fitToAreaBounds = true) {
  if (!trafficMap || !areaMarkerLayer) {
    return;
  }
  areaMarkerLayer.clearLayers();
  const rowsByRoad = new Map(trafficRows.map((row) => [row.road_id, row]));
  const bounds = L.latLngBounds([]);
  (cityAreaData[document.getElementById('city').value] || []).forEach((area) => {
    const latitude = Number(area.latitude);
    const longitude = Number(area.longitude);
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
      return;
    }
    const traffic = rowsByRoad.get(area.road_id);
    const level = traffic ? traffic.congestion_level : 'Unknown';
    const liveTraffic = currentLiveTrafficByRoadId.get(area.road_id);
    const hasLiveTraffic = liveTraffic &&
      Number.isFinite(Number(liveTraffic.current_speed_kmph)) &&
      Number.isFinite(Number(liveTraffic.free_flow_speed_kmph_reference));
    const color = hasLiveTraffic
      ? '#2563eb'
      : level === 'High' ? '#d83b3b' : level === 'Medium' ? '#e99a20' : '#25845a';
    const marker = L.circleMarker([latitude, longitude], {
      radius: 7, color, fillColor: color, fillOpacity: 0.8, weight: 2
    });
    const popup = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = area.area + (hasLiveTraffic
      ? ' · Live speed'
      : ' · ' + level + ' sample congestion');
    popup.appendChild(title);
    if (traffic) {
      const details = document.createElement('p');
      details.textContent = hasLiveTraffic
        ? 'TomTom: ' + Number(liveTraffic.current_speed_kmph).toFixed(1) + ' km/h current · ' +
          Number(liveTraffic.free_flow_speed_kmph_reference).toFixed(1) + ' km/h free-flow.'
        : Number(traffic.avg_speed_kmph).toFixed(1) + ' km/h · ' +
          traffic.vehicle_count_estimated + ' estimated sample vehicles.';
      popup.appendChild(details);
      if (hasLiveTraffic) {
        const sampleDetails = document.createElement('p');
        sampleDetails.textContent = 'Latest sample: ' + level + ' congestion · ' +
          traffic.vehicle_count_estimated + ' estimated vehicles.';
        popup.appendChild(sampleDetails);
      }
    }
    marker.bindPopup(popup).addTo(areaMarkerLayer);
    bounds.extend([latitude, longitude]);
  });
  if (fitToAreaBounds && bounds.isValid()) {
    trafficMap.fitBounds(bounds, { padding: [20, 20], maxZoom: 12 });
  }
}

function updateRouteAreas(areas, resetSelection = false) {
  const originSelect = document.getElementById('routeOrigin');
  const destinationSelect = document.getElementById('routeDestination');
  const previousOrigin = originSelect.value;
  const previousDestination = destinationSelect.value;
  const previousOriginName = originSelect.selectedOptions[0]?.textContent || '';
  const previousDestinationName = destinationSelect.selectedOptions[0]?.textContent || '';
  originSelect.replaceChildren();
  destinationSelect.replaceChildren();
  areas.forEach((area) => {
    const option = new Option(area.area, area.road_id);
    option.dataset.latitude = area.latitude;
    option.dataset.longitude = area.longitude;
    originSelect.add(option.cloneNode(true));
    destinationSelect.add(option);
  });
  if (resetSelection) {
    originSelect.selectedIndex = 0;
    destinationSelect.selectedIndex =
      destinationSelect.options.length > 1 ? 1 : 0;
    return;
  }
  let originIndex = Array.from(originSelect.options).findIndex((option) => option.value === previousOrigin);
  let destinationIndex = Array.from(destinationSelect.options).findIndex((option) => option.value === previousDestination);
  if (originIndex < 0) {
    originIndex = Array.from(originSelect.options).findIndex((option) => option.textContent === previousOriginName);
  }
  if (destinationIndex < 0) {
    destinationIndex = Array.from(destinationSelect.options).findIndex((option) => option.textContent === previousDestinationName);
  }
  if (originIndex < 0) {
    originIndex = 0;
  }
  if (destinationIndex < 0) {
    destinationIndex = Math.min(1, destinationSelect.options.length - 1);
  }
  originSelect.selectedIndex = originIndex >= 0 ? originIndex : 0;
  destinationSelect.selectedIndex = destinationIndex >= 0
    ? destinationIndex : Math.min(1, destinationSelect.options.length - 1);
}

async function loadTraffic() {
  const requestId = ++trafficRequestId;
  const city = document.getElementById('city').value;
  const output = document.getElementById('traffic');
  if (!city) {
    output.textContent = 'Select a city to load area data.';
    return false;
  }
  output.textContent = 'Loading ' + city + ' area data...';
  try {
    const data = await getJson('/api/traffic?city=' + encodeURIComponent(city));
    if (requestId !== trafficRequestId || city !== document.getElementById('city').value) {
      return false;
    }
    currentTrafficRows = data;
    renderCityAreas(data);
    if (!Array.isArray(data) || data.length === 0) {
      output.textContent = 'No area data is available for ' + city + '.';
      return false;
    }
    const lowCount = data.filter((row) => row.congestion_level === 'Low').length;
    const mediumCount = data.filter((row) => row.congestion_level === 'Medium').length;
    const highCount = data.filter((row) => row.congestion_level === 'High').length;
    output.textContent = city + ' loaded · ' + data.length +
      ' areas · Low: ' + lowCount + ' · Medium: ' + mediumCount +
      ' · High: ' + highCount;
    return true;
  } catch (error) {
    if (requestId !== trafficRequestId) {
      return false;
    }
    output.textContent = 'Could not load area data: ' + error.message;
    return false;
  }
}

async function predict(useCurrentTime = true) {
  const output = document.getElementById('prediction');
  const button = document.getElementById('predict');
  const requestId = ++predictionRequestId;
  if (useCurrentTime) {
    syncPredictionClock();
  }
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  const selectionKey = origin && destination ? origin.value + '|' + destination.value : '';
  const values = {
    speed: 'speed', free_flow_speed: 'free', hour: 'hour',
    day_of_week: 'day', rainfall_mm: 'rain', vehicle_count: 'vehicleCount'
  };
  const body = {};
  for (const [key, id] of Object.entries(values)) {
    const input = document.getElementById(id);
    const value = input.valueAsNumber;
    const numericValue = Number.isFinite(value) ? value : Number(input.value);
    if (input.value.trim() === '' || !Number.isFinite(numericValue)) {
      output.textContent = 'Enter a valid number for every prediction field.';
      input.focus();
      return;
    }
    body[key] = numericValue;
  }
  output.textContent = 'Calculating congestion prediction...';
  const routeCongestion = document.getElementById('route-congestion');
  routeCongestion.textContent = 'Calculating congestion prediction for the selected route...';
  button.disabled = true;
  try {
    const data = await getJson('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const currentOrigin = document.getElementById('routeOrigin').selectedOptions[0];
    const currentDestination = document.getElementById('routeDestination').selectedOptions[0];
    const currentSelectionKey = currentOrigin && currentDestination
      ? currentOrigin.value + '|' + currentDestination.value
      : '';
    if (requestId !== predictionRequestId || selectionKey !== currentSelectionKey) {
      return;
    }
    const probabilities = data.probabilities_supported && data.probabilities
      ? ['Low', 'Medium', 'High']
        .filter((label) => Object.prototype.hasOwnProperty.call(data.probabilities, label))
        .map((label) => label + ': ' + (Number(data.probabilities[label]) * 100).toFixed(1) + '%')
        .join('\n')
      : 'Not supported by the selected model.';
    const modelPredictions = Object.entries(data.model_predictions || {})
      .map(([name, label]) => name + ': ' + label)
      .join('\n');
    const modelMetrics = Object.entries(data.model_metrics || {})
      .map(([name, metrics]) => name + ': accuracy ' +
        (Number(metrics.accuracy) * 100).toFixed(1) + '%, balanced accuracy ' +
        (Number(metrics.balanced_accuracy) * 100).toFixed(1) + '%')
      .join('\n');
    const testMetrics = Object.entries(data.test_metrics || {})
      .map(([name, metrics]) => name + ': accuracy ' +
        (Number(metrics.accuracy) * 100).toFixed(1) + '%, balanced accuracy ' +
        (Number(metrics.balanced_accuracy) * 100).toFixed(1) + '%')
      .join('\n');
    const weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const inputSummary = [
      'Current inputs used:',
      'Average route speed: ' + body.speed.toFixed(1) + ' km/h',
      'Free-flow speed: ' + body.free_flow_speed.toFixed(1) + ' km/h',
      'City time (IST): ' + String(body.hour).padStart(2, '0') + ':00, ' +
        weekdays[body.day_of_week],
      'Rainfall sample: ' + body.rainfall_mm.toFixed(2) + ' mm',
      'Estimated vehicle sample: ' + Math.round(body.vehicle_count)
    ].join('\n');
    output.textContent = 'Predicted congestion from current inputs: ' + data.predicted_congestion +
      '\nSelected model: ' + (data.model_name || 'Selected model') +
      (modelPredictions ? '\n\nPredictions by model:\n' + modelPredictions : '') +
      (modelMetrics ? '\n\n3-fold cross-validation (training split):\n' + modelMetrics : '') +
      (testMetrics ? '\n\nIndependent 20% test set:\n' + testMetrics : '') +
      '\n\n' + inputSummary +
      '\n\nClass probabilities (model estimates, not guaranteed outcomes):\n' + probabilities +
      (data.note ? '\n\n' + data.note : '');
    const origin = document.getElementById('routeOrigin').selectedOptions[0];
    const destination = document.getElementById('routeDestination').selectedOptions[0];
    const originTraffic = origin &&
      currentTrafficRows.find((row) => row.road_id === origin.value);
    const destinationTraffic = destination &&
      currentTrafficRows.find((row) => row.road_id === destination.value);
    if (origin && destination && originTraffic && destinationTraffic) {
      routeCongestion.textContent =
        'Route congestion: ' + data.predicted_congestion +
        '\n' + origin.textContent + ': ' + originTraffic.congestion_level + ' congestion' +
        '\n' + destination.textContent + ': ' + destinationTraffic.congestion_level + ' congestion';
      routeCongestion.classList.toggle(
        'alert-high',
        data.predicted_congestion.toLowerCase() === 'high'
      );
    }
    if (origin && destination && origin.value !== destination.value) {
      try {
        const junctions = await getJunctionEstimate(origin, destination);
        output.textContent += '\n\nApproximate junctions on ' + origin.textContent + ' → ' +
          destination.textContent + ': ' + junctions.junction_count +
          '\n' + junctions.note;
      } catch (error) {
        output.textContent += '\n\nJunction estimate unavailable: ' + error.message;
      }
    }
    const isHigh = data.predicted_congestion.toLowerCase() === 'high';
    output.classList.toggle('alert-high', isHigh);
    if (isHigh) {
      output.textContent += '\n\nHIGH CONGESTION ALERT: route alternatives are shown below.';
    }
  } catch (error) {
    output.textContent = 'Prediction failed: ' + error.message;
  } finally {
    button.disabled = false;
  }
}

function renderCityPredictionDistribution(city, areas) {
  const chart = document.getElementById('all-city-chart');
  const analysis = document.getElementById('all-city-analysis');
  const labels = ['High', 'Medium', 'Low'];
  const total = areas.length;
  const counts = labels.reduce((result, label) => {
    result[label] = 0;
    return result;
  }, {});
  areas.forEach((area) => {
    counts[area.present_congestion || area.predicted_congestion] += 1;
  });
  chart.replaceChildren();
  labels.forEach((label) => {
    const count = counts[label];
    const percent = total > 0 ? count / total * 100 : 0;
    const row = document.createElement('div');
    row.className = 'city-prediction-row';
    const name = document.createElement('span');
    name.textContent = label;
    name.className = 'congestion-' + label.toLowerCase();
    const track = document.createElement('div');
    track.className = 'city-prediction-track';
    if (count === 0) {
      track.classList.add('city-prediction-track-zero');
    }
    const bar = document.createElement('span');
    bar.className = 'city-prediction-fill congestion-' + label.toLowerCase();
    bar.style.width = count > 0 ? percent + '%' : '4px';
    bar.setAttribute('aria-hidden', 'true');
    track.appendChild(bar);
    const value = document.createElement('strong');
    value.textContent = count + ' areas · ' + percent.toFixed(1) + '%';
    row.append(name, track, value);
    chart.appendChild(row);
  });

  const maximumCount = Math.max(...labels.map((label) => counts[label]));
  const mostCommon = labels.filter((label) => counts[label] === maximumCount);
  const commonSummary = mostCommon.length === 1
    ? mostCommon[0] + ' is the most common present level'
    : mostCommon.join(' and ') + ' are tied as the most common present levels';
  const highPercent = total > 0 ? counts.High / total * 100 : 0;
  analysis.textContent = 'Analysis for ' + city + ': ' + commonSummary + ' (' +
    maximumCount + ' of ' + total + ' areas). ' + counts.High + ' areas (' +
    highPercent.toFixed(1) + '%) have present High pressure. Present conditions use the latest included samples, not live readings for every area.';
  return counts;
}

async function predictAllCities() {
  const button = document.getElementById('predictAllCities');
  const summary = document.getElementById('all-city-summary');
  const tableOutput = document.getElementById('all-city-table');
  const chart = document.getElementById('all-city-chart');
  const analysis = document.getElementById('all-city-analysis');
  const city = document.getElementById('city').value;
  const requestId = ++allCityPredictionRequestId;
  button.disabled = true;
  summary.textContent = 'Predicting the latest traffic sample for every area in ' + city + '...';
  tableOutput.replaceChildren();
  chart.textContent = 'Creating prediction graph...';
  analysis.textContent = 'Analyzing predicted area distribution...';
  try {
    const data = await getJson('/api/predict-all-cities?city=' + encodeURIComponent(city));
    if (requestId !== allCityPredictionRequestId || city !== document.getElementById('city').value) {
      return;
    }
    if (!Array.isArray(data.areas) || data.areas.length === 0) {
      throw new Error('The prediction service returned no area predictions.');
    }
    const order = ['High', 'Medium', 'Low'];
    const validLevels = new Set(order);
    if (data.areas.some((area) => {
      const level = area.present_congestion || area.predicted_congestion;
      return !validLevels.has(level);
    })) {
      throw new Error('The prediction service returned an unknown congestion level.');
    }
    const counts = renderCityPredictionDistribution(city, data.areas);
    const overall = order.map((label) => label + ': ' + counts[label]).join(' · ');
    summary.textContent = city + ' · ' + data.areas.length + ' areas · ' + overall +
      ' · Present condition estimates use latest area telemetry.';
    const columns = [
      ['area', 'Area'], ['speed_kmph', 'Speed km/h'], ['vehicle_count', 'Vehicles'],
      ['present_congestion', 'Dataset Label'], ['predicted_congestion', 'AI prediction']
    ];
    const table = document.createElement('table');
    table.className = 'area-table';
    const head = table.createTHead().insertRow();
    columns.forEach(([, label]) => {
      const cell = document.createElement('th');
      cell.textContent = label;
      head.appendChild(cell);
    });
    const body = table.createTBody();
    const severityOrder = { High: 0, Medium: 1, Low: 2 };
    [...data.areas]
      .sort((a, b) => (
        (severityOrder[a.present_congestion || a.predicted_congestion] ?? 3) -
        (severityOrder[b.present_congestion || b.predicted_congestion] ?? 3)
      ))
      .forEach((area) => {
      const row = body.insertRow();
      columns.forEach(([key]) => {
        const cell = row.insertCell();
        cell.textContent = area[key];
        if (key === 'present_congestion') {
          cell.className = 'congestion-' +
            (area.present_congestion || area.predicted_congestion).toLowerCase();
        }
      });
      });
    const scroll = document.createElement('div');
    scroll.className = 'traffic-scroll';
    scroll.appendChild(table);
    tableOutput.appendChild(scroll);
  } catch (error) {
    if (requestId === allCityPredictionRequestId) {
      summary.textContent = 'Could not predict traffic for ' + city + ': ' + error.message;
      chart.textContent = 'Prediction graph is unavailable.';
      analysis.textContent = 'Could not analyze predictions: ' + error.message;
    }
  } finally {
    if (requestId === allCityPredictionRequestId) {
      button.disabled = false;
    }
  }
}

async function simulate() {
  const output = document.getElementById('simulation');
  const button = document.getElementById('simulate');
  const body = {
    vehicle_count: document.getElementById('vehicles').valueAsNumber,
    diverted_percent: document.getElementById('divert').valueAsNumber,
    waiting_minutes: document.getElementById('wait').valueAsNumber
  };
  if (Object.values(body).some((value) => !Number.isFinite(value))) {
    output.textContent = 'Enter valid numbers in all scenario fields.';
    return;
  }
  output.textContent = 'Calculating scenario...';
  button.disabled = true;
  try {
    const data = await getJson('/api/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    output.textContent = 'Estimated vehicles after diversion: ' + data.vehicles_after_estimated +
      ' (from ' + data.vehicles_before + ')' +
      '\nEstimated waiting time: ' + data.waiting_after_estimated_minutes +
      ' minutes (from ' + data.waiting_before_minutes + ' minutes)' +
      '\nEstimated wait reduction: ' + data.estimated_wait_reduction_percent + '%' +
      (data.note ? '\n\n' + data.note : '');
  } catch (error) {
    output.textContent = 'Scenario failed: ' + error.message;
  } finally {
    button.disabled = false;
  }
}

async function loadPeakHours() {
  const output = document.getElementById('peak-summary');
  const chart = document.getElementById('peak-chart');
  const city = document.getElementById('city').value;
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  if (!city || !origin || !destination) {
    return;
  }
  const params = new URLSearchParams({ city });
  params.append('area', origin.textContent);
  if (destination.value !== origin.value) {
    params.append('area', destination.textContent);
  }
  output.textContent = 'Analyzing historical samples...';
  try {
    const data = await getJson('/api/peak-hours?' + params.toString());
    currentPeakData = data;
    const topPeriods = data.peak_hours.map((period) =>
      period.time + ' (' + period.high_congestion_percent +
      '% high-congestion samples, average speed ' + period.average_speed_kmph + ' km/h)'
    ).join('\n');
    output.textContent = 'Most congested estimated hour: ' + data.peak_time +
      '\nOther busy periods:\n' + topPeriods;
    chart.replaceChildren();
    data.hourly.forEach((hour) => {
      const column = document.createElement('div');
      column.className = 'hour-column';
      const bar = document.createElement('div');
      bar.className = 'hour-bar';
      bar.style.height = Math.max(3, hour.high_congestion_percent) + '%';
      bar.title = hour.hour + ':00 · ' + hour.high_congestion_percent +
        '% high congestion · avg speed ' + hour.average_speed_kmph + ' km/h';
      const label = document.createElement('span');
      label.className = 'hour-label';
      label.textContent = hour.hour % 3 === 0 ? String(hour.hour).padStart(2, '0') : '';
      column.append(bar, label);
      chart.appendChild(column);
    });
  } catch (error) {
    output.textContent = 'Could not estimate peak hours: ' + error.message;
    chart.replaceChildren();
  }
}

async function predictAtPeakHour() {
  const output = document.getElementById('peak-summary');
  if (!currentPeakData) {
    output.textContent = 'Peak-hour data is not available yet.';
    return;
  }
  const peak = currentPeakData.hourly.find((hour) => hour.hour === currentPeakData.peak_hour);
  if (!peak) {
    output.textContent = 'No peak-hour traffic sample is available for this selection.';
    return;
  }
  document.getElementById('speed').value = peak.average_speed_kmph;
  document.getElementById('free').value = peak.average_free_flow_speed_kmph;
  document.getElementById('hour').value = peak.hour;
  document.getElementById('vehicleCount').value = peak.average_vehicle_count;
  document.getElementById('rain').value = peak.average_rainfall_mm;
  document.getElementById('prediction-context').textContent =
    'Testing the estimated peak hour (' + peak.hour + ':00) for the selected areas.';
  await predict(false);
}

async function findRoutes() {
  const output = document.getElementById('routes');
  const button = document.getElementById('findRoutes');
  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  const requestId = ++routeRequestId;
  const selectionKey = origin && destination ? origin.value + '|' + destination.value : '';
  if (!destination || (origin && origin.value === destination.value)) {
    output.textContent = 'Choose two different areas for the route.';
    return;
  }
  output.textContent = 'Requesting route alternatives...';
  button.disabled = true;
  try {
    const data = await getJson('/api/routes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        origin_lat: Number(origin.dataset.latitude),
        origin_lon: Number(origin.dataset.longitude),
        destination_lat: Number(destination.dataset.latitude),
        destination_lon: Number(destination.dataset.longitude)
      })
    });
    const currentOrigin = document.getElementById('routeOrigin').selectedOptions[0];
    const currentDestination = document.getElementById('routeDestination').selectedOptions[0];
    const currentSelectionKey = currentOrigin && currentDestination
      ? currentOrigin.value + '|' + currentDestination.value
      : '';
    if (requestId !== routeRequestId || selectionKey !== currentSelectionKey) {
      return;
    }
    if (routeLineLayer) {
      routeLineLayer.clearLayers();
    }
    const routeBounds = trafficMap ? L.latLngBounds([]) : null;
    output.replaceChildren();
    data.routes.forEach((route, index) => {
      const card = document.createElement('article');
      card.className = 'route-option';
      const title = document.createElement('h3');
      title.textContent = route.name;
      const details = document.createElement('p');
      details.textContent = route.distance_km + ' km · ' + route.travel_time_minutes + ' min' +
        (route.traffic_delay_minutes === null ? '' :
          ' · traffic delay ' + route.traffic_delay_minutes + ' min');
      card.append(title, details);
      output.appendChild(card);
      if (trafficMap && routeLineLayer && Array.isArray(route.geometry) && route.geometry.length > 1) {
        const line = L.polyline(route.geometry, {
          color: index === 0 ? '#155eef' : '#e28b18',
          weight: index === 0 ? 6 : 4,
          opacity: 0.85
        });
        line.bindPopup(route.name + ': ' + route.distance_km + ' km, ' +
          route.travel_time_minutes + ' min');
        line.addTo(routeLineLayer);
        route.geometry.forEach((point) => routeBounds.extend(point));
      }
    });
    const originTraffic = currentTrafficRows.find((row) => row.road_id === origin.value);
    const destinationTraffic = currentTrafficRows.find((row) => row.road_id === destination.value);
    if (originTraffic && destinationTraffic) {
      const trafficTitle = document.createElement('h3');
      trafficTitle.textContent = 'Selected route traffic';
      output.appendChild(trafficTitle);
      const table = document.createElement('table');
      table.className = 'area-table route-traffic-table';
      const head = table.createTHead().insertRow();
      ['Area', 'Road ID', 'Vehicles', 'Speed km/h', 'Free-flow km/h', 'Congestion']
        .forEach((label) => {
          const cell = document.createElement('th');
          cell.textContent = label;
          head.appendChild(cell);
        });
      const body = table.createTBody();
      [originTraffic, destinationTraffic].forEach((row) => {
        const tableRow = body.insertRow();
        [
          row.area,
          row.road_id,
          row.vehicle_count_estimated,
          row.avg_speed_kmph,
          row.free_flow_speed_kmph_reference,
          row.congestion_level
        ].forEach((value) => {
          tableRow.insertCell().textContent = value ?? '';
        });
      });
      const scroll = document.createElement('div');
      scroll.className = 'traffic-scroll';
      scroll.appendChild(table);
      output.appendChild(scroll);
    }
    const note = document.createElement('p');
    note.className = 'route-note';
    note.textContent = data.source + '. ' + data.note;
    output.appendChild(note);
    if (trafficMap && routeBounds && routeBounds.isValid()) {
      trafficMap.fitBounds(routeBounds, { padding: [30, 30] });
    }
  } catch (error) {
    output.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function loadRouteProviderStatus() {
  const status = document.getElementById('routeProviderStatus');
  const mapStatus = document.getElementById('trafficMapStatus');
  try {
    const data = await getJson('/api/routes/status');
    status.textContent = data.message;
    status.classList.toggle('fallback', !data.live_traffic_enabled);
    mapStatus.textContent = data.live_traffic_enabled
      ? 'TomTom live traffic overlay is enabled. Use the map layer control to toggle it.'
      : 'TomTom is not configured. The map shows area demo markers without live traffic.';
    return data.live_traffic_enabled;
  } catch (error) {
    status.textContent = 'Could not check the route provider: ' + error.message;
    mapStatus.textContent = 'Could not check TomTom live traffic: ' + error.message;
    return false;
  }
}

function addEdaCheck(list, label, count, detail) {
  const item = document.createElement('li');
  const description = document.createElement('span');
  description.textContent = label;
  const result = document.createElement('b');
  result.className = count === 0 ? 'eda-check-pass' : 'eda-check-attention';
  result.textContent = count === 0 ? 'PASS · ' + detail : count + ' · ' + detail;
  item.append(description, result);
  list.appendChild(item);
}

function renderEdaDistribution(items) {
  const chart = document.getElementById('eda-class-chart');
  chart.replaceChildren();
  items.forEach((item) => {
    const row = document.createElement('div');
    row.className = 'eda-class-row';
    const label = document.createElement('span');
    label.textContent = item.label;
    const track = document.createElement('div');
    track.className = 'eda-bar-track';
    const fill = document.createElement('span');
    fill.className = 'eda-class-fill congestion-' + item.label.toLowerCase();
    fill.style.width = item.percent + '%';
    track.appendChild(fill);
    const value = document.createElement('b');
    value.textContent = item.percent + '% · ' + item.count.toLocaleString();
    row.append(label, track, value);
    chart.appendChild(row);
  });
}

function renderEdaHourlyPattern(items) {
  const chart = document.getElementById('eda-hour-chart');
  chart.replaceChildren();
  const maximum = Math.max(1, ...items.map((item) => Number(item.high_percent)));
  items.forEach((item) => {
    const column = document.createElement('div');
    column.className = 'eda-hour-column';
    column.title = String(item.hour).padStart(2, '0') + ':00 · ' +
      item.high_percent + '% high across ' + item.sample_count + ' samples';
    const bar = document.createElement('span');
    bar.style.height = Math.max(3, Number(item.high_percent) / maximum * 100) + '%';
    column.appendChild(bar);
    if (item.hour % 4 === 0) {
      const label = document.createElement('small');
      label.textContent = String(item.hour).padStart(2, '0');
      column.appendChild(label);
    }
    chart.appendChild(column);
  });
}

function renderEdaAssociations(items) {
  const container = document.getElementById('eda-associations');
  const table = document.createElement('table');
  const head = table.createTHead().insertRow();
  ['Numeric feature', 'Spearman ρ'].forEach((label) => {
    const cell = document.createElement('th');
    cell.textContent = label;
    head.appendChild(cell);
  });
  const body = table.createTBody();
  items.forEach((item) => {
    const row = body.insertRow();
    row.insertCell().textContent = item.feature;
    row.insertCell().textContent = Number(item.spearman_correlation).toFixed(3);
  });
  container.replaceChildren(table);
}

function renderEdaFeatureImportance(items) {
  const chart = document.getElementById('eda-feature-chart');
  chart.replaceChildren();
  if (!items.length) {
    chart.textContent = 'Model importance is unavailable. Train the model to view this ranking.';
    return;
  }
  const maximum = Math.max(...items.map((item) => Number(item.importance)), 0.0001);
  items.forEach((item) => {
    const row = document.createElement('div');
    row.className = 'eda-feature-row';
    const label = document.createElement('span');
    label.textContent = item.feature;
    const track = document.createElement('div');
    track.className = 'eda-bar-track';
    const fill = document.createElement('span');
    fill.style.width = (Number(item.importance) / maximum * 100) + '%';
    track.appendChild(fill);
    const value = document.createElement('b');
    value.textContent = Number(item.importance).toFixed(3);
    row.append(label, track, value);
    chart.appendChild(row);
  });
}

async function loadEdaReview() {
  const status = document.getElementById('eda-status');
  const checks = document.getElementById('eda-quality-checks');
  try {
    const data = await getJson('/api/eda');
    document.getElementById('eda-record-count').textContent =
      Number(data.record_count).toLocaleString();
    document.getElementById('eda-feature-count').textContent = data.column_count;
    document.getElementById('eda-area-count').textContent =
      Number(data.area_count).toLocaleString();
    document.getElementById('eda-null-count').textContent =
      Number(data.missing_training_rows).toLocaleString();

    checks.replaceChildren();
    addEdaCheck(checks, 'Missing feature/label rows',
      data.missing_training_rows, 'training rows');
    addEdaCheck(checks, 'Exact duplicate records',
      data.duplicate_rows, 'duplicate rows');
    addEdaCheck(checks, 'Unparseable timestamps',
      data.invalid_timestamps, 'invalid timestamps');
    const rangeIssueCount = Object.values(data.range_issues)
      .reduce((total, count) => total + Number(count), 0);
    addEdaCheck(checks, 'Out-of-range values checked',
      rangeIssueCount, 'range issues');

    renderEdaDistribution(data.class_distribution);
    renderEdaHourlyPattern(data.hourly_high_congestion);
    renderEdaAssociations(data.feature_associations);
    renderEdaFeatureImportance(data.feature_importances);
    renderFeatureExplanations(
      document.getElementById('eda-top-explanations'),
      data.top_feature_explanations || []
    );
    renderEvaluationFeatureSummary(data);
    document.getElementById('eda-transform-note').textContent = data.scaling_method;
    document.getElementById('eda-selection-note').textContent =
      data.selection_method + ' Current trained input count: ' +
      data.trained_features.length + '.';
    document.getElementById('eda-note').textContent = data.note;
    status.textContent = 'PROFILE LOADED';
  } catch (error) {
    status.textContent = 'PROFILE ERROR';
    checks.replaceChildren();
    const item = document.createElement('li');
    item.textContent = 'Could not load dataset profile: ' + error.message;
    checks.appendChild(item);
  }
}

function renderFeatureExplanations(container, explanations) {
  if (!container) {
    return;
  }
  container.replaceChildren();
  explanations.forEach((item) => {
    const row = document.createElement('p');
    row.className = 'eval-feature-item';
    const strong = document.createElement('strong');
    strong.textContent = item.feature + ': ';
    row.append(strong, document.createTextNode(item.explanation));
    container.appendChild(row);
  });
}

function renderEvaluationFeatureSummary(edaData) {
  const container = document.getElementById('eval-feature-summary');
  if (!container) {
    return;
  }
  container.replaceChildren();
  const importanceMap = new Map(
    (edaData.feature_importances || []).map((item) => [item.feature, item.importance])
  );
  const spearmanMap = new Map(
    (edaData.feature_associations || []).map((item) => [item.feature, item.spearman_correlation])
  );
  const table = document.createElement('table');
  const head = table.createTHead().insertRow();
  ['Feature', 'Spearman ρ', 'RF Importance'].forEach((label) => {
    const cell = document.createElement('th');
    cell.textContent = label;
    head.appendChild(cell);
  });
  const body = table.createTBody();
  (edaData.feature_importances || edaData.feature_associations || []).forEach((item) => {
    const row = body.insertRow();
    row.insertCell().textContent = item.feature;
    const rho = spearmanMap.get(item.feature);
    row.insertCell().textContent = rho !== undefined ? Number(rho).toFixed(3) : '--';
    const imp = importanceMap.get(item.feature);
    row.insertCell().textContent = imp !== undefined ? Number(imp).toFixed(4) : '--';
  });
  const scroll = document.createElement('div');
  scroll.className = 'traffic-scroll';
  scroll.appendChild(table);
  container.appendChild(scroll);

  const explanationsBox = document.createElement('div');
  explanationsBox.className = 'eval-explanations-box';
  renderFeatureExplanations(explanationsBox, edaData.top_feature_explanations || []);
  container.appendChild(explanationsBox);
}

async function loadModelEvaluation() {
  const status = document.getElementById('eval-status');
  const comparisonContainer = document.getElementById('eval-comparison-table');
  const cmContainer = document.getElementById('eval-confusion-matrix');
  const reportContainer = document.getElementById('eval-classification-report');
  try {
    const data = await getJson('/api/model-evaluation');
    const selectedModel = data.selected_model || '--';
    const selectedTest = (data.test_metrics && data.test_metrics[selectedModel]) || {};
    const split = data.split_info || {};

    document.getElementById('eval-selected-model').textContent = selectedModel;
    document.getElementById('eval-test-accuracy').textContent =
      selectedTest.accuracy !== undefined ? (Number(selectedTest.accuracy) * 100).toFixed(2) + '%' : '--';
    document.getElementById('eval-test-balanced').textContent =
      selectedTest.balanced_accuracy !== undefined
        ? (Number(selectedTest.balanced_accuracy) * 100).toFixed(2) + '%'
        : '--';
    document.getElementById('eval-split-summary').textContent =
      split.train_samples && split.test_samples
        ? Number(split.train_samples).toLocaleString() + ' / ' + Number(split.test_samples).toLocaleString()
        : '--';

    // 1. Model Comparison Table
    const compTable = document.createElement('table');
    const compHead = compTable.createTHead().insertRow();
    ['Model', 'CV Accuracy', 'CV Balanced Acc.', 'Test Accuracy', 'Test Balanced Acc.', 'Status']
      .forEach((label) => {
        const th = document.createElement('th');
        th.textContent = label;
        compHead.appendChild(th);
      });
    const compBody = compTable.createTBody();
    const modelNames = Object.keys(data.cv_metrics || {});
    modelNames.sort((a, b) => {
      const aScore = (data.test_metrics?.[a]?.balanced_accuracy ?? data.cv_metrics?.[a]?.balanced_accuracy ?? 0);
      const bScore = (data.test_metrics?.[b]?.balanced_accuracy ?? data.cv_metrics?.[b]?.balanced_accuracy ?? 0);
      return bScore - aScore;
    });
    modelNames.forEach((name) => {
      const row = compBody.insertRow();
      const cv = data.cv_metrics?.[name] || {};
      const test = data.test_metrics?.[name] || {};
      row.insertCell().textContent = name;
      row.insertCell().textContent = cv.accuracy !== undefined ? (Number(cv.accuracy) * 100).toFixed(2) + '%' : '--';
      row.insertCell().textContent = cv.balanced_accuracy !== undefined ? (Number(cv.balanced_accuracy) * 100).toFixed(2) + '%' : '--';
      row.insertCell().textContent = test.accuracy !== undefined ? (Number(test.accuracy) * 100).toFixed(2) + '%' : '--';
      row.insertCell().textContent = test.balanced_accuracy !== undefined ? (Number(test.balanced_accuracy) * 100).toFixed(2) + '%' : '--';
      const statusCell = row.insertCell();
      if (name === selectedModel) {
        const badge = document.createElement('span');
        badge.className = 'eval-selected-badge';
        badge.textContent = 'Selected';
        statusCell.appendChild(badge);
      } else {
        statusCell.textContent = 'Evaluated';
      }
    });
    comparisonContainer.replaceChildren(compTable);

    // 2. Confusion Matrix Table
    const cm = data.confusion_matrix || {};
    const cmLabels = cm.labels || ['Low', 'Medium', 'High'];
    const cmMatrix = cm.matrix || [];
    const cmTable = document.createElement('table');
    cmTable.className = 'confusion-matrix-table';
    const cmHead = cmTable.createTHead().insertRow();
    const corner = document.createElement('th');
    corner.textContent = 'Actual \\ Predicted';
    cmHead.appendChild(corner);
    cmLabels.forEach((label) => {
      const th = document.createElement('th');
      th.textContent = label;
      cmHead.appendChild(th);
    });
    const cmBody = cmTable.createTBody();
    cmLabels.forEach((actualLabel, rIdx) => {
      const row = cmBody.insertRow();
      const th = document.createElement('th');
      th.textContent = actualLabel;
      row.appendChild(th);
      cmLabels.forEach((_, cIdx) => {
        const cell = row.insertCell();
        const val = cmMatrix[rIdx]?.[cIdx] ?? 0;
        cell.textContent = Number(val).toLocaleString();
        cell.className = rIdx === cIdx ? 'cm-cell-diag' : (val > 0 ? 'cm-cell-off' : '');
      });
    });
    cmContainer.replaceChildren(cmTable);

    // 3. Classification Report Table
    const report = data.classification_report || {};
    const perClass = report.per_class || {};
    const repTable = document.createElement('table');
    const repHead = repTable.createTHead().insertRow();
    ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'].forEach((label) => {
      const th = document.createElement('th');
      th.textContent = label;
      repHead.appendChild(th);
    });
    const repBody = repTable.createTBody();
    ['Low', 'Medium', 'High'].forEach((label) => {
      const metrics = perClass[label];
      if (!metrics) return;
      const row = repBody.insertRow();
      const classCell = row.insertCell();
      classCell.textContent = label;
      classCell.className = 'congestion-' + label.toLowerCase();
      row.insertCell().textContent = Number(metrics.precision).toFixed(3);
      row.insertCell().textContent = Number(metrics.recall).toFixed(3);
      row.insertCell().textContent = Number(metrics.f1_score).toFixed(3);
      row.insertCell().textContent = Number(metrics.support).toLocaleString();
    });
    [['Macro Avg', report.macro_avg], ['Weighted Avg', report.weighted_avg]].forEach(([label, avg]) => {
      if (!avg) return;
      const row = repBody.insertRow();
      row.className = 'eval-avg-row';
      row.insertCell().textContent = label;
      row.insertCell().textContent = Number(avg.precision).toFixed(3);
      row.insertCell().textContent = Number(avg.recall).toFixed(3);
      row.insertCell().textContent = Number(avg.f1_score).toFixed(3);
      row.insertCell().textContent = Number(avg.support).toLocaleString();
    });
    reportContainer.replaceChildren(repTable);

    document.getElementById('eval-note').textContent = data.note;
    status.textContent = 'EVALUATION READY';
  } catch (error) {
    status.textContent = 'EVALUATION ERROR';
    comparisonContainer.textContent = 'Could not load model evaluation: ' + error.message;
  }
}

let assistantContext = {};

function addAssistantMessage(text, messageClass, metaText = '') {
  const wrapper = document.createElement('div');
  wrapper.className = 'assistant-message ' + messageClass;
  if (metaText) {
    const meta = document.createElement('span');
    meta.className = 'assistant-meta';
    meta.textContent = metaText;
    wrapper.appendChild(meta);
  }
  const body = document.createElement('p');
  body.textContent = text;
  wrapper.appendChild(body);
  const messages = document.getElementById('assistantMessages');
  messages.appendChild(wrapper);
  messages.scrollTop = messages.scrollHeight;
}

function clearAssistantChat() {
  assistantContext = {};
  const messages = document.getElementById('assistantMessages');
  messages.replaceChildren();
  addAssistantMessage(
    'Chat cleared. Ask me any traffic question across all 6 cities and 90 areas, or ask for an ML congestion prediction.',
    'assistant-reply',
    'Assistant Help'
  );
}

async function askTrafficAssistant(event) {
  event.preventDefault();
  const questionInput = document.getElementById('assistantQuestion');
  const submitButton = document.getElementById('assistantSubmit');
  const loadingIndicator = document.getElementById('assistantLoading');
  const question = questionInput.value.trim();
  if (!question) {
    return;
  }

  const origin = document.getElementById('routeOrigin').selectedOptions[0];
  const destination = document.getElementById('routeDestination').selectedOptions[0];
  const body = {
    question,
    city: document.getElementById('city').value,
    origin_area: origin ? origin.textContent : '',
    destination_area: destination ? destination.textContent : '',
    context: assistantContext
  };
  addAssistantMessage(question, 'assistant-question');
  questionInput.value = '';
  submitButton.disabled = true;
  if (loadingIndicator) {
    loadingIndicator.hidden = false;
  }
  try {
    const response = await getJson('/api/assistant', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    if (response.context && typeof response.context === 'object') {
      assistantContext = response.context;
    }
    const metaParts = [];
    if (response.source_type) {
      metaParts.push(response.source_type);
    }
    if (response.city) {
      metaParts.push(response.city);
    }
    addAssistantMessage(response.answer, 'assistant-reply', metaParts.join(' · '));
  } catch (error) {
    addAssistantMessage('I could not answer that right now: ' + error.message, 'assistant-error', 'Error');
  } finally {
    if (loadingIndicator) {
      loadingIndicator.hidden = true;
    }
    submitButton.disabled = false;
    questionInput.focus();
  }
}

async function initializeDashboard() {
  const citySelect = document.getElementById('city');
  const output = document.getElementById('traffic');
  syncPredictionClock();
  window.setInterval(syncPredictionClock, 60 * 1000);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      syncPredictionClock();
    }
  });
  if (window.L) {
    initializeMap();
  } else {
    document.getElementById('traffic-map').textContent =
      'Map tiles are unavailable. Check your internet connection and reload.';
  }
  liveTrafficEnabled = await loadRouteProviderStatus();
  startLiveTrafficAutoRefresh();
  if (liveTrafficEnabled && trafficMap) {
    addTomTomTrafficLayer();
  }
  try {
    cityAreaData = await getJson('/api/cities');
    Object.keys(cityAreaData).forEach((city) => citySelect.add(new Option(city, city)));
    updateRouteAreas(cityAreaData[citySelect.value] || []);
    const routeOriginSelect = document.getElementById('routeOrigin');
    const routeDestinationSelect = document.getElementById('routeDestination');

    routeOriginSelect.addEventListener('change', () => {
      document.getElementById('route-insight').textContent = 'Updating the selected corridor...';
      document.getElementById('route-congestion').textContent = 'Updating congestion for the selected areas...';
      document.getElementById('routes').textContent = 'Updating route alternatives...';
      refreshSelectedRoute();
    });
    routeDestinationSelect.addEventListener('change', () => {
      document.getElementById('route-insight').textContent = 'Updating the selected corridor...';
      document.getElementById('route-congestion').textContent = 'Updating congestion for the selected areas...';
      document.getElementById('routes').textContent = 'Updating route alternatives...';
      refreshSelectedRoute();
    });
    citySelect.addEventListener('change', async () => {
      updateRouteAreas(cityAreaData[citySelect.value] || [], true);
      document.getElementById('route-insight').textContent =
        'Loading ' + citySelect.value + ' area traffic...';
      document.getElementById('route-congestion').textContent =
        'Waiting for ' + citySelect.value + ' congestion data...';
      document.getElementById('routes').textContent =
        'Route alternatives will refresh for the selected city areas.';
      if (routeLineLayer) {
        routeLineLayer.clearLayers();
      }
      document.getElementById('routes').textContent =
        'Choose a start and destination to compare routes.';
      await loadTraffic();
      refreshSelectedRoute();
      predictAllCities();
    });
    await loadTraffic();
    refreshSelectedRoute();
    loadEdaReview();
    loadModelEvaluation();
    predictAllCities();
  } catch (error) {
    output.textContent = 'Could not load cities: ' + error.message;
  }
}

function showDashboardScreen(screenId, updateHistory) {
 const screens = Array.from(document.querySelectorAll('.dashboard-screen'));
 const screen = screens.find((item) => item.id === screenId);
 if (!screen) {
   return false;
 }

 screens.forEach((item) => {
   const active = item === screen;
   item.hidden = !active;
   item.classList.toggle('active', active);
 });
 document.querySelectorAll('.sidebar-nav a[href^="#"]').forEach((link) => {
   if (link.hash === '#' + screenId) {
     link.setAttribute('aria-current', 'page');
   } else {
     link.removeAttribute('aria-current');
   }
 });

 const screenTitles = {
   'overview-screen': ['Operations overview', 'Smart City Traffic Dashboard'],
   'traffic-screen': ['Live traffic', 'Traffic map & route planning'],
   'predictions-screen': ['AI insights', 'Congestion prediction'],
   'city-overview-screen': ['City insights', 'City overview'],
   'review-screen': ['Data science review', 'Exploratory analysis'],
   'guide-screen': ['Project guide', 'How this project works'],
   'implementation-screen': ['Project progress', 'Implementation'],
   'evaluation-screen': ['Model evaluation', 'Classification performance & metrics']
 };
 const [eyebrow, title] = screenTitles[screenId];
 document.getElementById('screen-eyebrow').textContent = eyebrow;
 document.getElementById('screen-title').textContent = title;

 if (updateHistory && window.location.hash !== '#' + screenId) {
   window.history.pushState(null, '', '#' + screenId);
 }
 window.scrollTo({ top: 0, behavior: 'smooth' });
 if (screenId === 'traffic-screen' && trafficMap) {
   window.setTimeout(() => trafficMap.invalidateSize(), 100);
 }
 return true;
}

document.addEventListener('DOMContentLoaded', async () => {
 const requestedScreen = window.location.hash.slice(1);
 showDashboardScreen(requestedScreen || 'overview-screen', false);
 window.addEventListener('popstate', () => {
   showDashboardScreen(window.location.hash.slice(1) || 'overview-screen', false);
 });
  document.querySelectorAll('.sidebar-nav a[href^="#"], .project-overview-link[href^="#"]')
    .forEach((link) => {
    link.addEventListener('click', (event) => {
     const screenId = link.hash.slice(1);
     const target = document.getElementById(screenId);
     if (!target || !target.classList.contains('dashboard-screen')) {
        return;
      }
      event.preventDefault();
     showDashboardScreen(screenId, true);
    });
    });
  document.getElementById('loadTraffic').addEventListener('click', async () => {
    await loadTraffic();
    refreshSelectedRoute();
  });
  document.getElementById('assistantForm').addEventListener('submit', askTrafficAssistant);
  const clearAssistantButton = document.getElementById('assistantClear');
  if (clearAssistantButton) {
    clearAssistantButton.addEventListener('click', clearAssistantChat);
  }
  document.querySelectorAll('[data-assistant-prompt]').forEach((button) => {
    button.addEventListener('click', () => {
      const questionInput = document.getElementById('assistantQuestion');
      questionInput.value = button.dataset.assistantPrompt;
      questionInput.focus();
    });
  });
  document.getElementById('quickPredict').addEventListener('click', () => {
    showDashboardScreen('predictions-screen', true);
    document.getElementById('predict').scrollIntoView({ behavior: 'smooth', block: 'center' });
    predict();
  });
  document.getElementById('quickScenario').addEventListener('click', () => {
    showDashboardScreen('predictions-screen', true);
    document.getElementById('simulate').scrollIntoView({ behavior: 'smooth', block: 'center' });
    simulate();
  });
  document.getElementById('predict').addEventListener('click', predict);
  document.getElementById('predictAllCities').addEventListener('click', predictAllCities);
  document.getElementById('simulate').addEventListener('click', simulate);
  document.getElementById('findRoutes').addEventListener('click', findRoutes);
  document.getElementById('predictPeak').addEventListener('click', predictAtPeakHour);
  document.getElementById('demo-login').addEventListener('submit', async (event) => {
    event.preventDefault();
    const displayName = document.getElementById('display-name').value.trim();
    if (!displayName) {
      return;
    }
    sessionStorage.setItem('demoDisplayName', displayName);
    document.getElementById('welcome-name').textContent = 'Welcome, ' + displayName;
    document.getElementById('login-screen').hidden = true;
    document.getElementById('dashboard').hidden = false;
    if (!dashboardInitialized) {
      dashboardInitialized = true;
      await initializeDashboard();
    } else {
      window.setTimeout(() => trafficMap && trafficMap.invalidateSize(), 100);
    }
  });
  document.getElementById('logout').addEventListener('click', () => {
    sessionStorage.removeItem('demoDisplayName');
    document.getElementById('dashboard').hidden = true;
    document.getElementById('login-screen').hidden = false;
  });
  const savedName = sessionStorage.getItem('demoDisplayName');
  if (savedName) {
    document.getElementById('welcome-name').textContent = 'Welcome, ' + savedName;
    document.getElementById('login-screen').hidden = true;
    document.getElementById('dashboard').hidden = false;
    dashboardInitialized = true;
    await initializeDashboard();
  }
});
