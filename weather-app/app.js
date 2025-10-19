const qs = (sel) => document.querySelector(sel);
const statusEl = qs('#status');
const resultEl = qs('#result');
const inputEl = qs('#searchInput');

const placeNameEl = qs('#placeName');
const coordsEl = qs('#coords');
const updatedAtEl = qs('#updatedAt');
const tempEl = qs('#temperature');
const codeEl = qs('#weatherCode');
const windEl = qs('#windspeed');
const humidEl = qs('#humidity');

const WEATHER_CODES = {
  0: '맑음', 1: '대체로 맑음', 2: '부분 흐림', 3: '흐림',
  45: '안개', 48: '얼음 안개',
  51: '이슬비 약', 53: '이슬비 보통', 55: '이슬비 강',
  56: '언 이슬비 약', 57: '언 이슬비 강',
  61: '비 약', 63: '비 보통', 65: '비 강',
  66: '언 비 약', 67: '언 비 강',
  71: '눈 약', 73: '눈 보통', 75: '눈 강', 77: '싸락눈',
  80: '소나기 약', 81: '소나기 보통', 82: '소나기 강',
  85: '소낙눈 약', 86: '소낙눈 강',
  95: '천둥번개', 96: '우박 약', 99: '우박 강'
};

function setStatus(message) {
  statusEl.textContent = message ?? '';
}
function showResult(show) {
  resultEl.classList.toggle('hidden', !show);
}

async function geocode(query) {
  const url = new URL('https://geocoding-api.open-meteo.com/v1/search');
  url.searchParams.set('name', query);
  url.searchParams.set('count', '1');
  url.searchParams.set('language', 'ko');
  url.searchParams.set('format', 'json');
  const res = await fetch(url);
  if (!res.ok) throw new Error('지오코딩 실패');
  const data = await res.json();
  if (!data.results || data.results.length === 0) return null;
  const r = data.results[0];
  return {
    name: [r.name, r.admin1, r.country].filter(Boolean).join(', '),
    latitude: r.latitude,
    longitude: r.longitude,
  };
}

async function fetchWeather(lat, lon) {
  const url = new URL('https://api.open-meteo.com/v1/forecast');
  url.searchParams.set('latitude', String(lat));
  url.searchParams.set('longitude', String(lon));
  url.searchParams.set('current_weather', 'true');
  // Also request humidity so we can show it alongside current weather
  url.searchParams.set('hourly', 'relative_humidity_2m');
  url.searchParams.set('timezone', 'auto');
  const res = await fetch(url);
  if (!res.ok) throw new Error('날씨 조회 실패');
  const data = await res.json();
  return data;
}

function getCurrentHourHumidity(hourly, currentIso) {
  if (!hourly?.time || !hourly?.relative_humidity_2m) return null;
  const idx = hourly.time.indexOf(currentIso);
  if (idx >= 0) return hourly.relative_humidity_2m[idx] ?? null;
  // Fallback: choose nearest hour by time difference
  const currentTime = new Date(currentIso).getTime();
  let bestIdx = 0;
  let bestDiff = Number.POSITIVE_INFINITY;
  for (let i = 0; i < hourly.time.length; i++) {
    const t = new Date(hourly.time[i]).getTime();
    const diff = Math.abs(t - currentTime);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  return hourly.relative_humidity_2m[bestIdx] ?? null;
}

function formatUpdated(iso) {
  try {
    const d = new Date(iso);
    return new Intl.DateTimeFormat('ko-KR', { dateStyle: 'medium', timeStyle: 'short' }).format(d);
  } catch { return iso; }
}

async function updateUIFromPlace(place) {
  if (!place) {
    setStatus('검색 결과가 없습니다. 다른 키워드를 시도해보세요.');
    showResult(false);
    return;
  }
  setStatus('날씨를 불러오는 중…');
  const weather = await fetchWeather(place.latitude, place.longitude);

  placeNameEl.textContent = place.name;
  coordsEl.textContent = `(${place.latitude.toFixed(4)}, ${place.longitude.toFixed(4)})`;

  const cw = weather.current_weather;
  tempEl.textContent = Math.round(cw.temperature);
  codeEl.textContent = WEATHER_CODES[cw.weathercode] ?? `코드 ${cw.weathercode}`;
  windEl.textContent = cw.windspeed;

  // humidity from hourly
  let humidity = getCurrentHourHumidity(weather.hourly, cw.time);
  humidEl.textContent = humidity ?? '-';

  updatedAtEl.textContent = `업데이트: ${formatUpdated(cw.time)}`;
  setStatus('');
  showResult(true);
}

async function handleSearch() {
  const q = inputEl.value.trim();
  if (!q) {
    setStatus('검색어를 입력해주세요.');
    return;
  }
  setStatus('위치를 찾는 중…');
  try {
    const place = await geocode(q);
    await updateUIFromPlace(place);
  } catch (e) {
    console.error(e);
    setStatus('검색 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.');
  }
}

async function handleLocate() {
  if (!('geolocation' in navigator)) {
    setStatus('이 기기에서는 위치 기능을 사용할 수 없습니다.');
    return;
  }
  setStatus('내 위치를 확인 중…');
  navigator.geolocation.getCurrentPosition(async (pos) => {
    try {
      const { latitude, longitude } = pos.coords;
      const place = { name: '현재 위치', latitude, longitude };
      await updateUIFromPlace(place);
    } catch (e) {
      console.error(e);
      setStatus('내 위치 날씨를 불러오지 못했습니다.');
    }
  }, (err) => {
    console.warn(err);
    setStatus('위치 권한이 거부되었거나 실패했습니다.');
  }, { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 });
}

qs('#searchBtn').addEventListener('click', handleSearch);
qs('#locateBtn').addEventListener('click', handleLocate);
inputEl.addEventListener('keydown', (e) => { if (e.key === 'Enter') handleSearch(); });

// Initial hint
setStatus('도시 이름을 검색하거나, "내 위치"를 눌러보세요.');
