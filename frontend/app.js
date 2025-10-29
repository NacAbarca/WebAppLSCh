// === Importa funciones de dibujo de MediaPipe desde el objeto global ===
const { drawConnectors, drawLandmarks, POSE_CONNECTIONS, HAND_CONNECTIONS } = window;

// === Configuración general ===
const videoElement = document.getElementById('video');
const canvasElement = document.getElementById('output');
const canvasCtx = canvasElement.getContext('2d');

let recording = false;
let recordedSeq = [];
let detectSimple = false;

// === Inicializa MediaPipe Holistic ===
const holistic = new Holistic({
  locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5/${file}`
});

holistic.setOptions({
  modelComplexity: 1,
  smoothLandmarks: true,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5
});

holistic.onResults(onResults);

// === Inicializa cámara ===
async function initCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  videoElement.srcObject = stream;
  await videoElement.play();
  canvasElement.width = videoElement.videoWidth || 720;
  canvasElement.height = videoElement.videoHeight || 540;
}

// === Procesa frames continuamente ===
async function startProcessing() {
  const fps = 30;
  async function frameLoop() {
    await holistic.send({ image: videoElement });
    setTimeout(frameLoop, 1000 / fps);
  }
  frameLoop();
}

// === Extrae vectores de landmarks ===
function extractFeatureVector(results) {
  const vec = [];
  function pushLandmarks(landmarks) {
    if (!landmarks) return;
    for (const lm of landmarks) vec.push(lm.x, lm.y, lm.z || 0);
  }
  pushLandmarks(results.leftHandLandmarks);
  pushLandmarks(results.rightHandLandmarks);
  if (results.poseLandmarks) {
    for (const lm of results.poseLandmarks) vec.push(lm.x, lm.y, lm.z || 0);
  }
  return vec;
}

// === Callback principal ===
function onResults(results) {
  canvasCtx.save();
  canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
  canvasCtx.drawImage(results.image, 0, 0, canvasElement.width, canvasElement.height);

  

  // Dibuja landmarks
  if (results.poseLandmarks)
    drawConnectors(canvasCtx, results.poseLandmarks, POSE_CONNECTIONS, { color: '#00FFAA', lineWidth: 2 });
  if (results.leftHandLandmarks)
    drawConnectors(canvasCtx, results.leftHandLandmarks, HAND_CONNECTIONS, { color: '#FF00FF', lineWidth: 2 });
  if (results.rightHandLandmarks)
    drawConnectors(canvasCtx, results.rightHandLandmarks, HAND_CONNECTIONS, { color: '#00BFFF', lineWidth: 2 });

  const vec = extractFeatureVector(results);
  if (recording) recordedSeq.push(vec);

  // === Enviar un frame al servidor para predicción ===
  if (!recording && vec.length > 0) {
    fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame: vec })
    })
    .then(res => res.json())
    .then(data => {
      if (data.label) {
        label = data.label; // muestra la predicción en pantalla
      }
    })
    .catch(err => console.error("Error predicción:", err));
  }


  let label = "NO_SEÑANDO";
  if (detectSimple && (results.leftHandLandmarks || results.rightHandLandmarks)) label = "SEÑANDO";

  canvasCtx.fillStyle = "rgba(0,0,0,0.5)";
  canvasCtx.fillRect(10, 10, 220, 40);
  canvasCtx.fillStyle = "white";
  canvasCtx.font = "18px sans-serif";
  canvasCtx.fillText("Estado: " + label, 20, 36);

  canvasCtx.restore();
}

// === Botones ===
document.getElementById('startRecord').onclick = () => {
  recording = true;
  recordedSeq = [];
  document.getElementById('status').innerText = "🎬 Grabando...";
  console.log("🎬 Grabando...");
};

document.getElementById('stopRecord').onclick = async () => {
  recording = false;
  document.getElementById('status').innerText = "📝 Guardando...";
  console.log("📝 Guardando...");
  const payload = { frames: recordedSeq, label: "SEÑANDO" };
  try {
    const res = await fetch('http://127.0.0.1:5000/save_sequence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    document.getElementById('status').innerText = "💾 Guardado: " + data.file;
    console.log("💾 Guardado: " + data.file);
  } catch (e) {
    console.error(e);
    document.getElementById('status').innerText = "⚠️ Error guardando (ver consola)";
    console.log("⚠️ Error guardando (ver consola)");
    
  }
};

document.getElementById('toggleDetect').onclick = () => {
  detectSimple = !detectSimple;
  document.getElementById('status').innerText = detectSimple
    ? "🟢 Detección simple: ON"
    : "🔴 Detección simple: OFF";
    console.log("Detección simple: " + detectSimple)
};

// === Inicialización ===
(async () => {
  await initCamera();
  startProcessing();
})();
