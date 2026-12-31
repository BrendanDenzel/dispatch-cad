// Low-delay live audio. Each page sets RADIO_URL.
let radio = null;

function toggleAudio() { radio ? stopRadio() : startRadio(); }

function radioUI(on) {
  const btn = document.getElementById('sb-btn');
  btn.textContent = on ? '■ Stop' : '▶ Monitor';
  btn.classList.toggle('on', on);
  document.getElementById('sb-viz').classList.toggle('active', on);
  document.getElementById('sb-onair').classList.toggle('active', on);
}

function startRadio() {
  if (navigator.audioSession) navigator.audioSession.type = 'playback';
  const Ctx = window.AudioContext || window.webkitAudioContext;
  radio = { ctx: new Ctx({ sampleRate: 8000 }), ws: null, next: 0, last: 0 };
  radio.ctx.resume();
  connectRadio();
  radio.timer = setInterval(() => {          // recover on its own
    if (radio.ctx.state !== 'running') radio.ctx.resume();
    if (Date.now() - radio.last > 5000) connectRadio();
  }, 2000);
  if ('mediaSession' in navigator) {
    navigator.mediaSession.metadata = new MediaMetadata({ title: document.title });
    navigator.mediaSession.setActionHandler('pause', stopRadio);
  }
  radioUI(true);
}

function closeSocket() {
  if (!radio.ws) return;
  radio.ws.onmessage = null;
  radio.ws.close();
}

function connectRadio() {
  closeSocket();
  radio.last = Date.now();
  radio.next = 0;
  radio.ws = new WebSocket(RADIO_URL);
  radio.ws.binaryType = 'arraybuffer';
  radio.ws.onmessage = e => {
    const ctx = radio.ctx;
    radio.last = Date.now();
    const pcm = new Int16Array(e.data);
    const buf = ctx.createBuffer(1, pcm.length, 8000);
    buf.getChannelData(0).set(Float32Array.from(pcm, v => v / 32768));
    if (radio.next < ctx.currentTime + 0.02) radio.next = ctx.currentTime + 0.3;
    if (radio.next > ctx.currentTime + 1) return;   // fell behind: jump to live
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(radio.next);
    radio.next += buf.duration;
  };
}

function stopRadio() {
  if (!radio) return;
  clearInterval(radio.timer);
  closeSocket();
  radio.ctx.close();
  radio = null;
  radioUI(false);
}
