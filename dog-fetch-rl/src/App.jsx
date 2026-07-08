import { useState, useRef, useCallback, useEffect } from "react";

const GRID = 10;
const CELL = 40;
const SIZE = GRID * CELL;
const ACTIONS = ["up", "down", "left", "right", "pickup", "drop"];
const ACTION_DELTAS = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0], pickup: [0, 0], drop: [0, 0] };
const LEARNING_RATE = 0.15;
const DISCOUNT = 0.95;
const EPISODES = 300;
const MAX_STEPS = 120;

function stateKey(s) {
  return `${s.dogX},${s.dogY},${s.stickX},${s.stickY},${s.hasStick ? 1 : 0}`;
}

function getQ(Q, key, action) { return Q[key]?.[action] ?? 0; }

function bestAction(Q, key) {
  let best = ACTIONS[0], bestVal = -Infinity;
  for (const a of ACTIONS) { const v = getQ(Q, key, a); if (v > bestVal) { bestVal = v; best = a; } }
  return best;
}

function step(state, action, ownerX, ownerY) {
  let { dogX, dogY, stickX, stickY, hasStick } = state;
  let reward = -0.5, done = false;
  if (action === "pickup") {
    if (!hasStick && dogX === stickX && dogY === stickY) { hasStick = true; reward = 15; } else { reward = -2; }
  } else if (action === "drop") {
    if (hasStick && dogX === ownerX && dogY === ownerY) { hasStick = false; stickX = ownerX; stickY = ownerY; reward = 50; done = true; }
    else if (hasStick) { hasStick = false; stickX = dogX; stickY = dogY; reward = -10; }
    else { reward = -2; }
  } else {
    const [dx, dy] = ACTION_DELTAS[action];
    const nx = Math.max(0, Math.min(GRID - 1, dogX + dx)), ny = Math.max(0, Math.min(GRID - 1, dogY + dy));
    const targetX = hasStick ? ownerX : stickX, targetY = hasStick ? ownerY : stickY;
    reward += (Math.abs(state.dogX - targetX) + Math.abs(state.dogY - targetY) - Math.abs(nx - targetX) - Math.abs(ny - targetY)) * 1.5;
    dogX = nx; dogY = ny;
    if (hasStick) { stickX = nx; stickY = ny; }
  }
  return { next: { dogX, dogY, stickX, stickY, hasStick }, reward, done };
}

function runTraining(ownerX, ownerY) {
  const Q = {}, episodes = [], rewardHistory = [];
  for (let ep = 0; ep < EPISODES; ep++) {
    let state = { dogX: Math.floor(Math.random()*GRID), dogY: Math.floor(Math.random()*GRID),
      stickX: Math.floor(Math.random()*GRID), stickY: Math.floor(Math.random()*GRID), hasStick: false };
    const epsilon = Math.max(0.05, 1 - ep / (EPISODES * 0.6));
    const frames = [{ ...state }];
    let totalReward = 0;
    for (let s = 0; s < MAX_STEPS; s++) {
      const key = stateKey(state);
      const action = Math.random() < epsilon ? ACTIONS[Math.floor(Math.random() * ACTIONS.length)] : bestAction(Q, key);
      const { next, reward, done } = step(state, action, ownerX, ownerY);
      totalReward += reward;
      const nextKey = stateKey(next), oldVal = getQ(Q, key, action);
      const bestNext = Math.max(...ACTIONS.map(a => getQ(Q, nextKey, a)));
      if (!Q[key]) Q[key] = {};
      Q[key][action] = oldVal + LEARNING_RATE * (reward + DISCOUNT * bestNext - oldVal);
      state = next; frames.push({ ...state, action, reward: reward.toFixed(1) });
      if (done) break;
    }
    rewardHistory.push(totalReward);
    if (ep < 5 || ep % 20 === 0 || ep === EPISODES - 1)
      episodes.push({ ep, frames, totalReward: totalReward.toFixed(1), epsilon: epsilon.toFixed(2) });
  }
  return { episodes, rewardHistory, Q };
}

// ── GIF Encoder (pure JS, browser-only, no dependencies) ──────
function createGif(width, height, frames, delay) {
  const buf = [];
  const w = (b) => buf.push(b);
  const wStr = (s) => { for (let i = 0; i < s.length; i++) buf.push(s.charCodeAt(i)); };
  const colorMap = new Map(), palette = [];
  for (const fr of frames) {
    const d = fr.data;
    for (let i = 0; i < d.length; i += 4) {
      const k = (d[i] << 16) | (d[i+1] << 8) | d[i+2];
      if (!colorMap.has(k) && palette.length < 256) { colorMap.set(k, palette.length); palette.push([d[i], d[i+1], d[i+2]]); }
    }
  }
  let palSize = 2;
  while (palSize < palette.length) palSize *= 2;
  while (palette.length < palSize) palette.push([0, 0, 0]);
  const palBits = Math.log2(palSize) - 1;
  wStr("GIF89a");
  w(width & 0xff); w((width >> 8) & 0xff); w(height & 0xff); w((height >> 8) & 0xff);
  w(0x80 | (palBits & 7)); w(0); w(0);
  for (const [r, g, b] of palette) { w(r); w(g); w(b); }
  w(0x21); w(0xff); w(11); wStr("NETSCAPE2.0"); w(3); w(1); w(0); w(0); w(0);
  for (const fr of frames) {
    w(0x21); w(0xf9); w(4); w(0);
    const d2 = Math.round(delay / 10); w(d2 & 0xff); w((d2 >> 8) & 0xff); w(0); w(0);
    w(0x2c); w(0); w(0); w(0); w(0);
    w(width & 0xff); w((width >> 8) & 0xff); w(height & 0xff); w((height >> 8) & 0xff); w(0);
    const minCode = Math.max(2, palBits + 1);
    const pixels = [];
    for (let i = 0; i < fr.data.length; i += 4) {
      const k = (fr.data[i] << 16) | (fr.data[i+1] << 8) | fr.data[i+2];
      pixels.push(colorMap.get(k) ?? 0);
    }
    const lzw = lzwEncode(pixels, minCode);
    w(minCode);
    let pos = 0;
    while (pos < lzw.length) { const ch = Math.min(255, lzw.length - pos); w(ch); for (let i = 0; i < ch; i++) w(lzw[pos++]); }
    w(0);
  }
  w(0x3b);
  return new Uint8Array(buf);
}

function lzwEncode(pixels, minCodeSize) {
  const clearCode = 1 << minCodeSize, eoiCode = clearCode + 1;
  let codeSize = minCodeSize + 1, nextCode = eoiCode + 1;
  const table = new Map(), output = [];
  let curByte = 0, curBits = 0;
  const emit = (code) => { curByte |= (code << curBits); curBits += codeSize; while (curBits >= 8) { output.push(curByte & 0xff); curByte >>= 8; curBits -= 8; } };
  const reset = () => { table.clear(); for (let i = 0; i < clearCode; i++) table.set(String(i), i); nextCode = eoiCode + 1; codeSize = minCodeSize + 1; };
  emit(clearCode); reset();
  if (!pixels.length) { emit(eoiCode); if (curBits > 0) output.push(curByte & 0xff); return output; }
  let cur = String(pixels[0]);
  for (let i = 1; i < pixels.length; i++) {
    const next = cur + "," + pixels[i];
    if (table.has(next)) { cur = next; } else {
      emit(table.get(cur));
      if (nextCode < 4096) { table.set(next, nextCode++); if (nextCode > (1 << codeSize) && codeSize < 12) codeSize++; }
      else { emit(clearCode); reset(); }
      cur = String(pixels[i]);
    }
  }
  emit(table.get(cur)); emit(eoiCode);
  if (curBits > 0) output.push(curByte & 0xff);
  return output;
}

function quantize(data) {
  const out = new Uint8ClampedArray(data.length);
  for (let i = 0; i < data.length; i += 4) {
    out[i] = Math.round(data[i]/16)*16; out[i+1] = Math.round(data[i+1]/16)*16;
    out[i+2] = Math.round(data[i+2]/16)*16; out[i+3] = 255;
  }
  return out;
}

const TREES = [[0,0],[9,0],[0,9],[9,9],[4,0],[5,9]];

function drawFrame(ctx, frame, ownerX, ownerY, w, h) {
  const cell = w / GRID;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let x = 0; x < GRID; x++) for (let y = 0; y < GRID; y++) {
    ctx.fillStyle = (x+y)%2===0 ? "#4a7c4a" : "#437143";
    ctx.fillRect(x*cell, y*cell, cell, cell);
  }
  ctx.font = `${cell*0.55}px serif`;
  for (const [tx,ty] of TREES) ctx.fillText("\u{1F333}", tx*cell+cell/2, ty*cell+cell/2);
  ctx.font = `${cell*0.6}px serif`;
  ctx.fillText("\u{1F9D1}", ownerX*cell+cell/2, ownerY*cell+cell/2);
  if (!frame.hasStick) {
    ctx.font = `${cell*0.45}px serif`;
    ctx.fillText("\u{1F9B4}", frame.stickX*cell+cell/2, frame.stickY*cell+cell/2);
  }
  ctx.font = `${cell*0.6}px serif`;
  ctx.fillText(frame.hasStick ? "\u{1F415}" : "\u{1F436}", frame.dogX*cell+cell/2, frame.dogY*cell+cell/2);
  ctx.fillStyle = "#000000bb"; ctx.fillRect(0, h-22, w, 22);
  ctx.fillStyle = "#00d4aa"; ctx.font = "bold 13px sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
  ctx.fillText(frame.hasStick ? "Carrying stick to owner!" : "Looking for stick...", 6, h-5);
}

function exportGif(episode, ownerX, ownerY) {
  const gw = SIZE, gh = SIZE;
  const canvas = document.createElement("canvas"); canvas.width = gw; canvas.height = gh;
  const ctx = canvas.getContext("2d");
  const maxFrames = 60, frameStep = Math.max(1, Math.floor(episode.frames.length / maxFrames));
  const sampled = episode.frames.filter((_, i) => i % frameStep === 0 || i === episode.frames.length - 1);
  const gifFrames = sampled.map(f => {
    ctx.clearRect(0, 0, gw, gh); drawFrame(ctx, f, ownerX, ownerY, gw, gh);
    return { data: quantize(ctx.getImageData(0, 0, gw, gh).data) };
  });
  const gifData = createGif(gw, gh, gifFrames, 120);
  const blob = new Blob([gifData], { type: "image/gif" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `episode_${episode.ep}.gif`; a.click(); URL.revokeObjectURL(a.href);
}

// ── UI ─────────────────────────────────────────────────────────
function ParkCanvas({ frame, ownerX, ownerY }) {
  return (
    <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`}
      style={{ borderRadius: 10, border: "2px solid #3a5a3a", background: "#4a7c4a" }}>
      {Array.from({ length: GRID }).map((_, x) =>
        Array.from({ length: GRID }).map((_, y) => (
          <rect key={`${x}-${y}`} x={x*CELL} y={y*CELL} width={CELL} height={CELL}
            fill={(x+y)%2===0 ? "#4a7c4a" : "#437143"} />
        ))
      )}
      {[[0,0],[9,0],[0,9],[9,9],[4,0],[5,9]].map(([tx,ty],i) => (
        <text key={`t${i}`} x={tx*CELL+CELL/2} y={ty*CELL+CELL/2+6} textAnchor="middle" fontSize="22">🌳</text>
      ))}
      <text x={ownerX*CELL+CELL/2} y={ownerY*CELL+CELL/2+6} textAnchor="middle" fontSize="24">🧑</text>
      {!frame.hasStick && <text x={frame.stickX*CELL+CELL/2} y={frame.stickY*CELL+CELL/2+5} textAnchor="middle" fontSize="18">🦴</text>}
      <text x={frame.dogX*CELL+CELL/2} y={frame.dogY*CELL+CELL/2+6} textAnchor="middle" fontSize="24">
        {frame.hasStick ? "🐕" : "🐶"}
      </text>
    </svg>
  );
}

function RewardChart({ data }) {
  if (!data.length) return null;
  const w = 360, h = 120, pad = 30;
  const min = Math.min(...data), max = Math.max(...data), range = max - min || 1;
  const pts = data.map((v, i) => `${pad+(i/(data.length-1))*(w-pad*2)},${h-pad-((v-min)/range)*(h-pad*2)}`).join(" ");
  const wnd = 15;
  const avg = data.map((_, i) => { const sl = data.slice(Math.max(0,i-wnd),i+1); return sl.reduce((a,b)=>a+b,0)/sl.length; });
  const avgPts = avg.map((v, i) => `${pad+(i/(data.length-1))*(w-pad*2)},${h-pad-((v-min)/range)*(h-pad*2)}`).join(" ");
  return (
    <svg width={w} height={h} style={{ background: "#1a1a2e", borderRadius: 8 }}>
      <polyline points={pts} fill="none" stroke="#555" strokeWidth="1" />
      <polyline points={avgPts} fill="none" stroke="#00d4aa" strokeWidth="2" />
      <text x={pad} y={14} fill="#aaa" fontSize="11">Reward per Episode</text>
    </svg>
  );
}

export default function App() {
  const [result, setResult] = useState(null);
  const [playing, setPlaying] = useState(false);
  const [epIdx, setEpIdx] = useState(0);
  const [frameIdx, setFrameIdx] = useState(0);
  const [speed, setSpeed] = useState(80);
  const [exporting, setExporting] = useState(null);
  const timerRef = useRef(null);
  const ownerX = 5, ownerY = 5;

  const train = useCallback(() => {
    setPlaying(false); clearInterval(timerRef.current);
    setResult(runTraining(ownerX, ownerY)); setEpIdx(0); setFrameIdx(0);
  }, []);

  useEffect(() => { train(); }, [train]);

  const play = () => {
    if (!result) return; setPlaying(true); clearInterval(timerRef.current);
    timerRef.current = setInterval(() => {
      setFrameIdx(prev => {
        const ep = result.episodes[epIdx]; if (!ep) return prev;
        if (prev < ep.frames.length - 1) return prev + 1;
        setEpIdx(ei => {
          if (ei < result.episodes.length - 1) { setFrameIdx(0); return ei + 1; }
          setPlaying(false); clearInterval(timerRef.current); return ei;
        });
        return prev;
      });
    }, speed);
  };

  const pause = () => { setPlaying(false); clearInterval(timerRef.current); };
  useEffect(() => () => clearInterval(timerRef.current), []);
  useEffect(() => { if (playing) { pause(); play(); } }, [speed]);

  const handleExport = (which) => {
    if (!result) return;
    const ep = which === "first" ? result.episodes[0] : result.episodes[result.episodes.length - 1];
    setExporting(which);
    setTimeout(() => { exportGif(ep, ownerX, ownerY); setExporting(null); }, 50);
  };

  const ep = result?.episodes[epIdx];
  const frame = ep?.frames[frameIdx] ?? { dogX:0, dogY:0, stickX:3, stickY:3, hasStick:false };

  return (
    <div style={{ fontFamily: "'Segoe UI', system-ui, sans-serif", background: "#0f0f1a", color: "#e0e0e0",
      minHeight: "100vh", display: "flex", flexDirection: "column", alignItems: "center", padding: "24px 12px", gap: 16 }}>
      <h1 style={{ margin: 0, fontSize: 22, color: "#00d4aa" }}>🐶 Q-Learning: Fetch!</h1>
      <p style={{ margin: 0, fontSize: 13, color: "#888", maxWidth: 450, textAlign: "center" }}>
        A dog learns to fetch via Q-learning. Export GIFs of the first (random) and last (trained) episodes.
      </p>
      <div style={{ display: "flex", gap: 20, flexWrap: "wrap", justifyContent: "center", alignItems: "flex-start" }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 10, alignItems: "center" }}>
          <ParkCanvas frame={frame} ownerX={ownerX} ownerY={ownerY} />
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", justifyContent: "center" }}>
            <button onClick={train} style={btn("#335")}>🔄 Retrain</button>
            {!playing ? <button onClick={play} style={btn("#253")}>▶ Play</button>
              : <button onClick={pause} style={btn("#532")}>⏸ Pause</button>}
            <label style={{ fontSize: 12, color: "#aaa" }}>Speed
              <input type="range" min={20} max={200} value={200-speed+20}
                onChange={e => setSpeed(220 - +e.target.value)} style={{ width: 70, verticalAlign: "middle", marginLeft: 4 }} />
            </label>
          </div>
          <div style={{ display: "flex", gap: 8, justifyContent: "center" }}>
            <button onClick={() => handleExport("first")} disabled={!result||!!exporting}
              style={{ ...btn("#553"), opacity: exporting ? 0.5 : 1 }}>
              {exporting==="first" ? "⏳ Encoding..." : "📥 GIF: First Episode"}
            </button>
            <button onClick={() => handleExport("last")} disabled={!result||!!exporting}
              style={{ ...btn("#355"), opacity: exporting ? 0.5 : 1 }}>
              {exporting==="last" ? "⏳ Encoding..." : "📥 GIF: Last Episode"}
            </button>
          </div>
          {result && (
            <div style={{ display: "flex", gap: 4, flexWrap: "wrap", justifyContent: "center" }}>
              {result.episodes.map((e, i) => (
                <button key={i} onClick={() => { pause(); setEpIdx(i); setFrameIdx(0); }}
                  style={{ ...btn(i===epIdx ? "#00d4aa" : "#333"), color: i===epIdx ? "#000" : "#ccc", fontSize: 10, padding: "3px 7px" }}>
                  Ep {e.ep}
                </button>
              ))}
            </div>
          )}
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 12, minWidth: 200 }}>
          {ep && (
            <div style={panel}>
              <div style={{ fontSize: 13, fontWeight: 700, color: "#00d4aa", marginBottom: 6 }}>Episode {ep.ep}</div>
              <div style={row}>ε: <b>{ep.epsilon}</b></div>
              <div style={row}>Steps: <b>{frameIdx}/{ep.frames.length-1}</b></div>
              <div style={row}>Reward: <b>{ep.totalReward}</b></div>
              <div style={row}>Has stick: <b>{frame.hasStick ? "✅" : "❌"}</b></div>
              {frame.action && <div style={row}>Action: <b>{frame.action}</b></div>}
            </div>
          )}
          {result && (
            <div style={panel}>
              <div style={{ fontSize: 13, fontWeight: 700, color: "#00d4aa", marginBottom: 6 }}>Training Curve</div>
              <RewardChart data={result.rewardHistory} />
              <div style={{ fontSize: 10, color: "#777", marginTop: 4 }}>Q-table: {Object.keys(result.Q).length.toLocaleString()} states</div>
            </div>
          )}
          <div style={{ ...panel, fontSize: 11, color: "#999", lineHeight: 1.6 }}>
            <b style={{ color: "#ccc" }}>GIF Export</b><br />
            GIFs use the same emoji as the live view: 🐶🐕🧑🦴🌳
          </div>
        </div>
      </div>
    </div>
  );
}

const btn = (bg) => ({ background: bg, color: "#e0e0e0", border: "none", borderRadius: 6, padding: "6px 14px", cursor: "pointer", fontSize: 13, fontWeight: 600 });
const panel = { background: "#1a1a2e", borderRadius: 10, padding: 14, border: "1px solid #2a2a3e" };
const row = { fontSize: 12, marginBottom: 3, color: "#bbb" };
