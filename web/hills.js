// The opening scene: four hills, each moving with a real recording. Silence one, or all four, and the page says what that means.
(() => {
  const V = [
    { id: "koel", name: "Asian koel", x: .76, y: 540, s: 1.3, fill: "#8E88C9", crest: "#D9D5FF" },
    { id: "junglefowl", name: "Grey junglefowl", x: .25, y: 640, s: 4.1, fill: "#6B66B0", crest: "#C9C4FF" },
    { id: "laughingthrush", name: "Nilgiri laughingthrush", x: .64, y: 750, s: 7.7, fill: "#494A8C", crest: "#B9B5F2" },
    { id: "whistlingthrush", name: "Malabar whistling thrush", x: .36, y: 855, s: 2.2, fill: "#2C3166", crest: "#A9A5EE" }];
  const LOOP = 14, H = 1080, still = matchMedia("(prefers-reduced-motion: reduce)").matches, on = V.map(() => true), life = V.map(() => 1); let loud = null, ac = null, gains = [], t0 = 0, sound = false;
  V.forEach(v => v.home = v.x); const narrow = W => W < 760, treeline = W => narrow(W) ? 896 : 968, yOf = (v, W) => narrow(W) ? 545 + (v.y - 540) * .8 : v.y;   // a phone needs more ground for the text
  const land = (x, s) => Math.sin(x / 310 + s) * 46 + Math.sin(x / 143 + s * 2.7) * 20 + Math.sin(x / 71 + s * 5.1) * 7;
  const teeth = (x, s) => .35 + .65 * Math.abs(Math.sin(x / 13 + s) * Math.sin(x / 31 + s * 3) + .35 * Math.sin(x / 7.3 + s));
  const level = (id, t) => { if (!loud || still) return 0; const k = (((t % LOOP) + LOOP) % LOOP) * 30, e = loud[id], i = Math.floor(k), a = e[i] || 0, b = e[(i + 1) % e.length] || 0; return a + (b - a) * (k - i) };
  const crest = (v, x, W, t, a) => { const far = Math.abs(x - v.x * W), w = Math.min(330, W * .26); return yOf(v, W) - (land(x, v.s) + level(v.id, t - far / 1500) * Math.exp(-far * far / (2 * w * w)) * teeth(x, v.s) * 150) * a };
  const trace = (g, W, f) => { g.beginPath(); for (let x = -10; x <= W + 15; x += 5) x < 0 ? g.moveTo(x, f(x)) : g.lineTo(x, f(x)) };
  function fit(c) { const r = c.getBoundingClientRect(), q = Math.min(devicePixelRatio || 1, 1.75); c.width = Math.round(r.width * q); c.height = Math.round(r.height * q); return { k: c.height / H, W: r.width / r.height * H } }
  function scene(c, { k, W }, t, dawn, lives, ghosts) {
    const g = c.getContext("2d"); g.setTransform(k, 0, 0, k, 0, 0); g.fillStyle = "#141933"; g.fillRect(0, 0, W, H);
    g.globalAlpha = .22 + .78 * dawn; let s = g.createLinearGradient(0, 0, 0, H); [["#232858", 0], ["#4B479A", .32], ["#9A7FC4", .48], ["#E5A58F", .6], ["#F7CFA4", .7]].forEach(([a, b]) => s.addColorStop(b, a)); g.fillStyle = s; g.fillRect(0, 0, W, H);
    const sx = W * .53, sy = 640 - dawn * 215; g.globalAlpha = dawn; s = g.createRadialGradient(sx, sy, 40, sx, sy, 520); [[0, .62], [.12, .46], [.28, .25], [.48, .1], [.72, .025], [1, 0]].forEach(([p, a]) => s.addColorStop(p, `rgba(255,205,165,${a})`)); g.fillStyle = s; g.fillRect(sx - 520, sy - 520, 1040, 1040); g.fillStyle = "#FFE9CC"; g.beginPath(); g.arc(sx, sy, 70, 0, 7); g.fill();
    g.globalAlpha = .65; g.fillStyle = "#B9A3D6"; trace(g, W, x => 492 - Math.sin(x / 210 + 1) * 34 - Math.sin(x / 87) * 12); g.lineTo(W, H); g.lineTo(0, H); g.fill(); g.globalAlpha = 1;
    V.forEach((v, i) => { const a = lives[i], l = level(v.id, t) * a, f = x => crest(v, x, W, t, a);
      trace(g, W, f); g.lineTo(W + 15, H); g.lineTo(-10, H); g.fillStyle = v.fill; g.fill(); trace(g, W, f); g.lineWidth = 2 + l * 4; g.strokeStyle = v.crest; g.globalAlpha = (.35 + .65 * Math.min(1, l)) * a; g.stroke();
      if (a < .99) { g.globalAlpha = 1 - a; g.strokeStyle = "#F0A277"; g.lineWidth = 3.5; g.stroke(); if (ghosts) { g.setLineDash([3, 13]); g.lineCap = "round"; trace(g, W, x => yOf(v, W) - land(x, v.s)); g.stroke(); g.setLineDash([]); g.lineCap = "butt" } }
      g.globalAlpha = .33 * dawn + .06; const my = yOf(v, W); s = g.createLinearGradient(0, my + 20, 0, my + 150); s.addColorStop(0, "rgba(247,207,164,0)"); s.addColorStop(.55, "rgba(243,201,208,.5)"); s.addColorStop(1, "rgba(243,201,208,0)"); g.fillStyle = s; g.fillRect(0, my + 20, W, 130); g.globalAlpha = 1 });
    g.fillStyle = "#141933"; g.beginPath(); g.moveTo(0, H); for (let i = 0; i * 15 <= W + 15; i++) g.lineTo(i * 15, treeline(W) - Math.abs(Math.sin(i * 1.7) * 16 + Math.sin(i * .61) * 26) - Math.sin(i / 19) * 16); g.lineTo(W + 15, H); g.fill();
  }
  const top = $("#hills"), foot = $("#hillsEnd"), box = $("#voices"); let A = fit(top), B = fit(foot), shown = true, start = performance.now(), last = start;
  box.innerHTML = V.map((v, i) => `<button class="voice" aria-pressed="true" data-i="${i}"><i></i>${v.name}</button>`).join("");
  // Each name sits where its own hill shows the most ground, near the place it was given.
  const place = () => { const px = top.clientHeight / H; [...box.children].forEach((b, i) => { const v = V[i], w = (b.offsetWidth / 2 + 14) / px, half = b.offsetHeight / 2 / px, line = (j, x) => j < 4 ? yOf(V[j], A.W) - land(x, V[j].s) : treeline(A.W) - 26; let best = null;
    for (let x = w; x <= A.W - w; x += 10) { const pts = [x - w * .8, x, x + w * .8], hi = Math.max(...pts.map(p => line(i, p))), lo = Math.min(...pts.map(p => line(i + 1, p))), room = Math.min(lo - hi, half * 2 + 26), cost = -room * 3 + Math.abs(x - v.home * A.W) * .12; if (!best || cost < best.cost) best = { cost, x, y: (hi + Math.min(lo, hi + half * 2 + 60)) / 2 } }
    best ??= { x: v.home * A.W, y: yOf(v, A.W) + 30 }; v.x = best.x / A.W; b.style.left = best.x * px + "px"; b.style.top = best.y * px + "px" }) };
  function say() {
    const off = V.filter((_, i) => !on[i]).map(v => v.name), n = off.length; let a, b;
    if (!n) [a, b] = ["All four answer.", "The sensor is working. Tap a hill to silence it."];
    else if (n < 4) [a, b] = [n === 1 ? `The ${off[0]} is silent.` : `${["", "", "Two", "Three"][n]} are silent.`, n === 3 ? "One voice still answers, so the sensor hears something. That is weak proof that the others have left." : `${n === 1 ? "Three" : "Two"} others still answer, so the sensor works. ${n === 1 ? "The animal has probably left." : "The two have probably left."}`];
    else [a, b] = ["Nobody answers.", "The sensor has probably failed. This silence says nothing about the animals."];
    $("#sayHead").textContent = a; $("#sayBody").textContent = b; top.classList.toggle("dead", n === 4); $("#wake").hidden = !n;
  }
  const flip = (i, to = !on[i]) => { on[i] = to; box.children[i].setAttribute("aria-pressed", to); if (gains[i]) gains[i].gain.setTargetAtTime(to ? .7 : 0, ac.currentTime, .06); say(); if (still) requestAnimationFrame(frame) };
  box.onclick = e => { const b = e.target.closest("button"); if (b) flip(+b.dataset.i) }; $("#wake").onclick = () => V.forEach((_, i) => flip(i, true));
  const under = e => { const r = top.getBoundingClientRect(), x = (e.clientX - r.left) / r.height * H, y = (e.clientY - r.top) / r.height * H; if (y > treeline(A.W) - 20) return -1; for (let i = 3; i >= 0; i--) if (y > crest(V[i], x, A.W, 0, life[i])) return i; return -1 };
  top.onpointermove = e => { const i = under(e); top.style.cursor = i < 0 ? "" : "pointer"; [...box.children].forEach((b, j) => b.classList.toggle("near", i === j)) }; top.onpointerleave = () => [...box.children].forEach(b => b.classList.remove("near")); top.onclick = e => { const i = under(e); if (i >= 0) flip(i) };
  $("#listen").onclick = async () => { const b = $("#listen"); try {
    if (!ac) { ac = new AudioContext(); const buf = await Promise.all(V.map(v => fetch(`/web/voices/${v.id}.ogg`).then(r => r.arrayBuffer()).then(x => ac.decodeAudioData(x)))); const at = ac.currentTime + .08, from = clock() % LOOP; t0 = at - from; buf.forEach((x, i) => { const s = ac.createBufferSource(), g = ac.createGain(); s.buffer = x; s.loop = true; s.loopEnd = LOOP; g.gain.value = on[i] ? .7 : 0; s.connect(g).connect(ac.destination); s.start(at, from); gains[i] = g }); sound = true }
    else { sound = !sound; await (sound ? ac.resume() : ac.suspend()) } b.setAttribute("aria-pressed", sound); b.textContent = sound ? "Turn the sound off" : "Hear the hills" } catch { b.textContent = "Sound is not available here"; b.disabled = true } };
  const clock = () => ac && t0 ? ac.currentTime - t0 : (performance.now() - start) / 1000;
  function frame(now) { const d = Math.min(.1, (now - last) / 1000); last = now; life.forEach((a, i) => life[i] = still ? +on[i] : a + (on[i] - a) * (1 - Math.exp(-d * 5.5))); const p = still ? 1 : Math.min(1, (now - start) / 2600); scene(top, A, clock(), 1 - Math.pow(1 - p, 3), life); if (!still && shown && !document.hidden) requestAnimationFrame(frame); else running = false }
  let running = true; const go = () => { if (!running) { running = true; last = performance.now(); requestAnimationFrame(frame) } };
  new IntersectionObserver(([e]) => { shown = e.isIntersecting; document.body.classList.toggle("onhills", e.intersectionRatio > .12); if (shown) go(); else if (sound) $("#listen").click() }, { threshold: [0, .12, .2] }).observe($("#dawn"));
  const end = () => scene(foot, B, 0, .12, [1, 1, 0, 1], true); addEventListener("resize", () => { A = fit(top); B = fit(foot); place(); end(); go() }); document.addEventListener("visibilitychange", go);
  document.fonts.ready.then(place); say(); place(); end(); requestAnimationFrame(frame); fetch("/web/voices/loudness.json").then(r => r.json()).then(d => loud = d).catch(() => { });
  const links = [...document.querySelectorAll(".mast nav a")], io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => { const me = a.hash === "#" + e.target.id; me ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current") }) }), { rootMargin: "-45% 0px -50%" }); links.forEach(a => { const s = $(a.hash); if (s) io.observe(s) });
})();
