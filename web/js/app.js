/* ==========================================================================
   EntroLing · lógica de la página
   Implementa en el navegador el mismo cálculo que el paquete Python:
   preprocesamiento → entropía cruzada con cada modelo → arg min.
   Los modelos (conteos de n-gramas) se generan con `python entrenar.py`.
   ========================================================================== */
"use strict";

const ALFABETO = "abcdefghijklmnopqrstuvwxyz ";
const M = ALFABETO.length; // 27
// Paleta azul (#F3F8FD #D0E1F2 #9FC0E3 #6E9ECC) + dos azules oscuros derivados para texto y contraste
const PALETA = ["#F3F8FD", "#D0E1F2", "#9FC0E3", "#6E9ECC", "#2F5A86", "#142536"];
const C = { fondo: "#FFFFFF", suave: "#9FC0E3", acento: "#6E9ECC", medio: "#4B6A88", profundo: "#2F5A86", tinta: "#142536", claro: "#F3F8FD" };
const SERIES = ["#142536", "#2F5A86", "#6E9ECC", "#4B6A88", "#9FC0E3"];
const GUIONES = ["", "6 3", "2 3", "8 3 2 3", "1 2"];

const estado = {
  modo: "idioma",
  datos: {},          // json cargados
  modelos: {},        // {idioma: {...}, autor: {...}} preparados
  fuentesTipo: "idiomas",
  fuenteSel: null,
  expTipo: "idioma",
};

/* ------------------------------------------------------------------ utilidades */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = (x, d = 3) => (x == null || !isFinite(x)) ? "—" :
  x.toLocaleString("es-CO", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => fmt(x * 100, d) + " %";
const simbolo = (c) => (c === " " ? "␣" : c);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function cargarJSON(nombre) {
  if (!estado.datos[nombre]) {
    const r = await fetch(`data/${nombre}.json`);
    if (!r.ok) throw new Error(`No se pudo cargar data/${nombre}.json (${r.status})`);
    estado.datos[nombre] = await r.json();
  }
  return estado.datos[nombre];
}

/* ------------------------------------------------------------------ preprocesamiento (Etapa 2) */
const TRANSLIT = { "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ð": "d", "þ": "th", "ł": "l", "ı": "i" };

function preprocesar(texto) {
  let t = texto.toLowerCase().replace(/[ßæœøđðþłı]/g, (c) => TRANSLIT[c]);
  t = t.normalize("NFD").replace(/\p{M}/gu, "");
  t = t.replace(/[^a-z]+/g, " ").replace(/ +/g, " ").trim();
  return t;
}

/* ------------------------------------------------------------------ modelo de n-gramas (Etapa 3) */
class Modelo {
  constructor(d) {
    this.nombre = d.nombre;
    this.alpha = d.alpha;
    this.ordenMax = d.orden_max;
    this.ngr = d.ngramas.map((o) => new Map(Object.entries(o)));
    // c(s) = Σ_x c(sx)
    this.ctx = this.ngr.map((mapa) => {
      const c = new Map();
      for (const [g, n] of mapa) { const s = g.slice(0, -1); c.set(s, (c.get(s) || 0) + n); }
      return c;
    });
  }
  prob(contexto, x) {
    const k = contexto.length;
    const num = (this.ngr[k].get(contexto + x) || 0) + this.alpha;
    const den = (this.ctx[k].get(contexto) || 0) + this.alpha * M;
    return num / den;
  }
  /** Ecuación (2.15) / Algoritmo 1 */
  entropiaCruzada(texto, k) {
    const n = texto.length;
    k = Math.min(k, this.ordenMax, Math.max(n - 1, 0));
    let bits = 0;
    for (let i = k; i < n; i++) bits -= Math.log2(this.prob(texto.slice(i - k, i), texto[i]));
    return bits / (n - k);
  }
  /** Información propia de cada letra (con contexto de hasta k símbolos) */
  infoPorLetra(texto, k) {
    const out = new Array(texto.length);
    for (let i = 0; i < texto.length; i++) {
      const kk = Math.min(i, k, this.ordenMax);
      out[i] = -Math.log2(this.prob(texto.slice(i - kk, i), texto[i]));
    }
    return out;
  }
}

async function modelos(tipo) {
  if (!estado.modelos[tipo]) {
    const d = await cargarJSON(tipo === "idioma" ? "modelos_idioma" : "modelos_autor");
    estado.modelos[tipo] = Object.fromEntries(Object.entries(d).map(([k, v]) => [k, new Modelo(v)]));
  }
  return estado.modelos[tipo];
}

function entropiaEmpirica(texto) {
  const c = {};
  for (const ch of texto) c[ch] = (c[ch] || 0) + 1;
  let h = 0;
  for (const v of Object.values(c)) { const p = v / texto.length; h -= p * Math.log2(p); }
  return h;
}

/* ------------------------------------------------------------------ clasificador (Etapa 4) */
async function clasificar(textoBruto, tipo, k) {
  const x = preprocesar(textoBruto);
  if (!x) throw new Error("El texto no contiene letras del alfabeto latino.");
  const mods = await modelos(tipo);
  const h = Object.fromEntries(Object.entries(mods).map(([c, m]) => [c, m.entropiaCruzada(x, k)]));
  const ranking = Object.entries(h).sort((a, b) => a[1] - b[1]);
  const n = x.length - Math.min(k, x.length - 1);
  // P(L|x) ∝ 2^{-n·H}  (priors uniformes)
  const logs = ranking.map(([c, v]) => [c, -n * v * Math.LN2]);
  const mx = Math.max(...logs.map((l) => l[1]));
  const z = logs.reduce((s, l) => s + Math.exp(l[1] - mx), 0);
  const posterior = Object.fromEntries(logs.map(([c, v]) => [c, Math.exp(v - mx) / z]));
  return { x, h, ranking, ganador: ranking[0][0], margen: ranking.length > 1 ? ranking[1][1] - ranking[0][1] : Infinity, posterior, modelos: mods };
}

function nombreClase(tipo, clave) {
  const f = estado.datos.fuentes;
  if (tipo === "idioma" || tipo === "idiomas") return f.idiomas[clave]?.nombre || clave;
  return clave;
}

/* ------------------------------------------------------------------ tooltip */
const tip = () => $("#tooltip");
function mostrarTip(ev, html) {
  const t = tip(); t.innerHTML = html; t.classList.add("visible");
  const x = Math.min(ev.clientX + 14, window.innerWidth - t.offsetWidth - 8);
  t.style.left = x + "px"; t.style.top = (ev.clientY + 16) + "px";
}
function ocultarTip() { tip().classList.remove("visible"); }
function conTooltip(raiz) {
  raiz.addEventListener("mousemove", (ev) => {
    const el = ev.target.closest("[data-tip]");
    if (el) mostrarTip(ev, el.getAttribute("data-tip")); else ocultarTip();
  });
  raiz.addEventListener("mouseleave", ocultarTip);
}

/* ------------------------------------------------------------------ escala de color */
function hex2rgb(h) { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
const PAL_RGB = PALETA.map(hex2rgb);
function colorEscala(t) {
  t = Math.max(0, Math.min(1, t));
  const p = t * (PAL_RGB.length - 1), i = Math.min(Math.floor(p), PAL_RGB.length - 2), f = p - i;
  const a = PAL_RGB[i], b = PAL_RGB[i + 1];
  return `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * f)).join(",")})`;
}
const textoSobre = (t) => (t > 0.55 ? C.claro : C.tinta);

/* ------------------------------------------------------------------ gráficos SVG */
const NS = "http://www.w3.org/2000/svg";
function svg(w, h) {
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  s.setAttribute("role", "img");
  return s;
}
function el(tag, attrs = {}, padre) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (padre) padre.appendChild(e);
  return e;
}
function txt(padre, x, y, s, attrs = {}) { const t = el("text", { x, y, ...attrs }, padre); t.textContent = s; return t; }
function niceMax(v) { if (v <= 0) return 1; const p = 10 ** Math.floor(Math.log10(v)); const m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; }

/** Barras horizontales. items: [{etiqueta, valor, destacado, tip}] */
function barrasH(cont, items, { formato = (v) => fmt(v, 3), max } = {}) {
  const W = 860, fila = 38, izq = 130, der = 70, H = items.length * fila + 26;
  const s = svg(W, H), vmax = max ?? niceMax(Math.max(...items.map((i) => i.valor)));
  const ancho = W - izq - der;
  for (let g = 0; g <= 5; g++) {
    const x = izq + (ancho * g) / 5;
    el("line", { x1: x, x2: x, y1: 4, y2: H - 22, class: "rejilla-linea" }, s);
    txt(s, x, H - 6, fmt((vmax * g) / 5, 1), { "text-anchor": "middle" });
  }
  items.forEach((it, i) => {
    const y = 6 + i * fila, w = Math.max(2, (it.valor / vmax) * ancho);
    txt(s, izq - 10, y + 18, it.etiqueta, { "text-anchor": "end", class: it.destacado ? "etq-fuerte" : "" });
    el("rect", { x: izq, y: y + 4, width: w, height: fila - 12, rx: 2, fill: it.destacado ? C.profundo : C.suave, class: "barra", "data-tip": esc(it.tip ?? `${it.etiqueta}: ${formato(it.valor)}`) }, s);
    txt(s, izq + w + 8, y + 18, formato(it.valor), { class: it.destacado ? "etq-fuerte" : "" });
  });
  cont.replaceChildren(s); conTooltip(cont);
}

/** Barras verticales (histograma). */
function barrasV(cont, etiquetas, valores, { formato = (v) => pct(v, 2) } = {}) {
  const W = 860, H = 240, izq = 38, abajo = 26, arriba = 8;
  const s = svg(W, H), vmax = niceMax(Math.max(...valores));
  const ancho = (W - izq - 6) / valores.length, alto = H - abajo - arriba;
  for (let g = 0; g <= 4; g++) {
    const y = arriba + alto - (alto * g) / 4;
    el("line", { x1: izq, x2: W, y1: y, y2: y, class: "rejilla-linea" }, s);
    txt(s, izq - 6, y + 4, fmt((vmax * g * 100) / 4, 0), { "text-anchor": "end" });
  }
  valores.forEach((v, i) => {
    const h = (v / vmax) * alto, x = izq + i * ancho;
    el("rect", { x: x + 2, y: arriba + alto - h, width: ancho - 4, height: h, rx: 1, fill: C.acento, class: "barra", "data-tip": `${simbolo(etiquetas[i])}: ${formato(v)} · I = ${fmt(-Math.log2(v), 2)} bits` }, s);
    txt(s, x + ancho / 2, H - 8, simbolo(etiquetas[i]), { "text-anchor": "middle" });
  });
  txt(s, 2, 10, "%");
  cont.replaceChildren(s); conTooltip(cont);
}

/** Líneas con eje x categórico. series: [{nombre, valores}] */
function lineas(cont, etiquetasX, series, { ymin = 0, ymax, divisiones = 5, formatoY = (v) => fmt(v, 1), etiquetaX = "", formatoTip = (v) => fmt(v, 3) } = {}) {
  const W = 860, H = 300, izq = 44, der = 14, arriba = 10, abajo = 40;
  const s = svg(W, H), todos = series.flatMap((se) => se.valores.filter((v) => v != null));
  ymax = ymax ?? niceMax(Math.max(...todos));
  const ancho = W - izq - der, alto = H - arriba - abajo;
  const X = (i) => izq + (etiquetasX.length === 1 ? ancho / 2 : (ancho * i) / (etiquetasX.length - 1));
  const Y = (v) => arriba + alto - ((v - ymin) / (ymax - ymin)) * alto;
  for (let g = 0; g <= divisiones; g++) {
    const v = ymin + ((ymax - ymin) * g) / divisiones;
    el("line", { x1: izq, x2: W - der, y1: Y(v), y2: Y(v), class: "rejilla-linea" }, s);
    txt(s, izq - 8, Y(v) + 4, formatoY(v), { "text-anchor": "end" });
  }
  etiquetasX.forEach((e, i) => txt(s, X(i), H - abajo + 18, e, { "text-anchor": "middle" }));
  if (etiquetaX) txt(s, izq + ancho / 2, H - 4, etiquetaX, { "text-anchor": "middle" });
  series.forEach((se, j) => {
    const color = se.color || SERIES[j % SERIES.length];
    const pts = se.valores.map((v, i) => (v == null ? null : [X(i), Y(v)])).filter(Boolean);
    el("polyline", { points: pts.map((p) => p.join(",")).join(" "), fill: "none", stroke: color, "stroke-width": 2.2, "stroke-dasharray": se.guion ?? GUIONES[j % GUIONES.length], "stroke-linejoin": "round" }, s);
    se.valores.forEach((v, i) => {
      if (v == null) return;
      el("circle", { cx: X(i), cy: Y(v), r: 4.5, fill: C.fondo, stroke: color, "stroke-width": 2, class: "barra", "data-tip": esc(`${se.nombre} · ${etiquetasX[i]}: ${formatoTip(v)}`) }, s);
    });
  });
  const ley = document.createElement("div"); ley.className = "leyenda";
  ley.innerHTML = series.map((se, j) => `<span><svg viewBox="0 0 26 8"><line x1="1" y1="4" x2="25" y2="4" stroke="${se.color || SERIES[j % SERIES.length]}" stroke-width="2.4" stroke-dasharray="${se.guion ?? GUIONES[j % GUIONES.length]}"/></svg>${esc(se.nombre)}</span>`).join("");
  cont.replaceChildren(s, ley); conTooltip(cont);
}

/** Mapa de calor. */
function mapaCalor(cont, matriz, filas, columnas, { formato = (v) => fmt(v, 3), max, min = 0, mostrarValores = true, tamCelda, tipFn, log = false } = {}) {
  const nF = filas.length, nC = columnas.length;
  const izq = Math.max(...filas.map((f) => f.length)) * 7.5 + 16, arriba = mostrarValores ? 30 : 22;
  const cel = tamCelda ?? Math.min(64, (860 - izq) / nC);
  const W = izq + cel * nC + 4, H = arriba + cel * nF + 4;
  const s = svg(W, H);
  s.style.maxWidth = `${Math.round(W * 1.3)}px`; s.style.margin = "0 auto";
  const valores = matriz.flat().filter((v) => v != null && isFinite(v));
  const vmax = max ?? Math.max(...valores);
  const tr = (v) => (log ? Math.log10(Math.max(v, 1e-6)) : v);
  const a = tr(log ? Math.max(min, 1e-4) : min), b = tr(vmax);
  columnas.forEach((c, j) => txt(s, izq + j * cel + cel / 2, arriba - 9, c, { "text-anchor": "middle", style: `font-size:${Math.min(12, cel * .55)}px` }));
  filas.forEach((f, i) => {
    txt(s, izq - 8, arriba + i * cel + cel / 2 + 4, f, { "text-anchor": "end", style: `font-size:${Math.min(12, cel * .55)}px` });
    columnas.forEach((c, j) => {
      const v = matriz[i][j], t = v == null ? 0 : (tr(v) - a) / (b - a || 1);
      el("rect", { x: izq + j * cel + 1, y: arriba + i * cel + 1, width: cel - 2, height: cel - 2, rx: 2, fill: colorEscala(t), class: "celda", "data-tip": esc(tipFn ? tipFn(i, j, v) : `${f} → ${c}: ${formato(v)}`) }, s);
      if (mostrarValores) txt(s, izq + j * cel + cel / 2, arriba + i * cel + cel / 2 + 4, formato(v), { "text-anchor": "middle", style: `fill:${textoSobre(t)};font-size:${Math.min(13, cel * .26)}px` });
    });
  });
  cont.replaceChildren(s); conTooltip(cont);
}

/** Árbol de Huffman a partir de la tabla de códigos. */
function arbolHuffman(cont, codigo, probs) {
  const raiz = { hijos: {} };
  for (const [s, c] of Object.entries(codigo)) {
    let n = raiz;
    for (const b of c) n = n.hijos[b] ??= { hijos: {} };
    n.simbolo = s;
  }
  let hoja = 0, prof = 0;
  (function ubicar(n, d) {
    n.d = d; prof = Math.max(prof, d);
    const hs = ["0", "1"].map((b) => n.hijos[b]).filter(Boolean);
    if (!hs.length) { n.x = hoja++; return; }
    hs.forEach((h) => ubicar(h, d + 1));
    n.x = hs.reduce((s, h) => s + h.x, 0) / hs.length;
  })(raiz, 0);
  const dx = 30, dy = 44, W = hoja * dx + 20, H = prof * dy + 50;
  const s = svg(W, H); s.setAttribute("width", W); s.setAttribute("height", H);
  const P = (n) => [10 + n.x * dx + dx / 2, 16 + n.d * dy];
  (function dibujar(n) {
    const [x, y] = P(n);
    for (const b of ["0", "1"]) {
      const h = n.hijos[b]; if (!h) continue;
      const [x2, y2] = P(h);
      el("line", { x1: x, y1: y, x2, y2, stroke: C.suave, "stroke-width": 1.4 }, s);
      txt(s, (x + x2) / 2 + (b === "0" ? -7 : 4), (y + y2) / 2 - 2, b, { style: `fill:${C.acento};font-size:10px` });
      dibujar(h);
    }
    if (n.simbolo != null) {
      el("circle", { cx: x, cy: y, r: 11, fill: C.profundo, "data-tip": esc(`${simbolo(n.simbolo)} · p = ${fmt(probs[n.simbolo], 4)} · código ${codigo[n.simbolo]}`) }, s);
      txt(s, x, y + 4, simbolo(n.simbolo), { "text-anchor": "middle", style: `fill:${C.claro};font-weight:600` });
    } else el("circle", { cx: x, cy: y, r: 4, fill: C.acento }, s);
  })(raiz);
  cont.replaceChildren(s); conTooltip(cont);
}

/* ================================================================== CLASIFICAR */
function actualizarContador() {
  const n = preprocesar($("#entrada").value).length;
  $("#contador").textContent = `${n.toLocaleString("es-CO")} caracteres útiles`;
}

function pintarEjemplos() {
  const ej = estado.datos.ejemplos[estado.modo];
  $("#lista-ejemplos").innerHTML = ej.map((e, i) =>
    `<button class="chip" data-i="${i}" title="${esc(e.titulo)} — ${esc(e.autor)}">${esc(estado.modo === "idioma" ? nombreClase("idioma", e.idioma) : e.autor)} · <i>${esc(e.titulo)}</i></button>`).join("");
}

async function analizar() {
  const texto = $("#entrada").value;
  const k = +$("#orden").value;
  const tipo = estado.modo;
  const res = $("#resultado");
  res.hidden = false;
  if (!preprocesar(texto)) {
    res.innerHTML = `<div class="vacio"><div class="vacio__icono">∅</div><p>Escribe o pega un texto con letras para analizarlo.</p></div>`;
    $("#detalle").hidden = true; return;
  }
  res.innerHTML = `<div class="vacio"><div class="spinner" style="margin:0 auto 1rem"></div><p>Calculando…</p></div>`;
  await new Promise((r) => setTimeout(r, 20));
  let r;
  try { r = await clasificar(texto, tipo, k); } catch (e) { res.innerHTML = `<div class="vacio"><p>${esc(e.message)}</p></div>`; return; }

  const fuentes = estado.datos.fuentes[tipo === "idioma" ? "idiomas" : "autores"];
  const n = r.x.length;
  const avisos = [];
  if (tipo === "idioma" && n < 50) avisos.push("Texto corto: con menos de ~50 letras la decisión es menos confiable.");
  if (tipo === "autor" && n < 1000) avisos.push("Para atribuir autoría se recomiendan más de 1 000 letras: las diferencias de estilo entre autores de un mismo idioma son muy pequeñas.");
  if (tipo === "autor") {
    const li = await clasificar(texto, "idioma", 2);
    if (li.ganador !== "es") avisos.push(`El texto parece estar en ${nombreClase("idioma", li.ganador).toLowerCase()}; los modelos de autoría son de autores en español.`);
  }

  const nom = nombreClase(tipo, r.ganador);
  res.innerHTML = `
    <div class="res-etiqueta">${tipo === "idioma" ? "Idioma estimado" : "Autor más probable"}</div>
    <div class="res-ganador">${esc(nom)}</div>
    <div class="res-metricas">
      <div class="metrica"><span>Ĥ(x; M) ganador</span><strong>${fmt(r.h[r.ganador])} b/s</strong></div>
      <div class="metrica"><span>Margen sobre el 2.º</span><strong>${fmt(r.margen)} b/s</strong></div>
      <div class="metrica"><span>Letras analizadas (n)</span><strong>${n.toLocaleString("es-CO")}</strong></div>
      <div class="metrica"><span>Entropía empírica del texto</span><strong>${fmt(entropiaEmpirica(r.x))} b/s</strong></div>
    </div>
    <div class="posterior">
      <div class="res-etiqueta" style="margin-top:.4rem">Probabilidad a posteriori · P ∝ 2<sup>−n·Ĥ</sup></div>
      ${r.ranking.map(([c]) => `<div class="posterior__fila ${c === r.ganador ? "gana" : ""}"><span>${esc(nombreClase(tipo, c))}</span><div class="posterior__barra"><i style="width:${(r.posterior[c] * 100).toFixed(2)}%"></i></div><span>${r.posterior[c] > 0.999 ? "≈100 %" : pct(r.posterior[c], 1)}</span></div>`).join("")}
    </div>
    ${avisos.map((a) => `<div class="aviso">${esc(a)}</div>`).join("")}`;

  // Gráfico de entropías cruzadas
  barrasH($("#grafico-entropias"), r.ranking.map(([c, v]) => ({
    etiqueta: nombreClase(tipo, c), valor: v, destacado: c === r.ganador,
    tip: `${nombreClase(tipo, c)}: ${fmt(v)} bits/símbolo (+${fmt(v - r.h[r.ganador])} sobre el ganador)`,
  })), { max: Math.ceil(Math.max(...Object.values(r.h)) + 0.5) });

  // Huffman práctico
  const huff = Object.entries(fuentes).map(([c, f]) => {
    let bits = 0; for (const ch of r.x) bits += f.huffman.codigo[ch].length;
    return [c, bits];
  }).sort((a, b) => a[1] - b[1]);
  $("#titulo-huffman").textContent = `Bits al codificar con el Huffman de cada ${tipo === "idioma" ? "idioma" : "autor"}`;
  barrasH($("#grafico-huffman"), huff.map(([c, b], i) => ({
    etiqueta: nombreClase(tipo, c), valor: b / n, destacado: i === 0,
    tip: `${nombreClase(tipo, c)}: ${b.toLocaleString("es-CO")} bits en total (${fmt(b / n)} bits/letra)`,
  })), { max: 5 });

  // Texto coloreado por información propia
  const MAXC = 4000, frag = r.x.slice(0, MAXC);
  const info = r.modelos[r.ganador].infoPorLetra(frag, k);
  $("#texto-coloreado").innerHTML = [...frag].map((c, i) => {
    const t = Math.min(info[i] / 10, 1);
    return `<span style="background:${colorEscala(t)};color:${textoSobre(t)}" data-tip="'${simbolo(c)}' · I = ${fmt(info[i], 2)} bits">${c === " " ? "&nbsp;" : c}</span>`;
  }).join("") + (r.x.length > MAXC ? `<span class="tenue"> … (${(r.x.length - MAXC).toLocaleString("es-CO")} letras más)</span>` : "");
  conTooltip($("#texto-coloreado"));
  $("#detalle").hidden = false;
}

function initClasificar() {
  $$(".seg[data-modo]").forEach((b) => b.addEventListener("click", () => {
    estado.modo = b.dataset.modo;
    $$(".seg[data-modo]").forEach((x) => { x.classList.toggle("activo", x === b); x.setAttribute("aria-checked", x === b); });
    $("#entrada").placeholder = estado.modo === "idioma"
      ? "Pega aquí un texto en español, inglés, portugués, francés o alemán…"
      : "Pega aquí un texto en español (idealmente de más de 1 000 letras)…";
    // La autoría necesita modelos con más memoria (ver Experimentos)
    $("#orden").value = estado.modo === "autor" ? "3" : "2";
    pintarEjemplos();
    if (preprocesar($("#entrada").value)) analizar();
  }));
  $("#entrada").addEventListener("input", actualizarContador);
  $("#entrada").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analizar(); });
  $("#analizar").addEventListener("click", analizar);
  $("#orden").addEventListener("change", () => { if (preprocesar($("#entrada").value)) analizar(); });
  $("#limpiar").addEventListener("click", () => {
    $("#entrada").value = ""; actualizarContador(); $("#detalle").hidden = true; $("#resultado").hidden = true;
    $("#resultado").innerHTML = `<div class="vacio"><div class="vacio__icono">∑</div><p>El resultado aparecerá aquí.</p></div>`;
  });
  $("#archivo").addEventListener("change", (e) => {
    const f = e.target.files[0]; if (!f) return;
    const lector = new FileReader();
    lector.onload = () => { $("#entrada").value = lector.result; actualizarContador(); analizar(); };
    lector.readAsText(f, "utf-8");
    e.target.value = "";
  });
  $("#lista-ejemplos").addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    $("#entrada").value = estado.datos.ejemplos[estado.modo][+b.dataset.i].texto;
    actualizarContador(); analizar();
  });
  pintarEjemplos();
}

/* ================================================================== FUENTES */
function initFuentes() {
  $$("#fuentes-tipo .seg").forEach((b) => b.addEventListener("click", () => {
    estado.fuentesTipo = b.dataset.tipo; estado.fuenteSel = null;
    $$("#fuentes-tipo .seg").forEach((x) => x.classList.toggle("activo", x === b));
    pintarFuentes();
  }));
  $("#fuente-sel").addEventListener("change", (e) => { estado.fuenteSel = e.target.value; pintarFuentes(); });
  pintarFuentes();
}

function pintarFuentes() {
  const F = estado.datos.fuentes, tipo = estado.fuentesTipo, fuentes = F[tipo];
  const claves = Object.keys(fuentes);
  if (!estado.fuenteSel || !fuentes[estado.fuenteSel]) estado.fuenteSel = claves[0];
  const sel = estado.fuenteSel, fs = fuentes[sel];
  $("#fuente-sel").innerHTML = claves.map((c) => `<option value="${esc(c)}" ${c === sel ? "selected" : ""}>${esc(nombreClase(tipo, c))}</option>`).join("");
  ["hist", "bi", "huff"].forEach((id) => { $(`#nombre-fuente-${id}`).textContent = nombreClase(tipo, sel); });

  // Tabla de entropías
  const K = F.orden_max;
  $("#tabla-entropias").innerHTML = `<thead><tr><th>${tipo === "idiomas" ? "Idioma" : "Autor"}</th><th>Caracteres</th><th>H₀</th>${Array.from({ length: K + 1 }, (_, k) => `<th>F${k}</th>`).join("")}<th>R (F${K})</th><th>I(X<sub>n−1</sub>;X<sub>n</sub>)</th><th>Huffman L̄</th><th>η</th></tr></thead>
    <tbody>${claves.map((c) => {
      const m = fuentes[c].medidas, h = fuentes[c].huffman;
      return `<tr class="${c === sel ? "sel" : ""}"><td>${esc(nombreClase(tipo, c))}</td><td>${m.n_caracteres.toLocaleString("es-CO")}</td><td>${fmt(m.H0)}</td>${m.F.map((v) => `<td>${fmt(v)}</td>`).join("")}<td>${pct(m.redundancia[K])}</td><td>${fmt(m.info_mutua)}</td><td>${fmt(h.L)}</td><td>${pct(h.eficiencia)}</td></tr>`;
    }).join("")}</tbody>`;

  // F_k por orden
  lineas($("#grafico-fk"), ["H₀", ...Array.from({ length: K + 1 }, (_, k) => `F${k}`)],
    claves.map((c) => ({ nombre: nombreClase(tipo, c), valores: [F.H0, ...fuentes[c].medidas.F] })),
    { ymin: 2, ymax: 5, divisiones: 6, formatoY: (v) => fmt(v, 1), etiquetaX: "orden de la aproximación", formatoTip: (v) => fmt(v) + " bits" });

  // Histograma
  barrasV($("#grafico-hist"), [...F.alfabeto], fs.unigramas);

  // KL
  const kl = F[tipo === "idiomas" ? "kl_idiomas" : "kl_autores"];
  const nombres = kl.nombres.map((c) => nombreClase(tipo, c));
  mapaCalor($("#grafico-kl"), kl.D, nombres, nombres.map((n) => n.length > 9 ? n.slice(0, 8) + "." : n), {
    formato: (v) => fmt(v, tipo === "idiomas" ? 3 : 4),
    tipFn: (i, j, v) => `D(${nombres[i]} ‖ ${nombres[j]}) = ${fmt(v, 4)} bits`,
  });

  // Bigramas
  const etq = [...F.alfabeto].map(simbolo);
  mapaCalor($("#grafico-bigramas"), fs.bigramas, etq, etq, {
    mostrarValores: false, log: true, min: 0.001, max: 1, tamCelda: 19,
    tipFn: (i, j, v) => `p(${etq[j]} | ${etq[i]}) = ${fmt(v, 4)}`,
  });

  // Huffman
  const h = fs.huffman, probs = Object.fromEntries([...F.alfabeto].map((a, i) => [a, fs.unigramas[i]]));
  $("#huffman-resumen").innerHTML = `
    <div class="metrica"><span>Entropía H(X)</span><strong>${fmt(h.H)} bits</strong></div>
    <div class="metrica"><span>Longitud media L̄</span><strong>${fmt(h.L)} bits</strong></div>
    <div class="metrica"><span>Eficiencia η = H / L̄</span><strong>${pct(h.eficiencia, 2)}</strong></div>
    <div class="metrica"><span>¿H ≤ L̄ &lt; H + 1?</span><strong>${h.H <= h.L && h.L < h.H + 1 ? "Sí ✓" : "No"}</strong></div>`;
  const orden = [...F.alfabeto].sort((a, b) => probs[b] - probs[a]);
  $("#tabla-huffman").innerHTML = `<thead><tr><th>Símbolo</th><th>p(x)</th><th>I(x)</th><th>Código</th></tr></thead><tbody>${orden.map((a) =>
    `<tr><td>${simbolo(a)}</td><td>${fmt(probs[a], 4)}</td><td>${fmt(-Math.log2(probs[a]), 2)}</td><td class="codigo-bits">${h.codigo[a]}</td></tr>`).join("")}</tbody>`;
  arbolHuffman($("#arbol-huffman"), h.codigo, probs);
}

/* ================================================================== EXPERIMENTOS */
function initExperimentos() {
  $$("#exp-tipo .seg").forEach((b) => b.addEventListener("click", () => {
    estado.expTipo = b.dataset.tipo;
    $$("#exp-tipo .seg").forEach((x) => x.classList.toggle("activo", x === b));
    pintarExperimentos(true);
  }));
  $("#conf-n").addEventListener("change", () => pintarConfusion());
  $("#conf-k").addEventListener("change", () => pintarConfusion());
  pintarExperimentos(true);
}

function pintarExperimentos(reiniciar) {
  const E = estado.datos.experimentos[estado.expTipo];
  const L = E.longitudes, K = E.ordenes;
  const valor = (n, k, campo) => E.resultados.find((r) => r.n === n && r.k === k)[campo];
  const series = K.map((k) => ({ nombre: `k = ${k}`, valores: L.map((n) => valor(n, k, "exactitud") * 100) }));
  if (E.huffman && E.huffman.length) series.push({ nombre: "Huffman (práctico)", valores: E.huffman.map((h) => h.exactitud * 100), color: "#9FC0E3", guion: "1 3" });
  const ymin = Math.floor(Math.min(...series.flatMap((s) => s.valores)) / 10) * 10;
  lineas($("#grafico-exactitud"), L.map(String), series, { ymin, ymax: 100, divisiones: Math.max(1, (100 - ymin) / 10), formatoY: (v) => fmt(v, 0) + "%", etiquetaX: "longitud del texto n [caracteres]", formatoTip: (v) => fmt(v, 1) + " %" });
  lineas($("#grafico-margen"), L.map(String), K.map((k) => ({ nombre: `k = ${k}`, valores: L.map((n) => valor(n, k, "margen_promedio")) })),
    { formatoY: (v) => fmt(v, 2), etiquetaX: "longitud del texto n [caracteres]", formatoTip: (v) => fmt(v) + " bits/símbolo" });

  $("#tabla-exactitud").innerHTML = `<thead><tr><th>Orden</th>${L.map((n) => `<th>n = ${n}</th>`).join("")}</tr></thead><tbody>${K.map((k) =>
    `<tr><td>k = ${k}</td>${L.map((n) => `<td>${fmt(valor(n, k, "exactitud") * 100, 1)}</td>`).join("")}</tr>`).join("")}${E.huffman && E.huffman.length ? `<tr><td>Huffman</td>${E.huffman.map((h) => `<td>${fmt(h.exactitud * 100, 1)}</td>`).join("")}</tr>` : ""}</tbody>`;
  $("#nota-exp").textContent = `${E.por_clase} fragmentos por ${estado.expTipo === "idioma" ? "idioma" : "autor"} y por longitud, tomados al azar de las obras de prueba. Suavizado aditivo α = ${estado.datos.fuentes.alpha.toLocaleString("es-CO")}.`;

  if (reiniciar) {
    $("#conf-n").innerHTML = L.map((n) => `<option value="${n}">${n}</option>`).join("");
    $("#conf-k").innerHTML = K.map((k) => `<option value="${k}">${k}</option>`).join("");
    $("#conf-n").value = estado.expTipo === "idioma" ? 20 : 500;
    $("#conf-k").value = 2;
  }
  pintarConfusion();
}

function pintarConfusion() {
  const tipo = estado.expTipo, E = estado.datos.experimentos[tipo];
  const n = +$("#conf-n").value, k = +$("#conf-k").value;
  const r = E.resultados.find((x) => x.n === n && x.k === k);
  const nombres = E.clases.map((c) => nombreClase(tipo, c));
  const corto = nombres.map((s) => s.length > 9 ? s.slice(0, 8) + "." : s);
  const filasPct = r.confusion.map((fila) => { const s = fila.reduce((a, b) => a + b, 0); return fila.map((v) => v / s); });
  mapaCalor($("#grafico-confusion"), filasPct, nombres, corto, {
    formato: (v) => fmt(v * 100, 0) + "%", max: 1,
    tipFn: (i, j, v) => `Verdadero ${nombres[i]} → predicho ${nombres[j]}: ${r.confusion[i][j]} (${fmt(v * 100, 1)} %)`,
  });
}

/* ================================================================== NAVEGACIÓN E INICIO */
let temporizadorPestana;
function irA(tab) {
  if (!document.getElementById(tab)) tab = "clasificar";
  $$(".pestana").forEach((p) => p.classList.toggle("activa", p.dataset.tab === tab));
  if (location.hash !== "#" + tab) history.replaceState(null, "", "#" + tab);
  // Cambio seco: se oculta la sección actual y la nueva aparece tras una pausa mínima
  clearTimeout(temporizadorPestana);
  $$(".seccion").forEach((s) => s.classList.remove("activa"));
  window.scrollTo(0, 0);
  temporizadorPestana = setTimeout(() => {
    $$(".seccion").forEach((s) => s.classList.toggle("activa", s.id === tab));
  }, 70);
  if (window.matchMedia("(max-width: 900px)").matches) document.body.classList.remove("menu-abierto");
}

function initMenu() {
  const boton = $("#menu");
  boton.addEventListener("click", () => {
    const movil = window.matchMedia("(max-width: 900px)").matches;
    document.body.classList.toggle(movil ? "menu-abierto" : "menu-mini");
    boton.setAttribute("aria-expanded", movil ? document.body.classList.contains("menu-abierto") : !document.body.classList.contains("menu-mini"));
  });
}

async function iniciar() {
  try {
    await Promise.all(["fuentes", "experimentos", "ejemplos"].map(cargarJSON));
    await modelos("idioma");
    modelos("autor"); // se carga en segundo plano
  } catch (e) {
    $("#cargando").innerHTML = `<p style="max-width:420px;text-align:center">No se pudieron cargar los datos del modelo.<br><span class="tenue">${esc(e.message)}. Si abriste el archivo directamente, sirve la carpeta con un servidor local (ver README).</span></p>`;
    return;
  }
  $$("[data-tab]").forEach((b) => b.addEventListener("click", (e) => { e.preventDefault(); irA(b.dataset.tab); }));
  window.addEventListener("hashchange", () => irA(location.hash.slice(1)));
  initMenu();
  initClasificar();
  initFuentes();
  initExperimentos();
  irA(location.hash.slice(1) || "clasificar");
  $("#cargando").classList.add("oculto");
}

document.addEventListener("DOMContentLoaded", iniciar);
