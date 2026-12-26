/* Pantalla sencilla del estudio: personaje, armaduras, aldeanos, animación y guardados.
   Maneja el motor de siempre a través de window.__motor; lo demás queda en «Versión completa». */
(function () {
  'use strict';
  const FOTOS = 'sencillo/fotos/', GRADOS = ['D', 'C', 'B', 'A', 'SR'], CLASES = [['pesada', 'Pesada'], ['ligera', 'Ligera'], ['mago', 'Mago']];
  const raiz = document.documentElement, $ = (id) => document.getElementById(id), sencilla = () => raiz.classList.contains('sencillo');
  const el = (tag, attrs, ...hijos) => {
    const n = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => { if (k === 'clase') n.className = v; else if (k === 'alPulsar') n.addEventListener('click', v); else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? '' : v); });
    hijos.flat().forEach(h => { if (h !== null && h !== undefined) n.append(h); }); return n;
  };
  const el1 = (l) => l[Math.floor(Math.random() * l.length)], entre = (a, b) => a + Math.random() * (b - a), azar = (p) => Math.random() < p;

  // Tonos de pelo [nombre, raíz, punta, reflejo]
  const PELOS = {
    negro: ['Negro', '#08080c', '#1b1c26', '#4a5164'], castano: ['Castaño', '#24140b', '#5a3620', '#a06a3c'], moreno: ['Moreno', '#120b07', '#38200f', '#8a5a2e'], miel: ['Miel', '#6b4a26', '#c99a55', '#f3d79a'],
    rubio: ['Rubio', '#c98d48', '#ffdc96', '#fff2cf'], cobre: ['Cobrizo', '#4a1508', '#a83c16', '#ee8a45'], caoba: ['Caoba', '#2d0f0b', '#6b2418', '#b85a3a'], gris: ['Gris', '#5b5e66', '#a7abb4', '#e4e6ea'],
    plata: ['Plata', '#8d8f96', '#e4e6ea', '#ffffff'], hielo: ['Hielo', '#6f7688', '#dfe6f2', '#ffffff'], vino: ['Vino', '#2d161b', '#8c1d40', '#ff4d79'], bosque: ['Verde bosque', '#0c1f14', '#2f6b46', '#8fd0a0']
  };
  const PIELES = [['#f2d0be', 'Muy clara'], ['#ecc0a2', 'Clara'], ['#e0ad8c', 'Rosada'], ['#d79f7c', 'Tostada'], ['#c4926c', 'Oliva'], ['#a87450', 'Canela'], ['#7d4f35', 'Morena'], ['#6b412c', 'Oscura'], ['#4d2e20', 'Muy oscura'], ['#77824a', 'Orco'], ['#6d6484', 'Elfo oscuro']];
  const OJOS = [['#3a2214', 'Castaño oscuro'], ['#6b4423', 'Castaño'], ['#b5761f', 'Ámbar'], ['#7a8a3a', 'Avellana'], ['#3f9a63', 'Verde'], ['#4a7fae', 'Azul'], ['#7f9fd6', 'Azul claro'], ['#8a93a0', 'Gris'], ['#8d3be6', 'Violeta'], ['#b3261e', 'Rojo']];
  // Orígenes: pieles, ojos, pelos y rasgos que van juntos
  const ORIGENES = [
    { p: 4, piel: ['#f2d0be', '#ecc0a2', '#e0ad8c', '#dfa283'], ojos: ['#4a7fae', '#3f9a63', '#6b4423', '#8a93a0', '#7a8a3a'], pelo: ['miel', 'rubio', 'cobre', 'castano', 'caoba', 'negro'], f: {} },
    { p: 3, piel: ['#d79f7c', '#c4926c', '#bd8560', '#dba088'], ojos: ['#3a2214', '#6b4423', '#b5761f', '#7a8a3a'], pelo: ['moreno', 'castano', 'negro', 'caoba'], f: {} },
    { p: 2, piel: ['#dcae8a', '#e8b79c', '#d6a27c'], ojos: ['#2c1a10', '#3a2214'], pelo: ['negro', 'negro', 'moreno', 'castano'], f: { asia: [.7, .95] } },
    { p: 2, piel: ['#6b412c', '#4d2e20', '#7d4f35', '#5a3726'], ojos: ['#3a1f10', '#5a3214', '#6b4423'], pelo: ['negro', 'negro', 'moreno'], cortes: true, f: { africa: [.7, 1], nariz_ancha: [.15, .35], labio_sup: [.3, .45], labio_inf: [.3, .45] } }
  ];
  const CORTES_M = ['p_larga', 'p_ondas', 'p_bob', 'p_coleta', 'p_mono', 'p_rizos', 'p_corto', 'p_trenza', 'p_revuelto'], CORTES_H = ['p_corto', 'p_revuelto', 'p_raya', 'p_mono', 'p_trenza', 'p_rizos', 'melena_leon', 'p_halcon', 'p_ondas'], CORTES_AFRO = ['p_afro', 'p_corto', 'p_rizos', 'p_trenza', 'p_mono'];

  window.iniciarSencillo = function (M) {
    const app = $('s-app'), S = M.STATE; if (!app) return;
    const E = { pestana: 'personaje', persona: null, conjunto: null, azar: { quien: '', clase: '', grado: '', piezas: '', color: '', fijo: {} }, plegado: false };
    const nombreConjunto = (cp) => cp.name.replace(/^★\s*|^\d+\.\s*|\s*\((Blender|Lineage II)\)\s*/g, '').trim();
    const CONJUNTOS = M.CHARACTER_PRESETS.filter(cp => cp.grado).map(cp => ({ cp, id: `${cp.grado}_${cp.clase}${cp.serie ? '_' + cp.serie : ''}`, serie: cp.serie || 1, nombre: nombreConjunto(cp), grado: cp.grado, clase: cp.clase }));
    const EQUIPOS = M.CHARACTER_PRESETS.filter(cp => cp.enemigo).map(cp => ({ cp, id: 'e_' + cp.enemigo, nombre: nombreConjunto(cp) }));      // lo que visten los enemigos
    const aldeanos = () => S.fit.villagerOutfit;

    /* ---------------- Acciones ---------------- */
    // El peinado que trae un conjunto no cambia el del personaje: aquí manda quien lo crea
    function vestirConjunto(c, sinPintar) {
      const par = (window.__tarjetasConjunto || []).find(q => q[1] === c.cp); if (!par) return;
      const f = c.cp.fit || {}, p = f.peinado; if (p) delete f.peinado;
      try { par[0].click(); } finally { if (p) f.peinado = p; }
      E.conjunto = c.id; if (window.syncVillagerUI) window.syncVillagerUI(); if (sinPintar) return; armaNueva(); pintar();
    }
    /* Partes que se pueden cambiar sueltas: qué ajustes y qué huecos del equipo trae cada una */
    const PARTES = [
      ['casco', 'Casco', ['blenderHelmet'], ['helmet']], ['peto', 'Peto', ['blenderTorso', 'gemColor'], ['torso', 'underlayer']], ['hombreras', 'Hombreras', ['blenderShoulders', 'halfArmPauldron', 'shoulderUserScale'], ['shoulders']],
      ['guantes', 'Guantes', ['blenderGloves'], ['gloves']], ['cintura', 'Cintura', ['blenderBelt', 'blenderTassets', 'beltDrop'], ['belt', 'tassets']], ['piernas', 'Piernas', ['blenderCuisses', 'blenderKnees', 'blenderBoots'], ['cuisses', 'knees', 'boots']],
      ['arma', 'Arma', ['blenderWeapon', 'blenderShield', 'blenderBow', 'blenderQuiver', 'dosArmas'], ['weapon', 'shield']]
    ];
    const MEZCLABLES = CONJUNTOS.filter(c => c.cp.fit.blenderBoots);      // los conjuntos hechos por piezas
    const copia = (v) => (v && typeof v === 'object' ? JSON.parse(JSON.stringify(v)) : v);
    function ponerParte(parte, c) {                // c = null: sin esa parte
      const [, , ajustes, huecos] = PARTES.find(p => p[0] === parte), f = c ? c.cp.fit : {};
      ajustes.forEach(k => { if (k in f) S.fit[k] = copia(f[k]); else if (k in M.FIT_DEFAULTS) S.fit[k] = copia(M.FIT_DEFAULTS[k]); else delete S.fit[k]; }); huecos.forEach(h => { if (c && h === 'shield' && !(h in c.cp.gear)) delete S.equipment[h]; else S.equipment[h] = c ? c.cp.gear[h] || 0 : 0; });   // sin dato de escudo, el arma trae el suyo
      if (parte === 'arma' && !c) ['weapon', 'shield'].forEach(h => { S.equipment[h] = 0; });
      if (c && parte === 'peto') { Object.assign(S, c.cp.colors || {}); S.glowColor = c.cp.glow; }
    }
    // El tinte cubre toda la ropa puesta; la malla interior sale del conjunto del peto
    function ponerTinte(t) { S.fit.tinte = t || null; const c = CONJUNTOS.find(q => q.id === origen().peto); if (c && c.cp.colors) S.clothColor = M.tenirHex(c.cp.colors.clothColor, t); }
    // De qué conjunto viene cada parte puesta
    const origen = () => { const o = {}; if (aldeanos() || !S.fit.paintedLook) return o; PARTES.forEach(([p, , aj]) => { const v = aj.filter(k => /^blender/.test(k)), puesto = v.some(k => S.fit[k]); const c = puesto && MEZCLABLES.find(q => v.every(k => ((q.cp.fit[k] || {}).idx) === ((S.fit[k] || {}).idx))); o[p] = c ? c.id : null; }); return o; };
    // Parejas de conjuntos cuyos colores casan solos; las demás se unifican con un tinte
    const CASAN = { pesada: ['D_C', 'C_B', 'B_SR', 'D_SR', 'C_A', 'C2_B2', 'C2_A2', 'B2_A2', 'D_D2', 'A2_SR'], ligera: ['D_C', 'B_A', 'A_SR', 'D_D2', 'C2_A2', 'B2_SR'], mago: ['B_A', 'A_SR', 'B_SR', 'C2_A2', 'A_A2', 'B_A2'] };
    function vestirMezcla(base, color) {
      const g = (c) => GRADOS.indexOf(c.grado), otros = MEZCLABLES.filter(c => c.clase === base.clase && c !== base && Math.abs(g(c) - g(base)) <= (base.clase === 'pesada' ? 2 : 1)), otro = el1(otros);
      vestirConjunto(base, true); if (!otro) return;
      const tiene = (p) => PARTES.find(q => q[0] === p)[2].some(k => /^blender/.test(k) && otro.cp.fit[k]), partes = PARTES.map(p => p[0]).filter(tiene).sort(() => Math.random() - .5), n = 2 + Math.floor(Math.random() * 2);
      partes.slice(0, n).forEach(p => ponerParte(p, otro));
      const n1 = base.grado + (base.serie > 1 ? base.serie : ''), n2 = otro.grado + (otro.serie > 1 ? otro.serie : ''), casan = CASAN[base.clase].some(p => p === `${n1}_${n2}` || p === `${n2}_${n1}`); if (!casan && !color) color = el1(Object.keys(M.TINTES)); if (color) ponerTinte(color);
      M.updateWardrobePieces(); armaNueva();
    }
    function limpiarRopa() { const v = JSON.parse(JSON.stringify(M.FIT_DEFAULTS)); Object.keys(S.fit).forEach(k => { if (!(k in v) && k !== 'blenderHuesos') delete S.fit[k]; }); Object.assign(S.fit, v); S.fit.paintedLook = false; S.fit.villagerOutfit = null; Object.keys(S.equipment).forEach(k => { S.equipment[k] = 0; }); E.conjunto = null; }
    function desvestir() { limpiarRopa(); M.updateWardrobePieces(); if (window.syncVillagerUI) window.syncVillagerUI(); armaNueva(); pintar(); }
    function vestirAldeano(prof) { limpiarRopa(); M.applyVillagerOutfit({ professionId: prof.id, professionName: prof.name, ...prof.outfit }); armaNueva(); pintar(); }
    // Lo que acompaña al arma sale del conjunto del peto: escudo del pesado, libro u orbe del mago, carcaj del arquero
    function cambiarArma(idx) {
      const c = EQUIPOS.concat(CONJUNTOS).find(q => (q.cp.fit.blenderTorso || {}).idx === (S.fit.blenderTorso || {}).idx), f = (c && !aldeanos() && c.cp.fit) || {}, o = f.blenderShield && !f.dosArmas ? f.blenderShield.idx : 0, mago = c && M.getWeaponClassId(c.cp.gear.weapon) === 'bastones';
      M.ponerArma(idx, { escudo: mago ? 0 : o, libro: mago ? o : 0, carcaj: (f.blenderQuiver || {}).idx }); M.updateWardrobePieces(); armaNueva();
    }
    function cambiarEscudo(idx) { const e = M.ponerEscudo(idx); M.updateWardrobePieces(); armaNueva(); if (e) M.showToast('Con esa arma no cabe un escudo: te pongo la ' + e.nombre); }
    function cambiarLibro(idx) { const b = M.ponerLibro(idx); M.updateWardrobePieces(); armaNueva(); if (b) M.showToast('Va con báculo: te pongo el ' + b.nombre); }
    function sinEscudo() { M.quitarEscudo(); M.updateWardrobePieces(); armaNueva(); }
    function sinArma() { ponerParte('arma', null); M.updateWardrobePieces(); armaNueva(); }
    const TIPO_DE = { espadas: 'espada', mandobles: 'mandoble', hachas: 'hacha', hachas_2m: 'hacha', dagas: 'dagas', lanzas: 'lanza', bastones: 'baculo', arcos: 'arco' }, ARMAS_DE = { pesada: ['espada', 'mandoble', 'hacha', 'maza', 'lanza'], ligera: ['dagas', 'arco'], mago: ['baculo'] };
    // Si la animación era de otra arma, vuelve a la guardia
    function armaNueva() { if (!['idle', 'none', 'walk', 'run', 'jump', 'crouch', 'swim', 'victory'].includes(S.currentAnim)) animar('idle'); if (window.syncWeaponSkillsUI) window.syncWeaponSkillsUI(); }
    function animar(v) { const s = $('anim-select'); s.value = v; s.dispatchEvent(new Event('change', { bubbles: true })); }

    /* ---------------- Personaje al azar ---------------- */
    const mezcla = (a, b, t) => { const o = {}; new Set([...Object.keys(a), ...Object.keys(b)]).forEach(k => { o[k] = +((a[k] || 0) * (1 - t) + (b[k] || 0) * t).toFixed(3); }); return o; };
    function personaAzar(quien, generoFijo) {
      let tipo = quien; if (!tipo) { const r = Math.random(); tipo = r < .40 ? 'mujer' : r < .78 ? 'hombre' : r < .92 ? 'elfo' : 'orco'; if (generoFijo !== null && tipo === 'orco') tipo = 'elfo'; }
      const fem = generoFijo !== null ? generoFijo : tipo === 'mujer' || (tipo === 'elfo' && azar(.5)); if (tipo === 'mujer' || tipo === 'hombre') tipo = 'humano';
      const mayor = tipo === 'humano' && azar(.12), C = M.CARAS, ruido = (f, n) => { M.RASGOS.forEach(([k, , g, m]) => { if (m < 0) f[k] = Math.max(-1, Math.min(1, +((f[k] || 0) + (Math.random() + Math.random() - 1) * (g === 'Orejas' ? n * .6 : n)).toFixed(3))); }); return f; };
      let origen, bolsa = []; ORIGENES.forEach(o => { for (let i = 0; i < o.p; i++) bolsa.push(o); }); origen = el1(bolsa);
      const o = { fem, medidas: { torso: { talla: entre(.95, 1.05) } }, peso: undefined };
      if (tipo === 'orco') {
        Object.assign(o, { cuerpo: 'orco', formas: ruido({ ...C.orco.f }, .22), marcas: { ...C.orco.p }, piel: el1(['#77824a', '#6c7a4e', '#8a8a55', '#5f6f52']), ojos: el1(['#a06a22', '#b3261e', '#c9a227']), corte: el1(['p_orco', 'p_orco', 'p_trenza', 'p_mono']) }); o.pelo = PELOS[el1(['negro', 'negro', 'gris', 'caoba'])].slice(1); return o;
      }
      if (tipo === 'elfo') {
        const oscuro = azar(.18); o.formas = ruido({ ...(fem ? C.elfa : C.elfo).f }, .16); o.marcas = { ...(fem ? C.elfa : C.elfo).p }; o.cuerpo = fem ? 'mujer' : 'esbelto';
        o.piel = oscuro ? el1(['#6d6484', '#5b5470']) : el1(['#f2bfaa', '#ecc0a2', '#e4bfae', '#f2d0be', '#d79f7c']); o.ojos = el1(oscuro ? ['#8d3be6', '#b3261e', '#c9a227'] : ['#7fa3c4', '#3f9a63', '#7f9fd6', '#8d3be6', '#b5761f']);
        o.pelo = PELOS[el1(oscuro ? ['plata', 'hielo', 'plata'] : ['plata', 'hielo', 'rubio', 'miel', 'negro', 'cobre', 'bosque'])].slice(1); o.corte = el1(fem ? ['p_elfica', 'p_larga', 'p_ondas', 'p_trenza', 'p_coleta'] : ['p_revuelto', 'p_larga', 'p_elfica', 'p_corto', 'p_mono']); return o;
      }
      // Humanos: se parte de dos caras buenas y se mezclan; así sale alguien nuevo pero proporcionado
      const base = fem ? ['guerrera', 'dama', 'hechicera', 'barbara'] : ['heroe', 'noble', 'veterano', 'barbaro', 'joven', 'asesino'], a = C[el1(base)], b = C[el1(base)], f = mezcla(a.f, b.f, entre(.15, .55));
      ['asia', 'africa', 'elfico', 'orco', 'halcon', 'oreja_elfo'].forEach(k => { f[k] = 0; }); f.edad = mayor ? entre(.6, .95) : Math.min(f.edad || 0, .35); f.mujer = fem ? entre(.88, 1) : 0; ruido(f, .2);
      Object.entries(origen.f).forEach(([k, [m, n]]) => { f[k] = +entre(m, n).toFixed(3); }); o.formas = f;
      const p = { cejas: a.p && a.p.cejas ? a.p.cejas : fem ? 'finas' : 'pobladas' };
      if (!fem) { p.barba = el1(['ninguna', 'ninguna', 'completa', 'completa', 'perilla']); p.barbaF = +entre(.2, .8).toFixed(2); }
      else { p.labios = el1(['#9c3f3c', '#7a2a32', '#b5524a', '#6b2f2c']); p.labiosF = +entre(.1, .45).toFixed(2); p.linea = +entre(0, .6).toFixed(2); }
      if (azar(.2)) p.pecas = +entre(.3, .6).toFixed(2); if (azar(.16)) { p.marca = el1(['cicatriz_ojo', 'cicatriz_mejilla', 'cicatriz_labio', 'banda', 'runas', 'tribal']); p.marcaColor = el1(['#8f1d18', '#1d3f7a', '#1a1a20', '#2f5a34']); p.marcaF = .75; }
      Object.assign(o, { marcas: p, piel: el1(origen.piel), ojos: el1(origen.ojos) });
      o.pelo = PELOS[mayor ? el1(['gris', 'plata', 'plata']) : azar(.05) ? el1(['vino', 'hielo']) : el1(origen.pelo)].slice(1); o.corte = el1(origen.cortes && azar(.75) ? CORTES_AFRO : fem ? CORTES_M : CORTES_H);
      o.cuerpo = mayor ? (fem ? 'anciana' : 'anciano') : fem ? 'mujer' : el1(['hombre', 'hombre', 'esbelto', 'culturista', 'robusto']);
      const t = o.medidas.torso; if (!mayor) { t.chestWidth = entre(.97, 1.03); t.waistWidth = entre(.95, 1.05); t.hipWidth = entre(.97, 1.05); } return o;
    }
    function pensarPersona(quien, fijo) {
      const CH = window.CreadorHumano, C = CH.CONFIG, atado = fijo.cara || fijo.cuerpo, fem = (C.cara.feminine || 0) > .5, eraOrco = (M.ROSTRO.formas.orco || 0) > .5, o = personaAzar(atado ? (eraOrco ? 'orco' : quien === 'elfo' ? 'elfo' : fem ? 'mujer' : 'hombre') : quien, atado ? fem : null);
      if (fijo.cara) Object.assign(o, { formas: { ...M.ROSTRO.formas }, marcas: { ...M.ROSTRO.piel }, piel: C.colors.skin, ojos: C.colors.eyes, fem });
      if (fijo.pelo) Object.assign(o, { corte: M.corte || o.corte, pelo: [M.HAIR_CONFIG.colorRoot, M.HAIR_CONFIG.colorTip, M.HAIR_CONFIG.colorHighlight] });
      if (fijo.cuerpo) o.cuerpo = null; return o;
    }
    const crearPersona = (o) => { M.ponerPersonaje(o); E.persona = null; };
    function ocupado(si) { app.classList.toggle('s-ocupado', si); }
    // El trabajo pesado va después de pintar el aviso, para que el botón responda al momento
    let cola = Promise.resolve(), esperando = 0;
    const luego = (hacer, corte) => {            // de una en una y en orden: nada de lo pulsado se pierde
      esperando++; ocupado(true); const pintado = new Promise(si => requestAnimationFrame(() => setTimeout(si, 20)));
      cola = Promise.all([cola, corte && M.cargarPeinado(corte), pintado]).then(() => {
        try { hacer(); } catch (e) { console.error(e); M.showToast('No se pudo completar'); } if (!--esperando) ocupado(false); pintar();
      });
    };

    function todoAlAzar() {
      if (esperando) return;
      const A = E.azar, f = A.fijo, o = f.cara && f.pelo && f.cuerpo ? null : pensarPersona(A.quien, f); luego(() => {
        if (o) crearPersona(o);
        if (!f.armadura) {
          let l = CONJUNTOS.filter(c => (!A.clase || c.clase === A.clase) && (!A.grado || c.grado === A.grado)); if (l.length > 1) l = l.filter(c => c.id !== E.conjunto);
          const c = el1(l), color = A.color && c.cp.fit.blenderBoots && azar(.85) ? el1(Object.keys(M.TINTES)) : null;
          if (A.piezas && MEZCLABLES.includes(c)) vestirMezcla(c, color); else { vestirConjunto(c, true); if (color) { ponerTinte(color); M.updateWardrobePieces(); } armaNueva(); }
          if (azar(.6)) cambiarArma(el1(M.ARMAS.filter(a => a.grado === c.grado && ARMAS_DE[c.clase].includes(a.tipo))).idx);
          if (c.clase === 'pesada' && M.cabeEscudo() && azar(.5)) cambiarEscudo(el1(M.ESCUDOS.filter(e => e.grado === c.grado)).idx);
          if (c.clase === 'mago' && azar(.6)) cambiarLibro(el1(M.LIBROS.filter(e => e.grado === c.grado)).idx);
        }
      }, o && o.corte);
    }
    function aldeanoAlAzar() {
      if (esperando) return;
      const era = $('s-epoca').value, o = pensarPersona(el1(['mujer', 'hombre']), {});
      luego(() => { crearPersona(o); vestirAldeano(el1(M.VILLAGER_PROFESSIONS.filter(p => (era === 'all' || p.era === era) && (p.prefGender === 'any' || (p.prefGender === 'mujer') === o.fem)))); }, o.corte);
    }

    /* ---------------- Piezas de la pantalla ---------------- */
    const foto = (archivo, nombre, datos, alPulsar, extra) => el('button', { type: 'button', clase: 's-foto', ...datos, alPulsar }, el('img', { src: FOTOS + archivo + '.webp?v=6', alt: '', loading: 'lazy', width: 180, height: 224 }), el('span', { clase: 's-pie' }, nombre), extra);
    const seccion = (titulo, ...hijos) => el('section', { clase: 's-sec' }, titulo ? el('h2', {}, titulo) : null, ...hijos);
    const plegable = (titulo, ...hijos) => el('details', { clase: 's-pleg' }, el('summary', {}, titulo), el('div', { clase: 's-prest' }, ...hijos));
    const muestras = (lista, dato, alPulsar, libre) => el('div', { clase: 's-muestras' }, lista.map(([c, n, fondo]) => el('button', { type: 'button', clase: 's-muestra', [dato]: c, title: n, 'aria-label': n, style: `background:${fondo || c}`, alPulsar: () => alPulsar(c) })), libre || null);
    const tinte = (nombre, alCambiar) => { const i = el('input', { type: 'color', 'aria-label': nombre, title: nombre }); i.addEventListener('input', () => alCambiar(i.value)); return el('label', { clase: 's-tinte', title: nombre }, '+', i); };
    const opciones = (nombre, lista, valor, alCambiar) => { const s = el('select', { 'aria-label': nombre }, lista.map(([v, t]) => el('option', { value: v }, t))); s.value = valor; s.addEventListener('change', () => alCambiar(s.value)); return s; };
    const ponColor = (k, v) => { window.CreadorHumano.CONFIG.colors[k] = v; M.aplicarRostro(false, true); M.sincronizarPanelRostro(); pintar(); };
    const hueco = (id) => el('div', { clase: 's-hueco', 'data-hueco': id });

    // --- Personaje
    const tPersonaje = el('div', { clase: 's-tab', id: 's-tab-personaje' },
      seccion('Personas', el('div', { clase: 's-rejilla s-r4' }, Object.entries(M.PERSONAS).map(([k, p]) => foto('p_' + k, p.n, { 'data-s-persona': k, title: p.d }, () => luego(() => { if (!aldeanos() && EQUIPOS.some(c => c.cp.fit.blenderTorso.idx === (S.fit.blenderTorso || {}).idx)) vestirConjunto(CONJUNTOS.find(c => c.id === 'B_ligera') || CONJUNTOS[0], true); M.ponerPersona(k); E.persona = k; }, p.q[4]))))),
      seccion('Enemigos', el('div', { clase: 's-rejilla s-r4' }, Object.entries(M.ENEMIGOS).map(([k, p]) => foto('p_' + k, p.n, { 'data-s-persona': k, title: p.d }, () => luego(() => { const c = EQUIPOS.find(q => q.id === 'e_' + p.conjunto); M.ponerPersona(k); if (c) vestirConjunto(c); E.persona = k; }))))),
      seccion('Piel', muestras(PIELES, 'data-s-piel', (c) => ponColor('skin', c), tinte('Otro tono de piel', (c) => ponColor('skin', c)))),
      seccion('Ojos', muestras(OJOS, 'data-s-ojos', (c) => ponColor('eyes', c), tinte('Otro color de ojos', (c) => ponColor('eyes', c)))),
      seccion('Peinado', el('div', { clase: 's-rejilla s-r5' }, Object.entries(M.HAIR_GLB_STYLES).filter(([, h]) => h.tarjetas).map(([k, h]) => foto('h_' + k, h.name.replace(/\s*\(.*\)/, ''), { 'data-s-pelo': k }, () => luego(() => M.applyHairCutPreset(k, true), k)))),
        muestras(Object.entries(PELOS).map(([k, p]) => [k, p[0], `linear-gradient(135deg,${p[1]},${p[2]} 55%,${p[3]})`]), 'data-s-color', (k) => { const p = PELOS[k]; M.setHairPresetColor(p[1], p[2], p[3], true); pintar(); })),
      plegable('Ajustar la cara', el('div', { clase: 's-fila' }, el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => { const c = window.CreadorHumano.CONFIG, o = personaAzar((M.ROSTRO.formas.orco || 0) > .5 ? 'orco' : (M.ROSTRO.formas.oreja_elfo || 0) > .5 ? 'elfo' : c.cara.feminine > .5 ? 'mujer' : 'hombre', c.cara.feminine > .5); M.ROSTRO.formas = o.formas; M.ROSTRO.piel = { ...M.ROSTRO.piel, ...o.marcas }; M.aplicarRostro(true, true); M.sincronizarPanelRostro(); E.persona = null; pintar(); } }, 'Otra cara'), el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => camara('head') }, 'Ver de cerca')), hueco('rostro-grupos')),
      plegable('Ajustar el cuerpo', hueco('cuerpo-panel')));

    // --- Armaduras: la tabla de grados y clases
    const tintes = seccion('Color de la tela', el('div', { clase: 's-muestras' }, el('button', { type: 'button', clase: 's-sec-b s-orig', 'data-s-tinte': '', alPulsar: () => luego(() => { ponerTinte(null); M.updateWardrobePieces(); }) }, 'Original'),
      Object.entries(M.TINTES).map(([k, t]) => el('button', { type: 'button', clase: 's-muestra', 'data-s-tinte': k, title: t[0], 'aria-label': t[0], style: `background:${t[4]}`, alPulsar: () => luego(() => { ponerTinte(k); M.updateWardrobePieces(); }) }))));
    const filasMezcla = PARTES.map(([p, n]) => { const s = el('select', { 'aria-label': n, 'data-s-parte': p }); s.addEventListener('change', () => { const c = MEZCLABLES.find(q => q.id === s.value) || null; luego(() => { ponerParte(p, c); if (S.fit.tinte && p === 'peto') ponerTinte(S.fit.tinte); M.updateWardrobePieces(); if (p === 'arma') armaNueva(); }); }); return [p, n, s, el('label', { clase: 's-mez' }, n, s)]; });
    const mezclar = plegable('Mezclar piezas', ...filasMezcla.map(f => f[3]), el('p', { clase: 's-nota' }, 'Piezas de los conjuntos de la misma clase. Si los colores chocan, elige un color de tela y se igualan.'));
    const tArmaduras = el('div', { clase: 's-tab', id: 's-tab-armaduras' }, tintes, mezclar,
      el('div', { clase: 's-tabla' }, el('span', { clase: 's-esq' }), CLASES.map(([, n]) => el('span', { clase: 's-clase' }, n)),
        GRADOS.flatMap(g => [el('span', { clase: 's-grado s-g-' + g, title: 'Grado ' + g }, g), ...[1, 2].flatMap(n => CLASES.map(([c]) => [n, c])).map(([n, c]) => { const q = CONJUNTOS.find(x => x.grado === g && x.clase === c && x.serie === n); return q ? foto('c_' + q.id, q.nombre, { 'data-s-conjunto': q.id, title: q.cp.desc }, () => luego(() => vestirConjunto(q))) : el('span'); })])),
      el('button', { type: 'button', clase: 's-sec-b s-ancho', alPulsar: () => luego(desvestir) }, 'Quitar la armadura'));

    // --- Armas: un tipo cada vez, por grados
    const TIPOS_ARMA = [['espada', 'Espadas'], ['mandoble', 'Mandobles'], ['dagas', 'Dagas'], ['hacha', 'Hachas'], ['maza', 'Mazas'], ['lanza', 'Lanzas'], ['baculo', 'Báculos'], ['arco', 'Arcos'], ['escudo', 'Escudos'], ['libro', 'Libros y orbes']], tablaArmas = el('div', { clase: 's-tabla s-armas' });
    const notaEscudo = el('p', { clase: 's-nota', hidden: true }, 'Se llevan con espada, hacha o maza de una mano. Con otra arma, se pone la espada a juego.'), sinEsc = el('button', { type: 'button', clase: 's-sec-b', hidden: true, alPulsar: () => luego(sinEscudo) }, 'Sin escudo');
    function pintarArmas() {
      const t = E.tipoArma || 'espada'; if (tablaArmas.dataset.tipo === t) return; tablaArmas.dataset.tipo = t; tablaArmas.textContent = ''; const E2 = { escudo: M.ESCUDOS, libro: M.LIBROS }[t]; tablaArmas.classList.toggle('s-dos', Boolean(E2)); notaEscudo.hidden = sinEsc.hidden = !E2; notaEscudo.textContent = t === 'libro' ? 'Se llevan en la mano izquierda, con el báculo. Con otra arma, se pone el báculo a juego.' : 'Se llevan con espada, hacha o maza de una mano. Con otra arma, se pone la espada a juego.'; sinEsc.textContent = t === 'libro' ? 'Sin libro' : 'Sin escudo';
      tablaArmas.append(...GRADOS.flatMap(g => [el('span', { clase: 's-grado s-g-' + g, title: 'Grado ' + g }, g), ...(E2 ? [...E2].sort((a, b) => a.forma.localeCompare(b.forma)).filter(a => a.grado === g).map(a => foto('e_' + a.idx, a.nombre, { 'data-s-escudo': a.idx, title: a.nombre }, () => luego(() => (t === 'libro' ? cambiarLibro : cambiarEscudo)(a.idx)))) : M.ARMAS.filter(a => a.tipo === t && a.grado === g).map(a => foto('w_' + a.idx, a.nombre, { 'data-s-arma': a.idx, title: a.nombre }, () => luego(() => cambiarArma(a.idx)))))]));
    }
    const suArma = el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => luego(() => { const c = MEZCLABLES.find(q => q.id === origen().peto); if (c) { ponerParte('arma', c); M.updateWardrobePieces(); armaNueva(); } }) }, 'La de su armadura');
    const tArmas = el('div', { clase: 's-tab', id: 's-tab-armas' }, el('div', { clase: 's-chips' }, TIPOS_ARMA.map(([k, n]) => el('button', { type: 'button', clase: 's-chip', 'data-s-tipo': k, alPulsar: () => { E.tipoArma = k; pintar(); } }, n))), notaEscudo, tablaArmas, el('div', { clase: 's-fila' }, suArma, sinEsc, el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => luego(sinArma) }, 'Sin arma')));

    // --- Aldeanos
    const epoca = opciones('Época', [['all', 'De cualquier época'], ['medieval', 'Medieval'], ['modern', 'Ropa actual']], 'all', () => { tAldeanos.querySelectorAll('[data-s-epoca]').forEach(b => { b.hidden = epoca.value !== 'all' && b.dataset.sEpoca !== epoca.value; }); }); epoca.id = 's-epoca';
    const tAldeanos = el('div', { clase: 's-tab', id: 's-tab-aldeanos' },
      el('div', { clase: 's-fila' }, el('button', { type: 'button', clase: 's-sec-b', id: 's-aldeano-azar', alPulsar: aldeanoAlAzar }, 'Aldeano al azar'), epoca),
      seccion('Vestir a tu personaje', el('div', { clase: 's-rejilla s-r3' }, M.VILLAGER_PROFESSIONS.slice().sort((a, b) => (a.era === 'modern') - (b.era === 'modern')).map(p => foto('a_' + p.id, p.name.replace(/\s*\(.*\)/, ''), { 'data-s-aldeano': p.id, 'data-s-epoca': p.era, title: p.desc }, () => luego(() => vestirAldeano(p)))))),
      plegable('Cambiar prendas y colores', hueco('villager-ropa')));

    // --- Animación
    const limpia = (t) => t.replace(/^[★✦]\s*/, '').replace(/\s*\(.*\)\s*$/, ''), PROPIO = { idle: 'En guardia', none: 'Quieto', walk: 'Andar', run: 'Correr', jump: 'Saltar', crouch: 'Agacharse', swim: 'Nadar', victory: 'Victoria', death: 'Morir', dodge: 'Esquivar', hit: 'Recibir golpe', normal_slash: 'Golpe', normal_combo: 'Tres golpes', normal_heavy: 'Golpe pesado', attack: 'Combo del arma' };
    const anims = [...$('anim-select').querySelectorAll('optgroup')].map(g => [...g.children].map(o => ({ v: o.value, t: PROPIO[o.value] || limpia(o.textContent) })));
    const botonAnim = (a) => el('button', { type: 'button', clase: 's-chip', 'data-s-anim': a.v, alPulsar: () => { animar(a.v); pintar(); } }, a.t.replace(/^[^:]*:\s*/, ''));
    const grupoAnim = (l) => el('div', { clase: 's-chips' }, l.map(botonAnim)), deArma = (a) => /^[^:]+:/.test(a.t), comun = (a) => a.v === 'dodge' || a.v === 'hit', suyas = el('div', { clase: 's-chips' }), secSuyas = seccion('Con su arma', suyas), secGolpes = seccion('Golpes', grupoAnim(anims[1]));
    const sonido = el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => { $('btn-skill-sfx-toggle').click(); pintar(); } }, 'Sonido');
    // Lo cotidiano: arriba si va de aldeano, abajo con las demás si lleva armadura
    const vidaChips = grupoAnim(anims[5]), oficioChips = grupoAnim(anims[6]), botonesOficio = [...oficioChips.children], otrasChips = el('div', { clase: 's-chips' }), secVida = seccion('Vida diaria', vidaChips), secOficio = seccion('Su oficio', oficioChips), otras = el('div', { clase: 's-sub' }, el('h3', {}, 'Vida diaria y oficios'), otrasChips);
    const tAnimacion = el('div', { clase: 's-tab', id: 's-tab-animacion' },
      el('div', { clase: 's-fila' }, el('button', { type: 'button', clase: 's-sec-b', alPulsar: () => $('btn-restart-anim').click() }, 'Repetir'), sonido),
      seccion('Moverse', grupoAnim([...anims[0], ...anims[2].filter(comun)])), secOficio, secVida, secSuyas, secGolpes,
      plegable('Todas las demás', el('p', { clase: 's-nota' }, 'Estas no van en la descarga, salvo que lo marques en «Descargar». Las de arco cambian el arma por un arco.'), otras, el('div', { clase: 's-sub' }, el('h3', {}, 'Combate'), grupoAnim(anims[2].filter(a => !comun(a)))), el('div', { clase: 's-sub' }, el('h3', {}, 'Especiales'), grupoAnim([...anims[3].filter(a => !deArma(a)), ...anims[4]])), ...['Espada', 'Daga', '2M', 'Arco'].map(g => el('div', { clase: 's-sub' }, el('h3', {}, { Espada: 'Espada', Daga: 'Dagas', '2M': 'Dos manos', Arco: 'Arco' }[g]), grupoAnim(anims[3].filter(a => a.t.startsWith(g)))))));

    // --- Guardados
    const tGuardados = el('div', { clase: 's-tab', id: 's-tab-guardados' }, hueco('fichas-panel'), el('p', { clase: 's-nota' }, 'Se guardan en este navegador. Descarga una copia de vez en cuando para no perderlos.'));

    const PESTANAS = [['personaje', 'Personaje', tPersonaje], ['armaduras', 'Armaduras', tArmaduras], ['armas', 'Armas', tArmas], ['aldeanos', 'Aldeanos', tAldeanos], ['animacion', 'Animación', tAnimacion], ['guardados', 'Guardados', tGuardados]];
    const estrecho = () => window.matchMedia('(max-width: 760px)').matches;
    const nav = el('div', { clase: 's-nav', role: 'tablist', 'aria-label': 'Apartados' }, PESTANAS.map(([k, n]) => el('button', { type: 'button', role: 'tab', id: 's-nav-' + k, 'aria-controls': 's-tab-' + k, 'data-s-nav': k, alPulsar: () => { if (estrecho() && E.pestana === k) E.plegado = !E.plegado; else { E.pestana = k; E.plegado = false; } pintar(); encajar(); } }, n)));
    PESTANAS.forEach(([k, , t]) => { t.setAttribute('role', 'tabpanel'); t.setAttribute('aria-labelledby', 's-nav-' + k); });

    // --- Barra de arriba
    const candado = (k, n) => { const i = el('input', { type: 'checkbox' }); i.addEventListener('change', () => { E.azar.fijo[k] = i.checked; }); return el('label', { clase: 's-check' }, i, n); };
    const opAzar = el('div', { clase: 's-menu', id: 's-menu-azar', hidden: true },
      el('label', {}, 'Quién', opciones('Quién', [['', 'Cualquiera'], ['mujer', 'Mujer'], ['hombre', 'Hombre'], ['elfo', 'Elfo o elfa'], ['orco', 'Orco']], '', v => { E.azar.quien = v; })),
      el('label', {}, 'Armadura', opciones('Armadura', [['', 'Cualquier clase'], ...CLASES], '', v => { E.azar.clase = v; })),
      el('label', {}, 'Grado', opciones('Grado', [['', 'Cualquier grado'], ...GRADOS.map(g => [g, 'Grado ' + g])], '', v => { E.azar.grado = v; })),
      el('label', {}, 'Piezas', opciones('Piezas', [['', 'Conjunto completo'], ['mezcla', 'Mezcladas']], '', v => { E.azar.piezas = v; })),
      el('label', {}, 'Color', opciones('Color', [['', 'El del conjunto'], ['azar', 'Al azar']], '', v => { E.azar.color = v; })),
      el('fieldset', {}, el('legend', {}, 'No cambiar'), candado('cara', 'Cara'), candado('pelo', 'Pelo'), candado('cuerpo', 'Cuerpo'), candado('armadura', 'Ropa')));
    const opBajar = el('div', { clase: 's-menu s-der', id: 's-menu-bajar', hidden: true },
      el('button', { type: 'button', clase: 's-op', alPulsar: () => { menu(null); M.exportLightweightGLB(false); } }, el('b', {}, 'Ligero'), el('span', {}, 'De 7 a 12 MB. Para el protagonista o verlo de cerca.')),
      el('button', { type: 'button', clase: 's-op', id: 's-bajar-web', alPulsar: () => { menu(null); M.exportLightweightGLB(false, false, true); } }, el('b', {}, 'Para juego web'), el('span', {}, 'De 3 a 5 MB. Para tener muchos a la vez.')),
      el('button', { type: 'button', clase: 's-op', alPulsar: () => { menu(null); M.showToast('Preparando el archivo…'); setTimeout(() => M.exportSlotToGLB('full_character'), 60); } }, el('b', {}, 'Máxima calidad'), el('span', {}, 'De 10 a 30 MB. Para Blender.')),
      el('button', { type: 'button', clase: 's-op', alPulsar: () => { menu(null); M.takeSnapshot(); } }, el('b', {}, 'Foto'), el('span', {}, 'Imagen de lo que ves ahora.')),
      el('label', { clase: 's-todas' }, el('input', { type: 'checkbox', id: 's-todas-anim', alPulsar: (e) => { M.todasLasAnimaciones = e.target.checked; } }), el('span', {}, 'Con todas las animaciones', el('small', { id: 's-cuantas-anim' }))));
    const bOp = el('button', { type: 'button', clase: 's-pri s-flecha', 'aria-label': 'Opciones del azar', 'aria-expanded': 'false', alPulsar: () => menu(opAzar) }, '▾'), bBajar = el('button', { type: 'button', clase: 's-sec-b', id: 's-bajar', 'aria-expanded': 'false', alPulsar: () => { $('s-cuantas-anim').textContent = `Si no, solo las ${M.animacionesPropias().size} suyas.`; menu(opBajar); } }, 'Descargar');
    const menus = [[opAzar, bOp], [opBajar, bBajar]], menu = (cual) => menus.forEach(([m, b]) => { m.hidden = m !== cual || !m.hidden; b.setAttribute('aria-expanded', String(!m.hidden)); });
    document.addEventListener('pointerdown', (e) => { if (!e.target.closest || !e.target.closest('.s-conmenu')) menu(null); }); document.addEventListener('keydown', (e) => { if (e.key === 'Escape') menu(null); });
    const barra = el('header', { clase: 's-barra' }, el('span', { clase: 's-marca' }, 'Estudio de personajes'),
      el('div', { clase: 's-acciones' }, el('div', { clase: 's-conmenu' }, el('button', { type: 'button', clase: 's-pri', id: 's-azar', alPulsar: () => { menu(null); todoAlAzar(); } }, el('span', { clase: 's-solo-ancho' }, 'Personaje '), el('span', { clase: 's-may' }, 'al azar')), bOp, opAzar), el('div', { clase: 's-conmenu' }, bBajar, opBajar), el('button', { type: 'button', clase: 's-texto', id: 's-completa', alPulsar: () => vista(false) }, 'Versión completa')));

    // --- Cámara
    let camActual = 'full'; const camara = (v) => { camActual = v; if (v === 'full') { const z = estrecho() ? 3.95 : 3.45; M.animateCamera([z * .3, 1.3, z * .95], [0, estrecho() ? 1.0 : 1.03, 0]); } else M.switchCameraView(v); pintar(); };
    const camaras = el('div', { clase: 's-camara', role: 'group', 'aria-label': 'Cámara' }, [['full', 'Entero'], ['head', 'Cara'], ['torso', 'Torso'], ['legs', 'Piernas']].map(([v, n]) => el('button', { type: 'button', 'data-s-cam': v, alPulsar: () => camara(v) }, n)));
    const espera = el('div', { clase: 's-espera', role: 'status' }, 'Preparando el estudio…');
    const panel = el('aside', { clase: 's-panel' }, nav, el('div', { clase: 's-cuerpo' }, PESTANAS.map(p => p[2])));
    app.append(barra, camaras, panel, espera);

    /* ---------------- Mandos del motor que se reutilizan: cambian de sitio según la vista ---------------- */
    const ropa = $('villager-sel-torso').closest('.grid').parentElement; ropa.id = 'villager-ropa';
    const sitios = ['rostro-grupos', 'cuerpo-panel', 'villager-ropa', 'fichas-panel'].map(id => { const n = $(id), marca = document.createComment(id); n.before(marca); return { n, marca, h: app.querySelector(`[data-hueco="${id}"]`) }; });
    const colocar = () => sitios.forEach(({ n, marca, h }) => { if (sencilla()) h.append(n); else marca.after(n); });

    /* ---------------- Vista ---------------- */
    window.__visor = () => { const W = window.innerWidth, H = window.innerHeight; if (!sencilla()) return { x: 0, y: 0, w: W, h: H }; const r = panel.getBoundingClientRect(); return estrecho() ? { x: 0, y: 0, w: W, h: Math.max(160, Math.round(H - r.height)) } : { x: 0, y: 0, w: Math.max(240, Math.round(W - r.width)), h: H }; };
    const encajar = () => M.onWindowResize();
    // «Equipado: …» sobra cuando la elección ya se ve marcada
    window.__aviso = (t) => sencilla() && /^(Equipado|Peinado|Set|Conjunto|Personaje desvestido|Ropa )/.test(String(t));
    function vista(simple) { raiz.classList.toggle('sencillo', simple); try { localStorage.setItem('estudio_vista', simple ? 'sencilla' : 'completa'); } catch (e) { /* sin almacenamiento, sólo dura esta visita */ } menu(null); colocar(); encajar(); pintar(); if (!simple) { const b = $('btn-vista-sencilla'); if (b) b.focus(); } }
    $('btn-vista-sencilla').addEventListener('click', () => vista(true));

    let armaVista = null;
    function pintar() {
      if (!sencilla()) return;
      app.classList.toggle('s-plegado', E.plegado && estrecho());
      PESTANAS.forEach(([k, , t]) => { t.hidden = k !== E.pestana; }); nav.querySelectorAll('[data-s-nav]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.sNav === E.pestana)));
      const marca = (dato, v) => app.querySelectorAll(`[${dato}]`).forEach(b => b.setAttribute('aria-pressed', String(v !== null && v !== undefined && b.getAttribute(dato) === String(v))));
      const C = window.CreadorHumano && window.CreadorHumano.CONFIG, v = aldeanos(), bt = S.fit.blenderTorso, O = origen(), arma = M.armaPuesta(), escudo = M.escudoPuesto() || M.libroPuesto(), suelto = arma || escudo, puestos = [...new Set(Object.values(O).filter(Boolean))], entero = (c) => c.cp.fit.blenderBoots ? puestos.length === 1 && PARTES.every(([p, , aj]) => (p === 'arma' && suelto) || Boolean(O[p]) === aj.some(k => /^blender/.test(k) && c.cp.fit[k])) : true, q = !v && S.fit.paintedLook && bt && CONJUNTOS.find(c => c.cp.fit.blenderTorso && c.cp.fit.blenderTorso.idx === bt.idx && entero(c)); E.conjunto = q ? q.id : null;
      const peto = MEZCLABLES.find(c => c.id === O.peto); tintes.hidden = mezclar.hidden = !peto; marca('data-s-tinte', peto ? S.fit.tinte || '' : null);
      if (peto) filasMezcla.forEach(([p, n, s]) => { const f = PARTES.find(q => q[0] === p)[2], l = MEZCLABLES.filter(c => c.clase === peto.clase && f.some(k => /^blender/.test(k) && c.cp.fit[k])), firma = p + peto.clase; if (s.dataset.firma !== firma) { s.dataset.firma = firma; s.textContent = ''; if (p !== 'peto') s.append(el('option', { value: '' }, p === 'cintura' ? 'Sin nada' : 'Sin ' + n.toLowerCase())); if (p === 'arma') s.append(el('option', { value: '*', hidden: true }, 'De la pestaña Armas')); l.forEach(c => s.append(el('option', { value: c.id }, `${c.nombre} (${c.grado})`))); } s.value = p === 'arma' && suelto ? '*' : O[p] || ''; });
      if (!E.tipoArma && E.pestana === 'armas') E.tipoArma = TIPO_DE[M.getWeaponClassId(S.equipment.weapon || 0)] || 'espada'; if (E.pestana === 'armas') pintarArmas(); suArma.disabled = !peto; marca('data-s-tipo', E.tipoArma); marca('data-s-arma', arma); marca('data-s-escudo', escudo);
      marca('data-s-persona', E.persona); marca('data-s-conjunto', E.conjunto); marca('data-s-aldeano', v && v.professionId); marca('data-s-pelo', M.corte); marca('data-s-anim', S.currentAnim); marca('data-s-cam', camActual);
      marca('data-s-color', Object.keys(PELOS).find(k => PELOS[k][1] === M.HAIR_CONFIG.colorRoot && PELOS[k][2] === M.HAIR_CONFIG.colorTip)); if (C) { marca('data-s-piel', String(C.colors.skin).toLowerCase()); marca('data-s-ojos', String(C.colors.eyes).toLowerCase()); }
      const clase = v ? 'none' : M.getWeaponClassId(S.equipment.weapon || 0), activa = S.activeWeaponSkill && S.activeWeaponSkill.id; secSuyas.hidden = clase === 'none';
      if (clase !== armaVista || suyas.dataset.activa !== String(activa)) { armaVista = clase; suyas.dataset.activa = String(activa); suyas.textContent = ''; if (clase !== 'none') document.querySelectorAll('#weapon-skills-list [data-skill-id]').forEach(b => suyas.append(el('button', { type: 'button', clase: 's-chip', 'aria-pressed': String(b.dataset.skillId === activa), alPulsar: () => { const x = document.querySelector(`#weapon-skills-list [data-skill-id="${b.dataset.skillId}"]`); if (x) x.click(); pintar(); } }, b.querySelector('.truncate').textContent.replace(/\s*\(2M\)/, '')))); }
      // Un aldeano enseña lo cotidiano y lo de su oficio; con armadura, eso baja a «Todas las demás»
      const tareas = v ? M.tareasDe(v) : []; secVida.hidden = secOficio.hidden = !v; secGolpes.hidden = Boolean(v);
      if (v) secVida.append(vidaChips); else otrasChips.before(vidaChips); botonesOficio.forEach(b => (tareas.includes(b.dataset.sAnim) ? oficioChips : otrasChips).append(b));
      if (activa) app.querySelectorAll('[data-s-anim]').forEach(b => b.setAttribute('aria-pressed', 'false'));
      const mudo = $('skill-sfx-icon-on').classList.contains('hidden'); sonido.textContent = mudo ? 'Sonido: no' : 'Sonido: sí';
    }

    /* ---------------- Arranque ---------------- */
    app.addEventListener('click', (e) => { if (e.target.closest('[data-hueco]')) setTimeout(pintar, 60); });
    window.addEventListener('resize', pintar); colocar(); pintar(); encajar();
    window.__sencillo = { E, CONJUNTOS, EQUIPOS, PELOS, vestirConjunto, vestirAldeano, desvestir, todoAlAzar, crearPersona, pensarPersona, PARTES, MEZCLABLES, ponerParte, cambiarArma, sinArma, cambiarEscudo, cambiarLibro, sinEscudo, ponerTinte, vestirMezcla, origen, personaAzar, vista, pintar, camara };
    if (sencilla()) {
      const primero = CONJUNTOS.find(c => c.id === 'SR_pesada') || CONJUNTOS[0]; vestirConjunto(primero);
      const t0 = Date.now(), mira = () => {
        if (!M.listo && Date.now() - t0 < 30000) return setTimeout(mira, 80);
        if (!E.puesta) { E.puesta = true; camara('full'); if (!M.CABEZA.fallo) { M.ponerPersona('darian'); E.persona = 'darian'; } M.cargarPeinado(M.corte).then(() => { E.peinada = true; }); }
        if ((M.faltanBlender() || !E.peinada) && Date.now() - t0 < 30000) return setTimeout(mira, 80);
        espera.classList.add('s-fuera'); setTimeout(() => espera.remove(), 500); pintar();
      }; mira();
    } else espera.remove();
  };
})();
