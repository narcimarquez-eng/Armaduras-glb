// Creador aleatorio de seres humanos basado en Humanoit + Momentum Human Rig.
//
// - Controles semánticos (altura, complexión, músculo, cintura, piernas...), su
//   mapeo a coeficientes de identidad MHR, el esculpido local y la evaluación
//   del rig son un port de Humanoit (src/body/parameters.js, shape.js,
//   regions.js, rig.js) · MIT License · Copyright (c) 2026 Avetis Zakharyan and
//   Humanoit contributors · https://github.com/azakhary/humanoit
// - Malla, pesos, vectores de identidad y rig: Momentum Human Rig LOD1
//   (Meta Platforms, Apache-2.0) empaquetados con tools/humanoit/empaquetar_mhr.py.
//   Ver public/assets/humanoit/LICENSE-MHR.txt y NOTICE.txt.
//
// No requiere Humanoit Companion ni los modelos de Epic/MetaHuman: sólo el cuerpo abierto MHR.

const KINDS = { u8: Uint8Array, i8: Int8Array, i16: Int16Array, u16: Uint16Array, u32: Uint32Array, f32: Float32Array }

async function readArchive(url) {
  const res = await fetch(url)
  if (!res.ok) throw new Error('No se pudo cargar el cuerpo MHR (HTTP ' + res.status + ')')
  const buffer = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  const view = new DataView(buffer)
  if (view.getUint32(0) !== 0x464d5231) throw new Error('Cabecera MHR inválida')
  const size = view.getUint32(4, true)
  const desc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, size)))
  const data = { jointNames: desc.jointNames, vertexCount: desc.vertexCount }
  for (const [name, [kind, offset, count]] of Object.entries(desc.arrays))
    data[name] = new KINDS[kind](buffer, 8 + size + offset, count)
  return data
}

// ---------------------------------------------------------------- parámetros
const smooth = (a, b, x) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)))
  return t * t * (3 - 2 * t)
}
const bell = (x, c, r) => smooth(r, 0, Math.abs(x - c))

const ROWS = {
  Cuerpo: [['height', 'Altura (cm)'], ['frame', 'Complexión ♀/♂'], ['fullness', 'Volumen'], ['muscle', 'Músculo']],
  Torso: [['shoulders', 'Hombros'], ['chest', 'Pecho'], ['bust', 'Busto'], ['waist', 'Cintura'], ['hips', 'Caderas'], ['seat', 'Glúteos'], ['depth', 'Profundidad torso'], ['torsoLength', 'Largo torso']],
  Piernas: [['legLength', 'Largo piernas'], ['thighLength', 'Largo muslo'], ['thighs', 'Muslos'], ['knees', 'Rodillas'], ['calves', 'Gemelos'], ['ankles', 'Tobillos'], ['footLength', 'Largo pie'], ['footWidth', 'Ancho pie'], ['arch', 'Arco']],
  Brazos: [['armLength', 'Largo brazos'], ['upperArms', 'Bíceps'], ['forearms', 'Antebrazos'], ['wrists', 'Muñecas'], ['handSize', 'Manos']],
  Cabeza: [['neckLength', 'Largo cuello'], ['neckWidth', 'Ancho cuello'], ['headSize', 'Cabeza']],
}
export const controls = Object.entries(ROWS).flatMap(([group, list]) =>
  list.map(([id, label]) => ({ id, label, group, min: id === 'height' ? 145 : -100, max: id === 'height' ? 210 : 100, default: id === 'height' ? 173 : 0 }))
)
function normalized(values) {
  const u = {}
  for (const { id, min, max, default: d } of controls) {
    const v = values?.[id]
    u[id] = Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : d
    if (id !== 'height') u[id] *= 0.01
  }
  return u
}

const ANGLES = {
  a: [0.01865, 0.06211, 0.03168, -0.23446, -0.21462, -0.38643, 0.00649, 0.00769, -0.01522],
  t: [0.13135, 0.14582, 0.18932, 0.74389, 0.11519, -0.5, -0.1265, 0.02764, -0.14363],
  relaxed: [0.01915, 0.19687, 0.43126, -0.43834, -0.41212, -0.2785, -0.45786, 0.02934, 0.02574],
  narrow: [0.06701, 0.09557, -0.07595, 0.0252, 0.00926, 0.04848, -0.09749, 0, 0.00032],
}

// Port de humanoit/src/body/parameters.js · configure() (poses a, t y relaxed)
function configure(u, pose, p, id) {
  p.fill(0)
  id.fill(0)
  const F = u.frame, W = u.fullness, M = u.muscle
  id[0] = W * (W < 0 ? 2.48 : 1.87) - 0.2 * M - 0.1
  id[1] = -1.74 * F - 0.39 * M + 0.27 * u.hips
  id[2] = -0.64 * M + 0.39 * u.depth + 0.27 * u.bust
  id[3] = -0.46 * u.seat - 0.32 * M
  id[4] = 0.68 * F - 0.46 * u.bust + 0.36 * u.waist
  id[5] = 0.49 * M - 0.28 * u.depth
  id[6] = -0.71 * M - 0.48 * u.upperArms
  id[7] = 0.29 * u.calves - 0.19 * W
  id[8] = 0.39 * u.knees + 0.28 * u.thighs
  id[9] = 0.55 * u.calves + 0.19 * M
  id[10] = 0.41 * u.thighs
  id[11] = 0.36 * M
  id[12] = 0.21 * u.seat
  id[20] = 0.8 * F + 0.25 * W + 0.16 * M
  id[21] = -0.25 * F - 0.14 * W
  id[22] = -0.21 * F
  id[23] = 0.3 * F
  id[24] = 0.31 * W
  id[40] = u.handSize
  p[139] = 0.74 * u.torsoLength - 0.12 * u.legLength + 0.06 * F
  p[140] = 0.225 * u.neckLength - 0.033 * M
  const ribs = Math.max(0, Math.min(1, W + 0.24 + 0.54 * u.chest + 0.25 * M + 0.21 * u.upperArms))
  p[141] = 0.275 * u.shoulders + 0.151 * F + 0.032 * M + 0.162 * ribs * Math.max(0, -u.shoulders - 0.29)
  p[142] = 0.392 * u.armLength + 0.025 * F
  p[143] = 0.356 * u.armLength + 0.016 * F
  p[144] = p[145] = 0.18 * u.handSize + 0.022 * F
  p[146] = 0.14 * u.hips - 0.041 * F
  p[149] = 0.52 * u.legLength + 0.317 * u.thighLength
  p[150] = 0.588 * u.legLength - 0.369 * u.thighLength
  p[153] = -0.147 * u.footLength
  p[152] = 0.931 * p[153] - 0.049 * u.legLength
  const narrow = Math.max(0, -0.2 - u.shoulders) * Math.max(0, Math.min(1, 2.7 * (W + 0.53 + 0.14 * M)))
  const cushion = (0.176 + 0.24 * Math.max(0, M - 0.25)) * narrow + 0.074 * Math.max(0, u.waist) + 0.071 * Math.max(0, 0.32 + W) * Math.max(0, -u.chest)
  const room = Math.max(0.068, Math.min(0.625,
    0.157 + 0.235 * W + 0.096 * M + 0.09 * u.upperArms + 0.082 * u.chest + 0.178 * Math.max(0, u.chest - 0.1) -
    0.103 * u.shoulders - 0.023 * F + Math.max(0, M - 0.7) * 0.22 + cushion))
  const opening = { a: Math.max(0, 0.84 * (room - 0.145)), relaxed: room }
  const arm = (k) => {
    p.set(ANGLES[k], 31)
    p.set(ANGLES[k], 41)
    p[34] += opening[k] || 0
    p[44] += opening[k] || 0
  }
  arm(ANGLES[pose] ? pose : 'a')
  p.set(ANGLES.narrow, 50)
  p.set(ANGLES.narrow, 59)
  const inner = Math.max(0, -u.hips - 0.28) * Math.max(0, W + 0.15) * (0.285 + 0.055 * u.thighs)
  const extra = Math.max(-0.03, 0.01 + (W + 0.38) * 0.064 + u.thighs * 0.082 + M * 0.025 + u.hips * 0.008 + inner)
  p[51] -= extra
  p[60] -= extra
  p[56] += extra
  p[65] += extra
  return p
}

// Port de humanoit/src/body/regions.js (sólo máscaras usadas por sculpt)
function makeRegions({ base, weights, jointIds }) {
  const n = base.length / 3
  const arms = new Float32Array(n), legs = new Float32Array(n), neck = new Float32Array(n)
  for (let j = 0, i = 0; j < n; j++, i += 3) {
    const x = Math.abs(base[i]), y = base[i + 1]
    let arm = 0, leg = 0
    for (let h = j * 8; h < j * 8 + 8; h++) {
      const k = jointIds[h], w = weights[h]
      if (!w) continue
      if (k >= 2 && k <= 33) leg += w
      if ((k >= 39 && k <= 73) || (k >= 75 && k <= 109)) arm += w
    }
    arms[j] = arm
    legs[j] = leg
    neck[j] = smooth(139, 146, y) * smooth(155, 150, y) * smooth(9, 6, x)
  }
  return { arms, legs, neck }
}

// Port de humanoit/src/body/shape.js · sculpt()
const axisX = [18, 18, 18, 17.9, 17.7, 17.5, 17.3, 17.1, 16.7, 16.4, 16.2, 16, 15.8, 15.5, 14.9, 14.1, 13.2, 12.6, 12.2, 11.9, 11.7, 11.5, 11.2, 11, 10.8, 10.6, 10.3, 10.4, 10.5, 10.5, 10.4, 10.1]
const axisZ = [-5.2, -5.2, -5.2, -6.1, -6.5, -6.8, -6.8, -6.8, -6.9, -6.9, -6.9, -6.9, -6.7, -6.5, -6.1, -5.1, -4, -3.2, -2.4, -1.7, -1.1, -0.8, -0.1, 0.3, 0.8, 1.3, 1.6, 1.3, 0.7, 0.4, 0.4, 0.6]
const longCalf = [0, 0, 4.8, 8.4, 9.2, 0.1, -6.2, -7.6, -6.2, -4.1, -1.4, 1, 2.5, 4.5, 6.5, 5.1, -1.1, -7.2, -6.1, -2.6, 0.9, 3.1, 4.4, 2.5, 0.1, 0, 0, 0, 0, 0, 0, 0]
function cubic(ring, y) {
  const s = Math.max(1, Math.min((y - 2) / 3, ring.length - 2.001)), k = Math.floor(s), t = s - k
  const a = ring[k - 1], b = ring[k], c = ring[k + 1], d = ring[k + 2]
  return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
}
function sculpt(v, base, regions, u) {
  const { muscle: M, frame: F } = u
  const calfFit = smooth(0.05, 0.68, -u.thighLength) * smooth(0.05, 0.79, u.legLength)
  for (let i = 0, j = 0; i < v.length; i += 3, j++) {
    const x = Math.abs(base[i]), y = base[i + 1], z = base[i + 2], sign = base[i] < 0 ? -1 : 1
    const X = v[i] * sign, Y = v[i + 1], Z = v[i + 2]
    const arm = regions.arms[j], leg = regions.legs[j], torso = 1 - arm
    let dx = 0, dy = 0, dz = 0
    if (y > 68 && y < 149 && torso > 0.001) {
      const waist = bell(y, 112, 18.5), rib = bell(y, 129, 17), pelvis = bell(y, 90, 20)
      const bust = bell(y, 128.7, 10.4) * bell(x, 8.2, 9.4) * smooth(6.4, 12.2, z)
      const hip = pelvis * smooth(5, 16.5, x)
      const back = bell(y, 91, 16) * smooth(-2, -10, z)
      const cross = smooth(74, 94, y) * smooth(149, 135, y)
      const chest = 0.166 * u.chest + 0.067 * M
      const underarm = bell(x, 19.6, 7.8) * bell(y, 130.4, 9.2) * bell(z, -2.2, 13.4)
      const inset = 0.48 * smooth(-0.17, -0.73, u.shoulders) * underarm * Math.max(0, chest)
      dx += torso * (X * (u.waist * 0.235 * waist + (chest - inset) * rib) + hip * 2.89 * u.hips)
      dz += torso * ((Z - 1.5) * (0.18 * u.waist * waist + 0.102 * u.chest * rib + 0.187 * u.depth * cross) +
        4.28 * bust * (u.bust - 0.22 * F) - 3.65 * back * u.seat + 0.84 * M * rib * smooth(6, 12, z))
      dy += torso * bust * (0.48 * u.bust + 0.44 * M)
    }
    if (y < 94 && leg > 0.001) {
      const thigh = bell(y, 69, 23), knee = bell(y, 49, 12), calf = bell(y, 32.8, 17.7), ankle = bell(y, 11, 13)
      const cx = cubic(axisX, y), cz = cubic(axisZ, y)
      const w = (0.24 * u.thighs + 0.111 * M) * thigh + 0.158 * u.knees * knee + (0.264 * u.calves + 0.119 * M) * calf + 0.161 * u.ankles * ankle * smooth(3, 8, y)
      dx += leg * (X - cx) * (w + 0.01 * calfFit * cubic(longCalf, y))
      dz += leg * (Z - cz) * w
      if (y < 14) {
        const fx = 18.8 + 0.069 * (z + 5)
        dx += leg * (X - fx) * (0.166 * u.footWidth - 0.031 * u.arch) * smooth(12, 4, y)
        dy += leg * 1.18 * u.arch * bell(z, 1, 7.75) * smooth(22, 15, x) * smooth(8, 1, y)
      }
    }
    if (arm > 0.001 && x > 10) {
      const upper = (X - 17.6) * 0.67 - (Y - 141.94) * 0.741 + (Z + 3.22) * 0.054
      const lower = (X - 34.8) * 0.712 - (Y - 122.92) * 0.43 + (Z + 1.85) * 0.558
      const biceps = arm * (bell(upper, 13.9, 15.2) * (0.261 * u.upperArms + 0.17 * M) + (0.077 * M + 0.039 * u.shoulders) * bell(x, 20, 9))
      const forearm = arm * (bell(lower, 10, 14) * (0.209 * u.forearms + 0.119 * M) + 0.156 * u.wrists * bell(x, 53, 6))
      dx += biceps * (X - 17.6 - 0.67 * upper) + forearm * (X - 34.8 - 0.712 * lower)
      dy += biceps * (Y - 141.94 + 0.741 * upper) + forearm * (Y - 122.92 + 0.43 * lower)
      dz += biceps * (Z + 3.22 - 0.054 * upper) + forearm * (Z + 1.85 - 0.558 * lower)
    }
    if (y > 138 && x < 12) {
      const nk = regions.neck[j] * (0.186 * u.neckWidth + 0.051 * M)
      dx += X * nk
      dz += (Z - 0.68) * nk
    }
    v[i] = sign * (X + dx)
    v[i + 1] = Y + dy
    v[i + 2] = Z + dz
  }
}

// ---------------------------------------------------------------- rig (port de humanoit/src/body/rig.js, sin correctivos neuronales)
function mulQ(a, b, c, d, x, y, z, w, r, i) {
  const s = d * x + a * w + b * z - c * y, t = d * y - a * z + b * w + c * x
  const u = d * z + a * y - b * x + c * w, v = d * w - a * x - b * y - c * z
  const n = 1 / Math.sqrt(s * s + t * t + u * u + v * v)
  r[i] = s * n; r[i + 1] = t * n; r[i + 2] = u * n; r[i + 3] = v * n
}
function jointState(d, params, st, local, headScale) {
  const { joints, rotations: r, scales } = st
  local.fill(0)
  for (let i = 0; i < d.paramData.length; i++) local[d.paramRow[i]] += d.paramData[i] * params[d.paramCol[i]]
  if (headScale !== 1) local[113 * 7 + 6] += Math.log2(headScale)
  for (let j = 0; j < 127; j++) {
    const i = j * 7, k = j * 3, q = j * 4, parent = d.parents[j]
    const x = d.offset[k] + local[i], y = d.offset[k + 1] + local[i + 1], z = d.offset[k + 2] + local[i + 2]
    const ax = local[i + 3], ay = local[i + 4], az = local[i + 5]
    const ar = Math.cos(ax / 2), br = Math.sin(ax / 2), ap = Math.cos(ay / 2), bp = Math.sin(ay / 2), aw = Math.cos(az / 2), bw = Math.sin(az / 2)
    mulQ(d.preRot[q], d.preRot[q + 1], d.preRot[q + 2], d.preRot[q + 3],
      br * ap * aw - ar * bp * bw, ar * bp * aw + br * ap * bw, ar * ap * bw - br * bp * aw, ar * ap * aw + br * bp * bw, r, q)
    const scale = 2 ** local[i + 6]
    if (parent < 0) {
      joints[k] = x; joints[k + 1] = y; joints[k + 2] = z; scales[j] = scale
    } else {
      const q0 = parent * 4, k0 = parent * 3
      const a = r[q0], b = r[q0 + 1], c = r[q0 + 2], dd = r[q0 + 3], s = scales[parent]
      const e = b * z - c * y, f = c * x - a * z, g = a * y - b * x
      joints[k] = joints[k0] + s * (x + 2 * (dd * e + b * g - c * f))
      joints[k + 1] = joints[k0 + 1] + s * (y + 2 * (dd * f + c * e - a * g))
      joints[k + 2] = joints[k0 + 2] + s * (z + 2 * (dd * g + a * f - b * e))
      scales[j] = s * scale
      mulQ(a, b, c, dd, r[q], r[q + 1], r[q + 2], r[q + 3], r, q)
    }
  }
}
function palette(st, inv, M) {
  const { joints, rotations: r, scales } = st
  for (let j = 0; j < 127; j++) {
    const i = j * 8, k = j * 3, q = j * 4, m = j * 12
    const x = inv[i], y = inv[i + 1], z = inv[i + 2], a = r[q], b = r[q + 1], c = r[q + 2], d = r[q + 3]
    const e = b * z - c * y, f = c * x - a * z, g = a * y - b * x, s = scales[j]
    mulQ(a, b, c, d, inv[i + 3], inv[i + 4], inv[i + 5], inv[i + 6], M, m)
    const u = M[m], v = M[m + 1], w = M[m + 2], h = M[m + 3], t = s * inv[i + 7]
    M[m] = (1 - 2 * (v * v + w * w)) * t; M[m + 1] = 2 * (u * v - w * h) * t; M[m + 2] = 2 * (u * w + v * h) * t
    M[m + 3] = joints[k] + s * (x + 2 * (d * e + b * g - c * f))
    M[m + 4] = 2 * (u * v + w * h) * t; M[m + 5] = (1 - 2 * (u * u + w * w)) * t; M[m + 6] = 2 * (v * w - u * h) * t
    M[m + 7] = joints[k + 1] + s * (y + 2 * (d * f + c * e - a * g))
    M[m + 8] = 2 * (u * w - v * h) * t; M[m + 9] = 2 * (v * w + u * h) * t; M[m + 10] = (1 - 2 * (u * u + v * v)) * t
    M[m + 11] = joints[k + 2] + s * (z + 2 * (d * g + a * f - b * e))
  }
}

// ---------------------------------------------------------------- partes anatómicas
// Cada vértice se asigna al segmento cuyo hueso del estudio (nombres CreadorHumano) acumula más peso.
const PART_OF_JOINT = (() => {
  const t = new Array(127).fill('Torso')
  const set = (part, ...ids) => ids.forEach(i => (t[i] = part))
  const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i)
  for (const [s, o] of [['L', 0], ['R', 16]]) {
    set('Thigh_' + s, 2 + o, ...range(13 + o, 17 + o))
    set('Shin_' + s, 3 + o, ...range(9 + o, 12 + o))
    set('Foot_' + s, ...range(4 + o, 8 + o))
  }
  for (const [s, o] of [['R', 0], ['L', 36]]) {
    set('UpperArm_' + s, 39 + o, ...range(69 + o, 73 + o))
    set('Forearm_' + s, 40 + o, 41 + o, ...range(65 + o, 68 + o))
    set('Hand_' + s, ...range(42 + o, 64 + o))
  }
  set('Neck', 110, 111, 112)
  set('Head', ...range(113, 126))
  set('Eyes', 122, 123, 124, 125)
  set('Mouth', 115, ...range(117, 121))
  return t
})()

export const JOINT = { root: 1, spine0: 34, spine3: 37, neck: 110, head: 113,
  l_upleg: 2, l_lowleg: 3, l_foot: 4, r_upleg: 18, r_lowleg: 19, r_foot: 20,
  l_uparm: 75, l_lowarm: 76, l_wrist: 78, r_uparm: 39, r_lowarm: 40, r_wrist: 42,
  l_middle1: 88, r_middle1: 52, l_ball: 8, r_ball: 24, head_null: 126 }

export async function loadHumanoitBody(url) {
  const d = await readArchive(url)
  const n = d.vertexCount
  const weights = new Float32Array(n * 8)
  for (let i = 0; i < n; i++) {
    let s = 0
    for (let q = 0; q < 8; q++) s += d.weights[i * 8 + q]
    for (let q = 0; q < 8; q++) weights[i * 8 + q] = s ? d.weights[i * 8 + q] / s : 0
  }
  d.weights = weights
  const regions = makeRegions(d)
  // Segmento dominante por vértice
  const partOfVertex = new Array(n)
  for (let i = 0; i < n; i++) {
    const acc = {}
    let best = 'Torso', bw = -1
    for (let q = 0; q < 8; q++) {
      const w = weights[i * 8 + q]
      if (!w) continue
      const p = PART_OF_JOINT[d.jointIds[i * 8 + q]]
      acc[p] = (acc[p] || 0) + w
      if (acc[p] > bw) { bw = acc[p]; best = p }
    }
    partOfVertex[i] = best
  }
  // Máscara ocular de Humanoit (regions.js): apertura del párpado y distancia al centro del iris.
  const eyeIris = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = Math.abs(d.base[i * 3]), y = d.base[i * 3 + 1], z = d.base[i * 3 + 2]
    const ocular = Math.hypot((x - 3.18) / 1.57, (y - 162.31 - 0.048 * (x - 3.18)) / 0.59)
    const mask = smooth(1.25, 0.87, ocular) * smooth(9.7, 11.4, z)
    if (mask > 0.5) {
      partOfVertex[i] = 'Eyes'
      eyeIris[i] = smooth(0.95, 0.55, Math.hypot(x - 3.18, y - 162.31))
    }
  }
  const M = new Float64Array(127 * 12), local = new Float64Array(127 * 7)
  const st = { joints: new Float64Array(381), rotations: new Float64Array(508), scales: new Float64Array(127) }
  const shape = new Float32Array(n * 3), out = new Float32Array(n * 3)
  const p = new Float32Array(204), id = new Float32Array(45)

  function generate(values, { pose = 'a', identityDelta = null } = {}) {
    const u = normalized(values)
    configure(u, pose, p, id)
    if (identityDelta) for (let i = 0; i < 45; i++) id[i] += identityDelta[i] || 0
    shape.set(d.base)
    for (let s = 0; s < 45; s++) {
      const c = id[s]
      if (!c) continue
      const w = c * d.shapeScales[s], off = s * n * 3
      for (let i = 0; i < n * 3; i++) shape[i] += d.shapes[off + i] * w
    }
    sculpt(shape, d.base, regions, u)
    jointState(d, p, st, local, 1 + 0.123 * u.headSize)
    palette(st, d.inverse, M)
    for (let v = 0, h = 0; v < shape.length; v += 3, h += 8) {
      const x = shape[v], y = shape[v + 1], z = shape[v + 2]
      let X = 0, Y = 0, Z = 0
      for (let i = h; i < h + 8; i++) {
        const w = weights[i]
        if (!w) continue
        const m = d.jointIds[i] * 12
        X += w * (M[m] * x + M[m + 1] * y + M[m + 2] * z + M[m + 3])
        Y += w * (M[m + 4] * x + M[m + 5] * y + M[m + 6] * z + M[m + 7])
        Z += w * (M[m + 8] * x + M[m + 9] * y + M[m + 10] * z + M[m + 11])
      }
      out[v] = X; out[v + 1] = Y; out[v + 2] = Z
    }
    // Escala a la altura pedida (coronilla = vértices de la cabeza original > 155 cm) y pies en y = 0
    let min = Infinity, max = -Infinity
    for (let i = 1; i < out.length; i += 3) {
      if (out[i] < min) min = out[i]
      if (d.base[i] > 155 && out[i] > max) max = out[i]
    }
    const scale = (u.height * 0.01) / (max - min)
    const positions = new Float32Array(out.length)
    for (let i = 0; i < out.length; i += 3) {
      positions[i] = out[i] * scale
      positions[i + 1] = (out[i + 1] - min) * scale
      positions[i + 2] = out[i + 2] * scale
    }
    const joints = new Float32Array(381)
    for (let i = 0; i < 381; i += 3) {
      joints[i] = st.joints[i] * scale
      joints[i + 1] = (st.joints[i + 1] - min) * scale
      joints[i + 2] = st.joints[i + 2] * scale
    }
    return { positions, joints, values: { ...values }, identity: Float32Array.from(id) }
  }

  return {
    vertexCount: n,
    uv: d.uv,
    baseIndex: d.baseIndex,
    indices: d.indices,
    jointNames: d.jointNames,
    partOfVertex,
    eyeIris,
    generate,
  }
}

// ---------------------------------------------------------------- aleatorio
function gauss(rng) {
  let u = 0, v = 0
  while (!u) u = rng()
  while (!v) v = rng()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}
const clamp = (x, a, b) => Math.max(a, Math.min(b, x))

// Perfiles de población para el creador aleatorio. Las medias van en la escala -100..100 de Humanoit.
export const PROFILES = {
  hombre: { height: [178, 7], frame: [65, 18], fullness: [-5, 30], muscle: [25, 30], bust: [-40, 15], shoulders: [20, 20], hips: [-15, 18], waist: [0, 25] },
  mujer: { height: [165, 6.5], frame: [-65, 18], fullness: [-5, 30], muscle: [-10, 25], bust: [35, 25], shoulders: [-20, 18], hips: [25, 20], waist: [-15, 22], seat: [20, 25] },
  guerrero: { height: [184, 6], frame: [75, 12], fullness: [5, 15], muscle: [75, 15], bust: [-40, 10], shoulders: [45, 18], chest: [40, 20], upperArms: [45, 20], thighs: [30, 18], neckWidth: [40, 20], waist: [-10, 15] },
  guerrera: { height: [172, 6], frame: [-50, 15], fullness: [-10, 15], muscle: [45, 18], bust: [20, 18], shoulders: [5, 15], upperArms: [20, 18], thighs: [25, 15], hips: [15, 15], waist: [-20, 15] },
  robusto: { height: [175, 7], frame: [55, 25], fullness: [65, 20], muscle: [20, 25], waist: [40, 20], neckWidth: [35, 20], thighs: [30, 20] },
  esbelto: { height: [180, 8], frame: [0, 50], fullness: [-60, 18], muscle: [-15, 20], waist: [-30, 15], legLength: [25, 20], armLength: [15, 15] },
}

export function randomHumanValues(profile = 'random', rng = Math.random) {
  if (profile === 'random' || !PROFILES[profile]) {
    const keys = Object.keys(PROFILES)
    profile = keys[Math.floor(rng() * keys.length)]
  }
  const prof = PROFILES[profile]
  const values = {}
  for (const c of controls) {
    const [mu, sd] = prof[c.id] || (c.id === 'height' ? [173, 8] : [0, 22])
    values[c.id] = Math.round(clamp(mu + sd * gauss(rng), c.min, c.max))
  }
  // Variación de identidad: cuerpo sutil + rasgos faciales (componentes 25..39) y manos.
  const identityDelta = new Float32Array(45)
  for (let i = 0; i < 20; i++) identityDelta[i] = 0.25 * gauss(rng)
  for (let i = 25; i < 40; i++) identityDelta[i] = 0.9 * gauss(rng)
  for (let i = 41; i < 45; i++) identityDelta[i] = 0.4 * gauss(rng)
  return { profile, values, identityDelta }
}

export const EYE_COLORS = ['#3b2414', '#5a3a1e', '#2f4f6f', '#4a6b3a', '#6b5a3a', '#1e1410', '#5b7d96']
export const SKIN_TONES = ['#f2d0b8', '#e8b896', '#d9a07a', '#c68863', '#a86c4a', '#8a5236', '#6b3c26', '#4a2a1b', '#f5dcc8', '#e0ac8a']
