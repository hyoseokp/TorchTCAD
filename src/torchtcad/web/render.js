'use strict'
// Orthographic device viewport. Coordinates, axes and field samples come from the deck.
const $ = (id) => document.getElementById(id)
const esc = (s) =>
  String(s ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
const colors = {
  source: '#4575bd',
  drain: '#4575bd',
  gate: '#0ca593',
  silicon: '#91bce5',
  oxide: '#c8e8ff',
  metal: '#76899f',
  body: '#aab8cf',
}
const palette = [
  '#223699',
  '#275fc2',
  '#2194d8',
  '#32c5c7',
  '#8adca4',
  '#eee685',
  '#ffb444',
  '#f5663f',
  '#aa234a',
]
const rampStops = palette.map((c) => [
  parseInt(c.slice(1, 3), 16),
  parseInt(c.slice(3, 5), 16),
  parseInt(c.slice(5), 16),
])
const clamp = (a, b, c) => Math.max(b, Math.min(c, a))
const compact = (v, n = 4) => (Number.isFinite(+v) ? String(Number((+v).toPrecision(n))) : '–')
const sci = (v, n = 3) => (Number.isFinite(v) ? v.toExponential(n).replace('e+', 'e') : '–')
const signed = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v) / 1e13)
const format = (v, unit = '', sig = 4) => {
  if (v === null || !Number.isFinite(+v)) return '–'
  if (!+v) return '0 ' + unit
  const powers = {
    '-18': 'a',
    '-15': 'f',
    '-12': 'p',
    '-9': 'n',
    '-6': 'µ',
    '-3': 'm',
    0: '',
    3: 'k',
    6: 'M',
    9: 'G',
  }
  const p = 3 * Math.floor(Math.log10(Math.abs(+v)) / 3)
  if (p < -18 || p > 9) return sci(+v, 2) + ' ' + unit
  return compact(v / 10 ** p, sig) + ' ' + powers[p] + unit
}
function shade(col, x) {
  let rgb = [1, 3, 5].map((k) => parseInt(col.slice(k, k + 2), 16))
  return (
    'rgb(' +
    rgb.map((v) => Math.round(clamp(x > 1 ? v + (255 - v) * (x - 1) : v * x, 0, 255))).join(',') +
    ')'
  )
}
function valueColor(x, lo, hi) {
  const f = clamp((x - lo) / Math.max(hi - lo, 1e-24), 0, 1) * (palette.length - 1)
  const k = Math.min(rampStops.length - 2, Math.floor(f))
  return (
    'rgb(' +
    rampStops[k].map((a, j) => Math.round(a + (rampStops[k + 1][j] - a) * (f - k))).join(',') +
    ')'
  )
}
const view = {
  yaw: -0.72,
  pitch: 0.49,
  zoom: 1,
  plane: '3d',
  grid: false,
  gate: true,
  field: 'device',
  slice: 0.5,
  points: [],
  project: null,
}
const fieldLabel = {
  device: 'Geometry',
  dop: 'Net doping',
  phi_V: 'Potential',
  n_cm3: 'Electrons',
  p_cm3: 'Holes',
  Fn_V: 'Electron QF',
  Fp_V: 'Hole QF',
  band_correction_n_V: 'Band shift n',
  band_correction_p_V: 'Band shift p',
  Qn_V: 'Quantum n',
  Qp_V: 'Quantum p',
  Si_field_V_cm: 'Si field (V/cm)',
  BTBT_recombination_A: 'BTBT net (A)',
  gate_e_transfer_A: 'Gate transfer (A)',
  trap_occupancy: 'Trap occupancy',
  J_A_cm2: 'Current |J|',
  Jn_A_cm2: 'Electron |Jₙ|',
  Jp_A_cm2: 'Hole |Jₚ|',
  E_V_m: 'Electric field |E|',
}
const coord = (v, i, j, k) => v.index[(i * (v.shape[1] || 1) + j) * (v.shape[2] || 1) + k]
function fitView() {
  view.yaw = -0.72
  view.pitch = 0.49
  view.zoom = 1
  view.slice = 0.5
  drawScene()
}
function dataFor(v, state) {
  const key = view.field
  let values = key === 'dop' ? v.doping : state && state[key]
  if (!values || key === 'device') return null
  const a = new Float64Array(values.length)
  const log = key === 'n_cm3' || key === 'p_cm3'
  let min = Infinity,
    max = -Infinity
  for (let j = 0; j < values.length; j++) {
    let m = values[j]
    if (log) m = Math.log10(Math.max(m, 1e-20))
    if (key === 'dop') m = signed(m)
    min = Math.min(min, m)
    max = Math.max(max, m)
    a[j] = m
  }
  if (key === 'dop') {
    max = Math.max(0.01, Math.abs(min), Math.abs(max))
    min = -max
  }
  const unit = key.endsWith('_A')?'A':key==='Si_field_V_cm'?'V/cm':key.endsWith('_A_cm2')
    ? 'A/cm²'
    : key === 'E_V_m'
      ? 'V/m'
      : log
        ? 'log₁₀ cm⁻³'
        : key === 'dop'
          ? 'cm⁻³'
          : key.endsWith('_V')
            ? 'V'
            : ''
  const fmt = (n) =>
    key === 'dop' ? sci(Math.sign(n) * 1e13 * (10 ** Math.abs(n) - 1), 1) : compact(n, 3)
  return { a, values, min, max, unit, fmt }
}
function drawScene() {
  const c = $('scene'),
    v = app.view
  if (!c || !v || app.mode !== 'device') return
  const rect = c.getBoundingClientRect(),
    W = rect.width,
    H = rect.height
  if (!W || !H) return
  const ctx = c.getContext('2d'),
    px = Math.min(devicePixelRatio || 1, 2)
  c.width = Math.round(W * px)
  c.height = Math.round(H * px)
  ctx.scale(px, px)
  ctx.lineJoin = 'round'
  const dim = v.mesh.dimension,
    origin = v.mesh.bounds_nm[0],
    end = v.mesh.bounds_nm[1]
  const range = [0, 1, 2].map((k) => (k < dim ? end[k] - origin[k] : 0))
  const data = dataFor(v, app.fields)
  const arch = v.metadata.architecture,
    shape = v.shape
  const targets = []
  view.points = targets
  const yl = H - 40
  const axes = v.axes,
    plane = view.plane
  const poly = (pts, fill, stroke, width = 0.6) => {
    ctx.beginPath()
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)))
    ctx.closePath()
    if (fill) {
      ctx.fillStyle = fill
      ctx.fill()
    }
    if (stroke) {
      ctx.strokeStyle = stroke
      ctx.lineWidth = width
      ctx.stroke()
    }
  }
  function line(a, b, clr = '#9badc2', w = 0.8) {
    ctx.strokeStyle = clr
    ctx.lineWidth = w
    ctx.beginPath()
    ctx.moveTo(...a)
    ctx.lineTo(...b)
    ctx.stroke()
  }
  function text(s, x, y, clr = '#50647a', size = 11, align = 'center', weight = 500) {
    ctx.font = weight + ' ' + size + 'px Segoe UI,Arial,sans-serif'
    ctx.fillStyle = clr
    ctx.textAlign = align
    ctx.textBaseline = 'middle'
    ctx.fillText(s, x, y)
  }
  const order = plane === 'xz' ? [0, 2, 1] : plane === 'yz' ? [2, 1, 0] : [0, 1, 2]
  $('slice').hidden = !(plane !== '3d' && shape && dim === 3)
  $('hideGate').hidden = plane !== '3d' || dim !== 3
  if (data) {
    $('viewLegend').innerHTML =
      '<div class="ramp"><span>' +
      data.fmt(data.min) +
      '</span><div style="background:linear-gradient(90deg,' +
      palette.join(',') +
      ')"></div><span>' +
      data.fmt(data.max) +
      ' ' +
      data.unit +
      '</span></div>'
  } else if (arch === 'gaa3d'){
    $('viewLegend').innerHTML=[['Source / drain','#c56342'],['Si sheets','#efad4c'],['Substrate','#258592'],['Spacer','#83ae59'],['Oxides','#b7c1d8']].map(([l,c])=>'<span><b class="swatch" style="background:'+c+'"></b>'+l+'</span>').join('')
  } else if (arch === 'wire') {
    $('viewLegend').innerHTML = [
      ['Si', colors.silicon],
      ['SiO₂', colors.oxide],
      ['High-k', '#b4d6c9'],
      ['Spacer', '#d3bef1'],
      ['Gate', colors.gate],
    ]
      .map(([l, c]) => '<span><b class="swatch" style="background:' + c + '"></b>' + l + '</span>')
      .join('')
  } else if (arch) {
    $('viewLegend').innerHTML = [
      ['Source / drain', colors.source],
      ['Si channel', colors.silicon],
      ['Gate', colors.gate],
      ['EOT', colors.oxide],
    ]
      .map(([l, c]) => '<span><b class="swatch" style="background:' + c + '"></b>' + l + '</span>')
      .join('')
  } else
    $('viewLegend').innerHTML =
      '<span><b class="swatch" style="background:' +
      colors.silicon +
      '"></b>Semiconductor</span><span><b class="swatch" style="background:' +
      colors.gate +
      '"></b>Contacts</span>'
  if (dim === 1) {
    const vals = data ? data.a : v.doping.map(signed)
    const min = data ? data.min : Math.min(...vals),
      max = data ? data.max : Math.max(...vals)
    const y = v.xyz_nm.map((p, i) => [p[0], vals[i], i]).sort((a, b) => a[0] - b[0])
    const loc = y.map(([x, val, i]) => [
      55 + ((x - origin[0]) / range[0] - 0.5) * (W - 112) * view.zoom + (W - 112) / 2,
      yl - 28 - ((val - min) / (max - min || 1)) * (H - 135),
      i,
    ])
    for (let j = 0; j < 5; j++) {
      const yp = yl - 28 - (j * (H - 135)) / 4
      line([55, yp], [W - 56, yp], '#d6e3eb')
      text(compact(min + (j * (max - min)) / 4, 3), 45, yp, undefined, 10, 'right')
    }
    for (let i = 1; i < loc.length; i++) {
      const p = loc[i - 1],
        q = loc[i]
      const shade = data
        ? valueColor((vals[p[2]] + vals[q[2]]) / 2, min, max)
        : vals[p[2]] >= 0
          ? colors.source
          : '#c26778'
      line(p.slice(0, 2), q.slice(0, 2), shade, 2.3)
      if (view.grid) line([p[0], yl - 24], [p[0], yl - 20], '#536984')
      targets.push(q)
    }
    text('Position x (nm)', W / 2, yl - 8)
    text(
      data ? fieldLabel[view.field] + '  ·  ' + data.unit : 'Net doping  ·  signed log scale',
      53,
      65,
      '#243c59',
      12,
      'left',
      600,
    )
    return
  }
  // Build only exterior cell faces on a rectilinear mesh.
  let bounds = (v0, v1, j) => v1[j] - v0[j]
  let xdim = order[0],
    ydim = order[1],
    cut = order[2]
  const three = dim === 3 && plane === '3d'
  const sy = Math.sin(view.yaw),
    cy = Math.cos(view.yaw),
    cp = Math.cos(view.pitch),
    sp = Math.sin(view.pitch)
  function transform(p) {
    const x = p[0] - origin[0] - range[0] / 2,
      y = p[1] - origin[1] - range[1] / 2,
      z = dim === 3 ? p[2] - origin[2] - range[2] / 2 : 0
    if (!three)
      return [p[xdim] - origin[xdim] - range[xdim] / 2, -(p[ydim] - origin[ydim] - range[ydim] / 2), 0]
    const u = sy * x + cy * z
    return [cy * x - sy * z, sp * u - cp * y, cp * u + sp * y]
  }
  const off = three && arch ? 1.3 * (v.metadata.eot_nm || 1) : 0
  const mx = three ? Math.abs(cy) * range[0] + Math.abs(sy) * (range[2] + 2 * off) : range[xdim]
  const my = three
    ? (range[1] + 2 * off) * cp + sp * (Math.abs(sy) * range[0] + Math.abs(cy) * (range[2] + 2 * off))
    : range[ydim]
  const scale = Math.min((W - 114) / mx, (H - (three ? 104 : 138)) / my) * view.zoom
  const cx = W * 0.49,
    centre = H * 0.51 + (three ? 5 : 0)
  const proj = (p) => {
    const [a, b] = transform(p)
    return [cx + scale * a, centre + scale * b]
  }
  const mid = range.map((r, j) => r / 2 + (origin[j] || 0))
  const light = [sy * cp, sp, cy * cp]
  let surfaces = []
  function face(pts, c, stroke, opacity = 1, above = 0) {
    surfaces.push({
      pts: pts.map(proj),
      c,
      stroke,
      opacity,
      d: pts.reduce((d, p) => d + transform(p)[2], 0) / pts.length + above,
    })
  }
  function block(lo, hi, col, stroke = '#203f642b', alpha = 1, above = 0) {
    for (let a = 0; a < 3; a++) {
      const i = (a + 1) % 3,
        j = (a + 2) % 3
      let pts = [
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0],
      ].map(([r, s]) => {
        const p = lo.slice()
        p[a] = light[a] > 0 ? hi[a] : lo[a]
        p[i] = r ? hi[i] : lo[i]
        p[j] = s ? hi[j] : lo[j]
        return p
      })
      face(pts, shade(col, a === 1 ? 1.18 : a === 0 ? 0.74 : 0.93), stroke, alpha, above)
    }
  }
  let labels = []
  function label(s, p, dx, dy, c) {
    const [x, y] = proj(p),
      tx = clamp(x + dx, 53, W - 70),
      ty = clamp(y + dy, 62, H - 47)
    labels.push({ s, x, y, tx, ty, c })
  }
  if (three) {
    const floor = origin[1] - 2.6
    const longest = Math.max(...range)
    const g = Math.pow(10, Math.floor(Math.log10(longest / 8))) * 2
    const step = g * scale < 20 ? g * 2.5 : g
    for (let i = -20; i <= 20; i++) {
      line(
        proj([mid[0] - longest, floor, mid[2] + i * step]),
        proj([mid[0] + longest, floor, mid[2] + i * step]),
        '#829fb520',
        0.7,
      )
      line(
        proj([mid[0] + i * step, floor, mid[2] - longest]),
        proj([mid[0] + i * step, floor, mid[2] + longest]),
        '#829fb520',
        0.7,
      )
    }
  }
  if (three && arch==='gaa3d' && v.stack_surfaces){
    const paints=['#efad4c','#c56342','#258592','#b7c1d8','#8093c7','#83ae59','#bed4db']
    for(let k=0;k<v.stack_surfaces.length;k++){
      if ((k===3 || k===4) && (!view.gate || data)) continue
      if (k===5 && data) continue
      if(data&&k===6&&view.field!=='phi_V')continue
      for(const ids of v.stack_surfaces[k]){
        const xyz=ids.map(i=>v.xyz_nm[i])
        const col=data?valueColor(ids.reduce((s,i)=>s+data.a[i],0)/3,data.min,data.max):paints[k]
        const alpha = k === 3 || k === 4 ? 0.08 : 1
        face(xyz,col,view.grid?'#16375059':col,alpha)
      }
    }
    const a=v.metadata.channel_start_nm,b=v.metadata.channel_end_nm
    if(W>430&&H>240&&!data&&view.zoom<1.26){
      label('Source',[a*.3,end[1],range[2]*.45],-61,-21,colors.source)
      label('Drain',[b+.65*a,end[1],range[2]*.5],64,-25,colors.source)
      label('Body',[.5*(a+b),origin[1]+3,.5*range[2]],70,8,'#258592')
    }
  } else if (three && arch && v.metadata.template && !data && !view.grid && shape) {
    const a = v.metadata.channel_start_nm,
      b = v.metadata.channel_end_nm
    const h = v.metadata.height_nm,
      w = v.metadata.width_nm,
      ext = a,
      ox = v.metadata.eot_nm,
      wrap = arch === 'gaa'
    const sheets = v.metadata.sheets || 1,
      dy = sheets === 1 ? 0 : (range[1] - h) / (sheets - 1)
    if (arch === 'stack') {
      const roll = v.metadata.stack_offset_nm,
        x0 = a - v.metadata.spacer_nm,
        x1 = b + v.metadata.spacer_nm
      block([0, 0, 0], [x0, range[1], range[2]], colors.source)
      block([x1, 0, 0], [end[0], range[1], range[2]], colors.source)
      for (let level = 0; level < sheets; level++) {
        const yy = v.metadata.pitch_nm * level,
          top = yy + 2 * roll + h
        block([x0, yy + roll, roll], [x1, yy + roll + h, roll + w], colors.silicon, '#456da24a')
        if (view.gate) {
          block([a, yy, 0], [b, top, range[2]], colors.oxide, '#6296b4af', 0.62, 1)
          block(
            [a + 0.28, yy - 0.18, -0.18],
            [b - 0.28, top + 0.18, range[2] + 0.18],
            colors.gate,
            '#006252a8',
            0.68,
            2.4,
          )
        }
      }
      if (view.gate && W > 430 && H > 240) {
        label('Source', [x0 * 0.5, range[1], range[2] * 0.45], -82, -23, colors.source)
        label('Drain', [(x1 + end[0]) * 0.5, range[1], range[2] * 0.57], 70, -24, colors.source)
        label('Gate', [(a + b) / 2, range[1], range[2] * 0.3], -16, -56, colors.gate)
      }
    } else {
      for (let sheet = 0; sheet < sheets; sheet++) {
        const y = sheet * dy
        block([0, y, 0], [a, y + h, w], colors.source)
        block([a, y, 0], [b, y + h, w], colors.silicon)
        block([b, y, 0], [end[0], y + h, w], colors.source)
        if (view.gate) {
          const oxlo = wrap ? y - ox : y
          block([a, oxlo, -ox], [b, y + h + ox, w + ox], colors.oxide, '#4f799c65', 0.64, 2.6)
          const pad = 0.55
          block(
            [a + 0.16, wrap ? oxlo - pad : oxlo, -ox - pad],
            [b - 0.16, y + h + ox + pad, w + ox + pad],
            colors.gate,
            '#006052b5',
            0.78,
            5.3,
          )
          // Front edge showing the oxide strip at the gate boundary.
          for (const x of [a + 0.22, b - 0.22]) {
            for (const s of [0, 1]) {
              const z = s ? w + ox + 0.55 : -ox - 0.55
              if (light[2] > 0 === !!s)
                face(
                  [
                    [x, y, z],
                    [x + 0.15, y, z],
                    [x + 0.15, y + h + ox + 0.55, z],
                    [x, y + h + ox + 0.55, z],
                  ],
                  '#c9fff6',
                  null,
                  0.52,
                  7,
                )
            }
          }
          for (const x of [0, end[0] - 0.85]) {
            block(
              [x, y - 0.2, -0.2],
              [x + 0.85, y + h + 0.2, w + 0.2],
              colors.metal,
              '#2e405555',
              0.96,
              2,
            )
          }
        }
      }
      if (view.gate && H > 290 && W > 400 && view.zoom <= 1.26) {
        label('Source', [a * 0.4, range[1], w * 0.58], -85, -55, colors.source)
        label('Drain', [b + ext * 0.68, range[1], w * 0.6], 100, -15, colors.drain)
        label('Gate', [(a + b) / 2, range[1] + ox + 1, w * 0.26], -32, -59, colors.gate)
      }
    }
  } else if (shape) {
    const n = shape
    const filled = (q) => {
      for (let j = 0; j < dim; j++) {
        if (q[j] < 0 || q[j] >= n[j] - 1) return false
      }
      return (
        !v.occupancy ||
        !!v.occupancy[(q[0] * (n[1] - 1) + q[1]) * (dim === 3 ? n[2] - 1 : 1) + (dim === 3 ? q[2] : 0)]
      )
    }
    const sample = (p) => coord(v, p[0], p[1], p[2] || 0)
    const slice = dim === 3 ? Math.round(view.slice * (n[cut] - 1)) : 0
    if (!three && dim === 3) {
      $('sliceName').textContent = 'XYZ'[cut]
      $('sliceText').textContent = compact(axes[cut][slice], 3) + ' nm'
      Object.assign($('sliceValue'), { max: n[cut] - 1, value: slice })
    }
    const dims = three ? [0, 1, 2] : [cut]
    let maxD = 0
    for (const x of v.doping) maxD = Math.max(maxD, Math.abs(x))
    for (const a of dims) {
      const i = three ? (a + 1) % 3 : xdim,
        j = three ? (a + 2) % 3 : ydim
      const side = light[a] > 0 ? 1 : -1,
        ss = three ? n[a] : 1
      for (let s = 0; s < ss; s++)
        for (let h = 0; h < n[i] - 1; h++)
          for (let w = 0; w < n[j] - 1; w++) {
            const p = [0, 0, 0]
            p[i] = h
            p[j] = w
            p[a] = three ? s : slice
            const ids = [
              [0, 0],
              [1, 0],
              [1, 1],
              [0, 1],
            ].map(([dh, dw]) => {
              const q = p.slice()
              q[i] += dh
              q[j] += dw
              return sample(q)
            })
            if (ids.some((id) => id === undefined || id < 0)) continue
            if (dim === 3) {
              const lower = p.slice()
              lower[a] -= 1
              if (three) {
                if (side === 1 ? !filled(lower) || filled(p) : !filled(p) || filled(lower)) continue
              } else if (!filled(lower) && !filled(p)) continue
            } else if (!filled(p)) continue
            const pos = ids.map((id) => v.xyz_nm[id])
            const val = data ? ids.reduce((r, id) => r + data.a[id], 0) / 4 : 0
            const dop = ids.reduce((r, id) => r + v.doping[id], 0) / 4
            let color = data
              ? valueColor(val, data.min, data.max)
              : maxD && Math.abs(dop) > maxD * 0.35
                ? colors.source
                : colors.silicon
            if (!data && arch === 'planar' && dop < 0) color = '#93b9d3'
            if (!data && v.material_ids && v.materials) {
              const mat =
                dim === 2 && v.cell_regions
                  ? v.region_dict[v.cell_regions[p[0] * (n[1] - 1) + p[1]]]?.material
                  : v.materials[v.material_ids[ids[0]]]
              if (mat === 'spacer' || mat === 'Si3N4') color = '#d3bef1'
              if (mat === 'SiO2') color = colors.oxide
              if (mat === 'high_k' || mat === 'HfO2') color = '#b4d6c9'
            }
            if (!data && three) color = shade(color, a === 1 ? 1.2 : a === 0 ? 0.77 : 0.9)
            face(pos, color, view.grid ? '#14355b9c' : color, 1)
            if (!three && targets.length < 320000)
              for (let k = 0; k < 4; k++) targets.push([...proj(pos[k]), ids[k]])
          }
    }
    if (!three) {
      const x0 = cx - (scale * mx) / 2,
        x1 = cx + (scale * mx) / 2,
        y0 = centre + (scale * my) / 2
      if (!data && view.gate) {
        v.contact_nodes.forEach((list, l) => {
          let pts = list
            .filter((id) => dim < 3 || Math.abs(v.xyz_nm[id][cut] - axes[cut][slice]) < 1e-5)
            .map((id) => proj(v.xyz_nm[id]))
          if (pts.length > 1) {
            let xs = pts.map((p) => p[0]),
              ys = pts.map((p) => p[1])
            let a = [Math.min(...xs), Math.min(...ys)],
              b = [Math.max(...xs), Math.max(...ys)]
            if (Math.abs(a[0] - b[0]) < 0.02 || Math.abs(a[1] - b[1]) < 0.02)
              surfaces.push({
                pts: [a, b],
                stroke:
                  v.contacts[l].kind === 'gate' || v.contacts[l].name === 'gate'
                    ? colors.gate
                    : '#33476a',
                w: 4,
                d: 1e8,
                opacity: 1,
              })
          }
        })
      }
      for (let k = 0; k <= 4; k++)
        text(compact(origin[xdim] + (mx * k) / 4, 3), x0 + ((x1 - x0) * k) / 4, y0 + 14)
      for (let k = 0; k <= 2; k++)
        text(
          compact(origin[ydim] + (my * k) / 2, 3),
          x0 - 9,
          y0 - (k * scale * my) / 2,
          '#637c90',
          10,
          'right',
        )
      text('xyz'[xdim] + ' (nm)', cx, y0 + 30)
    }
  } else {
    for (const element of v.cells) {
      const items =
        dim === 2
          ? [element]
          : [
              [element[0], element[1], element[2]],
              [element[0], element[1], element[3]],
              [element[1], element[2], element[3]],
              [element[2], element[0], element[3]],
            ]
      for (const ids of items) {
        const c = data
          ? valueColor(ids.reduce((q, id) => q + data.a[id], 0) / ids.length, data.min, data.max)
          : colors.silicon
        face(
          ids.map((id) => v.xyz_nm[id]),
          c,
          view.grid ? '#203a6588' : c,
        )
      }
    }
  }
  surfaces
    .sort((a, b) => a.d - b.d)
    .forEach((s) => {
      ctx.globalAlpha = s.opacity
      poly(s.pts, s.c, s.stroke, s.w || 0.78)
    })
  ctx.globalAlpha = 1
  for (const a of labels) {
    let len = 19
    line([a.x, a.y], [a.tx, a.ty + (a.ty < a.y ? 9 : -9)], '#647c92', 0.9)
    ctx.beginPath()
    ctx.arc(a.x, a.y, 2.9, 0, Math.PI * 2)
    ctx.fillStyle = a.c
    ctx.fill()
    ctx.strokeStyle = 'white'
    ctx.lineWidth = 1
    ctx.stroke()
    ctx.font = '600 12px Segoe UI,Arial,sans-serif'
    const width = ctx.measureText(a.s).width + 16
    ctx.fillStyle = 'rgba(255,255,255,.95)'
    ctx.beginPath()
    ctx.roundRect(a.tx - width / 2, a.ty - 10, width, 20, 5)
    ctx.fill()
    ctx.strokeStyle = '#d4e1eb'
    ctx.lineWidth = 0.9
    ctx.stroke()
    text(a.s, a.tx, a.ty, '#233f56', 12, 'center', 600)
  }
  if (three && W > 460 && H > 230) {
    const b = [42, H - 46]
    for (let [i, col] of ['#d35856', '#118a71', '#4b78c6'].entries()) {
      let p = mid.slice()
      p[i] += 22 / scale
      const a = proj(p),
        dir = [a[0] - cx, a[1] - centre],
        end = [b[0] + dir[0], b[1] + dir[1]]
      line(b, end, col, 1.6)
      text('XYZ'[i], b[0] + dir[0] * 1.41, b[1] + dir[1] * 1.41, col, 10, 'center', 650)
    }
  }
  if (three && W > 500 && H > 270) {
    const span = 54 / scale
    const factor = 10 ** Math.floor(Math.log10(span))
    const nm = [1, 2, 5, 10]
      .map((p) => p * factor)
      .reduce((a, b) => (Math.abs(b - span) < Math.abs(a - span) ? b : a))
    const x = W - 17,
      y = H - 14
    line([x - nm * scale, y], [x, y], '#657990', 1.8)
    text(nm + ' nm', x - (nm * scale) / 2, y - 12, '#586f84', 10)
  }
}
function wireScene() {
  let drag = null
  const c = $('scene')
  c.onpointerdown = (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw: view.yaw, pitch: view.pitch }
    c.setPointerCapture(e.pointerId)
  }
  c.onpointerup = () => (drag = null)
  c.onpointercancel = () => (drag = null)
  c.onpointermove = (e) => {
    if (drag && view.plane === '3d' && app.view?.mesh.dimension === 3) {
      view.yaw = drag.yaw + (e.clientX - drag.x) * 0.012
      view.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.009, 0.06, 1.48)
      drawScene()
      return
    }
    const tip = $('probe')
    tip.hidden = true
    if (!view.points.length || (view.plane === '3d' && app.view.mesh.dimension === 3)) return
    const bounds = c.getBoundingClientRect(),
      x = e.clientX - bounds.x,
      y = e.clientY - bounds.y
    let dist = 1000,
      id = -1
    for (let [a, b, i] of view.points) {
      let d = (a - x) ** 2 + (b - y) ** 2
      if (d < dist) {
        id = i
        dist = d
      }
    }
    if (id >= 0) {
      const val =
        view.field === 'dop' || view.field === 'device'
          ? app.view.doping[id]
          : app.fields?.[view.field]?.[id]
      tip.innerHTML =
        esc(app.view.xyz_nm[id].map((v) => compact(v, 3)).join(', ')) +
        ' nm<br>' +
        esc(fieldLabel[view.field === 'device' ? 'dop' : view.field]) +
        '  ' +
        sci(val)
      tip.style.left = clamp(x + 10, 0, bounds.width - 165) + 'px'
      tip.style.top = Math.max(0, y - 53) + 'px'
      tip.hidden = false
    }
  }
  c.onpointerleave = () => ($('probe').hidden = true)
  c.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault()
      view.zoom = clamp(view.zoom * Math.exp(-0.001 * e.deltaY), 0.4, 4)
      drawScene()
    },
    { passive: false },
  )
  $('zoomPlus').onclick = () => {
    view.zoom = Math.min(4, view.zoom * 1.24)
    drawScene()
  }
  $('zoomMinus').onclick = () => {
    view.zoom = Math.max(0.4, view.zoom / 1.24)
    drawScene()
  }
  $('homeBtn').onclick = fitView
  $('hideGate').onclick = () => {
    view.gate = !view.gate
    $('hideGate').classList.toggle('selected', !view.gate)
    drawScene()
  }
  $('meshBtn').onclick = () => {
    view.grid = !view.grid
    $('meshBtn').classList.toggle('selected', view.grid)
    drawScene()
  }
  $('sliceValue').oninput = (e) => {
    view.slice = Number(e.target.value) / Math.max(1, Number(e.target.max))
    drawScene()
  }
  $('expand').onclick = () => {
    $('viewer').classList.toggle('full')
    requestAnimationFrame(drawScene)
  }
  $('field').onchange = (e) => {
    view.field = e.target.value
    drawScene()
  }
  $('planes').onclick = (e) => {
    const b = e.target.closest('button')
    if (b && !b.disabled) plane(b.dataset.plane)
  }
  new ResizeObserver(() => drawScene()).observe($('scene'))
}
function plane(p) {
  view.plane = p
  view.slice = 0.5
  view.zoom = 1
  for (const b of $('planes').children) b.classList.toggle('selected', b.dataset.plane === p)
  drawScene()
}
