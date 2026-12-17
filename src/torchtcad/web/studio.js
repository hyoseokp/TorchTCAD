'use strict'
const ICONS = {
  cube: 'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5M12 12v10',
  chip: 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  target: 'M12 2a10 10 0 1 0 10 10 M12 6a6 6 0 1 0 6 6 M12 12l9-9m-4 0v4h4',
  tiles: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  history: 'M3 4v5h5M4 8a9 9 0 1 1-1 6M12 7v5l3 2',
  help: 'M12 2a10 10 0 1 0 .01 0M9 9a3 3 0 1 1 4 3q-1 .4-1 2M12 17h.01',
  info: 'M12 2a10 10 0 1 0 .01 0M12 11v6m0-10h.01',
  next: 'm9 5 7 7-7 7',
  down: 'm5 9 7 7 7-7',
  folder: 'M3 19V5h7l2 2h8v4M3 19l3-8h16l-3 8z',
  code: 'm7 7-5 5 5 5m10-10 5 5-5 5m-3-14-4 18',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  cpu: 'M3 5h18v12H3zM9 21h6m-3-4v4M6 9h5v4H6zM15 10h2m-2 3h2',
  play: 'M6 3v18l15-9z',
  stop: 'M5 5h14v14H5z',
  reset: 'M3 10a9 9 0 1 1 1 7M3 4v6h6',
  grid: 'M3 3h18v18H3z M9 3v18m6-18v18M3 9h18M3 15h18',
  fit: 'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',
  layers: 'm2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  eye: 'M2 12q10-16 20 0-10 16-20 0M12 9a3 3 0 1 0 .01 0',
  chart: 'M3 4v16h18M6 16c11 0 6-10 14-12M6 11l6-4',
  camera: 'M3 7h4l2-3h6l2 3h4v13H3zM12 9a4 4 0 1 0 .01 0',
  close: 'M6 6l12 12M18 6 6 18',
  bolt: 'M13 2 4 14h7l-1 8 10-13h-8z',
  tune: 'M3 7h6m4 0h8M3 17h11m4 0h3M11 5a2 2 0 1 0 .01 0M16 15a2 2 0 1 0 .01 0',
  nodes: 'M6 3a3 3 0 1 0 .01 0M18 9a3 3 0 1 0 .01 0M6 15a3 3 0 1 0 .01 0M9 7l6 4M9 17l6-4',
  checked: 'M21 6 9 18l-6-6',
  save: 'M4 3h13l3 3v15H4z M8 3v6h8V3M8 21v-8h8v8',
  list: 'M8 5h13M8 12h13M8 19h13M3 5h.2M3 12h.2M3 19h.2',
  spark: 'M12 2q-1 9-10 10 9 1 10 10 1-9 10-10-9-1-10-10Z',
}
function ico(k) {
  return '<i data-icon="' + k + '"></i>'
}
function icons() {
  for (const item of document.querySelectorAll('i[data-icon]:empty')) {
    const d = ICONS[item.dataset.icon] || ICONS.info
    item.innerHTML =
      '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="' +
      d +
      '"/></svg>'
  }
}
const offline = !!window.TC_DEMO,
  app = {
    mode: 'device',
    template: 'gaa',
    view: null,
    fields: null,
    solution: null,
    custom: null,
    selected: 0,
    table: 'dc',
    scale: 'linear',
    signal: '',
    backend: 'cpu',
    busy: false,
    job: null,
    design: null,
    batch: null,
    readonly: offline,
    pending: false,
    token: 0,
    variant: 'run',
    serial: 0,
  }
const titles = {
  stack: 'Stacked GAA',
  gaa3d: 'Full 3D GAA',
  wire: 'Cylindrical GAA',
  gaa: 'GAA nanosheet',
  finfet: 'FinFET',
  planar: 'Planar MOSFET',
  double_gate: 'Double gate',
  pn: 'PN junction',
  moscap: 'MOS capacitor',
  resistor: '3D resistor',
  custom: 'Custom deck',
}
const config = {
  pts_cm3: ['PTS density / cm⁻³',''],
  length_nm: ['Gate length', 'nm'],
  width_nm: ['Sheet width', 'nm'],
  diameter_nm: ['Diameter', 'nm'],
  shell_nm: ['Gate shell', 'nm'],
  height_nm: ['Thickness', 'nm'],
  eot_nm: ['EOT', 'nm'],
  extension_nm: ['Extension', 'nm'],
  underlap_nm: ['Underlap', 'nm'],
  junction_nm: ['Junction σ', 'nm'],
  workfunction_V: ['Gate offset', 'V'],
  channel_cm3: ['Channel  /  cm⁻³', ''],
  sd_cm3: ['S / D  /  cm⁻³', ''],
  doping_cm3: ['Net doping  /  cm⁻³', ''],
  transition_nm: ['Transition', 'nm'],
  area_nm2: ['Area', 'nm²'],
  spacer_nm: ['Spacer', 'nm'],
  il_nm: ['SiO₂ layer', 'nm'],
  highk_nm: ['High-k layer', 'nm'],
  pitch_nm: ['Stack pitch', 'nm'],
  sheets: ['Sheets', ''],
  depth_nm: ['Si depth', 'nm'],
  intervals: ['Intervals', ''],
  steps: ['Points', ''],
  temp: ['Temperature', 'K'],
  drain: ['Drain voltage', 'V'],
  start: ['Start', 'V'],
  stop: ['Stop', 'V'],
  freq: ['AC frequencies  /  Hz', ''],
  minimum_drive: ['Min. drive', '%'],
  fraction: ['Max. leakage', '%'],
  maxiter: ['Steps', ''],
  resolution: ['Mesh scale', ''],
  fine: ['Fine mesh scale', ''],
}
const defaults = {
  gaa3d: {length_nm:12, width_nm:15, height_nm:5, pts_cm3:6e18},
  wire: {
    length_nm: 20,
    diameter_nm: 6,
    il_nm: 0.4,
    highk_nm: 2.82,
    shell_nm: 0.5,
    channel_cm3: 1e15,
    workfunction_V: -0.21,
  },
  stack: {
    length_nm: 20,
    width_nm: 14,
    height_nm: 5,
    extension_nm: 10,
    sheets: 3,
    pitch_nm: 14,
    spacer_nm: 4,
    underlap_nm: 0,
    il_nm: 0.5,
    highk_nm: 2.5,
    workfunction_V: -0.08,
    junction_nm: 1.5,
    channel_cm3: 1e16,
    sd_cm3: 1e19,
  },
  gaa: {
    length_nm: 20,
    width_nm: 15,
    height_nm: 6,
    eot_nm: 1,
    extension_nm: 10,
    underlap_nm: 0,
    sheets: 1,
    pitch_nm: 14,
    workfunction_V: -0.08,
    junction_nm: 1.5,
    channel_cm3: 1e16,
    sd_cm3: 1e19,
  },
  finfet: {
    length_nm: 20,
    width_nm: 7,
    height_nm: 22,
    eot_nm: 1,
    extension_nm: 10,
    underlap_nm: 0,
    workfunction_V: -0.08,
    junction_nm: 1.5,
    channel_cm3: 1e16,
    sd_cm3: 1e19,
  },
  planar: {
    length_nm: 20,
    width_nm: 1000,
    height_nm: 32,
    eot_nm: 1,
    extension_nm: 10,
    underlap_nm: 0,
    workfunction_V: -0.08,
    junction_nm: 1.5,
    channel_cm3: 1e16,
    sd_cm3: 1e19,
  },
  double_gate: {
    length_nm: 20,
    width_nm: 1000,
    height_nm: 6,
    eot_nm: 1,
    extension_nm: 10,
    underlap_nm: 0,
    workfunction_V: -0.08,
    junction_nm: 1.5,
    channel_cm3: 1e16,
    sd_cm3: 1e19,
  },
  pn: { length_nm: 2000, transition_nm: 10, area_nm2: 1e6, intervals: 501, doping_cm3: 1e17 },
  moscap: { depth_nm: 400, eot_nm: 1.8, area_nm2: 1e6, workfunction_V: 0, doping_cm3: -1e17 },
  resistor: { length_nm: 500, width_nm: 100, height_nm: 60, doping_cm3: 1e17 },
}
const transfers = ['gaa', 'stack', 'planar', 'finfet', 'double_gate', 'wire']
const initialInputs = (name) => {
  if (name==='gaa3d') return {...defaults.gaa3d, body:'bulk', leakage:'off', grid:'tiny', stackOperator:'direct',
    drain:.7,start:0,stop:.7,steps:3,ac:false,quantum:true,temp:300,vsat:false,fermi:false,learned:false,
    variable:'length_nm',values:'11.5, 12, 12.5'}
  let t = transfers.includes(name)
  const limits = t
    ? [0, 0.7, 15]
    : name === 'pn'
      ? [-0.3, 0.55, 18]
      : name === 'moscap'
        ? [-0.8, 1.2, 21]
        : [0, 0.2, 5]
  return {
    ...defaults[name],
    start: limits[0],
    stop: limits[1],
    steps: limits[2],
    polarity: 'n',
    drain: 0.7,
    temp: 300,
    ac: name === 'moscap' || name === 'gaa' || name === 'wire',
    fermi: name === 'wire',
    freq: '1000000',
    resolution: name === 'stack' ? 0.5 : 1,
    quantum: name === 'wire',
    learned: false,
    vsat: t,
    variable: t ? 'length_nm' : name === 'moscap' ? 'eot_nm' : 'length_nm',
    values: t ? '16, 18, 20, 22, 24' : name === 'moscap' ? '1, 1.5, 2.0' : '250, 500, 750',
  }
}
app.inputs = initialInputs('gaa')
app.search = { fraction: 75, maxiter: 18, resolution: 0.68, fine: 1.4, learned: false }
let toastID
function toast(text, duration = 5200) {
  $('notification').textContent = text
  $('notification').hidden = false
  clearTimeout(toastID)
  toastID = setTimeout(() => ($('notification').hidden = true), duration)
}
function status(text, type = '', detail = '') {
  $('jobLamp').className = 'lamp ' + type
  $('footText').textContent = text
  $('footRight').textContent = detail
}
function badge(txt, style = '') {
  const b = $('stateBadge')
  b.textContent = txt
  b.className = 'badge ' + style
}
function modal(title, body) {
  $('modalTitle').textContent = title
  $('modalBody').innerHTML = body
  icons()
  if (!$('modal').open) $('modal').showModal()
}
function closeModal() {
  $('modal').close()
}
async function fetchJSON(path, req) {
  if (offline) {
    if (path === '/api/demo/gaa') return window.TC_DEMO.gaa
    if (path.startsWith('/api/demo/')) return window.TC_DEMO[path.split('/').pop()]
    throw Error('Interactive archive. Use the installed Studio for live calculations.')
  }
  const r = await fetch(
    path,
    req
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req) }
      : {},
  )
  let data
  try {
    data = await r.json()
  } catch {
    throw Error('Studio returned ' + r.status + '. See the server log.')
  }
  if (!r.ok) throw Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail))
  return data
}
function download(filename, text, type = 'application/json') {
  const blob = new Blob([text], { type }),
    url = URL.createObjectURL(blob),
    a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
const kv = (a, b) => '<div class="kv"><span>' + a + '</span><b>' + b + '</b></div>'
const options = (obj, v) =>
  Object.entries(obj)
    .map(
      ([k, n]) =>
        '<option value="' +
        esc(k) +
        '" ' +
        (String(k) === String(v) ? 'selected' : '') +
        '>' +
        esc(n) +
        '</option>',
    )
    .join('')
const inp = (k, v, caption = null, wide = false, disabled = false) => {
  const [lbl, unit] = config[k] || [caption, '']
  let value = typeof v === 'number' && Math.abs(v) > 1e6 ? v.toExponential(2) : v
  return (
    '<label class="inputLabel ' +
    (wide ? 'wide' : '') +
    '"><span>' +
    esc(caption || lbl) +
    '</span><input type="' +
    (['freq', 'values'].includes(k) ? 'text' : 'number') +
    '" class="' +
    (!unit ? 'noUnit' : '') +
    '" name="' +
    esc(k) +
    '" step="any" value="' +
    esc(value) +
    '" ' +
    (disabled ? 'disabled' : '') +
    '>' +
    (!unit ? '' : '<small class="unit">' + unit + '</small>') +
    '</label>'
  )
}
function sel(k, name, obj, v) {
  return (
    '<div class="fieldRow"><span>' +
    name +
    '</span><select name="' +
    k +
    '" aria-label="' +
    name +
    '">' +
    options(obj, v) +
    '</select></div>'
  )
}
function check(k, label, active, disabled = false) {
  return (
    '<label class="checkrow"><input type="checkbox" name="' +
    k +
    '" ' +
    (active ? 'checked' : '') +
    (disabled ? ' disabled' : '') +
    '>' +
    label +
    '</label>'
  )
}
function group(s) {
  return '<div class="group">' + s + '</div>'
}
function section(title, icoName, body, open = true) {
  return (
    '<details ' +
    (open ? 'open' : '') +
    '><summary>' +
    ico(icoName) +
    esc(title) +
    '</summary>' +
    body +
    '</details>'
  )
}
const families = {
  single: 'Single sheet',
  bulk: 'Three sheets · bulk + leakage',
  isolated: 'Three sheets · isolated',
  'stackdg-anchored': 'Three sheets · StackDG anchored',
  stackdg: 'Three sheets · StackDG',
}
function stackStudy(v) {
  const learned = v.startsWith('stackdg')
  return {study: v, fraction: 70, maxiter: 20, length_nm:12, width_nm:15, height_nm:5,
          screen: learned ? 'coarse' : 'tiny', reference: learned ? 'intermediate' : 'coarse'}
}
function stackEditor(q) {
  const learned = q.study.startsWith('stackdg')
  const grids = {tiny:'Preview · 4,020', coarse:'Coarse · 8,759'}
  const refs = {intermediate:'Mid · 18,775', control:'Control · 36,987'}
  const choices = q.screen === 'tiny' ? {coarse:grids.coarse, ...refs} : refs
  return section('Starting shape','cube',
     group(inp('length_nm',q.length_nm)+inp('width_nm',q.width_nm)+inp('height_nm',q.height_nm)) +
     kv('Length','10.75 – 13.25 nm')+kv('Sheet width','13.25 – 16.75 nm')+kv('Thickness','4.5 – 5.5 nm')) +
   section('Maximize ON current','target',
     group(inp('fraction',q.fraction,'OFF budget')+inp('maxiter',q.maxiter)) +
     kv('Vd','0.70 V') + kv('Vg · OFF / ON','0 / 0.70 V') +
     '<p class="hint">OFF drain current as a percentage of the starting value. Combined silicon cross-section cannot increase.</p>') +
   section('Independent check','grid',
     (learned ? kv('Search',grids.coarse) : sel('screen','Search',grids,q.screen)) +
     sel('reference','Verify',choices,q.reference) +
     '<p class="hint">The reference uses two fresh 15-point sweeps on the finer mesh. CPU verification can take several minutes.</p>')
}
function stackSketch(q) {
  const {length_nm:L, width_nm:W, height_nm:H}=q
  const u=4.6, top=42, B=W+6, T=L+24, bulk=q.study==='bulk'
  const y=v=>25+(top-v)*u
  const left=lo=>compact(lo,5)
  function pane(mid, width, name, axis) {
    const at=a=>mid+(a-width/2)*u
    const color={si:'#077e79', hk:'#9cc4df',ox:'#e0eaf4',metal:'#294964',substrate:'#8aa4bd',sd:'#5475a2',spacer:'#abc8cf'}
    const rect=(a,b,w,h,k)=>'<rect x="'+at(a)+'" y="'+y(b+h)+'" width="'+u*w+'" height="'+u*h+'" fill="'+color[k]+'"/>'
    const text=(a,b,t)=>'<text x="'+a+'" y="'+b+'" font-size="12" text-anchor="middle" fill="currentColor">'+t+'</text>'
    let s=text(mid,15,name)+rect(0,-10,width,6,'substrate')+rect(0,-4,width,4,'ox')
    if(axis) {
      s+=rect(0,0,width,30+H+6,'metal')
      for(let i=0;i<3;i++){
        const lo=15*i
        s+=rect(0,lo,B,H+6,'hk')+rect(2.5,lo+2.5,W+1,H+1,'ox')
        const points=[[1,0],[W-1,0],[W,1],[W,H-1],[W-1,H],[1,H],[0,H-1],[0,1]]
        s+='<polygon points="'+points.map(([a,b])=>at(a+3)+','+y(lo+3+b)).join(' ')+'" fill="'+color.si+'"/>'
      }
      s+=text(mid,284,'W = '+left(W)+' nm')
    } else {
      s+=rect(0,0,T,H+36,'spacer')+rect(12,0,L,H+36,'metal')
      for(const x of [0,T-8])s+=rect(x,bulk?-4:0,8,H+(bulk?40:36),'sd')
      for(let i=0;i<3;i++){
        const lo=15*i
        s+=rect(12,lo,L,H+6,'hk')+rect(12,lo+2.5,L,H+1,'ox')+rect(8,lo+3,L+8,H,'si')
      }
      s+=text(mid,284,'L = '+left(L)+' nm')
    }
    return s
  }
  return '<div class="sheet" style="margin-top:14px"><h3>Starting cross-sections</h3>'+
    '<svg viewBox="0 0 430 300" role="img" aria-label="Gate and transport sections of three silicon sheets" style="display:block;width:100%;max-width:480px;margin:auto">'+
    pane(110,B,'Across the gate',true)+pane(314,T,'Source to drain',false)+'</svg>'+
    '<p class="hint">Geometry preview · teal silicon sheets, light dielectrics and dark gate regions. The lower substrate is cropped. Thickness '+compact(H)+' nm.</p></div>'
}
function stackOverview() {
  const q=app.search
  const model=q.study==='bulk'
    ? 'The connected body includes a PTS implant, local Hurkx generation and electron transfer through the two dielectrics.'
    : q.study==='isolated'
      ? 'The buried oxide isolates the substrate. The search uses direct density-gradient transport.'
      : 'StackDG corrects the coarse equations of the isolated device. Verification disables the learned operator.'
  const limits=[['Gate length',10.75,13.25,q.length_nm],['Sheet width',13.25,16.75,q.width_nm],['Sheet thickness',4.5,5.5,q.height_nm]]
  const area=3*(q.width_nm*q.height_nm-2)
  const good=limits.every(v=>v[3]>=v[1] && v[3]<=v[2]) && q.fraction>0 && q.fraction<=100 && Number.isInteger(q.maxiter) && q.maxiter>0 && q.maxiter<=35
  $('designView').innerHTML =
    '<div class="sheet"><div class="row designHead"><h2>Three-sheet GAA inverse design</h2>' +
    tag(good?'Ready for search':'Check inputs',good?'good':'warn') +
    '</div><p class="hint">'+model+'</p><div class="metricStrip">' +
    '<div><small>OFF current budget</small><b>'+compact(q.fraction)+'%</b><small>of starting drain current</small></div>' +
    '<div><small>Silicon area limit</small><b>'+compact(area)+' nm²</b><small>Three chamfered sheets</small></div>' +
    '<div><small>Design variables</small><b>3</b><small>Length, width and thickness</small></div></div></div>' +
    '<div class="designGrid"><div class="sheet"><h3>Shape bounds</h3><div class="tableBox"><table>' +
    tableHTML(['Parameter · nm','Initial','Min','Max'],limits.map(v=>[v[0],v[3],v[1],v[2]])) +
    '</table></div></div><div class="sheet"><h3>What happens on Optimize</h3><p class="hint">Each trial solves both bias states and differentiates the coupled 3D equations. The solver then checks OFF current, drive and charge on a finer grid. Open either result to inspect the internal fields.</p><p class="hint">First-order DC study at 300 K. The models have no process calibration.</p></div></div>' +
    (good ? stackSketch(q) : '')
  badge(good?'New design':'Check inputs',good?'':'warn')
  status('Configure the starting geometry','','Direct verification · 15 bias points')
}
function inspector() {
  if (app.mode === 'validation') {
    validationInspector()
    return
  }
  const d = app.inputs,
    t = app.template,
    trans = transfers.includes(t)
  let content = ''
  if (app.mode === 'design') {
    const q = app.search
    content = '<section><h3 class="caption">Design study</h3><select class="selectLead" name="study" aria-label="Design family">' +
      options(offline ? {single:families.single} : families,q.study || 'single') + '</select></section>'
    if(q.study && q.study !== 'single') {
      content += stackEditor(q)
    } else {
      content += section(
        'Constraints',
        'target',
        sel(
          'objective',
          'Goal',
          { drive: 'Maximize drive', delay: 'Reduce ΔQ / I' },
          q.objective || 'drive',
        ) +
          group(
            inp('fraction', q.fraction) +
              inp('maxiter', q.maxiter) +
              (q.objective === 'delay' ? inp('minimum_drive', q.minimum_drive ?? 100) : ''),
          ) +
          kv('Si area', '90 nm²') +
          kv('Length', '40 nm') +
          kv('EOT', '1 nm'),
      )
      content += section(
        'Variables',
        'tune',
        kv('Gate length', '14 – 24 nm') +
          kv('Thickness', '4.8 – 7.5 nm') +
          kv('Underlap', '±1.5 nm') +
          kv(
            'Gate offset',
            q.geometry_only ? 'Fixed · −80 mV' : q.learned ? '−170 to 20 mV' : '−220 to 70 mV',
          ) +
          check('geometry_only', 'Geometry only', q.geometry_only),
      )
      content += section(
        'Verification',
        'grid',
        group(
          inp('resolution', q.resolution, 'Design scale', false, q.learned) +
            inp('fine', q.fine, 'Check scale'),
        ) +
          check('learned', 'SPLG–TCAD search', q.learned) +
          (q.learned ? check('balanced', 'Balance charge and current', q.balanced) : '') +
          '<p class="hint">Both endpoints are checked with classical DD on the denser mesh.</p>',
      )
    }
  } else {
    content =
      '<section><h3 class="caption">Device template</h3><select aria-label="Device template" name="template" class="selectLead">' +
      options(
        Object.fromEntries(Object.entries(titles).filter(([k]) => k !== 'custom' || app.custom)),
        t,
      ) +
      '</select>'
    if (trans) content += sel('polarity', 'Polarity', { n: 'n-channel', p: 'p-channel' }, d.polarity)
    content += '</section>'
    if (t==='gaa3d') {
      if(app.mode==='batch') content+=section('Parameter sweep','tiles',
        sel('variable','Vary',{length_nm:'Gate length',width_nm:'Sheet width',height_nm:'Thickness'},d.variable)
        +group(inp('values',d.values,'Values, comma separated',true)))
      const learnedStack=d.body==='isolated'&&d.stackOperator!=='direct'
      const grids={tiny:'Preview · 4,020',coarse:'Coarse · 8,759',intermediate:'Intermediate · 18,775',control:'Control · 36,987'}
      content+=section('Three Si sheets','cube',group(inp('length_nm',d.length_nm)+inp('width_nm',d.width_nm)+inp('height_nm',d.height_nm))
        +sel('body','Substrate',{bulk:'Connected',isolated:'Buried oxide'},d.body)
        +(d.body==='bulk'?group(inp('pts_cm3',d.pts_cm3,null,true)):''))
      content+=section('DC sweep','bolt',group(inp('start',d.start,'Gate start')+inp('stop',d.stop)+inp('steps',d.steps)+inp('drain',d.drain)))
      content+=section('Transport','tune',
        (d.body==='bulk'?sel('leakage','Tunneling',{off:'Off',gate:'Gate · WKB',btbt:'Interband · Hurkx',both:'Both mechanisms'},d.leakage)
           :sel('stackOperator','Operator',{direct:'Direct DG',stackdg:'StackDG','stackdg-anchored':'StackDG · anchored'},d.stackOperator))
        +(learnedStack?'<p class="hint">8,759 nodes · isolated Si. Vd = 0.05 or 0.70 V. Use the CLI for fine-grid guidance.</p>':sel('grid','Mesh nodes',grids,d.grid))
        +'<p class="hint">DC · 300 K · electron and hole density gradients. The full 2,592,483-element grid is available via the CLI.</p>')
    } else if (t === 'custom') {
      content +=
        '<section><h3>' +
        esc(app.custom.name || 'Imported deck') +
        '</h3><p class="hint">Geometry, contacts, physics and sweep are defined by the imported JSON. Choose Deck to edit.</p></section>'
    } else {
      if (app.mode === 'batch') {
        content += section(
          'Parameter sweep',
          'tiles',
          sel(
            'variable',
            'Vary',
            Object.fromEntries(Object.keys(defaults[t]).map((k) => [k, config[k][0]])),
            d.variable,
          ) +
            group(inp('values', d.values, 'Values, comma separated', true)) +
            '<p class="hint">Each entry creates a separate device and a full bias sweep.</p>',
        )
      }
      const locked = new Set(
        d.learned
          ? [
              'eot_nm',
              'width_nm',
              'extension_nm',
              'sheets',
              'pitch_nm',
              'junction_nm',
              'channel_cm3',
              'sd_cm3',
              'temp',
              'drain',
            ]
          : [],
      )
      let geom = '',
        material = ''
      for (const k of Object.keys(defaults[t])) {
        let label = config[k][0]
        if (k === 'length_nm' && !trans) label = 'Length'
        if (k === 'width_nm' && !['gaa', 'stack'].includes(t)) label = 'Width'
        if (k === 'height_nm' && !['gaa', 'stack'].includes(t)) label = 'Height'
        if (t === 'finfet' && k === 'width_nm') label = 'Fin width'
        if (t === 'planar' && k === 'height_nm') label = 'Si depth'
        const input = inp(k, d[k], label, k === 'doping_cm3', locked.has(k))
        if (k.endsWith('_cm3') || ['workfunction_V', 'junction_nm'].includes(k)) material += input
        else geom += input
      }
      content += section('Geometry', 'cube', group(geom))
      const name = trans ? 'Gate' : t === 'pn' ? 'Anode' : t === 'moscap' ? 'Gate' : 'Drain'
      content += section(
        'DC sweep',
        'bolt',
        group(
          inp('start', d.start, name + ' start') +
            inp('stop', d.stop, 'Stop') +
            inp('steps', d.steps) +
            (trans ? inp('drain', d.drain, 'Drain', false, d.learned && d.closure !== 'sweep') : ''),
        ) +
          check('ac', 'Small-signal AC', d.ac, d.learned && d.closure !== 'sweep') +
          (d.ac
            ? '<div style="margin-top:9px">' + inp('freq', d.freq, null, true, d.learned) + '</div>'
            : ''),
      )
      content += section(
        'Materials & doping',
        'layers',
        group(material + inp('temp', d.temp, null, false, d.learned)),
        false,
      )
      content += section(
        'Numerics',
        'tune',
        sel(
          'resolution',
          'Mesh',
          {
            0.5: 'Fast preview',
            0.68: 'Coarse',
            1: 'Standard',
            1.4: 'Detailed',
            1.8: 'Fine',
            2.25: 'Very fine',
          },
          d.resolution,
        ) +
          (trans ? check('vsat', 'Velocity saturation', d.vsat, d.learned) : '') +
          check('fermi', 'Fermi–Dirac', d.fermi, d.learned) +
          (trans || t === 'moscap' ? check('quantum', 'Density gradient', d.quantum, d.learned) : '') +
          (t === 'gaa' && app.mode === 'device'
            ? check('learned', 'SPLG–TCAD', d.learned, d.polarity === 'p')
            : '') +
          (d.learned
            ? sel(
                'closure',
                'Operator',
                { current: 'Current', balanced: 'Current + charge', sweep: 'Variable drain' },
                d.closure || 'current',
              )
            : '') +
          (d.learned
            ? '<p class="hint">One sheet. Area fixed at 90 nm². Vary gate length, thickness, offset and underlap within the learned range.</p>'
            : ''),
      )
    }
  }
  $('setup').innerHTML = content
  $('preview').hidden = app.mode === 'design' || offline
  if (offline || app.busy)
    for (const el of $('setup').querySelectorAll('select,input')) el.disabled = true
  if (d.learned && app.mode !== 'design')
    for (const el of $('setup').querySelectorAll('[name=resolution],[name=polarity]')) el.disabled = true
  $('reset').disabled = app.busy
  icons()
}
function parseNumbers(str) {
  const arr = String(str)
    .split(',')
    .map((v) => (v.trim() === '' ? NaN : Number(v.trim())))
  if (!arr.length || !arr.every(Number.isFinite)) throw Error('Use comma-separated numbers')
  return arr
}
function request() {
  if(app.mode === 'design' && app.search.study && app.search.study !== 'single') {
    const q=app.search
    if(!(q.fraction>0 && q.fraction<=100) || !Number.isInteger(q.maxiter) || q.maxiter<1 || q.maxiter>35)
      throw Error('Use an OFF budget in (0, 100] and from 1 to 35 iterations')
    return {kind:'design',label:families[q.study],inverse:{
      family:'gaa3d',variant:q.study,grid:q.screen,reference_grid:q.reference,
      length_nm:q.length_nm,width_nm:q.width_nm,height_nm:q.height_nm,
      maxiter:q.maxiter,leakage_fraction:q.fraction/100,backend:app.backend,
    }}
  }
  if (app.mode === 'design')
    return {
      kind: 'design',
      label: 'GAA inverse design',
      inverse: {
        resolution: app.search.resolution,
        verify_resolution: app.search.fine,
        leakage_fraction: app.search.fraction / 100,
        maxiter: app.search.maxiter,
        backend: app.backend,
        learned: !!app.search.learned,
        closure: app.search.learned && app.search.balanced ? 'balanced' : 'current',
        geometry_only: !!app.search.geometry_only,
        objective: app.search.objective || 'drive',
        minimum_drive: (app.search.minimum_drive ?? 100) / 100,
      },
    }
  const t = app.template,
    d = app.inputs
  if (t === 'custom')
    return {
      kind: 'sweep',
      label: app.custom.name || 'Device',
      device: app.custom,
      options: {
        backend: app.backend,
        learned: !!d.learned,
        closure: d.learned ? d.closure || 'current' : 'current',
      },
      frequencies_Hz: d.ac ? parseNumbers(d.freq) : null,
    }
  if(t==='gaa3d'){
    if(!Number.isInteger(d.steps)||d.steps<1||d.steps>401)throw Error('Use 1 to 401 bias points')
    const use=d.body==='isolated'&&d.stackOperator!=='direct'
    const sweep={terminal:'gate',fixed:{drain:d.drain},values:Array.from({length:d.steps},(_,i)=>Number((d.start+(d.stop-d.start)*i/Math.max(d.steps-1,1)).toPrecision(13)))}
    const parameters={length_nm:d.length_nm,width_nm:d.width_nm,height_nm:d.height_nm,body:d.body,
      grid:use?'coarse':d.grid,leakage:d.body==='bulk'?d.leakage:'off'}
    if(d.body==='bulk') parameters.pts_cm3=d.pts_cm3
    const req={kind:app.mode==='batch'?'batch':'sweep',label:titles[t],device:{template:t,parameters,sweep},
       options:{backend:app.backend,predictor:'extrapolate',learned:use,closure:use?d.stackOperator:'current'}}
    if(app.mode==='batch'){req.variable=d.variable;req.values=parseNumbers(d.values)}
    return req
  }
  const params = Object.fromEntries(Object.keys(defaults[t]).map((k) => [k, d[k]]))
  const trans = transfers.includes(t)
  if (trans) params.polarity = d.polarity
  params.resolution = d.resolution
  let physics = {}
  if (trans) physics.vsat = d.vsat
  if (d.fermi) physics.statistics = 'fermi'
  if (d.quantum) physics.quantum = { method: 'dg', penetration_nm: 0.45 }
  if (t === 'wire') {
    params.quantum = d.quantum
    physics.statistics = d.fermi ? 'fermi' : 'boltzmann'
    if (d.quantum) physics.quantum.axes = 'y'
  }
  if (d.learned) {
    Object.assign(params, {
      resolution: 0.68,
      sheets: 1,
      eot_nm: 1,
      extension_nm: (40 - d.length_nm) / 2,
      width_nm: 90 / d.height_nm,
      sd_cm3: 1e19,
      channel_cm3: 1e16,
      junction_nm: 1.5,
      channel_intervals: 8,
    })
    // Use the exact template defaults for all fixed parameters.
    for (let k of ['sd_cm3', 'channel_cm3', 'eot_nm', 'junction_nm', 'pitch_nm', 'sheets', 'polarity'])
      delete params[k]
  }
  if (!Number.isInteger(d.steps) || d.steps < 1 || d.steps > 401) throw Error('Use 1 to 401 bias points')
  const sweep = {
    terminal: trans || t === 'moscap' ? 'gate' : t === 'pn' ? 'anode' : 'drain',
    fixed: trans ? { drain: d.drain } : {},
    values: Array.from({ length: d.steps }, (_, i) =>
      Number((d.start + (i * (d.stop - d.start)) / Math.max(1, d.steps - 1)).toPrecision(13)),
    ),
  }
  const device = { template: t, parameters: params, temperature_K: d.temp, model: physics, sweep }
  const req = {
    kind: app.mode === 'batch' ? 'batch' : 'sweep',
    label: titles[t],
    device,
    options: {
      backend: app.backend,
      learned: !!d.learned,
      closure: d.learned ? d.closure || 'current' : 'current',
    },
    frequencies_Hz: d.ac ? parseNumbers(d.freq) : null,
  }
  if (app.mode === 'batch') {
    req.variable = d.variable
    req.values = parseNumbers(d.values)
  }
  return req
}
function updateMode(mode) {
  if (!app.example && mode !== 'device') {
    toast('Loading the device library…')
    return
  }
  if (app.busy) {
    toast('Finish or cancel the running job first.')
    return
  }
  app.mode = mode
  if (mode === 'batch' && (app.template === 'custom' || app.inputs.learned)) {
    app.template = 'gaa'
    app.inputs = initialInputs('gaa')
    app.pending = true
  }
  for (const b of $('nav').children) b.classList.toggle('selected', b.dataset.mode === mode)
  for (const k of ['device', 'design', 'batch', 'validation']) $(k + 'View').hidden = k !== mode
  $('crumb').textContent = {
    device: 'Devices',
    design: 'Study',
    batch: 'Experiments',
    validation: 'Evidence',
  }[mode]
  $('pageTitle').textContent =
    mode === 'device'
      ? titles[app.template]
      : mode === 'design'
        ? 'Constrained optimization'
        : mode === 'validation'
          ? 'Numerical validation'
          : 'Parameter sweep'
  $('loadBtn').hidden = mode !== 'device' || offline
  $('editBtn').hidden = mode !== 'device'
  $('exportBtn').disabled = false
  inspector()
  buttonState()
  $('backendWrap').hidden = mode === 'validation' || offline
  if (mode === 'validation') showValidation()
  if (mode === 'design') showDesign(app.design)
  if (mode === 'batch') {
    showBatch(app.batch)
    badge(app.batch ? 'Dataset ready' : 'New study')
  }
  if (mode === 'device') {
    if (app.pending && !offline) preview()
    else {
      updateView()
      updateData()
      badge(app.solution ? (app.job ? 'Solved' : 'Example run') : 'Mesh ready')
      status(
        app.solution
          ? 'Showing ' + (app.job ? 'simulation results' : 'saved example')
          : 'Ready for simulation',
      )
    }
  }
}
function buttonState() {
  const b = $('runBtn')
  b.hidden = app.mode === 'validation'
  b.classList.toggle('stop', app.busy)
  b.innerHTML =
    ico(app.busy ? 'stop' : offline ? 'info' : 'play') +
    '<span>' +
    (app.busy
      ? 'Cancel'
      : offline
        ? 'Live setup'
        : { device: 'Run sweep', design: 'Optimize', batch: 'Run batch' }[app.mode]) +
    '</span>'
  for (const id of ['backend', 'loadBtn', 'editBtn', 'preview', 'runs'])
    $(id).disabled = app.busy || (offline && ['runs', 'backend'].includes(id))
  icons()
}
function busy(flag) {
  app.busy = flag
  buttonState()
  inspector()
}
function updateView() {
  const v = app.view
  if (!v) return
  const dim = v.mesh.dimension
  const types = { device: 'Geometry', dop: 'Net doping' }
  if (app.fields) for (const k of Object.keys(app.fields)) types[k] = fieldLabel[k] || k
  if (!types[view.field]) view.field = 'device'
  if (dim < 3) view.plane = 'xy'
  if (!v.shape && dim === 3) view.plane = '3d'
  $('field').innerHTML = options(types, view.field)
  for (const b of $('planes').children) {
    b.disabled =
      (dim < 3 && b.dataset.plane !== 'xy') || (dim === 3 && !v.shape && b.dataset.plane !== '3d')
    b.classList.toggle('selected', b.dataset.plane === view.plane)
  }
  $('viewStatus').innerHTML =
    '<span>' +
    ico('nodes') +
    ' <b>' +
    v.mesh.nodes.toLocaleString() +
    '</b> nodes</span><span><b>' +
    v.mesh.cells.toLocaleString() +
    '</b> cells</span><span>Min. spacing <b>' +
    compact(v.mesh.min_step_nm, 3) +
    ' nm</b></span><span class="flex"></span><span>' +
    (v.mesh.diagnostics?.coordinate_system === 'axisymmetric' ? 'x axial · y radial · ' : '') +
    v.temperature_K +
    ' K</span>'
  icons()
  requestAnimationFrame(drawScene)
}
async function preview() {
  const token = ++app.token
  if (app.mode === 'design' || offline) return
  try {
    const req = request()
    app.pending = true
    if (app.mode === 'device') {
      app.solution = null
      app.fields = null
      app.job = null
      updateData()
    }
    badge('Modified', 'warn')
    status('Checking geometry and terminal connectivity…', 'wait')
    const res = await fetchJSON('/api/preview', req)
    if (token !== app.token) return
    app.view = res.view
    app.deck = res.device
    view.zoom = 1
    if (app.mode === 'device') {
      app.pending = false
      updateView()
    }
    badge('Mesh ready', 'good')
    status('Mesh verified · ' + res.dofs.toLocaleString() + ' free unknowns', '', 'New solve required')
  } catch (e) {
    if (token !== app.token) return
    badge('Invalid input', 'bad')
    status(e.message, 'wait')
    toast(e.message)
  }
}
function onChange(e) {
  const f = e.target,
    k = f.name
  if (!k) return
  if (f.type === 'number' && (f.value === '' || !Number.isFinite(+f.value))) {
    toast('Enter a numeric value.')
    inspector()
    return
  }
  if (app.mode === 'validation') {
    selectValidation(k, f.value)
    return
  }
  if (app.mode === 'design') {
    if(k === 'study') {
      app.designId = null
      if(f.value === 'single'){
        app.design = app.designExample
        setDesignParameters(app.design)
      } else {
        app.search=stackStudy(f.value)
        app.design=null
      }
      inspector()
      showDesign(app.design)
      return
    }
    if(app.search.study && app.search.study !== 'single') {
      app.search[k]=(k==='screen'||k==='reference') ? f.value : +f.value
      if(k==='screen') {
        if(f.value==='coarse' && app.search.reference==='coarse') app.search.reference='intermediate'
        inspector()
      }
      app.designId=null
      app.design=null
      stackOverview()
      return
    }
    app.search[k] = f.type === 'checkbox' ? f.checked : k === 'objective' ? f.value : +f.value
    if (k === 'geometry_only' || k === 'objective') inspector()
    if (k === 'learned') {
      if (app.search.learned) {
        app.search.resolution = 0.68
        if (app.search.fraction === 75) app.search.fraction = 73
      } else if (app.search.fraction === 73) app.search.fraction = 75
      inspector()
    }
    badge('New constraints', 'warn')
    return
  }
  if (k === 'template') {
    app.template = f.value
    app.inputs = initialInputs(f.value)
    view.gate = f.value !== 'gaa3d'
    $('hideGate').classList.toggle('selected',!view.gate)
    if (f.value === 'gaa3d') {view.yaw = -.42; view.pitch = .19}
    app.custom = null
    view.plane = '3d'
    view.field = 'device'
    $('pageTitle').textContent = titles[f.value]
    app.signal = ''
    app.selected = 0
  } else {
    const d = app.inputs
    d[k] =
      f.type === 'checkbox'
        ? f.checked
        : ['freq','variable','values','polarity','closure','body','leakage','stackOperator','grid'].includes(k)
          ? f.value
          : Number(f.value)
    if (k === 'polarity') {
      const sign = d.polarity === 'n' ? 1 : -1
      d.start = 0
      d.stop = sign * Math.abs(d.stop)
      d.drain = sign * Math.abs(d.drain)
    }
    if (k === 'learned') {
      if (d.learned)
        Object.assign(d, {
          polarity: 'n',
          temp: 300,
          ac: false,
          closure: 'current',
          quantum: false,
          fermi: false,
          vsat: true,
          resolution: 0.68,
          drain: 0.7,
          start: 0,
          stop: 0.7,
          steps: 15,
          sheets: 1,
          pitch_nm: 14,
          eot_nm: 1,
          sd_cm3: 1e19,
          channel_cm3: 1e16,
          junction_nm: 1.5,
        })
      else d.resolution = 1
    }
    if (d.learned && k === 'closure') {
      if (d.closure === 'sweep') {
        d.freq = '1000000'
        d.ac = true
      } else {
        d.drain = 0.7
        d.ac = false
      }
    }
    if (d.learned) {
      d.extension_nm = (40 - d.length_nm) / 2
      d.width_nm = 90 / d.height_nm
    }
  }
  if (['template','polarity','ac','learned','variable','body','stackOperator'].includes(k) || app.inputs.learned)
    inspector()
  if (app.mode === 'batch') {
    app.pending = true
    app.batch = null
    app.batchId = null
    showBatch(null)
    badge('New sweep')
    return
  }
  preview()
}

function chartSVG(x, series, cfg = {}) {
  const W = cfg.width || 342,
    H = cfg.height || 239,
    L = 55,
    R = W - 17,
    T = 31,
    D = H - 45
  let minx = Math.min(...x),
    maxx = Math.max(...x)
  if (minx === maxx) {
    minx -= 0.05
    maxx += 0.05
  }
  const log = !!cfg.log,
    all = series.flatMap((u) => u.y).filter((v) => Number.isFinite(v) && (!log || v > 0))
  if (!all.length) return '<div class="empty">No finite values for this scale</div>'
  let top = Math.max(...all),
    bottom = Math.min(...all)
  const p = clamp(Math.floor(Math.log10(Math.max(Math.abs(top), Math.abs(bottom)) || 1) / 3), -6, 3)
  const scale = cfg.unit === '%' ? 1 : 10 ** (3 * p),
    prefix = ['a', 'f', 'p', 'n', 'µ', 'm', '', 'k', 'M', 'G'][p + 6]
  const unit = cfg.unit === '%' ? '%' : log ? cfg.unit || 'A' : cfg.unit ? prefix + cfg.unit : ''
  let yTicks = []
  if (log) {
    top = Math.ceil(Math.log10(top))
    bottom = Math.floor(Math.log10(bottom))
    if (bottom === top) bottom--
    const step = Math.max(1, Math.ceil((top - bottom) / 6))
    for (let a = bottom; a <= top; a += step) yTicks.push(a)
  } else {
    top = Math.max(0, top / scale)
    bottom = Math.min(0, bottom / scale)
    if (top === bottom) top = bottom + 1
    let rough = (top - bottom) / 5
    const m = 10 ** Math.floor(Math.log10(rough)),
      step = ([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((v) => v >= rough / m) || 10) * m
    top = Math.ceil(top / step) * step
    bottom = Math.floor(bottom / step) * step
    for (let i = bottom; i <= top + step * 0.01; i += step)
      yTicks.push(Math.abs(i) < step * 1e-5 ? 0 : i)
  }
  const tx = (v) => L + ((R - L) * (v - minx)) / (maxx - minx)
  const yy = (v) => D - ((v - bottom) / (top - bottom)) * (D - T)
  const ty = (v) => yy(log ? Math.log10(v) : v / scale)
  const text = (x, y, s, anchor = 'middle', color = '#627890', size = 10.7, weight = 450) =>
    '<text x="' +
    x +
    '" y="' +
    y +
    '" text-anchor="' +
    anchor +
    '" font-weight="' +
    weight +
    '" font-size="' +
    size +
    '" fill="' +
    color +
    '">' +
    esc(s) +
    '</text>'
  let s =
    '<svg viewBox="0 0 ' +
    W +
    ' ' +
    H +
    '" class="curve" role="img" aria-label="' +
    esc(cfg.label || 'Electrical curve') +
    '">'
  s +=
    '<defs><linearGradient id="fade' +
    (cfg.id || 'main') +
    '" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0da695" stop-opacity=".18"/><stop offset="100%" stop-color="#0da695" stop-opacity=".014"/></linearGradient></defs>'
  for (const t of yTicks) {
    s +=
      '<path d="M' +
      L +
      ' ' +
      yy(t) +
      'H' +
      R +
      '" stroke="#e4eaf1" stroke-width=".8"/>' +
      text(L - 8, yy(t) + 3, log ? '1e' + t : compact(t, 3), 'end')
  }
  const ticks = cfg.xTicks || 4
  for (let j = 0; j <= ticks; j++) {
    const a = minx + ((maxx - minx) * j) / ticks
    s +=
      '<path d="M' +
      tx(a) +
      ' ' +
      T +
      ' V' +
      D +
      '" stroke="#ecf0f5" stroke-width=".9"/>' +
      text(tx(a), D + 17, compact(a, 3))
  }
  s +=
    text(
      11,
      16,
      (cfg.label || 'Current') + (unit ? ' (' + unit + ')' : ''),
      'start',
      '#445f78',
      11,
      550,
    ) + text((L + R) / 2, H - 5, cfg.xlab || 'Gate voltage (V)', 'middle', '#52657a', 11)
  const idx = cfg.idx
  for (let [i, data] of series.entries()) {
    const pairs = x.map((v, k) => [tx(v), ty(data.y[k])]).filter((t) => Number.isFinite(t[1]))
    if (!pairs.length) continue
    const path = pairs.map((v, k) => (k ? 'L' : 'M') + v[0].toFixed(2) + ' ' + v[1].toFixed(2)).join(' ')
    if (series.length === 1 && !log && cfg.fill !== false)
      s +=
        '<path d="' +
        path +
        ' L' +
        pairs.at(-1)[0] +
        ' ' +
        D +
        ' L' +
        pairs[0][0] +
        ' ' +
        D +
        'Z" fill="url(#fade' +
        (cfg.id || 'main') +
        ')"/>'
    s +=
      '<path d="' +
      path +
      '" fill="none" stroke="' +
      data.c +
      '" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round" ' +
      (data.dash ? 'stroke-dasharray="5 4"' : '') +
      '/>'
    if ((series.length === 1 || data.dots) && x.length <= 34)
      for (let q of pairs)
        s += '<circle r="1.8" cx="' + q[0] + '" cy="' + q[1] + '" fill="' + data.c + '"/>'
    if (idx !== undefined && Number.isFinite(ty(data.y[idx]))) {
      const xx = tx(x[idx]),
        y = ty(data.y[idx])
      s +=
        '<path d="M' +
        xx +
        ' ' +
        T +
        'V' +
        D +
        '" stroke="#4c9f95" stroke-width="1" stroke-dasharray="3 3" opacity=".8"/>'
      s +=
        '<circle cx="' +
        xx +
        '" cy="' +
        y +
        '" r="5" fill="' +
        data.c +
        '" stroke="white" stroke-width="2"/>'
      s += text(R, 16, format(data.y[idx], cfg.unit, 4), 'end', data.c, 11.6, 650)
    }
  }
  return s + '</svg>'
}
function present() {
  if (!app.solution) return null
  const s = app.solution.summary,
    p = s.points
  if (!p.length) return null
  const terms = Object.keys(p[0].V)
  const varname = terms.find((t) => p.some((r) => r.V[t] !== p[0].V[t])) || terms[0]
  const signal = app.signal || ''
  const [type, term] = signal.split('|')
  let src = term || terms[0],
    values = [],
    unit = 'A',
    label = 'Current'
  if (type === 'C') {
    const data = s.ac.filter((r) => r.frequency_Hz === app.firstFreq)
    values = data.map((q) => q.C_F[q.terminals.indexOf(src)][q.terminals.indexOf(src)])
    unit = 'F'
    label = 'Capacitance'
  } else if (type === 'Q') {
    values = p.map((r) => r.Q_C[src])
    unit = 'C'
    label = 'Charge'
  } else if (type === 'gm') {
    values = p.map((r, j) => {
      const i = Math.max(0, j - 1),
        k = Math.min(p.length - 1, j + 1)
      return (p[k].I_A[src] - p[i].I_A[src]) / (p[k].V[varname] - p[i].V[varname] || 1)
    })
    unit = 'S'
    label = 'Slope'
  } else values = p.map((r) => r.I_A[src])
  const x = p.map((r) => r.V[varname])
  return { label, term: src, type, values, x, unit, varname }
}
function drawChart() {
  const r = present()
  if (!r) {
    $('chart').innerHTML = '<div class="empty">Run a sweep to view the curve.</div>'
    return
  }
  const log = app.scale === 'log'
  const vals = log ? r.values.map(Math.abs) : r.values
  const xv = r.x
  $('chart').innerHTML = chartSVG(xv, [{ y: vals, c: '#00877a' }], {
    unit: r.unit,
    label: log ? '|' + r.label + '|' : r.label,
    xlab: capitalize(r.varname) + ' voltage (V)',
    idx: app.selected,
    log,
  })
  const svg = $('chart').querySelector('svg')
  if (svg)
    svg.onclick = (e) => {
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse())
      const v = Math.min(...xv) + ((Math.max(...xv) - Math.min(...xv)) * (pt.x - 55)) / (342 - 17 - 55)
      choose(xv.reduce((k, t, i) => (Math.abs(v - t) < Math.abs(v - xv[k]) ? i : k), 0))
    }
  $('biasLabel').textContent = capitalize(r.varname) + ' bias'
  $('biasText').textContent = compact(r.x[app.selected]) + ' V'
  $('biasValue').max = r.x.length - 1
  $('biasValue').value = app.selected
  $('biasMin').textContent = compact(r.x[0]) + ' V'
  $('biasMax').textContent = compact(r.x.at(-1)) + ' V'
}
function capitalize(s) {
  return s ? s[0].toUpperCase() + s.slice(1) : ''
}
function showMetrics() {
  const a = app.solution
  if (!a) {
    $('metrics').innerHTML = '<p class="hint">No result for the current inputs.</p>'
    $('quality').innerHTML = ''
    $('checksTag').innerHTML = ''
    return
  }
  const m = a.metrics,
    s = a.summary,
    p = s.points[app.selected]
  const selected = present(),
    data = s.points
  let text = ''
  if (m && m.threshold_A) {
    text =
      kv('On current  ·  I<sub>ON</sub>', format(m.Ion_A, 'A')) +
      kv('Off current  ·  I<sub>OFF</sub>', format(m.Ioff_A, 'A')) +
      kv('Threshold  ·  V<sub>T</sub>', format(m.Vth_V, 'V')) +
      kv('SS', m.SS_mV_dec !== null ? compact(m.SS_mV_dec, 4) + ' mV/dec' : '–') +
      kv('Peak g<sub>m</sub>', format(m.gm_peak_S, 'S')) +
      kv('I<sub>ON</sub> / I<sub>OFF</sub>', sci(m.on_off_ratio, 2))
  } else {
    text = kv('Selected signal', format(selected.values[app.selected], selected.unit))
    for (const k of Object.keys(p.I_A))
      text +=
        kv(esc(capitalize(k)) + ' current', format(p.I_A[k], 'A')) +
        kv(esc(capitalize(k)) + ' charge', format(p.Q_C[k], 'C'))
  }
  if (m?.issues?.length) text += '<p class="hint">' + esc(m.issues.join(' ')) + '</p>'
  if(p.sheet_A){
    text+='<h3>Current paths</h3>'
    for(let i=0;i<3;i++)text+=kv(['Lower','Middle','Upper'][i]+' sheet',format(p.sheet_A[i],'A'))
    text+=kv('Lateral substrate',format(p.body_cut_A,'A'))+kv('Body contact',format(p.I_A.body,'A'))+
      kv('Gate exchange',format(p.I_A.gate,'A'))+kv('Pair generation × q',format(p.pair_gen_A,'A'))+
      kv('Section imbalance',sci(p.cut_error_A,2)+' A')
  }
  $('metrics').innerHTML = text
  $('checksTag').innerHTML = tag(s.ok ? 'Accepted' : 'Review', s.ok ? 'good' : 'warn')
  let q =
    kv('Worst DC imbalance', sci(Math.max(...data.map((v) => v.kcl_A)), 2) + ' A') +
    kv('Gauss residual', sci(Math.max(...data.map((v) => v.gauss_C)), 2) + ' C') +
    kv('Bias points', data.filter((z) => z.accepted).length + ' / ' + data.length) +
    kv('Retried steps', s.stats.rejected_steps) +
    kv('Linear solves', s.stats.linear_solves)
  if (s.ac.length) q += kv('Worst AC imbalance', sci(Math.max(...s.ac.map((y) => y.kcl_S)), 2) + ' S')
  $('quality').innerHTML = q
}
function tag(label, cls = '') {
  return '<span class="tag ' + cls + '">' + esc(label) + '</span>'
}
function tableHTML(cols, rows, ids = [], active = -1) {
  if (!rows.length) return ''
  return (
    '<thead><tr>' +
    cols.map((n) => '<th>' + esc(n) + '</th>').join('') +
    '</tr></thead><tbody>' +
    rows
      .map(
        (row, j) =>
          '<tr ' +
          (ids[j] !== undefined ? 'data-i="' + ids[j] + '"' : '') +
          (active === ids[j] ? ' class="active"' : '') +
          '>' +
          row.map((cell) => '<td>' + esc(cell) + '</td>').join('') +
          '</tr>',
      )
      .join('') +
    '</tbody>'
  )
}
function tableData() {
  let cols = [],
    rows = [],
    indices = []
  const s = app.solution?.summary
  if (!s) return { cols, rows, indices }
  const terms = Object.keys(s.points[0].V),
    q = present()
  if (app.table === 'dc') {
    cols = [
      capitalize(q.varname) + ' (V)',
      ...terms.map((t) => 'I · ' + t + ' (A)'),
      'Q · ' + q.varname + ' (C)',
      'KCL (A)',
      'Status',
    ]
    rows = s.points.map((p, i) => [
      compact(p.V[q.varname], 6),
      ...terms.map((t) => sci(p.I_A[t], 4)),
      sci(p.Q_C[q.varname]),
      sci(p.kcl_A, 2),
      p.accepted ? 'Pass' : 'Review',
    ])
    indices = rows.map((_, j) => j)
  } else if (app.table === 'ac') {
    cols = ['Bias (V)', 'Freq. (Hz)', 'Port', 'G (S)', 'B (S)', 'C (F)', 'KCL (S)']
    for (const r of s.ac)
      for (const [j, obs] of r.terminals.entries()) {
        rows.push([
          compact(q.x[r.point]),
          sci(r.frequency_Hz, 2),
          obs,
          sci(r.G_S[j][j]),
          sci(r.B_S[j][j]),
          sci(r.C_F?.[j][j]),
          sci(r.kcl_S, 2),
        ])
        indices.push(r.point)
      }
  } else {
    cols = ['Step', 'Terminal voltages (V)', 'Newton', 'Scaled residual', 'Duration', 'State']
    rows = app.solution.steps.map((p) => [
      p.kind,
      p.voltage.map((x) => compact(x, 3)).join('  '),
      p.iterations || '–',
      sci(p.residual),
      compact(1000 * p.time_s, 3) + ' ms',
      p.converged ? 'Converged' : 'Retry',
    ])
  }
  return { cols, rows, indices }
}
function drawTable(scroll = true) {
  const { cols, rows, indices } = tableData()
  $('dataTable').innerHTML = tableHTML(cols, rows, indices, app.selected)
  let z = $('tableWrap').querySelector('.empty')
  if (z) z.remove()
  if (!rows.length)
    $('tableWrap').insertAdjacentHTML(
      'beforeend',
      '<div class="empty">' +
        (app.table === 'ac'
          ? 'Enable small-signal AC and run a sweep.'
          : 'Run a sweep to inspect numerical results.') +
        '</div>',
    )
  $('tableCount').textContent = rows.length + ' rows'
  for (const b of $('tabBar').querySelectorAll('button[data-table]'))
    b.classList.toggle('selected', app.table === b.dataset.table)
  const active = $('dataTable').querySelector('.active')
  if (active && scroll)
    $('tableWrap').scrollTop =
      active.offsetTop - $('dataTable').offsetTop - $('tableWrap').clientHeight * 0.55
}
function updateData() {
  const a = app.solution
  $('bias').hidden = !a
  const choices = {}
  if (a) {
    const r = a.summary
    const names = Object.keys(r.points[0].I_A)
    for (const n of names) choices['I|' + n] = capitalize(n) + ' current'
    for (const n of names) choices['Q|' + n] = capitalize(n) + ' charge'
    if (names.includes('drain')) choices['gm|drain'] = 'Drain slope'
    const first = r.ac.find((v) => v.C_F)
    if (first) {
      app.firstFreq = first.frequency_Hz
      for (let n of names) choices['C|' + n] = 'C · ' + n + ' at ' + format(app.firstFreq, 'Hz', 3)
    }
    if (!choices[app.signal])
      app.signal = names.includes('drain')
        ? 'I|drain'
        : names.includes('anode')
          ? 'I|anode'
          : first
            ? 'C|gate'
            : names.includes('gate')
              ? 'Q|gate'
              : Object.keys(choices)[0]
  }
  $('signal').innerHTML = options(choices, app.signal)
  for (const b of $('scales').children) b.classList.toggle('selected', b.dataset.scale === app.scale)
  drawChart()
  drawTable()
  showMetrics()
}
async function choose(k, scroll = true) {
  if (!app.solution || k < 0 || k >= app.solution.summary.points.length) return
  const key = ++app.serial
  app.selected = +k
  drawChart()
  drawTable(scroll)
  showMetrics()
  try {
    let field = app.solution.demo_fields?.[k]
    if (!field && app.job && app.solution.has_fields)
      field = await fetchJSON('/api/jobs/' + app.job + '/field?index=' + k + '&variant=' + app.variant)
    if (key === app.serial && field) {
      app.fields = field
      drawScene()
    }
  } catch (e) {
    toast('Field unavailable. ' + e.message)
  }
}
function result(data, id = null, variant = 'run') {
  app.serial++
  app.token++
  app.solution = data
  app.pending = false
  app.view = data.view
  app.fields = data.initial_field
  app.selected = data.initial_index
  app.job = id
  app.variant = variant
  if (!Object.keys(app.fields).length) app.fields = null
  app.deck = data.device
  app.table = 'dc'
  app.signal = ''
  app.scale = 'linear'
  view.plane = app.view.mesh.dimension === 3 ? '3d' : 'xy'
  view.zoom = 1
  if (!id) {
    app.template = 'gaa'
    app.inputs = initialInputs('gaa')
    app.custom = null
    view.field = 'device'
  } else if (variant !== 'run' || !data.request?.device?.template) {
    app.template = 'custom'
    app.custom = data.device
    app.inputs = {
      ...initialInputs('gaa'),
      ac: !!data.summary.ac.length,
      learned: !!data.summary.stats.closure,
      closure: data.summary.stats.closure?.variant || 'current',
    }
    if (data.summary.ac.length)
      app.inputs.freq = [...new Set(data.summary.ac.map((r) => r.frequency_Hz))].join(', ')
  } else {
    const t = data.request.device.template,
      par = data.request.device.parameters || {}
    const spec = data.request.device.sweep || data.device.sweep
    app.template = t
    app.inputs = {
      ...initialInputs(t),
      ...par,
      temp: data.device.temperature_K,
      quantum: !!data.device.model.quantum,
      fermi: data.device.model.statistics === 'fermi',
      vsat: !!data.device.model.vsat,
      learned: !!data.request.options?.learned,
      closure: data.request.options?.closure || 'current',
      ac: !!data.request.frequencies_Hz?.length,
    }
    if(t==='gaa3d'){
      app.inputs.stackOperator=data.request.options?.learned?data.request.options.closure:'direct'
      app.inputs.learned=false
    }
    if (spec?.values)
      Object.assign(app.inputs, {
        start: spec.values[0],
        stop: spec.values.at(-1),
        steps: spec.values.length,
        drain: spec.fixed?.drain ?? 0.7,
      })
    if (app.inputs.ac) app.inputs.freq = data.request.frequencies_Hz.join(', ')
  }
  $('pageTitle').textContent = app.template === 'custom' ? data.device.name : titles[app.template]
  const s = data.summary
  badge(id ? (s.ok ? 'Solved' : 'Review') : 'Example run', id ? (s.ok ? 'good' : 'warn') : '')
  status(
    id
      ? 'Sweep complete · ' + s.points.length + ' bias points'
      : (offline ? 'Offline archive' : 'Saved example') +
          ' · 3D drift–diffusion · ' +
          s.points.length +
          ' bias points',
    s.ok ? '' : 'wait',
    s.stats.backend.toUpperCase() +
      '  /  ' +
      s.stats.linear_solver +
      '  ·  FP64  ·  ' +
      compact(s.stats.elapsed_s, 3) +
      ' s',
  )
  inspector()
  updateView()
  updateData()
}
function csvFile() {
  const { rows, cols } = tableData()
  if (!rows.length) return toast('No table data.')
  const quote = (x) => '"' + String(x).replace(/"/g, '""') + '"'
  download(
    'torchtcad-' + app.table + '.csv',
    [cols, ...rows].map((row) => row.map(quote).join(',')).join('\r\n'),
    'text/csv',
  )
}
function keyValues(p) {
  return Object.entries(p)
    .map(([k, v]) => kv(esc(k), esc(typeof v === 'number' ? compact(v, 6) : String(v))))
    .join('')
}
function showDesign(data) {
  const pane = $('designView')
  if(!data && app.search.study && app.search.study!=='single') return stackOverview()
  const stack = data?.family==='gaa3d'
  if (!data) {
    pane.innerHTML = '<div class="empty">No optimization loaded.</div>'
    return
  }
  const a = data.initial,
    b = data.optimized
  const x = a.points.map((r) => r.V.gate)
  const series = [
    { y: a.points.map((r) => r.I_A.drain), c: '#55719c', dash: true },
    { y: b.points.map((r) => r.I_A.drain), c: '#008674' },
  ]
  const sets = ['Gate length', 'Sheet height', 'Sheet width', 'Underlap', 'Gate offset'].map(
    (name, i) => {
      let key = ['length_nm', 'height_nm', 'width_nm', 'underlap_nm', 'workfunction_V'][i],
        u = i === 4 ? ' V' : ' nm'
      return [name, compact(a.parameters[key]) + u, compact(b.parameters[key]) + u]
    },
  )
  if(stack) sets.push(['Si section',compact(a.area_nm2)+' nm²',compact(b.area_nm2)+' nm²'])
  const h = data.history || []
  const samples = {
    dd: 'DD example',
    splg: 'SPLG example',
    dimensions: 'Geometry only',
    delay: 'ΔQ / I',
  }
  const picks =
    '<div class="seg" id="designExamples">' +
    Object.keys(samples)
      .map(
        (k) =>
          '<button data-load-study="' +
          k +
          '" class="' +
          (!app.designId && data === app.archivedStudies[k] ? 'selected' : '') +
          '">' +
          samples[k] +
          '</button>',
      )
      .join('') +
    '</div>'
  const dq = (r) => r.points.at(-1).Q_C.gate - r.points[0].Q_C.gate
  const tau = (r) => dq(r) / r.metrics.Ion_A
  const insight =
    '<div class="sheet" style="margin-top:14px"><h3>Charge and current tradeoff</h3><div class="metricStrip">' +
    '<div><small>Gate charge swing</small><b>' +
    format(dq(b), 'C') +
    '</b><small>Initial ' +
    format(dq(a), 'C') +
    '</small></div>' +
    '<div><small>ΔQ / I change</small><b>' +
    ((tau(b) / tau(a) - 1) * 100).toFixed(2) +
    '%</b><small>' +
    format(tau(a), 's') +
    ' → ' +
    format(tau(b), 's') +
    '</small></div>' +
    '<div><small>Leakage budget</small><b>' +
    (100 * data.leakage_limit).toFixed(1) +
    '%</b><small>of initial off-state current</small></div></div>' +
    '<p class="hint">ΔQ is the gate-charge change over the full gate sweep at fixed drain voltage. Dividing by I<sub>ON</sub> gives a static time estimate. Circuit delay also depends on loading, voltage trajectories and parasitics.</p></div>'
  pane.innerHTML =
    '<div class="sheet"><div class="row designHead"><h2>' + (stack?'Three-sheet GAA':'GAA') + ' inverse design</h2>' +
    tag(data.verified ? 'Constraint met' : 'Verify candidate', data.verified ? 'good' : 'warn') +
    '<span class="flex"></span>' +
    (stack ? '' : picks) +
    '</div><p class="hint">' +
    (stack ? esc(families[data.variant]) + ' · DG transport · constrained area' :
    (data.learned
      ? data.closure === 'balanced'
        ? 'SPLG–TCAD balanced'
        : 'SPLG–TCAD'
      : 'Classical DD') +
    ' search · ' +
    (data.geometry_only ? 'fixed gate offset · ' : '') +
    'fixed area and total length') + ' · V<sub>D</sub> = 0.70 V · refined verification on ' +
    a.nodes.toLocaleString() +
    ' nodes</p>' +
    '<div class="metricStrip"><div><small>Drive current</small><b>' +
    (data.drive_gain >= 0 ? '+' : '') +
    (data.drive_gain * 100).toFixed(2) +
    '%</b><small>' +
    format(a.metrics.Ion_A, 'A') +
    ' → ' +
    format(b.metrics.Ion_A, 'A') +
    '</small></div>' +
    '<div><small>Off-state current</small><b>' +
    ((data.leakage_ratio - 1) * 100).toFixed(2) +
    '%</b><small>' +
    format(a.metrics.Ioff_A, 'A') +
    ' → ' +
    format(b.metrics.Ioff_A, 'A') +
    '</small></div><div><small>Adjoint search</small><b>' +
    data.iterations +
    ' iterations</b><small>' +
    h.length +
    ' candidates · ' +
    (data.optimizer_converged ? 'converged' : 'iteration limit') +
    '</small></div></div></div>' +
    '<div class="designGrid">' +
    ['ON region', 'Full dynamic range']
      .map(
        (v, j) =>
          '<div class="sheet"><h3>' +
          v +
          '</h3>' +
          chartSVG(x, series, {
            log: !!j,
            label: 'Drain current',
            unit: 'A',
            width: 440,
            height: 235,
            id: 'd' + j,
          }) +
          '<div class="line"><span class="minor"><b class="swatch" style="background:#55719c"></b>Initial</span><span class="minor"><b class="swatch" style="background:#008674"></b>Optimized</span></div></div>',
      )
      .join('') +
    '<div class="sheet"><h3>Geometry and gate stack</h3><div class="tableBox"><table>' +
    tableHTML(['Parameter', 'Initial', 'Optimized'], sets) +
    '</table></div>' +
    (app.designId
      ? '<div class="row"><button class="sub" data-case="initial">Open initial</button><button class="sub" data-case="optimized">Open optimized</button></div>'
      : '') +
    '</div>' +
    '<div class="sheet"><h3>Search history</h3><div class="tableBox"><table>' +
    tableHTML(
      ['Candidate', 'I on (µA)', 'I off (pA)', 'Adjoint residual'],
      h.map((q) => [
        q.number,
        compact(q.on_A * 1e6, 5),
        compact(q.off_A * 1e12, 4),
        sci(q.on_adjoint_residual, 2),
      ]),
    ) +
    '</table></div></div></div>' +
    insight +
    '<div class="sheet" style="margin-top:14px"><h3>Interpretation</h3><p class="hint">' +
    (stack ? 'Both curves use direct three-sheet DC solves on the verification grid, with no learned correction. The OFF and area budgets are checked separately from drive improvement. ' +
        (data.drive_improved ? 'The candidate improves drive.' : 'The candidate does not improve drive.') +
        ' The model has no process calibration.</p></div>' :
    (data.objective === 'delay'
      ? 'The search minimizes ΔQ / I while retaining at least ' +
        (100 * data.minimum_drive).toFixed(1) +
        '% of the initial drive current.'
      : 'The search maximizes on-state current and requires a positive drive gain.') +
    ' The leakage budget is checked on the finer reference with learning disabled. This is a synthetic classical silicon model at 300 K. Process feasibility requires a separate measurement study.</p></div>')
  badge(app.designId ? 'Design run' : 'Example run', app.designId ? 'good' : '')
  for (const b of pane.querySelectorAll('[data-load-study]'))
    b.onclick = () => {
      if (app.busy) return
      app.designId = null
      app.design = app.archivedStudies[b.dataset.loadStudy]
      setDesignParameters(app.design)
      inspector()
      showDesign(app.design)
    }
  for (const e of pane.querySelectorAll('[data-case]'))
    e.onclick = () => openVariant(app.designId, e.dataset.case)
  status(
    app.designId ? 'Design result' : 'Saved example · GAA optimization',
    '',
    'Adjoint gradients · refined verification',
  )
}
function showBatch(data) {
  const pane = $('batchView'),
    values = app.inputs.values || ''
  const hdr =
    '<div class="sheet"><div class="row"><h2>Device dataset</h2>' +
    tag(data ? 'Results' : 'New study', data ? 'good' : '') +
    '</div><p class="hint">Each row runs the device sweep independently. Only complete, verified results belong in a training set.</p></div>'
  let vals = []
  try {
    vals = parseNumbers(values)
  } catch {}
  pane.innerHTML =
    hdr +
    '<div class="sheet"><h3>' +
    esc(data?.variable || app.inputs.variable) +
    '</h3><div class="tableBox"><table>' +
    tableHTML(
      ['Value', 'Status', 'Nodes', 'I on', 'I off', 'Time'],
      data
        ? data.records.map((a) => [
            a.value,
            a.status,
            a.nodes || '–',
            format(a.metrics?.Ion_A, 'A'),
            format(a.metrics?.Ioff_A, 'A'),
            a.seconds ? compact(a.seconds, 3) + ' s' : '–',
          ])
        : vals.map((v) => [v, 'Pending', '–', '–', '–', '–']),
      data ? data.records.map((_, j) => j) : [],
    ) +
    '</table></div>' +
    '<p class="hint">' +
    (data
      ? 'Choose a completed row to inspect its device in the viewer.'
      : 'Select the varying parameter and enter values in the left panel.') +
    '</p></div>'
  if (data) {
    for (const b of pane.querySelectorAll('tr[data-i]'))
      b.onclick = () => {
        const row = data.records[+b.dataset.i]
        if (row.status === 'failed') return toast(row.message)
        openVariant(app.batchId, 'case-' + b.dataset.i)
      }
  }
  if (data)
    status(
      'Dataset complete · ' +
        data.records.filter((x) => x.status === 'accepted').length +
        ' / ' +
        data.records.length +
        ' accepted',
    )
  else status('Configure a batch · ' + vals.length + ' cases', 'off')
}

async function openVariant(id, key) {
  try {
    const data = await fetchJSON('/api/jobs/' + id + '/result?variant=' + key)
    app.pending = false
    updateMode('device')
    result(data, id, key)
  } catch (e) {
    toast(e.message)
  }
}
async function finish(id, kind) {
  if (kind === 'sweep') return openVariant(id, 'run')
  const data = await fetchJSON('/api/jobs/' + id + '/result?variant=' + kind)
  if (kind === 'design') {
    app.designId = id
    app.design = data
    setDesignParameters(data)
    inspector()
    showDesign(data)
  } else {
    app.batchId = id
    app.batch = data
    showBatch(data)
    badge('Dataset ready', 'good')
  }
}
async function watch(id, kind) {
  busy(true)
  app.active = id
  badge('Queued', 'warn')
  try {
    for (;;) {
      const t = await fetchJSON('/api/jobs/' + id)
      if (t.status === 'complete') {
        busy(false)
        await finish(id, kind)
        break
      }
      if (t.status === 'failed' || t.status === 'cancelled' || t.status === 'interrupted')
        throw Error(t.message || capitalize(t.status))
      const note =
        t.last?.kind === 'candidate'
          ? 'Candidate ' +
            (t.last.number + 1) +
            '  ·  ' +
            format(t.last.on_A, 'A') +
            ' on  ·  ' +
            format(t.last.off_A, 'A') +
            ' off'
          : t.last?.kind === 'verification'
            ? 'Verifying ' + t.last.label + ' on fine grid'
            : t.completed + ' / ' + (t.total === 1 && !t.completed ? '…' : t.total) + ' complete'
      status(
        (t.status === 'queued' ? 'Queued' : 'Solving') + '  ·  ' + note,
        'busy',
        id.slice(0, 8) + ' · ' + Math.max(0, Date.now() / 1000 - t.started).toFixed(1) + ' s',
      )
      badge('Running', 'warn')
      await new Promise((done) => setTimeout(done, 350))
    }
  } catch (e) {
    toast(e.message, 9000)
    badge('Stopped', 'bad')
    status(e.message, 'wait')
  } finally {
    app.active = null
    busy(false)
  }
}
async function play() {
  if (offline) {
    showHelp()
    return
  }
  if (app.busy) {
    if (app.active) await fetchJSON('/api/jobs/' + app.active + '/cancel', {})
    return
  }
  try {
    const job = request()
    if (job.kind === 'batch' && !job.values) throw Error('Select a template first.')
    ++app.token
    busy(true)
    status('Queuing simulation…', 'busy')
    const { id } = await fetchJSON('/api/jobs', job)
    await watch(id, job.kind)
  } catch (e) {
    busy(false)
    toast(e.message)
    status(e.message, 'wait')
  }
}
async function loadRuns() {
  try {
    const items = await fetchJSON('/api/jobs')
    const html = items
      .map(
        (r) =>
          '<button class="menu" data-id="' +
          esc(r.id) +
          '">' +
          ico(r.kind === 'design' ? 'target' : r.kind === 'batch' ? 'tiles' : 'cube') +
          '<span>' +
          esc(r.label) +
          '<small>' +
          esc(new Date(r.started * 1000).toLocaleString()) +
          ' · ' +
          esc(r.id.slice(0, 8)) +
          '</small></span><span class="flex"></span>' +
          tag(
            r.accepted === false ? 'Review' : r.status,
            r.accepted ? 'good' : r.status === 'failed' ? 'bad' : '',
          ) +
          '</button>',
      )
      .join('')
    modal(
      'Run history',
      html || '<p>New runs will appear here. The built-in examples are available from Reset.</p>',
    )
    for (const el of $('modalBody').querySelectorAll('[data-id]'))
      el.onclick = async () => {
        const record = items.find((t) => t.id === el.dataset.id)
        if (['failed', 'cancelled', 'interrupted'].includes(record.status)) {
          closeModal()
          return toast(record.message || record.status)
        }
        closeModal()
        app.pending = false
        updateMode(record.kind === 'sweep' ? 'device' : record.kind)
        if (record.status === 'complete') await finish(record.id, record.kind)
        else await watch(record.id, record.kind)
      }
  } catch (e) {
    toast(e.message)
  }
}
function exportMenu() {
  if (app.mode === 'validation') {
    download('torchtcad-validation.json', JSON.stringify(app.evidence, null, 2))
    return
  }
  const file = app.mode === 'design' ? app.designId : app.mode === 'batch' ? app.batchId : app.job
  const data =
    app.mode === 'device' ? app.solution?.summary : app.mode === 'design' ? app.design : app.batch
  const items = []
  if (file)
    items.push(['archive', 'ZIP · complete run', 'Inputs, logs, measurements, arrays and checksums'])
  if (data) items.push(['results', 'JSON · results', 'Full precision values and simulation details'])
  if (app.deck && app.mode === 'device')
    items.push(['device', 'JSON · device deck', 'Resolved mesh, contacts and models'])
  if (app.solution && app.mode === 'device')
    items.push(
      ['table', 'CSV · visible table', 'Current tab, in display precision'],
      ['svg', 'SVG · plot', 'Scalable vector plot'],
    )
  if (!items.length) return toast('Run a simulation first.')
  modal(
    'Export',
    items
      .map(
        (a) =>
          '<button data-export="' +
          a[0] +
          '" class="menu">' +
          ico('download') +
          '<span>' +
          a[1] +
          '<small>' +
          a[2] +
          '</small></span></button>',
      )
      .join(''),
  )
  for (const btn of $('modalBody').querySelectorAll('[data-export]'))
    btn.onclick = () => {
      switch (btn.dataset.export) {
        case 'archive':
          window.location.href = '/api/jobs/' + file + '/download'
          break
        case 'results':
          download('torchtcad-' + app.mode + '.json', JSON.stringify(data, null, 2))
          break
        case 'device':
          download('device.json', JSON.stringify(app.deck, null, 2))
          break
        case 'table':
          csvFile()
          break
        case 'svg':
          savePlot()
          break
      }
      closeModal()
    }
}
function savePlot() {
  const svg = $('chart').querySelector('svg')
  if (!svg) return toast('No curve.')
  const dupe = svg.cloneNode(true)
  dupe.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
  dupe.setAttribute('font-family', 'Arial, sans-serif')
  download('torchtcad-plot.svg', dupe.outerHTML, 'image/svg+xml')
}
function editDeck(obj = app.deck) {
  if (!obj) return
  modal(
    'Device deck',
    '<p>Coordinates in nm · concentrations in cm⁻³ · bias in V. Edit regions, contacts, material parameters or the complete bias path.</p><textarea id="jsonText" spellcheck="false" aria-label="JSON device">' +
      esc(JSON.stringify(obj, null, 2)) +
      '</textarea><div id="deckErr" class="hint alert"></div><div class="row"><button class="sub" id="deckSave">Download JSON</button>' +
      (offline ? '' : '<button class="mainbtn" id="deckApply">Validate & apply</button>') +
      '</div>',
  )
  $('deckSave').onclick = () => {
    try {
      download('device.json', JSON.stringify(JSON.parse($('jsonText').value), null, 2))
    } catch (e) {
      $('deckErr').textContent = e.message
    }
  }
  if (offline) {
    $('jsonText').readOnly = true
    return
  }
  $('deckApply').onclick = async () => {
    try {
      const obj = JSON.parse($('jsonText').value)
      const r = await fetchJSON('/api/preview', { device: obj })
      closeModal()
      app.custom = r.device
      app.template = 'custom'
      app.inputs = initialInputs('gaa')
      app.inputs.ac = false
      app.solution = null
      app.job = null
      $('pageTitle').textContent = r.device.name
      inspector()
      view.plane = r.view.mesh.dimension === 3 ? '3d' : 'xy'
      view.zoom = 1
      await preview()
    } catch (e) {
      $('deckErr').textContent = e.message
    }
  }
}
function setDesignParameters(data) {
  if(data.family==='gaa3d'){
    const a=data.initial.parameters
    app.search={study:data.variant,screen:data.grid,reference:data.reference_grid,
       length_nm:a.length_nm,width_nm:a.width_nm,height_nm:a.height_nm,
       maxiter:data.request?.inverse?.maxiter || 20,fraction:+(data.leakage_limit*100).toFixed(6)}
    return
  }
  app.search = {
    fraction: +(100 * data.leakage_limit).toFixed(5),
    maxiter: data.request?.inverse?.maxiter || 18,
    resolution: data.coarse_resolution || 0.68,
    fine: data.verification_resolution || 2.25,
    learned: !!data.learned,
    balanced: data.closure === 'balanced',
    geometry_only: !!data.geometry_only,
    objective: data.objective || 'drive',
    minimum_drive: (data.minimum_drive || 1) * 100,
  }
}
async function reset() {
  if (app.mode === 'validation') {
    resetValidation()
    return
  }
  if (app.mode === 'design') {
    app.designId = null
    app.search = { fraction: 75, maxiter: 18, resolution: 0.68, fine: 1.4, learned: false }
    app.design = app.designExample
    setDesignParameters(app.design)
    inspector()
    showDesign(app.design)
    return
  }
  if (app.mode === 'batch') {
    app.batch = null
    app.batchId = null
    app.inputs = initialInputs(app.template)
    inspector()
    showBatch(null)
    return
  }
  const data = app.example
  view.grid = false
  view.gate = true
  $('meshBtn').classList.remove('selected')
  $('hideGate').classList.remove('selected')
  result(data)
  fitView()
}
function showHelp() {
  modal(
    'TorchTCAD Studio',
    '<p><strong>Device</strong> · Choose a template, edit the geometry and inspect the mesh. The initial archive contains a real, previously computed CUDA sweep. A parameter change requires a new solve.</p><p><strong>Fields</strong> · Drag the 3D view and scroll to zoom. Electric field and current-density magnitudes use a local projection of edge data. Integrate original edge fluxes for conservation checks. Choose XY, XZ or YZ and move the slice slider. Click a plot or table row to change the bias. The geometry view uses schematic gate and electrode thicknesses. EOT gates use a Robin boundary.</p><p><strong>Inverse design</strong> · Solve a fixed-area design with an implicit terminal adjoint, then compare on the finer grid. <strong>Datasets</strong> runs a list of independently defined structures.</p><p>Device dimensions are in nm and doping in cm⁻³. Currents in amperes are positive into the device. AC uses exp(+jωt). The AC table shows diagonal admittances. The complete matrices are in the JSON and ZIP exports.</p><p><strong>Validation</strong> · Compare archived device curves, measured planar data, mesh sensitivity and hardware times. Use the variable-drain operator for learned 1 MHz AC.</p><p><strong>Research software</strong> · Synthetic model parameters. Mesh and convergence checks do not establish process calibration.</p><pre>python -m pip install ".[studio]"\npython -m torchtcad studio --open</pre>' +
      (offline
        ? '<p>This file displays archived results. For new simulations use the Studio command from the source directory.</p>'
        : ''),
  )
}
async function boot() {
  icons()
  wireScene()
  buttonState()
  inspector()
  $('nav').onclick = (e) => {
    const b = e.target.closest('button[data-mode]')
    if (b) updateMode(b.dataset.mode)
  }
  $('setup').onchange = onChange
  $('backend').onchange = (e) => {
    app.backend = e.target.value
    status(app.backend.toUpperCase() + ' selected for next run', 'off')
  }
  $('tabBar').onclick = (e) => {
    const b = e.target.closest('button[data-table]')
    if (b) {
      app.table = b.dataset.table
      drawTable()
    }
  }
  $('dataTable').onclick = (e) => {
    const r = e.target.closest('tr[data-i]')
    if (r) choose(Number(r.dataset.i), false)
  }
  $('biasValue').oninput = (e) => choose(Number(e.target.value))
  $('signal').onchange = (e) => {
    app.signal = e.target.value
    drawChart()
    showMetrics()
  }
  $('scales').onclick = (e) => {
    const b = e.target.closest('button[data-scale]')
    if (b) {
      app.scale = b.dataset.scale
      updateData()
    }
  }
  $('help').onclick = showHelp
  $('closeModal').onclick = closeModal
  $('metricInfo').onclick = () =>
    modal(
      'Electrical metrics',
      '<p>On and off currents use the magnitude of the drain current at the specified supply and at zero gate bias. Currents are for the entire simulated device, without width normalization.</p><p>Threshold uses a constant 100 nA with log-current interpolation. SS is fitted in the 1 pA to 1 nA window, requiring at least three samples and a span above half a decade. Transconductance is a numerical voltage derivative.</p><p>DC imbalance is the absolute sum of all terminal currents. AC checks include displacement current. Small-signal capacitance is Im(Y)/ω. A missing threshold or insufficient SS window is reported as a dash.</p>',
    )
  $('preview').onclick = preview
  $('reset').onclick = reset
  $('runs').onclick = loadRuns
  $('runBtn').onclick = play
  $('editBtn').onclick = () => editDeck()
  $('loadBtn').onclick = () => $('fileLoad').click()
  $('fileLoad').onchange = async (e) => {
    const f = e.target.files[0]
    e.target.value = ''
    if (f) {
      try {
        editDeck(JSON.parse(await f.text()))
      } catch (er) {
        toast(er.message)
      }
    }
  }
  $('exportBtn').onclick = exportMenu
  $('csv').onclick = csvFile
  $('plotSave').onclick = savePlot
  $('engine').onclick = () =>
    modal(
      'Compute environment',
      '<pre>' +
        esc(JSON.stringify(app.doctor || { message: 'Waiting for local engine' }, null, 2)) +
        '</pre>',
    )
  $('modal').onclick = (e) => {
    if (e.target === $('modal') && e.clientX < $('modal').getBoundingClientRect().left) closeModal()
  }
  document.onkeydown = (e) => {
    if (e.key === 'Escape') $('viewer').classList.remove('full')
  }
  document.body.dataset.readonly = String(offline)
  if (offline) {
    $('backendWrap').hidden = true
    $('loadBtn').hidden = true
    $('runs').hidden = true
    $('engineText').textContent = 'Archive'
    $('healthLamp').className = 'lamp off'
    document.querySelector('button[data-mode=batch]').hidden = true
    app.doctor = { mode: 'Offline archive' }
  }
  try {
    const [init, design, learned, dimensions, delay, evidence] = await Promise.all(
      ['gaa', 'design', 'learned', 'dimensions', 'delay', 'validation'].map((k) =>
        fetchJSON('/api/demo/' + k),
      ),
    )
    app.archivedStudies = { dd: design, splg: learned, dimensions, delay }
    app.designExample = design
    app.learnedExample = learned
    app.evidence = evidence
    app.example = init
    app.design = design
    setDesignParameters(design)
    result(init)
    fitView()
    if (!offline) {
      const info = await fetchJSON('/api/info')
      $('version').textContent = info.version.replace(/a\d+$/, '')
      const cfg = await fetchJSON('/api/doctor')
      app.doctor = cfg
      if (cfg.cuda && cfg.cudss) {
        app.backend = 'cuda'
        $('backend').value = 'cuda'
        $('engineText').textContent = cfg.gpu.replace('NVIDIA GeForce ', '').replace('NVIDIA ', '')
      } else {
        $('engineText').textContent = 'CPU ready'
        $('backend').querySelector('option[value=cuda]').disabled = true
      }
    }
  } catch (e) {
    toast(e.message, 12000)
    status('Studio: ' + e.message, 'wait')
  }
}
boot()
