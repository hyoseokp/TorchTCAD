'use strict'
// Archived measurements and matched numerical comparisons.
const evidenceView = {
  suite: 'accuracy',
  structure: 0,
  sample: 0,
  observable: 'id_A',
  pairedHost: 'workstation',
  deviceType: 'nmos',
  curveType: 'other_transfer',
  port: 'cgg',
  drain: 0.35,
}
const vnum = (n, places = 2) => Number(n).toFixed(places)
const vpct = (n, p = 2) => vnum(100 * n, p) + '%'
const methodNames = {
  baseline: 'Coarse DD',
  original: 'Current fit',
  learned: 'SPLG–TCAD',
  extrapolate: 'Balanced + predictor',
  medium: 'Medium DD',
  training_grid: 'Training grid DD',
  refined: 'Fine DD',
}

function chooseEvidence() {
  const v = evidenceView,
    ev = app.evidence
  if (v.suite === 'balanced') return ev.balanced
  if (v.suite === 'family')
    return {
      measurements: ev.family.rows.map((r) => ({ ...r, calibration: r.fit, resolution: 1 })),
      source: ev.source,
      license_url: ev.license_url,
    }
  return ev
}
function biasExample() {
  const t = app.evidence.sweep,
    v = evidenceView
  return t.records.find((r) => r.index === v.structure && Math.abs(r.drain - v.drain) < 1e-8)
}
function biasInspector() {
  const t = app.evidence.sweep,
    v = evidenceView,
    d = biasExample().parameters
  const index = Object.fromEntries(
    Array.from({ length: t.devices }, (_, j) => [j, 'Device ' + String(j + 1).padStart(2, '0')]),
  )
  return (
    section(
      'Operating point',
      'chart',
      sel('structure', 'Shape', index, v.structure) +
        sel('drain', 'Drain', Object.fromEntries(t.Vd.map((v) => [v, vnum(v) + ' V'])), v.drain) +
        sel(
          'port',
          'Observable',
          {
            i: 'Drain current',
            q: 'Gate charge',
            gm: 'Transconductance',
            gds: 'Output conductance',
            cgg: 'Gate capacitance',
            cgd: 'Cgd',
          },
          v.port,
        ),
    ) +
    section(
      'Geometry',
      'cube',
      kv('Gate length', vnum(d.length_nm, 3) + ' nm') +
        kv('Height', vnum(d.height_nm, 3) + ' nm') +
        kv('Width', vnum(90 / d.height_nm, 3) + ' nm') +
        kv('Underlap', vnum(d.underlap_nm, 3) + ' nm') +
        kv('Gate offset', vnum(1000 * d.workfunction_V, 2) + ' mV'),
    ) +
    section(
      'Experiment',
      'grid',
      kv('Training biases', '0.05 V, 0.70 V') +
        kv('Frequency', '1 MHz') +
        kv('Fine nodes', '3,311') +
        kv('Coarse nodes', '270') +
        kv('GPU', 'RTX 5880 Ada'),
    )
  )
}
function biasEvidence() {
  const t = app.evidence.sweep,
    v = evidenceView,
    r = biasExample(),
    q = t.quality.learned.all
  const keys = {
    i: ['Drain current', 'A'],
    q: ['Gate charge', 'C'],
    gm: ['Transconductance', 'S'],
    gds: ['Output conductance', 'S'],
    cgg: ['Gate capacitance', 'F'],
    cgd: ['Cgd', 'F'],
  }
  const name = keys[v.port],
    a = r.fine[v.port]
  const series = ['fine', 'coarse', 'learned'].map((key, j) => ({
    name: ['Fine DD', 'Coarse DD', 'SPLG–TCAD'][j],
    c: ['#273d61', '#c37a22', '#008575'][j],
    dash: j < 2,
    y: r[key][v.port],
  }))
  const difference = series.slice(1).map((l) => ({ ...l, y: l.y.map((n, k) => Math.abs(n - a[k])) }))
  let result = vheading(
    'Drain-bias transfer and AC response',
    'A fixed operator for each geometry · 16 unseen shapes · 96 sweeps · DC and 1 MHz linearization',
    'Variable drain',
    [
      ['Mean current error', vpct(q.mean_abs_relative_I, 3), '1,200 nonzero-drain points'],
      ['Gate capacitance L2', vpct(q.cgg_relL2), '1,440 small-signal solutions'],
      ['Median time ratio', vnum(q.median_speedup) + '×', 'Fine DD / SPLG–TCAD with AC'],
    ],
  )
  result +=
    '<div class="designGrid vplots">' +
    vplot(name[0] + ' · ' + vnum(v.drain) + ' V drain', t.Vg, series, {
      label: name[0],
      unit: name[1],
      log: v.port === 'i' && v.drain > 0,
      id: 'bias1',
    }) +
    vplot('Absolute deviation', t.Vg, difference, {
      label: 'Absolute error',
      unit: name[1],
      id: 'bias2',
    }) +
    '</div>'
  const info = [
    ['Coarse DD', t.quality.coarse.all],
    ['Learned', q],
    ['Learned · interior biases', t.quality.learned.interior],
  ]
  result += vtable(
    'Comparison with the fine model',
    ['Sample', 'Mean |ΔI/I|', 'Charge L2', 'gm L2', 'gds L2', 'Cgg L2', 'Cgd L2', 'Time ratio'],
    info.map(([label, m]) => [
      label,
      vpct(m.mean_abs_relative_I, 3),
      vpct(m.q_relL2),
      vpct(m.gm_relL2),
      vpct(m.gds_relL2),
      vpct(m.cgg_relL2),
      vpct(m.cgd_relL2),
      vnum(m.median_speedup) + '×',
    ]),
    '<p class="hint">Gate bias spans 0 to 0.7 V. The intermediate drain biases are 0.20, 0.35 and 0.50 V. Both models solve the same continuity equations with the learned coefficients held fixed for each shape. The operator was fitted only to DC current and gate charge. At Vd = 0, current relative errors are undefined. Matrix capacitances use the signed Im(Y)/ω convention.</p>',
  )
  result += vtable(
    'Device ' + (v.structure + 1) + ' · ' + name[0],
    [
      'Gate voltage (V)',
      'Fine (' + name[1] + ')',
      'Coarse (' + name[1] + ')',
      'Learned (' + name[1] + ')',
    ],
    t.Vg.map((g, j) => [vnum(g, 3), ...series.map((v) => sci(v.y[j], 6))]),
  )
  return result
}
function stackEvidence() {
  const d = app.evidence.stack,
    dd = d.filter((a) => !a.q),
    last = dd.at(-1),
    prev = dd.at(-2)
  let result = vheading(
    'Three stacked nanosheets',
    'Shared source and drain · explicit SiO₂ and high-k · 15-point DC sweeps at Vd = 0.70 V',
    'RTX 5880 Ada',
    [
      ['Largest mesh', last.nodes.toLocaleString(), last.dofs.toLocaleString() + ' free unknowns'],
      ['On-current change', vpct((last.Ion - prev.Ion) / prev.Ion), 'Last two classical grids'],
      ['DC sweep', vnum(last.time) + ' s', 'Single warm classical solve'],
    ],
  )
  const trials = [dd[0], last, d.at(-1)]
  const series = trials.map((r, j) => ({
    name: (r.q ? 'DG + FD' : 'DD') + ' · ' + r.nodes.toLocaleString(),
    y: r.ids,
    dash: j === 0,
    c: ['#c37a22', '#273d61', '#008575'][j],
  }))
  result +=
    '<div class="designGrid vplots">' +
    [false, true]
      .map((log, j) =>
        vplot(log ? 'Full current range' : 'Drive region', last.vg, series, {
          log,
          label: 'Drain current',
          unit: 'A',
          id: 'stack' + j,
        }),
      )
      .join('') +
    '</div>'
  result += vtable(
    'Grid and physics sensitivity',
    ['Physics', 'Nodes', 'Free variables', 'Ion (µA)', 'Ioff (pA)', 'DC time (s)', 'Max. KCL (A)'],
    d.map((p) => [
      p.q ? 'DG + FD' : 'DD',
      p.nodes.toLocaleString(),
      p.dofs.toLocaleString(),
      vnum(1e6 * p.Ion, 4),
      vnum(1e12 * p.Ioff, 4),
      vnum(p.time, 3),
      sci(p.kcl, 3),
    ]),
    '<p class="hint">DD is classical drift–diffusion. DG + FD includes density-gradient terms and Fermi–Dirac statistics. The two dielectric layers are resolved in the mesh. The barrier penetration length is an illustrative 0.45 nm. Times include setup and DC continuation, with no AC or file export. Changes in the transport model can exceed the effect of the last refinement.</p>',
  )
  return result
}
function runtimeEvidence() {
  const t = app.evidence.reference,
    meta = app.evidence
  const a = meta.farm
  let result = vtable(
    'Independent GAA comparison · DEVSIM ' + meta.reference_version + ' and TorchTCAD',
    ['Nodes', 'DEVSIM CPU (s)', 'TorchTCAD CPU (s)', 'RTX 3060 (s)', 'DEVSIM / CUDA', 'Max. |ΔI/I|'],
    t.map((p) => [
      p.nodes.toLocaleString(),
      vnum(p.times.DEVSIM, 4),
      vnum(Math.min(p.times.superlu, p.times.pardiso), 4),
      vnum(p.times.cuDSS, 4),
      vnum(p.ratio) + '×',
      sci(p.max_error, 2),
    ]),
    '<p class="hint">Separate test on one Core i7-12700 workstation. Three warm FP64 runs per solver, 28 explicit drain-ramp steps, 29 gate points, contact currents and fields. Both decks use matching physical parameters. DEVSIM uses its own tetrahedral assembly, carrier variables and stopping criteria.</p>',
  )
  result += vtable(
    'Independent device scheduling · two computers',
    ['Workers', '12 sweeps (s)', 'Sweeps per minute', 'Relative to RTX 5880'],
    [
      ['RTX 3060', a.first],
      ['RTX 5880 Ada', a.second],
      ['Both', a.both],
    ].map(([k, s]) => [k, vnum(s, 3), vnum(720 / s), vnum(a.second / s) + '×']),
    '<p class="hint">Each worker runs an independent geometry. Times include full-case transfers, integrity checks and the combined CSV. The experiment uses warm workers and excludes environment setup. This comparison concerns independent cases only.</p>',
  )
  return result
}
function resetValidation() {
  Object.assign(evidenceView, {
    suite: 'accuracy',
    structure: 0,
    sample: 0,
    observable: 'id_A',
    pairedHost: 'workstation',
    deviceType: 'nmos',
    curveType: 'other_transfer',
    port: 'cgg',
    drain: 0.35,
  })
  validationInspector()
  showValidation()
}
function selectValidation(k, value) {
  if (!(k in evidenceView)) return
  if (['suite', 'deviceType', 'curveType'].includes(k)) {
    evidenceView.structure = 0
    evidenceView.sample = 0
  }
  evidenceView[k] = ['structure', 'sample', 'drain'].includes(k) ? +value : value
  validationInspector()
  showValidation()
}
function validationInspector() {
  const ev = chooseEvidence(),
    v = evidenceView
  $('preview').hidden = true
  if (!ev) return
  const names = {
    accuracy: 'GAA · current fit',
    balanced: 'GAA · current + charge',
    bias: 'GAA · variable drain & AC',
    stack: 'Stacked GAA',
    runtime: 'CUDA and multi-GPU',
    measured: 'IHP · single device',
    family: 'IHP · multiple lengths',
    complementary: 'IHP · NMOS and PMOS',
    quantum: 'Inversion layer · SP and DG',
    ...(app.evidence?.wire ? { wire: 'Cylindrical GAA · reference' } : {}),
    ...(app.evidence?.paired ? { paired: 'End-to-end comparison' } : {}),
  }
  let html =
    '<section><h3 class="caption">Benchmark library</h3><h2>Validation</h2><p class="hint">Select a saved experiment. Timings and device data are read-only.</p></section><section><select aria-label="Benchmark" name="suite">' +
    options(names, v.suite) +
    '</select></section>'
  if (v.suite === 'accuracy' || v.suite === 'balanced') {
    const d = ev.curves[v.structure].parameters
    html += section(
      'Test case',
      'cube',
      sel(
        'structure',
        'Shape',
        ev.curves.map((it, i) => 'Device ' + String(i + 1).padStart(2, '0')),
        v.structure,
      ) + sel('observable', 'Plot', { id_A: 'Drain current', qg_C: 'Gate charge' }, v.observable),
    )
    html += section(
      'Geometry',
      'layers',
      kv('Gate length', vnum(d.length_nm, 3) + ' nm') +
        kv('Sheet height', vnum(d.height_nm, 3) + ' nm') +
        kv('Sheet width', vnum(90 / d.height_nm, 3) + ' nm') +
        kv('Underlap', vnum(d.underlap_nm, 3) + ' nm') +
        kv('Gate offset', vnum(d.workfunction_V * 1000, 2) + ' mV'),
    )
    html += section(
      'Conditions',
      'grid',
      kv('Drain bias', '0.70 V') +
        kv('EOT', '1.0 nm') +
        kv('Temperature', '300 K') +
        kv('Si area', '90 nm²') +
        kv('Total length', '40 nm') +
        kv('GPU', 'RTX 3060'),
    )
  } else if (v.suite === 'complementary') {
    html += measuredSide()
  } else if (v.suite === 'paired') {
    html += pairedInspector()
  } else if (v.suite === 'wire') {
    const w = ev.wire.shapes[v.sample]
    html +=
      section(
        'Wire geometry',
        'cube',
        sel(
          'sample',
          'D × L',
          ev.wire.shapes.map((k) => k.diameter + ' × ' + k.length + ' nm'),
          v.sample,
        ) +
          kv('Diameter', w.diameter + ' nm') +
          kv('Gate length', w.length + ' nm') +
          kv('Nodes', w.nodes.toLocaleString()) +
          kv('Temperature', '300 K') +
          kv('Interfacial oxide', '0.40 nm') +
          kv('High-k', '2.82 nm'),
      ) +
      section(
        'Reference',
        'grid',
        '<p class="hint">Public forward-operation tables attributed to Silvaco Victory Device. The I–V fit used four geometries. Capacitances were held out for all devices.</p>' +
          '<p class="hint"><a href="' +
          esc(ev.wire.source_url) +
          '" target="_blank" rel="noopener noreferrer">View pinned source</a></p>',
      )
  } else if (v.suite === 'quantum') {
    html +=
      section(
        'Reference',
        'layers',
        kv('Orientation', '(100) silicon') +
          kv('Acceptors', '10¹⁷ cm⁻³') +
          kv('EOT', '1.5 nm') +
          kv('Depth', '160 nm') +
          kv('Temperature', '300 K') +
          kv('Valley groups', '2 + 4') +
          kv('Subbands', '56 per group') +
          kv('Intervals', '1,280'),
      ) +
      section(
        'Model assumptions',
        'grid',
        '<p class="hint">Electron confinement uses hard walls and local holes. Density gradient uses an electron mass of ⅓ and a 0.10 nm extrapolation length.</p>',
      )
  } else if (v.suite === 'bias') {
    html += biasInspector()
  } else if (v.suite === 'stack') {
    html += section(
      'Stack',
      'layers',
      kv('Sheets', '3') +
        kv('Gate length', '20 nm') +
        kv('Sheet width', '14 nm') +
        kv('Thickness', '5 nm') +
        kv('Pitch', '14 nm') +
        kv('Interfacial oxide', '0.50 nm') +
        kv('High-k layer', '2.50 nm') +
        kv('High-k εᵣ', '20') +
        kv('Supply', '0.70 V'),
    )
  } else if (v.suite === 'runtime') {
    html += section(
      'Hardware',
      'cpu',
      kv('GPU', 'RTX 5880 Ada') +
        kv('CPU', 'Xeon w3-2435') +
        kv('Threads', '6') +
        kv('Precision', 'FP64'),
    )
    html += section(
      'Test controls',
      'grid',
      kv('Gate points', '29') +
        kv('Drain bias', '0.70 V') +
        kv('Repetitions', '3') +
        kv('Comparison', 'Median') +
        '<p class="hint">A warm CUDA sweep is compared with the faster of two CPU reference solvers at the same mesh size.</p>',
    )
  } else {
    const d = ev.measurements[v.sample]
    html += section(
      'Sweep',
      'chart',
      sel(
        'sample',
        'Case',
        ev.measurements.map((it, i) => 'Run ' + (i + 1)),
        v.sample,
      ) +
        kv('Geometry', 'Planar NMOS') +
        kv('W', d.W_um + ' µm') +
        kv('L', d.L_um + ' µm') +
        kv('Drain', vnum(d.Vd) + ' V') +
        kv('Temperature', '27 °C') +
        kv('Mesh scale', d.resolution + '×'),
    )
    html += section(
      'Calibration',
      'grid',
      v.suite === 'family'
        ? '<p class="hint">Global fit using 104 points across four lengths and two drain biases. Other lengths and all 0.6 V curves were withheld. Three fitted parameters reached their bounds.</p>'
        : '<p class="hint">One 500 nm device, 50 mV drain bias. Work function, channel doping, mobility scale and EOT fitted to 13 gate values. Other lengths and drain biases were withheld.</p>',
    )
  }
  $('setup').innerHTML = html
  icons()
}
function vstrip(items) {
  return (
    '<div class="metricStrip">' +
    items
      .map(
        (a) =>
          '<div><small>' +
          esc(a[0]) +
          '</small><b>' +
          esc(a[1]) +
          '</b><small>' +
          esc(a[2]) +
          '</small></div>',
      )
      .join('') +
    '</div>'
  )
}
function vtable(title, columns, rows, after = '') {
  return (
    '<div class="sheet"><h3>' +
    esc(title) +
    '</h3><div class="tableBox"><table>' +
    tableHTML(columns, rows) +
    '</table></div>' +
    after +
    '</div>'
  )
}
function vplot(title, x, lines, cfg) {
  return (
    '<div class="sheet"><h3>' +
    esc(title) +
    '</h3>' +
    chartSVG(x, lines, { width: 455, height: 245, ...cfg }) +
    '<div class="line vlegend">' +
    lines
      .map(
        (s) =>
          '<span class="minor"><b class="swatch" style="background:' +
          s.c +
          '"></b>' +
          esc(s.name) +
          '</span>',
      )
      .join('') +
    '</div></div>'
  )
}
function vheading(name, detail, label, items) {
  return (
    '<div class="sheet"><div class="row designHead"><h2>' +
    esc(name) +
    '</h2>' +
    tag(label) +
    '</div><p class="hint">' +
    esc(detail) +
    '</p>' +
    vstrip(items) +
    '</div>'
  )
}
function showValidation() {
  const ev = chooseEvidence(),
    v = evidenceView,
    pane = $('validationView')
  if (!ev) return
  let html = ''
  if (v.suite === 'accuracy' || v.suite === 'balanced') {
    const d = ev.curves[v.structure],
      a = ev.summary.learned,
      b = ev.summary.baseline
    const current = v.observable === 'id_A',
      ref = d.cases.refined[v.observable],
      maxQ = Math.max(...ref.map(Math.abs))
    const lines = ['refined', 'baseline', 'learned'].map((key, i) => ({
      name: methodNames[key],
      c: ['#273d61', '#c37a22', '#008575'][i],
      dash: i < 2,
      y: d.cases[key][v.observable],
    }))
    const errors = lines.slice(1).map((it) => ({
      ...it,
      y: it.y.map((y, k) => (100 * Math.abs(y - ref[k])) / (current ? ref[k] : maxQ)),
    }))
    html += vheading(
      'Held-out GAA sweeps',
      ev.curves.length +
        ' unseen shapes · ' +
        ev.curves.length * d.Vg_V.length +
        ' gate-bias points · reference at ' +
        ev.summary.refined.nodes.toLocaleString() +
        ' nodes · 300 K',
      'Numerical reference',
      [
        ['Mean current error', vpct(a.mare, 3), vpct(b.mare, 3) + ' without correction'],
        ['Gate charge error', vpct(a.q_l2), 'Relative L2 across all sweeps'],
        ['Median time ratio', vnum(a.speed, 2) + '×', 'Fine DD / SPLG–TCAD on CUDA'],
      ],
    )
    html +=
      '<div class="designGrid vplots">' +
      vplot(
        'Device ' + (v.structure + 1) + ' · ' + (current ? 'Transfer curve' : 'Gate charge'),
        d.Vg_V,
        lines,
        {
          log: current,
          label: current ? 'Drain current' : 'Gate charge',
          unit: current ? 'A' : 'C',
          id: 'vh1',
        },
      ) +
      vplot('Deviation from the fine mesh', d.Vg_V, errors, {
        label: current ? 'Absolute relative error' : 'Absolute error / peak |Q|',
        unit: '%',
        id: 'vh2',
      }) +
      '</div>'
    html += vtable(
      'Across all ' + ev.curves.length + ' test devices',
      ['Method', 'Nodes', 'Mean |ΔI/I|', '95th percentile', 'Max. |ΔI/I|', 'Charge L2', 'Time ratio'],
      Object.keys(methodNames)
        .filter((key) => ev.summary[key])
        .map((key) => {
          const t = ev.summary[key]
          return [
            methodNames[key],
            t.nodes.toLocaleString(),
            vpct(t.mare, 3),
            vpct(t.p95, 3),
            vpct(t.maximum, 3),
            vpct(t.q_l2),
            vnum(t.speed) + '×',
          ]
        }),
      '<p class="hint">One warm, randomized comparison per geometry. Timings include the mesh, equilibrium and 29-point DC sweep. The correction modifies positive edge and gate coefficients on the coarse grid. The fine reference also has discretization error. No measured GAA curves were used.</p>',
    )
    html += vtable(
      'Device ' + (v.structure + 1) + ' · full sweep',
      ['Gate (V)', 'Fine current (A)', 'Coarse (A)', 'SPLG (A)', 'Fine charge (C)', 'SPLG charge (C)'],
      d.Vg_V.map((vg, k) => [
        vnum(vg, 3),
        sci(d.cases.refined.id_A[k], 5),
        sci(d.cases.baseline.id_A[k], 5),
        sci(d.cases.learned.id_A[k], 5),
        sci(d.cases.refined.qg_C[k], 5),
        sci(d.cases.learned.qg_C[k], 5),
      ]),
    )
  } else if (v.suite === 'complementary') {
    html = measuredView()
  } else if (v.suite === 'paired') {
    html = pairedComparison()
  } else if (v.suite === 'wire') {
    html = wireSummary(ev.wire, v.sample)
  } else if (v.suite === 'quantum') {
    html = quantumView()
  } else if (v.suite === 'bias') {
    html = biasEvidence()
  } else if (v.suite === 'stack') {
    html = stackEvidence()
  } else if (v.suite === 'runtime') {
    const r = ev.timing,
      peak = r.at(-1)
    html += vheading(
      'Matched-grid solver time',
      'One Si GAA transfer sweep with identical models, mesh and bias points. Each backend was warmed before three shuffled runs.',
      'RTX 5880 Ada',
      [
        [
          'At ' + peak.nodes.toLocaleString() + ' nodes',
          vnum(peak.speedup) + '×',
          'Best CPU time / CUDA time',
        ],
        ['CPU median', vnum(peak.cpu, 3) + ' s', 'SuperLU or PARDISO'],
        ['CUDA median', vnum(peak.cuda, 3) + ' s', 'Resident Newton with cuDSS'],
      ],
    )
    html +=
      '<div class="sheet"><h3>Time per sweep · seconds</h3><div class="runtimeBars">' +
      r
        .map(
          (k) =>
            '<div class="barRow"><b>' +
            k.nodes.toLocaleString() +
            ' nodes</b><div>' +
            ['cpu', 'cuda']
              .map(
                (m) =>
                  '<div class="runtimeTrack"><div style="background:' +
                  (m === 'cpu' ? '#55719c' : '#008575') +
                  ';width:' +
                  (100 * k[m]) / peak.cpu +
                  '%"></div><span>' +
                  vnum(k[m], 3) +
                  '</span></div>',
              )
              .join('') +
            '</div><strong>' +
            vnum(k.speedup) +
            '×</strong></div>',
        )
        .join('') +
      '</div><div class="line"><span class="minor"><b class="swatch" style="background:#55719c"></b>Best CPU</span><span class="minor"><b class="swatch" style="background:#008575"></b>CUDA</span></div></div>'
    html += vtable(
      'CPU and GPU medians',
      ['Nodes', 'SuperLU (s)', 'PARDISO (s)', 'cuDSS (s)', 'Speedup', 'Max. |ΔI/I|'],
      r.map((k) => [
        k.nodes.toLocaleString(),
        vnum(k.superlu, 4),
        vnum(k.pardiso, 4),
        vnum(k.cudss, 4),
        vnum(k.speedup) + '×',
        sci(k.error, 2),
      ]),
      '<p class="hint">Both solvers use the same TorchTCAD physical operators. Timings include setup, continuation and terminal readback. File export and cold compilation are excluded. This experiment does not compare commercial solvers or predict production-node throughput.</p>',
    )
    html += runtimeEvidence()
  } else {
    const d = ev.measurements[v.sample]
    const lines = [
      { y: d.measured, name: 'Measured, interpolated', dots: true, c: '#55719c', dash: true },
      { y: d.prediction, name: 'TorchTCAD', c: '#008575' },
    ]
    html += vheading(
      'IHP SG13G2 · planar NMOS',
      'Public transfer data at 27 °C · W = 10 µm · L = ' + d.L_um + ' µm · drain = ' + vnum(d.Vd) + ' V',
      d.calibration ? 'Calibration device' : 'Withheld condition',
      [
        ['Current error', vpct(d.relative_l2), 'Relative L2 over ' + d.Vg.length + ' points'],
        ['Log-current RMS', vnum(d.rms_dec, 3) + ' dec', 'All gate values'],
        ['On-current difference', (d.ion_error >= 0 ? '+' : '') + vpct(d.ion_error), 'At Vg = 1.20 V'],
      ],
    )
    html +=
      '<div class="designGrid vplots">' +
      [false, true]
        .map((log, j) =>
          vplot(log ? 'Subthreshold and on-state' : 'Drive current', d.Vg, lines, {
            log,
            label: 'Drain current',
            unit: 'A',
            id: 'ihp' + j,
          }),
        )
        .join('') +
      '</div>'
    html += vtable(
      'Calibration and transfer to new conditions',
      ['Case', 'L (µm)', 'Drain (V)', 'Mesh', 'Relative L2', 'RMS (dec)', 'Scope'],
      ev.measurements.map((r, j) => [
        j + 1,
        r.L_um,
        r.Vd,
        r.resolution,
        vpct(r.relative_l2),
        vnum(r.rms_dec, 3),
        r.calibration ? 'Calibration device' : 'Withheld',
      ]),
      '<p class="hint">' +
        (v.suite === 'family'
          ? 'A nine-variable fit uses 0.13, 0.50, 2 and 10 µm lengths at 0.05 and 1.20 V. Sixteen curves at new lengths or drain biases are excluded from fitting. Median relative L2 on these curves is ' +
            vpct(app.evidence.family.test.median_relative_l2) +
            '. Three parameters reached their bounds.'
          : 'The calibration geometry and bias appear in runs 1 and 2. Other conditions show the limitations of extrapolating an effective process model. The fitted mobility multiplier reached its upper search bound.') +
        ' This is planar Si data. GAA performance requires separate measurements.</p><p class="hint">' +
        esc(ev.source) +
        ' <a href="' +
        esc(ev.license_url) +
        '" target="_blank" rel="noopener noreferrer">Upstream license</a>.</p>',
    )
  }
  pane.innerHTML = html
  pane.scrollTop = 0
  badge('Archive')
  status('Validation · read-only measurements and numerical tests', '', 'Export JSON for full precision')
}

function measuredSide() {
  const v = evidenceView,
    s = app.evidence.complementary[v.deviceType]
  const list = s.groups[v.curveType],
    d = list[v.sample],
    out = v.curveType === 'output_curves'
  return (
    section(
      'Measurement',
      'chart',
      sel('deviceType', 'Device', { nmos: 'NMOS', pmos: 'PMOS' }, v.deviceType) +
        sel('curveType', 'Curve', { other_transfer: 'Id–Vg', output_curves: 'Id–Vd' }, v.curveType) +
        sel(
          'sample',
          'Run',
          list.map((p, i) => String(i + 1) + ' · ' + p.length + ' µm'),
          v.sample,
        ) +
        kv('Gate length', d.length + ' µm') +
        kv('Width', '10 µm') +
        kv(out ? 'Gate bias' : 'Drain bias', vnum(d.fixed, 3) + ' V') +
        kv('Temperature', '27 °C'),
    ) +
    section(
      'Fitted quantities',
      'layers',
      kv('Training curves', '8 per type') +
        kv('Fit points', '104 per type') +
        kv('Free parameters', '11') +
        kv('At bounds', s.bounds.length) +
        '<p class="hint">The input lengths and terminal voltages come from the public IHP measurements. No output sweep was used to fit these parameters.</p>',
    )
  )
}
function measuredView() {
  const ev = app.evidence,
    v = evidenceView,
    s = ev.complementary[v.deviceType],
    arr = s.groups[v.curveType],
    d = arr[v.sample],
    out = v.curveType === 'output_curves'
  const metric = s.summary[v.curveType]
  const x = d.volts.map(Math.abs),
    lines = [
      { name: 'IHP measured', c: '#55719c', dots: true, dash: true, y: d.measured.map(Math.abs) },
      { name: 'Simulated', c: '#008575', y: d.prediction.map(Math.abs) },
    ]
  let html = vheading(
    'IHP SG13G2 · ' + v.deviceType.toUpperCase() + ' ' + (out ? 'output' : 'transfer') + ' curves',
    'W = 10 µm · L = ' +
      d.length +
      ' µm · ' +
      (out ? 'Vg' : 'Vd') +
      ' = ' +
      vnum(d.fixed, 3) +
      ' V · run ' +
      (v.sample + 1) +
      ' of ' +
      arr.length,
    'Held out from fitting',
    [
      ['Curve error', vpct(d.err), 'Relative L2 over ' + x.length + ' points'],
      ['Median error', vpct(metric.median), metric.curves + ' curves'],
      ['Worst curve', vpct(metric.maximum), 'Same measured family'],
    ],
  )
  const xlabel = out ? 'Drain voltage magnitude (V)' : 'Gate voltage magnitude (V)'
  html +=
    '<div class="designGrid vplots">' +
    vplot('Current magnitude', x, lines, { label: '|Id|', unit: 'A', xlab: xlabel, id: 'cmos1' }) +
    vplot(
      out ? 'Signed model residual' : 'Logarithmic scale',
      x,
      out
        ? [
            {
              name: 'Prediction − measurement',
              c: '#c37a22',
              y: d.prediction.map((y, i) => y - d.measured[i]),
            },
          ]
        : lines,
      { log: !out, label: out ? 'ΔId' : '|Id|', unit: 'A', xlab: xlabel, id: 'cmos2' },
    ) +
    '</div>'
  html += vtable(
    'Summary of measured-data checks',
    ['Device', 'Curve', 'Count', 'Median error', '90th percentile', 'Maximum error'],
    Object.entries(ev.complementary).flatMap(([name, rec]) =>
      ['other_transfer', 'output_curves'].map((k) => {
        const y = rec.summary[k]
        return [
          name.toUpperCase(),
          k === 'other_transfer' ? 'Id–Vg' : 'Id–Vd',
          y.curves,
          vpct(y.median),
          vpct(y.p90),
          vpct(y.maximum),
        ]
      }),
    ),
    '<p class="hint">These exploratory fits emphasize the higher gate voltages. The same process family appears at several lengths. The NMOS fit reached four parameter bounds. IHP measurements are planar silicon at 27 °C. The geometry study of modern nanosheets is a separate numerical experiment.</p>',
  )
  html += vtable(
    'Signed terminal values',
    [out ? 'Vd (V)' : 'Vg (V)', 'Measured Id (A)', 'Simulated Id (A)', 'Difference (A)'],
    d.volts.map((z, i) => [
      vnum(z, 4),
      sci(d.measured[i], 5),
      sci(d.prediction[i], 5),
      sci(d.prediction[i] - d.measured[i], 4),
    ]),
    '<p class="hint">' +
      esc(ev.source) +
      ' <a href="' +
      esc(ev.license_url) +
      '" target="_blank" rel="noopener noreferrer">Upstream license</a>.</p>',
  )
  return html
}
function quantumView() {
  const data = app.evidence.confinement,
    e = data.errors
  const stages = ['SP1280k56', 'classical', 'dg_dense'],
    colors = ['#273d61', '#c37a22', '#008575'],
    names = ['Schrödinger–Poisson', 'Local Fermi', 'Density gradient']
  const series = (key) =>
    stages.map((k, i) => ({
      name: names[i],
      c: colors[i],
      dash: i === 1,
      y: data.curves[k].map((row) => row[key]),
    }))
  let html = vheading(
    'Silicon inversion layer',
    'Gate charge and electron centroid · effective-mass quantum reference at seven gate voltages',
    '1D equilibrium',
    [
      ['Local charge error', vpct(e.classical.charge_C_m2.relative_l2), 'Local Fermi statistics'],
      ['DG charge error', vpct(e.dg_dense.charge_C_m2.relative_l2), 'Density-gradient correction'],
      ['DG centroid error', vpct(e.dg_dense.centroid_nm.relative_l2), 'Relative L2 over gate biases'],
    ],
  )
  const x = data.curves.SP1280k56.map((k) => k.gate)
  html +=
    '<div class="designGrid vplots">' +
    vplot('Gate charge per area', x, series('charge'), { label: 'Charge', unit: 'C/m²', id: 'q1' }) +
    vplot('Electron centroid', x, series('centroid'), { label: 'Distance', unit: 'nm', id: 'q2' }) +
    '</div>'
  html += vtable(
    'Comparison against 1,280 intervals and 56 subbands per valley group',
    ['Calculation', 'Gate charge', 'Sheet density', 'Centroid', 'Surface potential'],
    [
      ['SP640k36', 'SP · 640 intervals, 36 states'],
      ['SP1280k36', 'SP · 1,280 intervals, 36 states'],
      ['classical', 'Local Fermi'],
      ['dg', 'Density gradient'],
      ['dg_dense', 'Density gradient · dense'],
    ].map(([k, label]) => [
      label,
      ...['charge_C_m2', 'electrons_cm2', 'centroid_nm', 'surface_V'].map((j) =>
        e[k][j].relative_l2 < 1e-5 ? '< 0.001%' : vpct(e[k][j].relative_l2, 3),
      ),
    ]),
    '<p class="hint">Errors are relative L2 across the full voltage set. The independent effective-mass calculation uses an infinite barrier. The DG boundary has a finite penetration length. An error in the charge centroid persists even if the terminal charge is close.</p>',
  )
  return html
}

function wireSummary(wire, j) {
  const w = wire.shapes[j],
    stats = wire.summary
  const label = (name, item, col, style = false) => ({ name, c: col, y: item, dash: style })
  let html = vheading(
    'Cylindrical GAA · model transfer',
    'Si nanowire · ' + w.diameter + ' nm diameter · ' + w.length + ' nm gate · Vd = 0.70 V · 1 MHz AC',
    w.calibration ? 'Fit geometry' : 'Held out of fit',
    [
      ['High-drain Id error', vpct(w.adapted.id_error), 'Against published simulation'],
      ['Cgg error', vpct(w.adapted.charge_error), 'No capacitance fit'],
      ['Output sweep error', vpct(w.output.id_error), 'Vg fixed at 0.70 V'],
    ],
  )
  html +=
    '<div class="designGrid vplots">' +
    vplot(
      'TorchTCAD · transfer current',
      w.raw.x,
      [
        label('Default DG', w.raw.current, '#55719c', true),
        label('Fitted BQP', w.adapted.current, '#008575'),
      ],
      { label: 'Drain current', unit: 'A', log: true, id: 'wcur' },
    ) +
    vplot(
      'TorchTCAD · gate capacitance',
      w.raw.x,
      [label('Default DG', w.raw.cgg, '#55719c', true), label('Fitted BQP', w.adapted.cgg, '#008575')],
      { label: 'Gate capacitance', unit: 'F', id: 'wcap' },
    ) +
    '</div>'
  const metrics = [
    ['Transfer, 25 mV drain', 'fitted', 'lin_Id'],
    ['Transfer, 0.70 V drain', 'fitted', 'sat_Id'],
    ['Output, 0.70 V gate', 'output', 'idvd_Id'],
    ['Cgg, grounded drain', 'cv', 'cv_Cgg'],
    ['Cgg, 0.70 V drain', 'fitted', 'sat_Cgg'],
  ]
  html += vtable(
    'Error against the external numerical curves · relative L2',
    ['Observable', 'Fit shapes · median', 'Other shapes · median', 'Other shapes · worst'],
    metrics.map(([name, pre, k]) => {
      const known = stats[pre + '_300_fit_geometry_' + k],
        other = stats[pre + '_300_other_geometry_' + k]
      return [name, vpct(known.median), vpct(other.median), vpct(other.max)]
    }),
    '<p class="hint">Fit shapes are the four corners of the diameter and length grid. The other eight geometries were excluded from fitting. Charts show two TorchTCAD model variants. The table compares against the independently published numerical values. The effective parameters absorb model discrepancies. These are uncalibrated simulation references. No commercial executable or measured nanowire data were available here.</p>',
  )
  html += vtable(
    'Geometry-level errors of the fitted model',
    [
      'Diameter',
      'Length',
      'Fit use',
      'Low-drain Id',
      'High-drain Id',
      'Output Id',
      'Cgg at 0 V',
      'Cgg at 0.70 V',
    ],
    wire.shapes.map((t) => [
      t.diameter + ' nm',
      t.length + ' nm',
      t.calibration ? 'Fit' : 'Held out',
      vpct(t.lin.id_error),
      vpct(t.adapted.id_error),
      vpct(t.output.id_error),
      vpct(t.zero.charge_error),
      vpct(t.adapted.charge_error),
    ]),
  )
  return html
}

const methodCaption = {
  cpu_fine: 'CPU · fine',
  cuda_fine: 'CUDA · fine',
  cuda_medium: 'CUDA · medium',
  cuda_coarse: 'CUDA · coarse',
  cuda_balanced: 'CUDA · balanced',
  cuda_balanced_predictor: 'CUDA · balanced + predictor',
}
function pairedInspector() {
  const v = evidenceView,
    b = app.evidence.paired[v.pairedHost]
  const design = b.rows[v.sample].design
  return (
    section(
      'Performance test',
      'cpu',
      sel('pairedHost', 'Host', { workstation: 'RTX 3060', server: 'RTX 5880 Ada' }, v.pairedHost) +
        sel(
          'sample',
          'Shape',
          b.rows.map((p) => 'Device ' + String(p.index + 1).padStart(2, '0')),
          v.sample,
        ) +
        kv('Host CPU', v.pairedHost === 'workstation' ? 'i7-12700' : 'Xeon w3-2435') +
        kv('CPU solver', 'PARDISO') +
        kv('GPU solver', 'cuDSS') +
        kv('Threads', '6') +
        kv('Trials per case', '3') +
        kv('Gate biases', '29'),
    ) +
    section(
      'Device geometry',
      'layers',
      kv('Gate length', vnum(design.length_nm, 3) + ' nm') +
        kv('Thickness', vnum(design.height_nm, 3) + ' nm') +
        kv('Underlap', vnum(design.underlap_nm, 3) + ' nm') +
        kv('Gate offset', vnum(design.workfunction_V * 1000, 2) + ' mV'),
    ) +
    section(
      'Method',
      'grid',
      '<p class="hint">Randomized order, FP64. Timings include geometry setup and the full transfer sweep. Training, compilation and file writing are excluded.</p>',
    )
  )
}
function pairedComparison() {
  const v = evidenceView,
    t = app.evidence.paired[v.pairedHost],
    m = t.summary,
    c = t.rows[v.sample].methods,
    a = m.cuda_balanced_predictor
  let html = vheading(
    'CPU, CUDA and learned-grid timing',
    'Eight matched designs · 29 voltage points · 3 repeats · warm FP64',
    v.pairedHost === 'server' ? 'RTX 5880 Ada' : 'RTX 3060',
    [
      ['CUDA on the fine mesh', vnum(m.cuda_fine.median_paired_CPU) + '×', 'CPU fine / CUDA fine'],
      ['End-to-end ratio', vnum(a.median_paired_CPU) + '×', 'CPU fine / CUDA learned + predictor'],
      ['Mean current error', vpct(a.current_mean, 3), 'Against 3,311-node CPU reference'],
    ],
  )
  const names = Object.keys(methodCaption)
  html += vtable(
    'Median across the eight designs',
    ['Mode', 'Nodes', 'Time (s)', 'CPU / run', 'CUDA fine / run', 'Current error', 'Charge L2'],
    names.map((k) => [
      methodCaption[k],
      c[k].nodes.toLocaleString(),
      vnum(m[k].median_s, 4),
      vnum(m[k].median_paired_CPU) + '×',
      vnum(m[k].median_paired_CUDA) + '×',
      k === 'cpu_fine'
        ? 'Reference'
        : m[k].current_mean < 0.00001
          ? '< 0.001%'
          : vpct(m[k].current_mean, 3),
      k === 'cpu_fine' ? 'Reference' : m[k].charge_l2 < 0.00001 ? '< 0.001%' : vpct(m[k].charge_l2, 3),
    ]),
    '<p class="hint">Time ratios use the median of each geometry’s paired time ratio. The ratio of total CPU seconds to total learned-predictor seconds is ' +
      vnum(a.total_ratio_CPU) +
      '×. Per-device ratios range from ' +
      vnum(a.range_CPU[0]) +
      '× to ' +
      vnum(a.range_CPU[1]) +
      '×. A shared workstation can vary with load.</p>',
  )
  const ref = c.cpu_fine.current
  const lines = ['cuda_coarse', 'cuda_medium', 'cuda_balanced_predictor'].map((k, j) => ({
    name: ['Coarse', 'Medium', 'Balanced + predictor'][j],
    c: ['#c16c27', '#5273ad', '#008575'][j],
    dash: j < 2,
    y: c[k].current.map((z, i) => Math.abs(z / ref[i] - 1) * 100),
  }))
  const timing = ['cpu_fine', 'cuda_fine', 'cuda_balanced_predictor'].map((k, j) => ({
    name: ['CPU fine', 'CUDA fine', 'Balanced + predictor'][j],
    c: ['#384f6d', '#5273ad', '#008575'][j],
    dots: true,
    y: t.rows.map((p) => p.methods[k].median),
  }))
  html +=
    '<div class="designGrid vplots">' +
    vplot(
      'Time by geometry',
      t.rows.map((p) => p.index + 1),
      timing,
      { label: 'Sweep time', unit: 's', xlab: 'Design number', xTicks: 7, log: true, id: 'pmethod' },
    ) +
    vplot('Device ' + (v.sample + 1) + ' · current accuracy', t.Vg, lines, {
      label: 'Absolute relative error',
      unit: '%',
      id: 'ppoints',
    }) +
    '</div>'
  html += vtable(
    'Device ' + (v.sample + 1) + ' · individual trial times',
    ['Mode', 'First (s)', 'Second (s)', 'Third (s)', 'Median (s)'],
    names.map((k) => [methodCaption[k], ...c[k].seconds.map((x) => vnum(x, 5)), vnum(c[k].median, 5)]),
    '<p class="hint">CPU and CUDA fine solve the same numerical problem. The accelerated operators use 270 nodes and introduce approximation error. No separate speed ratios are multiplied.</p>',
  )
  return html
}
