"""Exact energy maps: the toy machine, proposition 5.5, and a real-instance cut.

JSON paths contain indices into `traces`; rounding paths retain only changed
prefixes. Cut rows index u2, columns u1; JSON null denotes infinite energy.
`pick_cut_instance` accepts instances plus a spec mapping (or (spec, instance)
pairs); without a mapping it loads the guarded dev corpus.

    python -m constrained_trace_ebm.exact.carte
"""

from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from constrained_trace_ebm.exact import dp, energies, rounding

TOY_EVENTS = ('req', 'ack', 'tick')
BETAS = tuple(float(b) for b in np.geomspace(0.1, 10, 41))
RESULTS = Path(__file__).resolve().parents[3] / 'results' / 'jalon0' / 'carte'
PLOTLY = Path(__file__).with_name('vendor') / 'plotly-2.35.2.min.js'


def toy_step(state, event):
    """State is (busy, age); None refuses an event without advancing time."""
    busy, age = state
    if not busy:
        if event == 'ack':
            return None
        return (True, 0) if event == 'req' else state
    if event == 'req':
        return None
    if event == 'ack':
        return False, 0
    return None if age + 1 >= 2 else (True, age + 1)


def _toy_valid(a):
    state = (False, 0)
    for e in a:
        state = toy_step(state, e)
        if state is None:
            return False
    return True


def _gray(length):
    if length == 0:
        return [()]
    tail = _gray(length - 1)
    return [(e,) + a for i, e in enumerate(TOY_EVENTS) for a in (tail if i % 2 == 0 else tail[::-1])]


def _neighbour_table(a, alphabet, index, values):
    return np.array([[values[index[a[:t] + (e,) + a[t + 1:]]] for e in alphabet] for t in range(len(a))])


@lru_cache(None)
def toy_map(betas=BETAS):
    """All 729 toy traces, exact energies and paths; optionally override beta grid."""
    traces = list(product(TOY_EVENTS, repeat=6))
    index = {a: i for i, a in enumerate(traces)}
    A = dp.from_traces([a for a in traces if _toy_valid(a)], TOY_EVENTS)
    valid = [A.accepts(a) for a in traces]
    conf = [energies.e_conf(((False, 0), toy_step), a) for a in traces]
    opt = [dp.dopt(A, a) for a in traces]
    eb = [[dp.e_beta(A, a, b) for b in betas] for a in traces]
    values = {'E_conf': conf, 'd_opt': [d for d, _ in opt]}

    def descent(a, vs):
        out = energies.greedy_descent(lambda x: _neighbour_table(x, TOY_EVENTS, index, vs),
                                      a, TOY_EVENTS, A.accepts)
        return [index[x] for x in out.path]

    beta_values = list(zip(*eb))
    rows = []
    for i, a in enumerate(traces):
        r1 = []
        for b in betas:
            end = rounding.round_mu(A, a, b).events
            current, path = a, [i]
            for t, e in enumerate(end):
                if current[t] != e:
                    current = current[:t] + (e,) + current[t + 1:]
                    path.append(index[current])
            r1.append(path)
        rows.append(dict(trace=list(a), valid=valid[i], E_conf=conf[i], d_opt=opt[i][0], N_opt=opt[i][1],
                         E_beta=eb[i], r1=r1,
                         greedy={**{k: descent(a, vs) for k, vs in values.items()},
                                 'E_beta': [descent(a, vs) for vs in beta_values]}))
    order = _gray(3)
    return dict(alphabet=list(TOY_EVENTS), T=6, betas=list(betas), rows=[list(a) for a in order],
                cols=[list(a) for a in order], grid=[[index[r + c] for c in order] for r in order], traces=rows)


def cube():
    """The eight vertices, energies and invalid valleys of proposition 5.5."""
    alphabet = ('0', '1')
    traces = list(product(alphabet, repeat=3))
    index = {a: i for i, a in enumerate(traces)}
    A = dp.from_traces([tuple(s) for s in ('100', '010', '001')], alphabet)
    betas = [.5, 2.]
    values = [[dp.e_beta(A, a, b) for b in betas] for a in traces]
    rows = []
    for i, a in enumerate(traces):
        neighbours = [index[a[:t] + (e,) + a[t + 1:]] for t in range(3) for e in alphabet if e != a[t]]
        valleys = [not A.accepts(a) and all(values[j][k] >= values[i][k] - 1e-12 for j in neighbours)
                   for k in range(2)]
        rows.append(dict(trace=list(a), valid=A.accepts(a), E_beta=values[i], valleys=valleys))
    return dict(betas=betas, traces=rows)


def _automaton(spec, a0):
    return spec if isinstance(spec, dp.Automaton) else dp.from_spec(spec, len(a0))


def _repairs(A, a0, d):
    """Enumerate only the Hamming shell, in lexicographic event order."""
    repairs = []
    for positions in combinations(range(len(a0)), d):
        for events in product(*(tuple(e for e in sorted(A.alphabet) if e != a0[t]) for t in positions)):
            a = list(a0)
            for t, e in zip(positions, events):
                a[t] = e
            if A.accepts(a):
                repairs.append(tuple(a))
    return sorted(repairs)


def _repair_pair(A, a0, d):
    repairs = _repairs(A, a0, d)
    supports = [{t for t in range(len(a0)) if a[t] != a0[t]} for a in repairs]
    for i, r1 in enumerate(repairs):
        for j in range(i + 1, len(repairs)):
            if supports[i] != supports[j]:
                return r1, repairs[j], min(supports[i] - supports[j]), min(supports[j] - supports[i])
    raise ValueError('No optimal repairs at different positions')


def cut(spec, inst, n=41):
    """Exact two-coordinate cut; null marks -log(0), without epsilon smoothing."""
    if n < 2:
        raise ValueError('A cut needs at least two samples per axis')
    a0 = tuple(inst.start_events)
    A = _automaton(spec, a0)
    d, _ = dp.dopt(A, a0)
    if d not in (1, 2):
        raise ValueError('The cut requires d_opt in {1, 2}')
    r1, r2, t1, t2 = _repair_pair(A, a0, d)
    us = np.linspace(0, 1, n)
    grid = []
    for u2 in us:
        row = []
        for u1 in us:
            q = np.zeros((len(a0), len(A.alphabet)))
            q[np.arange(len(a0)), A.labels(a0)] = 1
            for t, repair, u in ((t1, r1, u1), (t2, r2, u2)):
                q[t, A.index[a0[t]]] = 1 - u
                q[t, A.index[repair[t]]] = u
            # dp's log semiring supports -inf, retaining exact one-hot zeros.
            with np.errstate(divide='ignore'):
                energy = -dp.log_prob_sat(A, np.log(q))
            row.append(float(energy) if np.isfinite(energy) else None)
        grid.append(row)
    return dict(instance_id=inst.instance_id, d_opt=d, fallback=d == 2, a0=list(a0),
                t1=t1, t2=t2, repair1=list(r1), repair2=list(r2),
                events=[[a0[t1], r1[t1]], [a0[t2], r2[t2]]], u=us.tolist(), energy=grid)


def pick_cut_instance(instances, specs=None):
    """First eligible exploration job by (distance, instance_id); return (spec, inst)."""
    instances = list(instances)
    if instances and isinstance(instances[0], tuple):
        jobs = instances
    else:
        if specs is None:
            from constrained_trace_ebm.dataset import DEV, load_corpus
            from constrained_trace_ebm.exact import registry
            corpus = load_corpus()
            specs = {p.spec_id: p.spec for p in registry.guarded(corpus).pairs_for_tuning_split(DEV)}
        jobs = [(specs[i.spec_id], i) for i in instances]
    for d in (1, 2):
        for spec, inst in sorted(jobs, key=lambda job: job[1].instance_id):
            if inst.d_opt != d:
                continue
            a0 = tuple(inst.start_events)
            A = _automaton(spec, a0)
            measured, _ = dp.dopt(A, a0)
            if measured != d:
                raise ValueError(f'Wrong d_opt for {inst.instance_id}: {measured} != {d}')
            try:
                _repair_pair(A, a0, d)
            except ValueError:
                continue
            return spec, inst
    raise ValueError('No exploration instance admits the requested cut')


def main():
    from constrained_trace_ebm.dataset import DEV, load_corpus
    from constrained_trace_ebm.exact import registry

    corpus = load_corpus()
    instances = registry.dev_registry(corpus)
    specs = {p.spec_id: p.spec for p in registry.guarded(corpus).pairs_for_tuning_split(DEV)}
    exploration, _ = registry.split(instances, registry.exploration_ids())
    spec, inst = pick_cut_instance(exploration, specs)
    data = dict(toy=toy_map(), cube=cube(), cut=cut(spec, inst))
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    (RESULTS / 'carte.json').write_text(payload, encoding='utf-8')
    (RESULTS / 'carte.html').write_text(page(payload), encoding='utf-8')
    c = data['cut']
    print(f"{RESULTS}: {inst.instance_id}, t1={c['t1']}, t2={c['t2']}, fallback={c['fallback']}")



def page(payload):
    """Self-contained HTML: Plotly is inlined, so the map opens offline or in a sandboxed viewer.

    Plotly's UTF-8 decoder holds raw U+FFFD in JS strings; the escape keeps the value and the file clean.
    """
    return _HTML.replace('__DATA__', payload.replace('</', '<\\/')).replace('__PLOTLY__', PLOTLY.read_text(encoding='utf-8').replace('\ufffd', '\\ufffd'))


_HTML = r'''<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>La carte exacte de l'énergie</title>
<script>__PLOTLY__</script>
<style>
:root{color-scheme:light dark;--bg:#fafafa;--fg:#18202b;--line:#bac1ca}
@media(prefers-color-scheme:dark){:root{--bg:#151a22;--fg:#edf1f7;--line:#566170}}
body{max-width:1150px;margin:2rem auto;padding:0 1rem;background:var(--bg);color:var(--fg);font:16px system-ui}
.plot{width:100%;height:650px}.small{height:470px}label{margin-right:1rem}select,input{font:inherit}
p{line-height:1.5}code{overflow-wrap:anywhere}button{font:inherit}#selection{min-height:3em}
</style></head><body><h1>La carte exacte de l'énergie</h1>
<p>Machine jouet : req, ack, tick · 6 événements · 729 traces · 44 valides. Chaque valeur est calculée exactement, sans apprentissage.</p>
<h2>1. Le paysage entier</h2>
<label>Énergie <select id="energy"><option>E_conf</option><option>d_opt</option><option>E_beta</option></select></label>
<label>β <input id="beta" type="range" min="0" max="40" value="36" step="1"><output id="bvalue"></output></label>
<p>Chaque case a 12 voisins à un événement ; seuls 4 la touchent sur la grille (moins aux bords).
Lignes : les 3 premiers événements ; colonnes : les 3 derniers, en code de Gray ternaire.</p>
<p>Les traces valides sont marquées par un cercle vert à zéro. E_β brut reste disponible au survol : son origine n'est pas zéro sur Sat.</p>
<div id="map" class="plot"></div><p id="selection">Cliquez sur une case pour suivre R1 (orange) et la descente gloutonne (rose).</p>
<h2>2. Le cube du creux</h2><p>Sat = {100, 010, 001}. À β = 0,5, 000 est un creux invalide ; à β = 2, aucun creux invalide. Les losanges rouges marquent les creux.</p>
<div style="display:flex;flex-wrap:wrap"><div id="cube0" class="small" style="flex:1;min-width:300px"></div><div id="cube1" class="small" style="flex:1;min-width:300px"></div></div>
<h2>3. Deux réparations, une coupe</h2><p id="cutcaption"></p>
<p>Les autres positions restent fixées sur a⁰. Les coins sont des traces exactes ; la probabilité est bilinéaire.
Les croix rouges signalent P = 0 (énergie infinie). Le carré central marque le col lorsque les deux portes sont exclusives.</p>
<div id="cut" class="plot small"></div><p>Positions t₁ et t₂ numérotées à partir de zéro. Page autonome : Plotly 2.35.2 (licence MIT) est inclus, elle s'ouvre sans réseau.</p>
<script>
const D=__DATA__, M=D.toy, C=D.cut, R=M.traces;
const dark=matchMedia('(prefers-color-scheme:dark)');
let selected=null;
function layout(title){const s=getComputedStyle(document.documentElement);return {title,paper_bgcolor:s.getPropertyValue('--bg').trim(),plot_bgcolor:s.getPropertyValue('--bg').trim(),font:{color:s.getPropertyValue('--fg').trim()},margin:{t:55,b:65,l:75,r:60}}}
// Dans la visionneuse claude.ai, le téléchargement natif de Plotly est bloqué : on passe par la capacité downloads.
const saveBtn={name:'Télécharger en image',icon:Plotly.Icons.camera,click:async gd=>{const d=window.claude?await claude.use('downloads').catch(()=>null):null;if(!d)return Plotly.downloadImage(gd,{format:'png',filename:'carte-'+gd.id});try{const u=await Plotly.toImage(gd,{format:'png',scale:2});await d.save({filename:'carte-'+gd.id+'.png',data:Uint8Array.from(atob(u.split(',')[1]),c=>c.charCodeAt(0))})}catch(e){}}};
const opts={responsive:true,displaylogo:false,modeBarButtonsToRemove:['toImage'],modeBarButtonsToAdd:[saveBtn]};
const pos={};M.grid.forEach((row,y)=>row.forEach((i,x)=>pos[i]=[x,y]));
function drawMap(){
 const key=document.getElementById('energy').value,k=+document.getElementById('beta').value,b=M.betas[k];
 document.getElementById('bvalue').textContent=b.toPrecision(4);
 document.getElementById('beta').disabled=key!=='E_beta';
 const val=i=>key==='E_beta'?R[i].E_beta[k]:R[i][key];
 const z=M.grid.map(row=>row.map(i=>R[i].valid?0:val(i)));
 const text=M.grid.map(row=>row.map(i=>`${R[i].trace.join(' ')}<br>${R[i].valid?'valide':'invalide'}<br>énergie brute = ${val(i).toPrecision(6)}<br>d_opt = ${R[i].d_opt}, N_opt = ${R[i].N_opt}`));
 const valid=R.map((r,i)=>i).filter(i=>R[i].valid);
 const traces=[{type:'heatmap',z,text,customdata:M.grid,hovertemplate:'%{text}<extra></extra>',colorscale:'Viridis',colorbar:{title:key}},
 {type:'scatter',mode:'markers',name:'Valide (zéro)',x:valid.map(i=>pos[i][0]),y:valid.map(i=>pos[i][1]),customdata:valid,marker:{color:'#25cc85',size:7,line:{color:'#102f25',width:1}},hovertemplate:'Trace valide<extra></extra>'}];
 if(selected!==null){const r=R[selected];const gp=key==='E_beta'?r.greedy.E_beta[k]:r.greedy[key];
 [[r.r1[k],'R1','#ff9d32'],[gp,'Descente','#ff64bd']].forEach(([p,name,color])=>traces.push({type:'scatter',mode:'lines+markers',name,x:p.map(i=>pos[i][0]),y:p.map(i=>pos[i][1]),customdata:p,line:{color,width:3},marker:{size:8},hovertemplate:'%{customdata}<extra>'+name+'</extra>'}));
 document.getElementById('selection').textContent=`Départ : ${r.trace.join(' ')} · R1 : ${r.r1[k].length-1} changements · descente : ${gp.length-1} changements, ${R[gp.at(-1)].valid?'valide':'bloquée'}. β de R1 : ${b.toPrecision(4)}.`;
 }
 const l=layout(`${key}${key==='E_beta'?' · β = '+b.toPrecision(4):''}`);
 l.xaxis={title:'Derniers événements',tickvals:M.cols.map((_,i)=>i),ticktext:M.cols.map(a=>a.join('/')),tickangle:-90,automargin:true};
 l.yaxis={title:'Premiers événements',tickvals:M.rows.map((_,i)=>i),ticktext:M.rows.map(a=>a.join('/')),autorange:'reversed',scaleanchor:'x',automargin:true};
 Plotly.react('map',traces,l,opts).then(()=>{const el=document.getElementById('map');el.removeAllListeners('plotly_click');el.on('plotly_click',e=>{const i=e.points[0].customdata;if(Number.isInteger(i)){selected=i;drawMap()}})});
}
function drawCube(k){
 const rows=D.cube.traces, xyz=rows.map(r=>r.trace.map(Number));let ex=[],ey=[],ez=[];
 xyz.forEach((a,i)=>xyz.forEach((b,j)=>{if(j>i&&a.reduce((s,v,t)=>s+(v!==b[t]),0)===1){ex.push(a[0],b[0],null);ey.push(a[1],b[1],null);ez.push(a[2],b[2],null)}}));
 const t=[{type:'scatter3d',mode:'lines',x:ex,y:ey,z:ez,line:{color:'#8792a5',width:3},hoverinfo:'skip',showlegend:false}];
 [[false,'Autres'],[true,'Creux']].forEach(([val,name])=>{const ids=rows.map((_,i)=>i).filter(i=>rows[i].valleys[k]===val);t.push({type:'scatter3d',mode:'markers+text',name,x:ids.map(i=>xyz[i][0]),y:ids.map(i=>xyz[i][1]),z:ids.map(i=>xyz[i][2]),text:ids.map(i=>rows[i].trace.join('')+'<br>'+rows[i].E_beta[k].toFixed(3)),textposition:'top center',marker:{size:val?9:6,symbol:val?'diamond':'circle',color:val?'#ff5264':ids.map(i=>rows[i].E_beta[k]),colorscale:'Viridis'},hoverinfo:'text'})});
 const l=layout('β = '+D.cube.betas[k]);l.scene={xaxis:{title:'a₁'},yaxis:{title:'a₂'},zaxis:{title:'a₃'},camera:{eye:{x:1.7,y:1.7,z:1.3}}};Plotly.react('cube'+k,t,l,opts);
}
function drawCut(){
 document.getElementById('cutcaption').textContent=`Instance ${C.instance_id} · d_opt = ${C.d_opt}${C.fallback?' · repli à d_opt = 2 : coupe projetée, les réparations complètes peuvent changer une autre position.':''} · t₁ = ${C.t1} : ${C.events[0].join(' → ')} · t₂ = ${C.t2} : ${C.events[1].join(' → ')}.`;
 const finite=C.energy.flat().filter(v=>v!==null),max=finite.length?Math.max(...finite):1;let ix=[],iy=[];
 C.energy.forEach((row,y)=>row.forEach((v,x)=>{if(v===null){ix.push(C.u[x]);iy.push(C.u[y])}}));
 const t=[{type:'heatmap',x:C.u,y:C.u,z:C.energy,colorscale:'Viridis',hoverongaps:false,colorbar:{title:'−log P'},hovertemplate:'u₁=%{x}<br>u₂=%{y}<br>−log P=%{z}<extra></extra>'},
 {type:'contour',x:C.u,y:C.u,z:C.energy,showscale:false,contours:{coloring:'none',start:0,end:max,size:Math.max(max/12,.05)},line:{color:'#bbc3cf',width:1},hoverinfo:'skip'},
 {type:'scatter',mode:'markers',name:'P = 0 (∞)',x:ix,y:iy,marker:{symbol:'x',color:'#ff5264',size:9}}];
 const corners=[C.energy[0][0],C.energy[0].at(-1),C.energy.at(-1)[0],C.energy.at(-1).at(-1)].map(v=>v===null?0:Math.exp(-v));
 const [p00,p10,p01,p11]=corners,d=p11-p10-p01+p00;
 if(p00===0&&p10===1&&p01===1&&p11===1)document.getElementById('cutcaption').textContent+=' Les deux changements combinés sont aussi valides : cette coupe a deux bords minimaux et aucun col intérieur.';
 if(d!==0){const u=-(p01-p00)/d,v=-(p10-p00)/d;if(u>0&&u<1&&v>0&&v<1)t.push({type:'scatter',mode:'markers',name:'Col',x:[u],y:[v],marker:{symbol:'square-open',size:14,color:'#ff9d32',line:{width:3}}})}
 const l=layout('Coupe exacte de −log P(Sat)');l.xaxis={title:'u₁',range:[0,1]};l.yaxis={title:'u₂',range:[0,1],scaleanchor:'x'};Plotly.react('cut',t,l,opts);
}
function draw(){drawMap();drawCube(0);drawCube(1);drawCut()}
document.getElementById('energy').onchange=drawMap;document.getElementById('beta').oninput=drawMap;dark.addEventListener('change',draw);draw();
</script></body></html>'''


if __name__ == '__main__':
    main()
