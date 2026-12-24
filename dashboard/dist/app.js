'use strict';
const $ = (q, root=document) => root.querySelector(q);
const $$ = (q, root=document) => [...root.querySelectorAll(q)];
const el = id => document.getElementById(id);
const txt = (id, v) => { el(id).textContent = v; };
const html = (id, v) => { if (el(id).innerHTML !== v) el(id).innerHTML = v; };
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = v => Number.isFinite(v) ? v.toLocaleString('en-US') : '—';
const dec = (v, n) => Number.isFinite(v) ? v.toFixed(n) : '—';
const clock = v => new Date(v).toLocaleTimeString('zh-CN', {hour12:false});
const pad = v => String(v).padStart(2,'0');
const duration = v => Number.isFinite(v) ? [Math.floor(v/3600), Math.floor(v/60)%60, Math.floor(v)%60].map(pad).join(':') : '—';
const shortStep = v => v >= 1000 ? +(v/1000).toFixed(2)+'k' : String(v);
const sep = '<span class="sep"></span>';
const paths = {
 benchmark:'M3 5h18v15H3zM3 10h18M3 15h18M10 5v15M16 5v15',
 research:'M5 3h10l4 4v14H5zM14 3v5h5M8 17v-3m4 3v-6m4 6v-4',
 dashboard:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 bars:'M4 20V10h3v10zm7 0V4h3v16zm7 0v-7h3v7z',
 image:'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z M7 8a1.7 1.7 0 1 0 3.4 0 1.7 1.7 0 1 0-3.4 0M4 17l4-4 3 3 6-6 4 4',
 terminal:'M5 3.5h14a2 2 0 0 1 2 2v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2zM7 9l3 3-3 3m6 0h4',
 down:'M6 9l6 6 6-6',left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',x:'M5 5l14 14M19 5 5 19',
 split:'M8.5 7 4 12l4.5 5m7-10 4.5 5-4.5 5',
 refresh:'M20 5v6h-6M4 19v-6h6M20 11a8 8 0 0 0-14-5M4 13a8 8 0 0 0 14 5',
 sun:'M12 7a5 5 0 1 0 0 10 5 5 0 1 0 0-10M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.4 1.4m11.2 11.2L19 19M5 19l1.4-1.4M17.6 6.4 19 5',
 moon:'M21 14a9.2 9.2 0 1 1-11-11 8.7 8.7 0 0 0 11 11Z',
 sliders:'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h3m4 0h11M6 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M14 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M6 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
 download:'M12 3v12m-5-5 5 5 5-5M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4',
 layers:'m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
 activity:'M2 12h5l3-9 4 18 3-9h5',
 timer:'M12 5a8.5 8.5 0 1 0 0 17 8.5 8.5 0 1 0 0-17M9 2h6m-3 0v3m0 4v5l3 1m3-8 2-2',
 chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
 expand:'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',
 copy:'M9 9h12v12H9zM15 6V3H3v12h3',
};

const icon = name => '<svg viewBox="0 0 24 24" class="ico" aria-hidden="true"><path d="'+paths[name]+'"/></svg>';
$$('i[data-i]').forEach(i => i.innerHTML=icon(i.dataset.i));
const names = {baseline:'Baseline',joint6:'Joint-6',texture6:'Texture-6',dino6:'DINO-6',dense6:'Dense-6',joint4:'Joint-4',joint8:'Joint-8',joint12:'V2 Joint-12',v3joint12:'V3 Joint-12'};
const describe = {baseline:'共享骨干',joint6:'语义 + 纹理',texture6:'纹理聚类',dino6:'DINOv2 聚类',dense6:'等参数无分区',joint4:'语义 + 纹理',joint8:'语义 + 纹理',joint12:'DINOv2 + 纹理',v3joint12:'DINOv3 + 纹理'};
const colors = ['var(--violet)','var(--mint)','var(--sky)','#e5a564','#e67aa8','#6acddc','#9bbf6b','#ea805d','#49ceda'];
const nameOf = n => names[n] ?? esc(n);
const colorOf = n => colors[Object.keys(names).indexOf(n)] || 'var(--mint)';
const statusText={complete:'已完成',waiting:'等待中',running:'训练中',paused:'已暂停',failed:'异常',stale:'更新停滞'};
const badge = (k,label) => '<span class="status '+(k==='stale'?'paused':k)+'"><b class="dot"></b>'+(label||statusText[k])+'</span>';
const modelLabel = (n,desc=true) => '<button class="modelName" aria-label="查看 '+nameOf(n)+' 详情"><span class="modelDot" style="--color:'+colorOf(n)+'"></span>'+nameOf(n)+(desc&&describe[n]?'<small>'+describe[n]+'</small>':'')+'</button>';
const getModel = n => data?.models.find(m => m.name === n);
const selected = () => getModel(data?.queue.active) || data?.models.findLast(m => m.step>0) || data?.models[0];
const latest = arr => arr?.at(-1);
const getVal = (m,step) => m?.validation.find(p=>p[0]===step);
const queueState = () => {
 const q=data.queue;
 if(q.stale) return 'stale';
 if(q.stage==='running') return 'running';
 return Object.hasOwn(statusText,q.stage)?q.stage:'waiting';
};
const modelState = m => {
 if(m.stage==='complete')return 'complete';
 if(m.stage==='failed')return 'failed';
 if(m.name===data.queue.active)return queueState();
 return m.stage==='paused'?'paused':'waiting';
};
let data=null, page='overview', metric='loss', compareMetric='psnr', basis='delta', withBase=true;
let samples=[], sampleIndex=0, rate=2, disconnected=false, requestTimer, busy=false, lastSampleCheck=0;
const hiddenModels=new Set(), gpuHistory=[];
function remember(k,v){try{localStorage.setItem('srlab.'+k,v);}catch{}}
function recall(k){try{return localStorage.getItem('srlab.'+k);}catch{return null;}}
function theme(light){
 document.documentElement.classList.toggle('light',light);
 html('theme',icon(light?'moon':'sun'));
 el('theme').ariaLabel='切换'+(light?'暗':'亮')+'色主题';
}
theme(recall('theme')==='light');
el('theme').onclick=()=>{const light=!document.documentElement.classList.contains('light');theme(light);remember('theme',light?'light':'dark');};
function options(id, rows, fallback){
 const s=el(id), prev=s.value;
 const key=JSON.stringify(rows);
 if(s.dataset.key===key)return;
 s.replaceChildren(...rows.map(([v,t])=>new Option(t,v)));
 s.value=rows.some(([v])=>String(v)===prev)?prev:String(fallback??rows[0]?.[0]??'');
 s.dataset.key=key;
}
function segmented(id,value,callback){
 const wrap=el(id);
 const show=v=>$$('button',wrap).forEach(b=>{
  const on=b.dataset.val===String(v);b.classList.toggle('on',on);b.setAttribute('aria-pressed',on);
 });
 show(value);
 wrap.onclick=e=>{const v=e.target.closest('button')?.dataset.val;if(v!==undefined){show(v);callback(v);}};
}
function renderStats(){
 const m=selected(), q=data.queue, state=queueState(), all=data.models;
 const steps=all.reduce((s,a)=>s+a.step,0), total=all.reduce((s,a)=>s+a.target,0);
 const progress=total?Math.min(100,steps/total*100):0;
 html('state',badge(state,q.pause_requested&&state==='running'?'暂停中':state==='running'&&m?.stage==='validating'?'验证中':null));
 html('progress',progress.toFixed(1)+'<em>%</em>');
 txt('stepTotal',fmt(steps)+' / '+fmt(total)+' 步');
 el('progressBar').style.width=progress+'%';
 el('progressBar').parentElement.setAttribute('aria-valuenow',progress.toFixed(1));
 txt('runlabel',state==='complete'?'最后实验':state==='running'?'当前实验':'最近实验');
 txt('runName',m?nameOf(m.name):'');
 txt('current',fmt(m?.step));txt('limit','/ '+fmt(m?.target)+' 步');
 const p=latest(m?.train), prev=m?.train.at(-11)??m?.train[0];
 const speed=p&&p[3]>prev[3]?(p[0]-prev[0])/(p[3]-prev[3]):null;
 html('speed','<span><b>'+dec(speed,1)+'</b> 步/秒</span>'+sep+'<span>LR <b>'+(p?p[2].toExponential(2).replace(/\.?0+e/,'e'):'—')+'</b></span>');
 el('speed').title='最近最多 1,000 步的平均速度和当前学习率';
 const eta=data.eta_sec, finish=new Date(Date.parse(data.timestamp)+1000*eta);
 txt('remaining',duration(eta));
 html('endtime',state==='complete'?'原实验队列已完成':eta==null?'暂无可用估算':'<span>预计 <b>'+clock(finish)+'</b> 完成</span>'+sep+'<span>整个队列</span>');
 el('remaining').title='按各组累计耗时和剩余步数估算，包含验证耗时';
 const g=data.gpu;
 txt('gpuName',g?.name?.replace(/NVIDIA |GeForce /g,'')||'');
 html('load',g?.util_pct!=null?fmt(g.util_pct)+'<em>%</em>':'—');
 html('memory',g?'<span>显存 <b>'+dec(g.used_mb==null?null:g.used_mb/1024,1)+' / '+dec(g.total_mb==null?null:g.total_mb/1024,0)+' GiB</b></span>'+sep+'<span>'+fmt(g.temp_c)+' °C</span>':'未获取到 GPU 读数');
 el('memory').title=g?g.name+' · '+dec(g.power_w,1)+' W':'';
 if(gpuHistory.length>1){
  const lo=Math.max(0,Math.min(...gpuHistory)-6), hi=Math.max(lo+10,Math.max(...gpuHistory)+4);
  const line=gpuHistory.map((v,i)=>(i*110/(gpuHistory.length-1)).toFixed(2)+','+(32-30*(v-lo)/(hi-lo)).toFixed(1)).join(' ');
  html('spark','<svg viewBox="0 0 110 34" preserveAspectRatio="none"><defs><linearGradient id="glow" x2="0" y2="1"><stop stop-color="var(--mint)" stop-opacity=".22"/><stop offset="1" stop-color="var(--mint)" stop-opacity="0"/></linearGradient></defs><polygon points="0,34 '+line+' 110,34" fill="url(#glow)"/><polyline points="'+line+'" fill="none" stroke="var(--mint)" stroke-width="1.65" stroke-linejoin="round"/></svg>');
  el('spark').title='本页最近 '+gpuHistory.length+' 次 GPU 利用率采样';
 }else html('spark','');
}
function updateBody(id,content){
 const body=$('#'+id+' tbody');
 if(body.dataset.rendered===content)return;
 const was=document.activeElement?.closest('tr')?.dataset.model;
 const focused=body.contains(document.activeElement);
 body.innerHTML=content;body.dataset.rendered=content;
 if(focused&&was)$('tr[data-model="'+was+'"] button',body)?.focus({preventScroll:true});
}
function renderQueue(){
 const filter=el('statusFilter').value, all=data.models;
 const rows=all.filter(m=>filter==='any'||modelState(m)===filter);
 txt('numModels',all.length);
 txt('queueSummary',all.filter(m=>m.stage==='complete').length+' / '+all.length+' 组已完成');
 updateBody('queueTable',rows.map(m=>{
  const s=modelState(m), v=latest(m.validation), t=latest(m.train);
  const pct=m.target?m.step/m.target*100:0;
  return '<tr data-model="'+m.name+'" class="'+(s==='running'?'active':s)+'"><td>'+modelLabel(m.name)+'</td><td>'+badge(s,s==='running'&&m.stage==='validating'?'验证中':null)+'</td>'+
   '<td><div class="progressCell" title="'+fmt(m.step)+' / '+fmt(m.target)+' 步"><div class="track"><div style="width:'+pct+'%"></div></div><span>'+Number(pct.toFixed(1))+'%</span></div></td>'+
   '<td>'+dec(t?.[1],5)+'</td><td>'+fmt(v?.[0])+'</td><td>'+dec(v?.[1],3)+'</td><td>'+dec(v?.[2],5)+'</td><td>'+duration(m.elapsed_sec)+'</td><td>'+icon('right')+'</td></tr>';
 }).join('')||'<tr><td colspan="9"><div class="empty">没有符合条件的实验</div></td></tr>');
}
el('statusFilter').onchange=()=>{if(data)renderQueue();};

function seriesFor(m,kind,color,min=0,max=Infinity){
 const src=kind==='loss'?m.train:m.validation, col=kind==='ssim'?2:1;
 const points=src.map((p,i)=>{
  const raw=p[col], trail=kind==='loss'?src.slice(Math.max(0,i-4),i+1):[];
  return {x:p[0],raw,y:trail.length?trail.reduce((v,r)=>v+r[col],0)/trail.length:raw};
 }).filter(p=>p.x>=min&&p.x<=max);
 return {name:nameOf(m.name),color,points};
}
function precision(kind){return kind==='psnr'?3:kind==='loss'?6:5;}
const chartCursors={};
function plot(id, kind, lines, extra={}){
 const box=el(id), w=box.clientWidth,h=box.clientHeight;
 if(!w||!h)return;
 const series=lines.filter(s=>s.points.length);
 const relative=extra.relative||(id==='comparePlot'&&basis==='delta');
 const points=series.flatMap(s=>s.points), loss=kind==='loss', d=extra.digits??(precision(kind)+(relative?1:0));
 if(!points.length){
  html(id,'<div class="empty">'+(lines.length?'等待首条指标记录':'请在图例中选择实验')+'</div>');
  box.onpointermove=box.onkeydown=box.onpointerleave=null;
  return;
 }
 const steps=[...new Set(points.map(p=>p.x))].sort((a,b)=>a-b);
 const xa=steps.length===1?0:steps[0], xb=latest(steps)||1;
 let low=Math.min(...points.map(p=>p.y)), high=Math.max(...points.map(p=>p.y));
 if(loss){
  const raw=series[0].points.map(p=>p.raw);
  low=Math.min(low,...raw);high=Math.max(high,...raw);
 }
 if(relative){low=Math.min(low,0);high=Math.max(high,0);}
 const padY=Math.max((high-low)*.08,extra.pad??(relative ? .00001 : kind==='psnr' ? .03 : .00008));
 low-=padY;high+=padY;
 const target=(high-low)/(h>300?7:5), mag=10**Math.floor(Math.log10(target));
 const unit=[1,1.5,2,2.5,3,4,5,6,8,10].map(n=>n*mag).find(v=>v>=target)||10*mag;
 const ydec=Math.max(kind==='psnr'?1:3,Math.min(8,unit<1e-6 ? 1-Math.floor(Math.log10(unit)) : String(Number(unit.toPrecision(4))).split('.')[1]?.length||0));
 const left=low.toFixed(ydec).length*7.2+12, right=w-(w<390?17:24), top=16,bottom=h-29;
 const X=x=>left+(x-xa)/(xb-xa)*(right-left),Y=y=>bottom-(bottom-top)*(y-low)/(high-low);
 const path=(s,prop)=>s.points.map((p,i)=>(i?'L':'M')+X(p.x).toFixed(2)+' '+Y(p[prop]).toFixed(2)).join(' ');
 let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+w+' '+h+'" aria-hidden="true"><defs><linearGradient id="fade'+id+'" x2="0" y2="1"><stop stop-color="var(--mint)" stop-opacity=".23"/><stop offset="1" stop-color="var(--mint)" stop-opacity=".005"/></linearGradient><clipPath id="clip'+id+'"><rect x="'+(left-6)+'" y="3" width="'+(right-left+13)+'" height="'+(bottom-2)+'"/></clipPath></defs>';
 for(let i=Math.ceil(low/unit);i<=Math.floor(high/unit);i++){
  const val=i*unit,y=Y(val);
  svg+='<path d="M'+left+' '+y+'H'+right+'" stroke="var(--line)" stroke-dasharray="4 4"/><text x="'+(left-11)+'" y="'+(y+4)+'" text-anchor="end">'+val.toFixed(ydec)+'</text>';
 }
 const cols=w>770?10:w>480?5:3;
 const ticks=steps.length<=cols+1?steps:Array.from({length:cols+1},(_,i)=>steps[Math.round((steps.length-1)*i/cols)]);
 for(const x of ticks)svg+='<text x="'+X(x)+'" y="'+(h-5)+'" text-anchor="middle">'+shortStep(x)+'</text>';
 svg+='<g clip-path="url(#clip'+id+')">';
 if(id==='trendPlot'){
  const s=series[0];
  svg+='<path fill="url(#fade'+id+')" d="'+path(s,'y')+'V'+bottom+'H'+X(s.points[0].x)+'Z"/>';
  if(loss)svg+='<path d="'+path(s,'raw')+'" fill="none" stroke="'+s.color+'" stroke-width="1.1" opacity=".21"/>';
 }
 series.forEach((s,i)=>{
  const dash=(id==='trendPlot'&&i>0)||s.dashed;
  svg+='<path d="'+path(s,'y')+'" fill="none" stroke="'+s.color+'" stroke-width="'+(dash?1.8:2.2)+'" stroke-linecap="round" stroke-linejoin="round" '+(dash?'stroke-dasharray="5 5" opacity=".91"':'')+'/>';
  if(!loss||s.points.length===1) for(const p of s.points)svg+='<circle cx="'+X(p.x)+'" cy="'+Y(p.y)+'" r="3" fill="var(--card)" stroke="'+s.color+'" stroke-width="1.7"/>';
 });
 svg+='</g>';
 if(id==='trendPlot'){
  const p=latest(series[0].points);
  svg+='<circle cx="'+X(p.x)+'" cy="'+Y(p.y)+'" r="8" fill="var(--mint)" opacity=".16"/><circle cx="'+X(p.x)+'" cy="'+Y(p.y)+'" r="4.3" fill="var(--mint)" stroke="var(--card)" stroke-width="1.5"/>';
 }
 box.innerHTML=svg+'<g class="cursor"></g></svg><div class="tip" hidden></div>';
 const cursor=$('.cursor',box),tip=$('.tip',box);
 const hide=()=>{delete chartCursors[id];tip.hidden=true;cursor.innerHTML='';};
 function show(ix){
  ix=Math.max(0,Math.min(steps.length-1,ix));
  const x=steps[ix],px=X(x);
  chartCursors[id]=x;
  let dots='<path d="M'+px+' '+top+'V'+bottom+'" stroke="var(--weak)" stroke-dasharray="4 4"/>';
  let tipText='<b>'+fmt(x)+' 步</b> · '+(extra.label||((relative?'Δ ':'')+(loss?'Loss':kind.toUpperCase())));
  series.forEach(s=>{
   const p=s.points.find(v=>v.x===x);if(!p)return;
   dots+='<circle cx="'+px+'" cy="'+Y(p.y)+'" r="4" fill="'+s.color+'" stroke="var(--card)" stroke-width="1.5"/>';
   tipText+='<div><span class="key" style="color:'+s.color+'"></span>'+s.name+'<b>'+dec(p.raw,d)+'</b></div>';
   if(loss&&id==='trendPlot')tipText+='<div class="small">滑动均值<b>'+dec(p.y,d)+'</b></div>';
  });
  cursor.innerHTML=dots;tip.innerHTML=tipText;tip.hidden=false;
  const tw=tip.offsetWidth;
  tip.style.left=Math.max(0,Math.min(w-tw,px+tw+16>w?px-tw-13:px+13))+'px';
  tip.style.top='4px';
 }
 const nearest=v=>steps.reduce((i,p,j)=>Math.abs(p-v)<Math.abs(steps[i]-v)?j:i,0);
 box.onpointermove=e=>show(nearest(xa+(xb-xa)*(e.clientX-box.getBoundingClientRect().left-left)/(right-left)));
 box.onpointerleave=box.onblur=hide;
 box.onkeydown=e=>{
  if(e.key==='Escape')hide();
  if(['ArrowLeft','ArrowRight'].includes(e.key)){
   e.preventDefault();show(nearest(chartCursors[id]??xb)+(e.key==='ArrowRight'?1:-1));
  }
 };
 if(chartCursors[id]!=null)show(nearest(chartCursors[id]));
}
function renderTrend(){
 if(!data||page!=='overview')return;
 const active=selected();
 if(!active)return;
 const labels=[['auto',nameOf(active.name)+' · 自动'],...data.models.map(m=>[m.name,nameOf(m.name)])];
 options('model',labels,'auto');
 const m=getModel(el('model').value)||active,base=getModel(m.name==='v3joint12'?'joint12':'baseline');
 if(base)html('compareBase','<span class="key purple"></span>'+nameOf(base.name));
 const loss=metric==='loss', rows=loss?m.train:m.validation;
 el('smooth').hidden=!loss;
 const end=latest(rows)?.[0]||0, range=Number(el('range').value);
 const begin=range?Math.max(0,end-range):0;
 const lines=[seriesFor(m,metric,'var(--mint)',begin,end)];
 el('compareBase').hidden=m===base||!base;
 el('compareBase').setAttribute('aria-pressed',withBase);
 if(m!==base&&base&&withBase&&end)lines.push(seriesFor(base,metric,'var(--violet)',begin,end));
 plot('trendPlot',metric,lines);
 const p=latest(lines[0].points);
 const v=latest(m.validation);
 const validation=v?'<span class="validated right">'+shortStep(v[0])+' 验证　PSNR <b>'+dec(v[1],3)+'</b> dB　SSIM <b>'+dec(v[2],5)+'</b></span>':'<span class="right">等待验证</span>';
 html('trendInfo',!p?'等待写入记录':'<span class="reading">'+fmt(p.x)+' 步'+sep+(loss?'Loss':metric.toUpperCase())+' <b class="mint">'+dec(p.raw,precision(metric))+(metric==='psnr'?' dB':'')+'</b></span>'+(loss?validation:'<span class="right">DIV2K · Y 通道</span>'));
}
segmented('metrics',metric,v=>{
 el('range').value=v==='loss'?'10000':'0';metric=v;delete chartCursors.trendPlot;renderTrend();
});
el('model').onchange=el('range').onchange=renderTrend;
el('compareBase').onclick=()=>{withBase=!withBase;renderTrend();};
function renderComparePlot(){
 if(!data||page!=='compare')return;
 const lines=data.models.filter(m=>!hiddenModels.has(m.name)).map(m=>seriesFor(m,compareMetric,colorOf(m.name)));
 if(basis==='delta'){
  const base=getModel('baseline'), col=compareMetric==='psnr'?1:2;
  for(const line of lines){
   line.points=line.points.flatMap(p=>{
    const value=getVal(base,p.x)?.[col];
    return value==null?[]:[{x:p.x,y:p.y-value,raw:p.raw-value}];
   });
  }
 }
 plot('comparePlot',compareMetric,lines);
}
function diff(v,n){
 return Number.isFinite(v)?'<span class="'+(v<0?'down':v>0?'up':'')+'">'+(v>0?'+':'')+dec(v,n)+'</span>':'—';
}
function renderCompare(){
 if(!data)return;
 const all=data.models;
 const checks=[...new Set(all.flatMap(m=>m.validation.map(p=>p[0])))].sort((a,b)=>b-a);
 const common=checks.find(s=>all.every(m=>getVal(m,s)));
 const opts=checks.map(s=>[s,fmt(s)+' 步 · '+all.filter(m=>getVal(m,s)).length+'/'+all.length+' 组']);
 if(common)opts.unshift(['auto','最新共同步数 · '+fmt(common)]);
 options('checkpoint',opts);
 const check=el('checkpoint').value==='auto'?common:Number(el('checkpoint').value);
 const base=getVal(getModel('baseline'),check);
 const rows=all.map(m=>({m,p:getVal(m,check)})).sort((a,b)=>(b.p?.[1]??-1)-(a.p?.[1]??-1));
 const max=Math.max(.00001,...rows.map(r=>Math.abs(r.p?.[1]-base?.[1])||0));
 txt('compareHint','DIV2K 验证集 100 张 · Y 通道 · 四边各裁 4 像素 · 按 PSNR 排序。差值相对同一步 Baseline。'+(rows.some(r=>!r.p)?'未完成该步验证的组显示为 —。':''));
 updateBody('rankTable',rows.map(({m,p})=>{
  const dp=p?.[1]-base?.[1], ds=p?.[2]-base?.[2],width=Math.abs(dp)/max*48;
  const bar=Number.isFinite(dp)?'<div class="delta"><span style="background:var(--'+(dp>=0?'accent':'bad')+');width:'+width+'%;left:'+(dp>=0?50:50-width)+'%"></span></div>':'—';
  return '<tr data-model="'+m.name+'"><td>'+modelLabel(m.name)+'</td><td>'+fmt(m.params)+'</td><td>'+dec(p?.[1],4)+'</td><td>'+diff(dp,4)+'</td><td>'+dec(p?.[2],6)+'</td><td>'+diff(ds,6)+'</td><td>'+bar+'</td><td>'+icon('right')+'</td></tr>';
 }).join(''));
 const legend=el('legend');
 const keys=all.map(m=>m.name).join(',');
 if(legend.dataset.keys!==keys){
  legend.dataset.keys=keys;legend.innerHTML=all.map(m=>'<button class="plain" data-name="'+m.name+'" aria-pressed="'+!hiddenModels.has(m.name)+'"><span class="key" style="color:'+colorOf(m.name)+'"></span>'+nameOf(m.name)+'</button>').join('');
 }
 renderComparePlot();
}
el('checkpoint').onchange=renderCompare;
segmented('compareMetrics',compareMetric,v=>{compareMetric=v;renderComparePlot();});
segmented('basis',basis,v=>{basis=v;renderComparePlot();});
el('legend').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 const n=b.dataset.name;
 if(hiddenModels.has(n))hiddenModels.delete(n);else hiddenModels.add(n);
 b.setAttribute('aria-pressed',!hiddenModels.has(n));renderComparePlot();
};
const observer=new ResizeObserver(()=>{renderTrend();renderComparePlot();renderFinePlot();});
observer.observe(el('trendPlot'));observer.observe(el('comparePlot'));observer.observe(el('finePlot'));

const custNames={frozen:'CUST 原版',joint12:'CUST V2',v3joint12:'CUST V3',texture12:'CUST 纹理'};
function sampleOptions(s){
 const outputs=[['baseline','Baseline',s.step,s.psnr]];
 for(const n of Object.keys(names)){
  const k=n+'_50k';
  if(s[k])outputs.push([k,nameOf(n),s[k+'_step'],s[k+'_psnr']]);
 }
 if(s.baseline5k)outputs.push(['baseline5k','Baseline',s.baseline5k_step,s.baseline5k_psnr]);
 if(s.joint6)outputs.push(['joint6','Joint-6',s.joint6_step,s.joint6_psnr]);
 for(const n of Object.keys(names)){
  const k=n+'_5k';
  if(s[k])outputs.push([k,nameOf(n),s[k+'_step'],s[k+'_psnr']]);
 }
 for(const [n,name] of Object.entries(custNames)){
  const k='cust_'+n;
  if(s[k])outputs.push([k,name,null,s[k+'_psnr']]);
 }
 for(const arm of [...arms,'R','J','S','T','T2',...(canRunT3()?['T3']:[])]){
  const k='fine_'+arm;
  if(s[k])outputs.push([k,'微调 '+arm,s[k+'_step'],s[k+'_psnr']]);
 }
 return outputs;
}
const finePairs={fine:'AD',de:'DE',ef:'EF',ag:'AG',gh:'GH',origH:['原版','H'],gj:'GJ',rj:'RJ',origJ:['原版','J'],js:'JS',gs:'GS',origS:['原版','S'],st:'ST',jt:'JT',gt:'GT',origT:['原版','T'],
 tt2:['T','T2'],st2:['S','T2'],jt2:['J','T2'],origT2:['原版','T2'],
 t2t3:['T2','T3'],tt3:['T','T3'],origT3:['原版','T3']};
const pairKey=a=>a==='原版'?'cust_frozen':'fine_'+a;
$$('[data-pair]').forEach(b=>b.onclick=()=>{
 const s=samples[sampleIndex];if(!s)return;
 const suffix=s.v3joint12_50k?'_50k':'_5k';
 const joint=b.dataset.pair==='joint';
 const pair=finePairs[b.dataset.pair];
 el('galleryRef').value=pair?pairKey(pair[0]):joint?'joint12'+suffix:b.dataset.pair==='cust'?'cust_frozen':'cust_joint12';
 renderSamples();
 el('galleryModel').value=pair?pairKey(pair[1]):joint?'v3joint12'+suffix:'cust_v3joint12';
 renderSamples();
 if(page!=='samples')location.hash='samples';
});
function imageView(id,s,left,right){
 const box=el(id);
 const prev=$('input',box)?.value||'50';
 const label=v=>v[1]+(v[2]?' · '+shortStep(v[2]):'');
 const key=s.id+s[left[0]]+s[right[0]];
 if(box.dataset.key===key)return;
 box.dataset.key=key;
 box.innerHTML='<img alt="'+esc(s.title)+' '+esc(label(left))+'" src="'+esc(s[left[0]])+'"><img alt="'+esc(s.title)+' '+esc(label(right))+'" class="after" src="'+esc(s[right[0]])+'">'+
  '<span class="tag lt">'+esc(label(left))+'</span><span class="tag rt">'+esc(label(right))+'</span>'+
  '<div class="handle"><b>'+icon('split')+'</b></div><input type="range" min="0" max="100" step=".1" value="'+prev+'" aria-label="左右拖动对比图像" title="拖动分界线查看细节">';
 const input=$('input',box);
 input.oninput=()=>{
  box.style.setProperty('--pos',input.value+'%');
  input.setAttribute('aria-valuetext','左图 '+Math.round(input.value)+'%，右图 '+Math.round(100-input.value)+'%');
 };
 input.oninput();
 $$('img',box).forEach(img=>img.onerror=()=>{
  delete box.dataset.key;box.innerHTML='<div class="empty">样本读取失败，请切换样本重试</div>';
 });
}
function renderSamples(){
 if(!samples.length)return;
 const s=samples[sampleIndex], outputs=sampleOptions(s);
 $$('[data-pair]').forEach(b=>{
  const pair=finePairs[b.dataset.pair];
  if(!pair){b.hidden=b.dataset.pair==='joint'?!s.v3joint12_5k:!s.cust_v3joint12;return;}
  const [left,right]=[...pair].map(pairKey);
  const step=s[right+'_step'];
  b.hidden=(pair[1]==='T3'&&!canRunT3())||(!!b.closest('#tHead')&&pair[1]!==selectedWeight())||!s[left]||!s[right]||!Number.isFinite(step)||(left!=='cust_frozen'&&step!==s[left+'_step']);
  if(!b.hidden&&b.closest('#jepa'))
    b.innerHTML=pair[0]+' / '+pair[1]+' · '+fmt(step)+' 步重建图 '+icon('right');
 });
 const refs=[['bicubic','Bicubic',null,s.bicubic_psnr],['hr','HR 原图',null,null],...outputs];
 const label=v=>[v[0],v[1]+(v[2]?' · '+shortStep(v[2]):'')];
 options('galleryRef',refs.map(label),'bicubic');
 const left=refs.find(v=>v[0]===el('galleryRef').value)||refs[0];
 const choices=outputs.filter(v=>v[0]!==left[0]);
 const paired=choices.find(v=>v[2]===left[2]);
 options('galleryModel',choices.map(label),paired?.[0]||choices[0]?.[0]);
 const right=choices.find(v=>v[0]===el('galleryModel').value)||choices[0];
 const current=outputs.filter(v=>v[2]===s.step).at(-1);
 const overviewRef=el('target').value==='hr'?refs[1]:refs[0];
 if(page==='overview')imageView('previewImg',s,overviewRef,current);
 if(page==='samples'){
  imageView('galleryImg',s,left,right);
  const sel=el('sampleChoices');
  if(sel.dataset.ids!==samples.map(s=>s.id).join()){
   sel.dataset.ids=samples.map(s=>s.id).join();
   sel.innerHTML=samples.map((v,i)=>'<button data-n="'+i+'" aria-label="'+esc(v.title)+'"><img src="'+esc(v.hr)+'" alt=""><span><strong>'+esc(v.title)+'</strong><small>DIV2K · '+esc(v.id)+'</small></span></button>').join('');
  }
  $$('button',sel).forEach((b,i)=>{b.classList.toggle('on',i===sampleIndex);b.setAttribute('aria-pressed',i===sampleIndex);});
  const info=v=>esc(label(v)[1])+(v[3]!=null?' <b>'+dec(v[3],4)+' dB</b>':'');
  html('galleryInfo','整图 Y-PSNR　'+info(left)+'　/　'+info(right)+(left[3]!=null?'　差值 '+diff(right[3]-left[3],4)+' dB':'')+
   '<br>画面为同一位置的 512 × 384 局部裁剪。分数来自整张验证图，四边各裁 4 像素。'+(left[2]&&left[2]!==right[2]?'<span class="warn">两侧训练步数不同。</span>':''));
 }
 $$('.sampleName').forEach(n=>{
  const v=n.closest('.gallery')?right:current;
  n.innerHTML='<strong>DIV2K #'+esc(s.id)+'</strong><span class="scene">'+esc(s.title)+'</span>'+sep+'<span>'+(v[2]?fmt(v[2])+' 步':'CUST · EMA')+'</span>';
  n.title=label(v)[1]+' · 整图 Y-PSNR '+dec(v[3],4)+' dB';
 });
 $$('.count').forEach(c=>c.textContent=(sampleIndex+1)+' / '+samples.length);
}
async function loadSamples(){
 lastSampleCheck=Date.now();
 try{
  const r=await fetch('/samples/index.json',{cache:'no-store',signal:AbortSignal.timeout(6000)});
  if(!r.ok)throw new Error();
  const v=await r.json();
  if(!Array.isArray(v)||!v.length)throw new Error();
  // Validation and sample replays are published independently. Match crops before offering comparisons.
  await Promise.allSettled([['fine','ABCD'],['fine_ef','EF'],['fine_gh','GH'],['fine_j','RJ'],['fine_s','S'],['fine_t','T'],['fine_t2',['T2']],...(canRunT3()?[['fine_t3',['T3']]]:[])].map(async ([file,group])=>{
   const extra=await fetch('/samples/'+file+'.json',{cache:'no-store',signal:AbortSignal.timeout(4000)});
   if(!extra.ok)return;
   const records=await extra.json();
   for(const s of v){
    const r=records.find(row=>row.id===s.id);
    if(!r?.crop||!s.crop||!['x','y','width','height'].every(k=>r.crop[k]===s.crop[k]))continue;
    for(const k of group){
     s['fine_'+k]=r[k];s['fine_'+k+'_psnr']=r[k+'_psnr'];s['fine_'+k+'_step']=r.step;
    }
   }
  }));
  samples=v;sampleIndex=sampleIndex%samples.length;renderSamples();
 }catch{
  if(!samples.length)$$('.viewer').forEach(box=>box.innerHTML='<div class="empty">等待检查点样本</div>');
 }
 try{
  const study=await fetch('/samples/v3.json',{cache:'no-store',signal:AbortSignal.timeout(6000)});
  if(study.ok)renderV3Analysis(await study.json());
 }catch{/* Keep the most recent verified summary until the next refresh. */}
}
function renderV3Analysis(summary){
 if(!summary)return;
 const desc=r=>diff(r.delta,5)+' dB，95% 逐图配对区间 ['+dec(r.low,5)+', '+dec(r.high,5)+']，'+r.wins+'/100 张图领先。';
 if(summary.joint){
  el('v3interval').hidden=false;
  html('v3interval','50,000 步，V3 相对 V2 为 '+desc(summary.joint)+' 区间只反映这 100 张图的抽样波动。');
 }
 if(summary.routing){
  el('routeDiagnosis').hidden=false;
  html('routeDiagnosis','按训练集对齐簇编号后，验证集 '+dec(summary.routing.changed*100,1)+'% 的网格改变了分组。原始分区比同时上下、左右翻转分区图高 '+dec(summary.routing.flip_gain,5)+' dB。');
 }
 if(summary.probe){
  el('jepaStudy').hidden=false;
  html('jepaProbe','在 '+fmt(summary.probe.n)+' 张训练图上，辅助损失的梯度已传回 CUST-Small。移除辅助分支后，输出逐值一致，推理仍用 '+fmt(summary.probe.params)+' 个参数。');
 }
 if(summary.cust){
  const labels={frozen:'CUST 原版',global:'全局线性',dense:'密集随机特征',joint12:'V2 + 纹理',v3joint12:'V3 + 纹理',texture12:'仅纹理'};
  el('custStudy').hidden=false;
  updateBody('custTable',summary.cust.map(v=>'<tr'+(v.mode==='v3joint12'?' class="active"':'')+'><td>'+labels[v.mode]+'</td><td>'+fmt(v.params_head)+'</td><td>'+dec(v.psnr,5)+'</td><td>'+dec(v.ssim,6)+'</td><td>'+diff(v.delta_psnr,5)+'</td><td>'+diff(v.delta_ssim,6)+'</td></tr>').join(''));
  html('custInterval','V3 校正相对 V2 校正为 '+desc(summary.cust_vs_v2)+' 相对 CUST 原版为 '+desc(summary.cust_vs_original));
 }
}
$$('.prev,.next').forEach(b=>b.onclick=()=>{
 if(!samples.length)return;
 sampleIndex=(sampleIndex+(b.classList.contains('next')?1:-1)+samples.length)%samples.length;
 renderSamples();
});
el('sampleChoices').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 sampleIndex=Number(b.dataset.n);renderSamples();
};
el('galleryModel').onchange=el('galleryRef').onchange=el('target').onchange=renderSamples;
function renderLogs(){
 if(!data)return;
 const recent=[...data.log],f=fourData;
 if(f&&!recent.some(l=>l.includes(' CUST-4 '))){
  if(f.paused_result)for(const r of f.paused_result.rows)recent.push('CUST-4 DIV2K · '+r.title+' · '+fmt(r.params)+' 参数 · '+dec(r.psnr,5)+' dB · SSIM '+dec(r.ssim,6));
  recent.push(f.updated+' CUST-4 '+f.name+' step '+f.step+' / '+f.steps+' · '+(f.stage.endsWith('paused')?'已保存检查点，训练暂停':f.stage));
 }
 options('logmodel',[['','所有实验'],...(recent.some(l=>l.includes(' CUST-4 '))?[['CUST-4','四主块 ×4']]:[]),...data.models.map(m=>[m.name,nameOf(m.name)])]);
 const n=el('logmodel').value;
 const lines=recent.filter(line=>!n||line.split(/\s+/).includes(n));
 const box=el('output'), old=box.scrollTop;
 const content=lines.map(line=>esc(line).replace(/^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)/,'<time>$1</time>').replace(/(\bstep \d+)/,'<span class="mint">$1</span>')).join('\n');
 const msg=content||'最近 '+data.log.length+' 行没有匹配的记录。';
 if(box.innerHTML!==msg){
  box.innerHTML=msg;
  box.scrollTop=el('follow').checked?box.scrollHeight:old;
 }
 txt('logCount','最近 '+recent.length+' 行 · 显示 '+lines.length+' 行');
 el('copyLog').disabled=!lines.length;
}
el('logmodel').onchange=renderLogs;
el('follow').onchange=()=>{if(el('follow').checked)el('output').scrollTop=el('output').scrollHeight;};
el('output').onwheel=e=>{if(e.deltaY<0)el('follow').checked=false;};
el('copyLog').onclick=async()=>{
 try{await navigator.clipboard.writeText(el('output').textContent);txt('copyLog','已复制');}
 catch{const r=document.createRange();r.selectNodeContents(el('output'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);txt('copyLog','请按 Ctrl+C');}
 setTimeout(()=>html('copyLog',icon('copy')+'复制日志'),1800);
};
const modal=el('modal');
let expanded=null, detailModel=null;
function dialog(title,content){
 $('#modalHead h2').textContent=title;
 el('modalContent').innerHTML=content;
 modal.showModal();
}
function details(rows){
 return '<dl class="details">'+rows.map(([k,v])=>'<div><dt>'+esc(k)+'</dt><dd>'+esc(v??'—')+'</dd></div>').join('')+'</dl>';
}
function configDialog(){
 if(page==='jepa')return dialog('CUST-Small · 微调配置',details([
  ['初始权重','CUST-Small EMA'],['训练预算',fmt((fineT||fineS||fineJ||fineGH||fineEF||fine)?.steps)+' 步 / 组'],['批大小',fmt((fineT||fineS||fineJ||fineGH||fineEF||fine)?.batch)],
  ['训练集','DIV2K ×4 · 800 对'],['裁剪大小','64 × 64 → 256 × 256'],['推理参数','309,213'],
  ['随机种子','2304'],['学习率','主干 1e−5 · 辅助头 5e−4'],['B–F 特征权重','0.0005'],['D 组教师动量','0.996'],
  ['验证集','DIV2K ×4 · '+fmt((fineT||fineS||fineJ||fineGH||fineEF||fine)?.n_valid)+' 张'],['共同监督','完整 LR → RGB L1'],
  ...(weightRuns.T2?[['T2 特征损失权重','0.01 · T 的 2 倍']]:[]),
  ...(weightRuns.T3?[['T3 特征损失权重','0.02 · T2 的 2 倍']]:[]),
  ...(fineT?[['T 教师','冻结 SST-XL+ ×4 · 与 S 相同'],['T 特征损失权重','0.005 · S 的 10 倍']]:[]),
  ...(fineS?[['S 教师','冻结 SST-XL+ ×4 · 完整 64 × 64 LR'],['S 目标','上采样前 224 维 · 16 × 16 网格'],['S 遮挡','回放 J 保存的 2,000 个窗口坐标'],['S 损失','RGB L1 + 0.05 × FFT + 0.0005 × 特征预测']]:[]),
  ...(fineGH?[['G / H 频域项','0.05 × FFTLoss'],['H 加权','前 20% 块权重加倍 · 逐图归一']]:[]),...activeArms().map(a=>[a,armLabels[a]]),
  ...(fineJ?[['R / J 教师','完整低清图 · EMA 0.996'],['R / J 损失','RGB L1 + 0.05 × FFT + 0.0005 × 特征预测'],['R','随机 8 × 8 窗口'],['J','MEDA 最高分 8 × 8 窗口']]:[])])+'<p>每轮内的实验同步推进。验证分数按原图取平均，微调的第 0 步与原九组的训练步数分别计数。</p>');
 const c=selected()?.config;
 if(!c||!c.train)return dialog('实验配置','<p>尚未读取到配置。</p>');
 dialog('实验配置 · DIV2K ×'+c.scale,
  details([['训练 / 验证',fmt(c.train)+' / '+fmt(c.valid)+' 张'],['每组预算',fmt(c.steps)+' 步'],['批大小',c.batch],['随机种子',c.seed],['LR 裁剪',c.patch+' × '+c.patch],['HR 裁剪',c.patch*c.scale+' × '+c.patch*c.scale],['优化器',c.optimizer],['损失函数',c.loss],['初始学习率',c.lr],['学习率减半',c.halvings?.map(f=>shortStep(Math.round(f*c.steps))).join(' / ')],['训练与验证',c.precision],['PyTorch',c.torch]])+
  '<h3>验证口径</h3><p>第 1,000 步和后续每 5,000 步验证一次。对 '+fmt(c.valid)+' 张验证图裁去四边各 4 像素，计算亮度通道的 PSNR 和 SSIM 并逐图平均。Bicubic 参考值为 '+dec(data.bicubic.psnr,4)+' dB 和 '+dec(data.bicubic.ssim,6)+'。</p>'+
  '<h3>区域分组</h3><p>Joint 使用 DINOv2 和纹理特征联合聚类。V3 Joint-12 换用冻结的 DINOv3 ViT-S/16，保留 14 × 14 网格与原纹理。DINO 与 Texture 分别只使用语义或纹理特征。Dense 与 Joint-6 参数量相同，所有位置使用全部附加通道。参数量仅计入超分网络。</p>');
}
el('settings').onclick=configDialog;
function detailContent(m){
 const t=latest(m.train);
 return '<p>'+esc(describe[m.name]||m.name)+' · '+esc(m.name)+' · '+fmt(m.params)+' 个可训练参数</p>'+
  details([['训练步数',fmt(m.step)+' / '+fmt(m.target)],['累计耗时',duration(m.elapsed_sec)],['最新 Loss',dec(t?.[1],6)],['学习率',t?.[2]]])+
  '<h3>全量验证记录</h3><div class="scroll"><table><thead><tr><th>步数</th><th>PSNR (dB)</th><th>SSIM</th><th>累计耗时</th></tr></thead><tbody>'+
  [...m.validation].reverse().map(p=>'<tr><td>'+fmt(p[0])+'</td><td>'+dec(p[1],5)+'</td><td>'+dec(p[2],6)+'</td><td>'+duration(p[3])+'</td></tr>').join('')+'</tbody></table></div>';
}
$$('#rankTable,#queueTable').forEach(t=>t.onclick=e=>{
 const tr=e.target.closest('tr[data-model]');if(!tr)return;
 const m=getModel(tr.dataset.model);detailModel=m.name;dialog(nameOf(m.name)+' · 实验详情',detailContent(m));
});
$$('[data-expand]').forEach(b=>b.onclick=()=>{
 if(expanded){modal.close();return;}
 const panel=el(b.dataset.expand),placeholder=document.createComment('panel');
 expanded={panel,placeholder,b,title:b.title};panel.before(placeholder);
 modal.classList.add('wide');
 modal.setAttribute('aria-label',$('h2',panel).textContent);
 el('modalContent').replaceChildren(panel);
 b.title=b.ariaLabel='退出放大';b.innerHTML=icon('x');modal.showModal();b.focus();
});
el('close').onclick=()=>modal.close();
modal.onclick=e=>{if(e.target===modal)modal.close();};
modal.onclose=()=>{
 if(expanded){
  const {panel,placeholder,b,title}=expanded;
  placeholder.replaceWith(panel);b.title=b.ariaLabel=title;b.innerHTML=icon('expand');expanded=null;
  modal.classList.remove('wide');modal.removeAttribute('aria-label');b.focus({preventScroll:true});
 }
 detailModel=null;el('modalContent').replaceChildren();
};

// CUST fine-tuning is published independently of the nine-arm training queue.
const arms=[...'ABCDEFGH'];
const activeArms=()=>arms.filter(a=>'ABCD'.includes(a)||('EF'.includes(a)?fineEF:fineGH));
const previousArm={E:'D',F:'E',G:'A',H:'G'};
function custDiagnostics(a){
 if(a.step!==500||!a.pairs||!a.detector)return;
 const percent=v=>dec(v*100,2)+'%';
 function bars(id,items){
  html(id,items.map(([name,value])=>'<div><span>'+name+'</span><div class="track"><div style="width:'+percent(value)+'"></div></div><b>'+percent(value)+'</b></div>').join(''));
 }
 const d=a.detector,g=d.meda_change_minus_gradient;
 bars('custRegionBars',[['低清亮度梯度',d.lr_gradient.mean],['MEDA 多尺度残差',d.meda_energy.mean],['MEDA 细化前后变化',d.meda_change.mean]]);
 txt('custRegionText','在 '+g.wins+' / 100 张图上，按 MEDA 的细化幅度选区比按低清梯度选区覆盖更多误差。平均多覆盖 '+dec(100*g.mean,2)+' 个百分点，95% 配对区间 ['+dec(g.lo*100,2)+', '+dec(g.hi*100,2)+']。这里衡量选区能力。训练加权的效果见上方 G / H 对照。');
 bars('custPoolBars',a.retained.map((v,i)=>[String(2**(i+1))+' × '+String(2**(i+1))+(i===3?' · F 组':'') ,v]));
 txt('custPoolText','F 组实际使用 16 × 16 均值池化，归一化前保留 '+percent(a.retained[3])+' 的两输入特征差异能量。其他尺寸只做离线测量。这个比值无法直接换算成 PSNR。');
 txt('custSpeedText','RTX 3090 每组每步 CUDA 时间中位数，正式训练 E / F 为 '+dec(a.timing.E,1)+' / '+dec(a.timing.F,1)+' ms，独立复测 32 次为 '+dec(a.bench.E,1)+' / '+dec(a.bench.F,1)+' ms。两组部署均使用 309,213 个参数。');
 const interval=id=>'['+a.pairs[id].slice(1).map(v=>dec(v,6)).join(', ')+']';
 txt('efConclusion','第 500 步 · PSNR 差的 95% 配对区间　E − D '+interval('E-D')+' dB，F − E '+interval('F-E')+' dB。两者均包含零。原版 EMA 为 '+dec(a.initial,6)+' dB。');
 el('efConclusion').hidden=false;
 el('efCust').hidden=false;
}
fetch('/samples/cust_analysis.json',{cache:'no-store'}).then(r=>r.json()).then(custDiagnostics).catch(()=>{});
function coveragePanel(a){
 if(a.step!==500||a.crops!==2000||!a.rng_state_verified||a.grid?.length!==16||a.grid.some(row=>row.length!==16))return;
 const canvas=el('coverageMap'), pen=canvas.getContext('2d');
 const mean=m=>m.flat().reduce((a,b)=>a+b,0)/4;
 const center=mean(a.center), corner=mean(a.corners);
 let rel;
 function details(x,y){
  txt('coverageDetail','第 '+(y+1)+' 行、第 '+(x+1)+' 列　方块内 '+fmt(a.grid[y][x])+' / '+fmt(a.crops)+' 次，权重为平均值的 '+dec(rel(a.grid[y][x]),2)+' 倍。');
 }
 function draw(mode){
  const w=Number(mode);
  rel=n=>256*((n/a.crops)/64+w*(1-n/a.crops)/192)/(1+w);
  pen.clearRect(0,0,384,384);
  a.grid.forEach((row,y)=>row.forEach((n,x)=>{
   const v=Math.min(1,rel(n)/3.2);
   pen.fillStyle='rgb('+[22+66*v,43+186*v,67+121*v].map(Math.round).join(',')+')';
   pen.fillRect(x*24+1,y*24+1,22,22);
  }));
  const ratio=dec(rel(center)/rel(corner),2);
  txt('coverageRatio',ratio+' 倍');
  canvas.setAttribute('aria-label','16 × 16 辅助损失热图，中心权重是角落的 '+ratio+' 倍');
  txt('coverageText',w===0?'实际采样。2,000 个裁剪中，中心每格平均入选 '+dec(center,1)+' 次，角落每格 '+dec(corner,1)+' 次。':
   w===.5?'按 E、F 的权重回放历史采样。将方块内平均误差与方块外平均误差的 0.5 倍相加，再除以 1.5。':
   '权重模拟。方块内外每格权重一致。遮挡输入仍可保留，尚未训练。');
  details(7,7);
 }
 canvas.onpointermove=canvas.onclick=e=>{
  const r=canvas.getBoundingClientRect();
  const cell=f=>Math.min(15,Math.max(0,Math.floor(f*16)));
  details(cell((e.clientX-r.left)/r.width),cell((e.clientY-r.top)/r.height));
 };
 segmented('coverageModes','0',draw);
 draw('0');el('maskAudit').hidden=false;
}
fetch('/samples/coverage.json',{cache:'no-store'}).then(r=>r.json()).then(coveragePanel).catch(()=>{});
let ctxItems=[],ctxSwap=false;
function showContext(){
 const item=ctxItems.find(x=>x.id===el('contextImage').value);
 if(!item)return;
 const source=ctxSwap?item.swap:item.id;
 el('contextLR').src='/samples/context_'+source+'.png';
 el('teacherLR').src='/samples/context_'+item.id+'.png';
 txt('contextIn','学生 · '+source+' 局部可见');
 txt('contextOut','教师 · '+item.id+' 完整输入');
 txt('contextExample',ctxSwap?'目标仍来自 '+item.id+'，可见区域换成 '+source+'。如果预测依赖原图线索，调换后误差应当上升。':'方框标出预测区域。学生用可见内容推断该区域的内部特征。这里显示的是低清输入，预测结果是向量。');
 el('contextViews').hidden=false;
}
segmented('contextMode','real',v=>{ctxSwap=v==='swap';showContext();});
el('contextImage').onchange=showContext;
fetch('/samples/context.json',{cache:'no-store'}).then(r=>r.json()).then(v=>{
 ctxItems=v;
 options('contextImage',ctxItems.map(x=>[x.id,x.id+' · '+x.title]),'0826');
 showContext();
}).catch(()=>{});
const armLabels={A:'RGB L1 对照',B:'DINOv3 高清蒸馏',C:'掩码蒸馏 · 25%',D:'I-JEPA 式联合训练',E:'增加可见区监督',F:'高清动量教师',G:'频域损失',H:'MEDA 块加权'};
const armColor={A:'var(--violet)',B:'var(--sky)',C:'var(--sun)',D:'var(--mint)',E:'var(--rose)',F:'var(--lime)',G:'var(--cyan)',H:'var(--coral)'};
const fineStages={loading:['waiting','加载中'],training:['running','训练中'],validating:['running','验证中'],complete:['complete','已完成'],failed:['failed','异常'],paused:['paused','已暂停']};
let fine=null,fineEF=null,fineGH=null,ghFailed=false,fineFailed=false,efFailed=false,fineMetric='psnr',fineBasis='control',readingFine=false;
let fineRows={valid:[],loss:[]},ghAnalysis=null;
// R/J has its own reference (G), paired intervals and training diagnostics.
let fineJ=null,jFailed=false,jMetric='share';
let fineS=null,sFailed=false,sMetric='aux';
let fineT=null,tMetric='aux',weightChoice='';
const weightRuns={},weightErrors={},weightReports={};
const weights={S:'0.0005',T:'0.005',T2:'0.01',T3:'0.02'};
const weightRefs={T:['S','J','G'],T2:['T','S','J','G'],T3:['T2','T','S','J','G']};
const t2Result=()=>weightRuns.T2?.valid.find(r=>r.step===500)?.T2;
function canRunT3(){
 const p=t2Result();
 return weightRuns.T2?.stage==='complete'&&Number.isFinite(p?.delta)&&Number.isFinite(p?.low)&&p.delta>0&&p.low>0;
}
const latestWeight=()=>weightRuns.T3&&canRunT3()?'T3':weightRuns.T2?'T2':'T';
const selectedWeight=()=>weightRuns[weightChoice]&&(weightChoice!=='T3'||canRunT3())?weightChoice:latestWeight();
function weightComparisons(arm){
 const labels={T:'相对 0.005',S:'相对 0.0005',J:'相对动量教师',G:'相对重建对照',EMA:'相对初始 EMA'};
 return [...weightRefs[arm],'EMA'].map((ref,i)=>[i?arm+ref:arm,arm+' − '+(ref==='EMA'?'原版':ref),i?labels[ref]:arm==='T'?'辅助权重提高十倍':'辅助权重加倍']);
}
el('weightTabs').onclick=e=>{
 const value=e.target.closest('button')?.dataset.val;
 if(!value||!weightRuns[value])return;
 weightChoice=value===latestWeight()?'':value;
 renderTStudy();renderSamples();setExport();
};
const sComparisons=[
 ['S','S − J','更换教师与预测头'],
 ['SG','S − G','相对重建损失对照'],
 ['SEMA','S − 原版','相对初始 EMA']
];
const jComparisons=[
 ['R','R − G','增加随机遮挡特征预测'],
 ['JR','J − R','改用 MEDA 选区'],
 ['J','J − G','两项合计']
];
const jMetrics={
 share:['_share','选区亮度平方误差占比 (%)','逐裁剪计算选区误差占总亮度平方误差的比例，再按记录区间取平均。虚线为 25% 面积参考。'],
 aux:['_aux','特征损失','只计算遮挡区特征预测的余弦距离。此处为原始值，训练时再乘 0.0005。'],
 rgb:['','RGB L1','完整低清图重建的像素误差，覆盖全部像素。'],
 fft:['_fft','0.05 × FFTLoss','频域损失已经乘以训练系数 0.05。']
};
function renderMaskPlot(prefix,metric,rows,series){
 const [suffix,label,description]=jMetrics[metric],share=metric==='share';
 const note=prefix==='t'&&metric==='aux'?'特征损失显示乘权重前的值。两条曲线仅比较相同训练区间，图例标明各自的训练权重。':prefix==='s'&&metric==='aux'?'S 的遮挡区特征损失尚未乘以 0.0005。两个教师的特征空间不同，此图只展示 S。':description;
 const lines=series.map(([a,name,color])=>({
  name:a+' · '+name,color,points:rows.filter(r=>Number.isFinite(r[a+suffix])).map(r=>{
   const y=r[a+suffix]*(share?100:1);
   return {x:r.step,y,raw:y};
  })
 }));
 const end=latest(rows)?.step,from=(rows.at(-2)?.step||0)+1;
 const interval=end==null?'等待首批记录':(from===end?fmt(end):fmt(from)+'–'+fmt(end))+' 步均值';
 html(prefix+'Legend','<span>'+interval+'</span>'+lines.map(l=>{
  const p=latest(l.points);
  return '<span><span class="key" style="color:'+l.color+'"></span>'+l.name+' <b>'+dec(p?.x===end?p?.y:null,share?2:6)+(share&&p?'%':'')+'</b></span>';
 }).join(''));
 if(share&&rows.length)lines.unshift({name:'窗口面积',color:'var(--weak)',dashed:true,points:rows.map(r=>({x:r.step,y:25,raw:25}))});
 txt(prefix+'PlotNote',note);
 el(prefix+'Plot').setAttribute('aria-label',label+'。'+note);
 plot(prefix+'Plot','loss',lines,{label,digits:share?2:7,pad:share?1:0.000001});
}
function renderJPlot(){
 if(page!=='jepa'||!fineJ)return;
 renderMaskPlot('j',jMetric,fineJ.loss,[['R','随机窗口','var(--violet)'],['J','MEDA 窗口','var(--mint)']]);
}
function renderTPlot(){
 if(page!=='jepa'||!fineT)return;
 const arm=selectedWeight(),ref=weightRefs[arm][0],source=ref==='S'?fineS:weightRuns[ref];
 const rows=weightRuns[arm].loss.map(row=>({...row}));
 const series=[[arm,weights[arm],'var(--mint)']];
 if(source?.loss.length){
  const refs=new Map(source.loss.map((row,i)=>[row.step,{row,start:source.loss[i-1]?.step||0}]));
  rows.forEach((row,i)=>{
   const prev=refs.get(row.step);
   if(prev&&prev.start===(rows[i-1]?.step||0)){
    for(const suffix of ['','_fft','_share','_aux'])row[ref+suffix]=prev.row[ref+suffix];
   }
  });
  series.unshift([ref,weights[ref],'var(--violet)']);
 }
 renderMaskPlot('t',tMetric,rows,series);
}
segmented('tMetric',tMetric,v=>{tMetric=v;renderTPlot();});
const tObserver=new ResizeObserver(renderTPlot);
tObserver.observe(el('tPlot'));
el('tToggle').onclick=()=>{
 const archive=el('sStudy');
 archive.hidden=!archive.hidden;
 el('tToggle').setAttribute('aria-expanded',!archive.hidden);
 if(!archive.hidden)renderSPlot();
};
function renderSPlot(){
 if(page!=='jepa'||!fineS)return;
 const series=[['S','SST-XL+ 教师','var(--mint)']];
 const rows=fineS.loss.map(row=>({...row}));
 if(sMetric!=='aux'&&fineJ?.loss.length){
  // Training logs contain means over intervals. Both ends must match to compare.
  const refs=new Map(fineJ.loss.map((row,i)=>[row.step,{row,start:fineJ.loss[i-1]?.step||0}]));
  rows.forEach((row,i)=>{
   const ref=refs.get(row.step);
   if(ref&&ref.start===(rows[i-1]?.step||0)){
    row.J=ref.row.J;row.J_fft=ref.row.J_fft;row.J_share=ref.row.J_share;
   }
  });
  series.unshift(['J','动量教师','var(--violet)']);
 }
 renderMaskPlot('s',sMetric,rows,series);
}
segmented('jMetric',jMetric,v=>{jMetric=v;renderJPlot();});
segmented('sMetric',sMetric,v=>{sMetric=v;renderSPlot();});
const sObserver=new ResizeObserver(renderSPlot);
sObserver.observe(el('sPlot'));
const jObserver=new ResizeObserver(renderJPlot);
jObserver.observe(el('jPlot'));
el('sToggle').onclick=()=>{
 const archive=el('jStudy');
 archive.hidden=!archive.hidden;
 el('sToggle').setAttribute('aria-expanded',!archive.hidden);
 if(!archive.hidden)renderJPlot();
};
el('jToggle').onclick=()=>{
 const archive=el('jArchive');
 archive.hidden=!archive.hidden;
 el('jToggle').setAttribute('aria-expanded',!archive.hidden);
 if(!archive.hidden)renderFinePlot();
};
let jAnalysis=null;
function renderJEvidence(current){
 const a=jAnalysis;
 const show=!!(a&&fineJ.stage==='complete'&&a.step===current?.step&&fineJ.updated===a.updated&&
  a.positions?.validation&&a.regions?.window&&a.context?.J?.meda&&a.gradient?.[500]?.J&&a.timing&&
  ['J','R','JR'].every(k=>Math.abs(current[k]?.delta-a.deltas?.[k])<1e-9));
 el('jExtra').hidden=!show;
 if(!show)return;
 const pct=v=>dec(v*100,2)+'%',d=v=>(v>0?'+':'')+dec(v,6),ci=v=>'['+d(v.low)+', '+d(v.high)+']';
 const p=a.positions.validation,u=a.positions.train,s=a.regions.window,c=a.context.J.meda,t=a.timing;
 const small=current.JR.low>0&&current.J.low<=0&&current.J.high>=0;
 txt('jDecision',small?'J 比随机遮挡 R 略高，但还无法确认比只用重建损失的 G 更好。平均 PSNR 仍以原版 EMA 最高。':'以下为固定选区、上下文和梯度的独立复测结果。');
 html('jShareBars',[['均匀随机',p.uniform],['跨图调换位置',p.shuffled],['MEDA 选区',p.matched]].map(([name,v])=>
  '<div><span>'+name+'</span><div class="track"><div style="width:'+pct(v)+'"></div></div><strong>'+pct(v)+'</strong></div>').join(''));
 txt('jBias','每次遮挡 25% 面积。保持位置分布，按其余 99 张图的坐标重新选区，平均误差覆盖率降低 '+dec(100*p.delta,2)+' 个百分点。');
 txt('jLocal','原版 EMA 在 '+fmt(a.regions.tiles)+' 个区块中各选一个连续窗口。区域内 J − R 为 '+d(s['J-R'].mean)+' dB，J − G 为 '+d(s['J-G'].mean)+' dB，后者的 95% 区间为 '+ci(s['J-G'])+' dB。');
 txt('jContext','另测中心裁剪，保持遮挡位置和目标不变，J 在 '+c.wins+' / 100 张图上用原图上下文预测得更准。这项检验衡量特征预测能力。');
 txt('jPosition','在 '+fmt(u.n)+' 个训练裁剪上，J 有 '+pct(u.guided.edge)+' 的窗口贴边，随机窗口为 '+pct(u.random.edge)+'。对同一份 J 输出，二者平均覆盖 '+pct(u.guided.share)+' 和 '+pct(u.random.share)+' 的亮度平方误差。');
 txt('jGrad','重放前 20 批训练裁剪。J 的加权辅助梯度与重建梯度范数比中位数从起点的 '+pct(a.gradient[0].J.ratio)+' 降至末轮的 '+pct(a.gradient[500].J.ratio)+'。');
 txt('jTiming','RTX 3090 每步训练中位数　G '+dec(t.G,2)+' ms　·　R '+dec(t.R,2)+' ms　·　J '+dec(t.J,2)+' ms。推理均为 309,213 个参数。');
}
function renderStudyHeader(prefix,run,failed,current,comparisons,brief,arm=prefix.toUpperCase()){ 
 const primary=run===(fineT||fineS||fineJ);
 const status=badge(...(failed?['paused','读取中断']:fineStages[run.stage]));
 const pct=run.steps?Math.max(0,Math.min(100,100*run.step/run.steps)):0;
 const count=fmt(run.step)+' / '+fmt(run.steps)+' 步';
 if(primary)for(const link of $$('.fineLink[href="#jepa"]')){
  link.innerHTML='<b>'+icon('activity')+' CUST 微调 · '+arm+'</b>'+status+'<span>'+count+'</span>'+
   '<div class="track"><div style="width:'+pct+'%"></div></div><span class="fineBrief">'+brief+
   '</span><strong>查看详情 '+icon('right')+'</strong>';
 }
 if(page!=='jepa')return;
 if(primary)html('state',status);
 if(prefix==='t'&&arm!==selectedWeight())return;
 txt(prefix+'Count',count+' · '+dec(pct,1)+'%');
 txt(prefix+'Time',run.updated?'更新于 '+clock(run.updated):'');
 el(prefix+'Bar').style.width=pct+'%';
 el(prefix+'Bar').parentElement.setAttribute('aria-valuenow',pct.toFixed(1));
 txt(prefix+'Meta',(prefix==='j'?'R / J 同步训练':arm+' · DIV2K 微调')+'　·　耗时 '+duration(run.elapsed_sec)+'　·　每批 '+fmt(run.batch)+' 块　·　验证集 '+fmt(run.n_valid)+' 张');
 txt(prefix+'Note',failed?'本次读取中断，保留最近一次记录。':run.note||'');
 txt(prefix+'Step',current?'第 '+fmt(current.step)+' 步'+(current.step?'':' · 微调前'):'等待验证');
 txt(prefix+'Absolute',current?arm+'　'+dec(current[arm].psnr,6)+' dB　·　SSIM '+dec(current[arm].ssim,7):'');
 html(prefix+'Pairs',comparisons.map(([key,title,desc])=>{
  const v=current?.[key];
  const paired=current?.step>0&&[v?.low,v?.high,v?.wins].every(Number.isFinite);
  return '<div><b>'+title+'</b> · '+desc+'<strong>'+diff(v?.delta,6)+' dB</strong>'+
   (paired?'<div>95% 区间 ['+dec(v.low,6)+', '+dec(v.high,6)+']</div><div>胜 '+fmt(v.wins)+' / '+fmt(run.n_valid)+' 张</div>':
    '<div>等待微调后配对结果</div>')+'</div>';
 }).join(''));
}
let sAnalysis=null;
function renderSEvidence(current){
 const a=sAnalysis;
 const test=a?.test,all=test?.paired?.filter(v=>v.dataset==='all_328'&&v.metric==='psnr');
 const sj=all?.find(v=>v.delta==='S-J'),se=all?.find(v=>v.delta==='S-EMA');
 const show=!!(sj&&se&&test.audit?.passed&&test.n===328&&test.step===a.step&&fineS.stage==='complete'&&
  fineS.updated===a.updated&&current?.step===a.step&&a.context?.meda&&a.regions?.window?.['S-J']&&
  a.gradient?.[500]&&a.ratios?.[500]?.J&&a.timing&&a.changes?.pairs?.['S-J']&&
  ['S','SG','SEMA'].every(k=>Math.abs(current[k]?.delta-a.paired?.[k])<1e-9));
 el('sExtra').hidden=!show;
 if(!show)return;
 const d=v=>(v>0?'+':'')+dec(v,6),ci=(l,h)=>'['+d(l)+', '+d(h)+']',pct=v=>dec(100*v,3)+'%';
 const w=a.regions.window['S-J'],c=a.context,t=a.timing,g=a.gradient[500];
 const uncertain=[sj,se].every(r=>r.lo<=0&&r.hi>=0);
 txt('sDecision',uncertain?'这次更换教师和预测头后，S 相对 J 和原版 EMA 均未显示稳定的 PSNR 提升。':'以下为固定 500 步学生权重的配对结果。');
 txt('sExternal','逐图平均 '+d(sj.mean)+' dB，95% 配对区间 '+ci(sj.lo,sj.hi)+' dB。S 在 '+sj.wins+' 张上更高、'+sj.losses+' 张上更低。相对原版 EMA 为 '+d(se.mean)+' dB。');
 txt('sLocal','用原版 EMA 选择窗口，在同一批区域比较。S − J 为 '+d(w.mean)+' dB，95% 配对区间 '+ci(w.low,w.high)+' dB，胜 '+w.wins+' / '+a.regions.n+' 张。');
 txt('sContext','在 100 张验证图的中心裁剪上，完整 SST-XL+ 比原版 EMA 高 '+dec(c.crop_psnr.teacher-c.crop_psnr.EMA,3)+' dB。固定 MEDA 遮挡位置和预测目标，S 在 '+c.meda.wins+' 张上用原图上下文预测特征的误差更小。');
 txt('sGrad','回放前 20 批训练数据，第 500 步的加权辅助梯度与重建梯度范数比中位数为 S '+pct(g.ratio)+'、J '+pct(a.ratios[500].J.ratio)+'。两路学生相对起点的参数更新方向余弦为 '+dec(a.changes.pairs['S-J'].update_cosine,4)+'。');
 txt('sTiming','RTX 3090 训练单步中位耗时为 S '+dec(t.S,1)+' ms、J '+dec(t.J,1)+' ms，S 约为 J 的 '+dec(t.S/t.J,2)+' 倍。测试时都只运行学生。区间仅反映图像抽样波动，本次各用一个训练种子。');
}
function renderTEvidence(current,arm,ref,run,comparisons){
 const a=weightReports[arm],test=a?.test,pair=arm+'-'+ref;
 const [ts,tj,te]=[pair,arm+'-J',arm+'-EMA'].map(key=>
  test?.paired?.find(v=>v.dataset==='all_328'&&v.metric==='psnr'&&v.delta===key));
 const w=a?.regions?.window?.[pair],c=a?.context,g=a?.gradient?.[500],s=a?.ratios?.[500];
 const timing=a?.timing,cos=a?.changes?.pairs?.[pair]?.update_cosine;
 const ready=ts&&tj&&te&&test.audit?.passed&&test.n===328&&test.step===500&&a.step===500&&
  current?.step===500&&run.stage==='complete'&&run.updated===a.updated&&
  comparisons.every(([k])=>Math.abs(current[k]?.delta-a.paired?.[k])<1e-9)&&
  [w?.mean,c?.meda?.wins,c?.crop_psnr?.teacher,c?.crop_psnr?.EMA,g?.ratio,s?.ratio,timing?.[arm],timing?.[ref],cos].every(Number.isFinite);
 el('tExtra').hidden=!ready;
 if(!ready)return;
 const d=v=>(v>0?'+':'')+dec(v,6),ci=(l,h)=>'['+d(l)+', '+d(h)+']',pct=v=>dec(100*v,3)+'%';
 const contrast=arm+' − '+ref;
 const effect=ts.lo>0?' 的 95% 配对区间完全高于零。':ts.hi<0?' 的 95% 配对区间完全低于零。':' 的 95% 配对区间包含零，尚不能确认提高权重有稳定收益。';
 const feature=a.transfer?.meda;
 const prediction=feature?'在 DIV2K 的 100 张中心裁剪中，'+arm+' 有 '+feature.reduced+' 张的 MEDA 遮挡特征预测误差低于 '+ref+'。':'';
 txt('tExternalLabel','整图测试 · '+contrast);
 el('tReport').href='/samples/'+arm.toLowerCase()+'_analysis.json';
 el('tReport').download=arm+'-analysis.json';
 txt('tDecision',prediction+'五套整图测试中，'+contrast+effect);
 txt('tExternal','328 张逐图等权，平均 '+d(ts.mean)+' dB，95% 配对区间 '+ci(ts.lo,ts.hi)+' dB。'+arm+' 在 '+ts.wins+' 张上更高、'+ts.losses+' 张上更低。相对 J 为 '+d(tj.mean)+' dB，相对原版 EMA 为 '+d(te.mean)+' dB。');
 txt('tLocal','用原版 EMA 选定相同窗口，'+contrast+' 为 '+d(w.mean)+' dB，95% 配对区间 '+ci(w.low,w.high)+' dB，胜 '+w.wins+' / '+a.regions.n+' 张。');
 txt('tContext','100 张验证图的中心裁剪上，完整 SST-XL+ 与原版 EMA 的 PSNR 差为 '+d(c.crop_psnr.teacher-c.crop_psnr.EMA)+' dB。固定 MEDA 遮挡和预测目标，'+arm+' 在 '+c.meda.wins+' 张上使用原图上下文的特征误差低于交换上下文。');
 txt('tGrad','回放前 20 批训练数据，第 500 步加权辅助梯度与重建梯度的范数比中位数为 '+arm+' '+pct(g.ratio)+'、'+ref+' '+pct(s.ratio)+'。相对起点，两组参数更新方向的余弦为 '+dec(cos,4)+'。');
 txt('tTiming','RTX 3090 训练单步中位耗时为 '+arm+' '+dec(timing[arm],1)+' ms、'+ref+' '+dec(timing[ref],1)+' ms。推理只使用学生。每组一个训练种子，配对区间仅反映图像抽样波动。');
}
function renderTStudy(){
 const active=selectedWeight(),newest=latestWeight();
 for(const arm of new Set([newest,active])){
  const run=weightRuns[arm],refs=weightRefs[arm],ref=refs[0],comparisons=weightComparisons(arm);
  const rows=run.valid.filter(r=>[arm,...refs].every(k=>Number.isFinite(r[k]?.psnr)));
  const current=latest(rows);
  const brief=current?.step>0?'验证 '+fmt(current.step)+' 步 · '+arm+' − '+ref+' '+diff(current[arm].delta,6)+' · '+arm+' − 原版 '+diff(current[arm+'EMA']?.delta,6)+' dB':'辅助权重 '+weights[arm]+' · 等待微调后验证';
  renderStudyHeader('t',run,weightErrors[arm],current,comparisons,brief,arm);
  if(page!=='jepa'||arm!==active)continue;
  el('tStudy').hidden=false;
  el('tArchiveHeader').hidden=!fineS;
  for(const button of $$('#weightTabs button')){
   const key=button.dataset.val;
   button.hidden=!weightRuns[key];
   button.classList.toggle('on',arm===key);
   button.setAttribute('aria-pressed',arm===key);
  }
  const gate=t2Result(),decided=weightRuns.T2?.stage==='complete'&&Number.isFinite(gate?.delta)&&Number.isFinite(gate?.low);
  el('weightGate').hidden=!weightRuns.T2||arm==='T';
  el('weightGate').classList.toggle('passed',canRunT3());
  txt('gateStatus',!decided?'T3 · 等待第 500 步验证':canRunT3()?'T3 · 已满足启动条件':'T3 · 未满足条件，不启动');
  const signed=v=>(v>0?'+':'')+dec(v,8);
  txt('gateDetail','仅当 DIV2K 第 500 步 T2 − T 的 Y-PSNR 均值与 95% 配对区间下限都大于 0，才启动 T3（0.02）。'+
   (decided?'实测均值 '+signed(gate.delta)+' dB，下限 '+signed(gate.low)+' dB。':''));
  txt('tTitle',arm+' · 权重 '+weights[ref]+' → '+weights[arm]);
  txt('weightPlotTitle',arm+' 与 '+ref+' · 训练诊断');
  txt('weightExplain',arm+' 只把 '+ref+' 的 JEPA 特征损失权重从 '+weights[ref]+' 提高到 '+weights[arm]+'。两组均使用冻结的 SST-XL+ ×4 教师、224 维预测头和相同的 2,000 个 MEDA 窗口。推理只用 CUST-Small 学生。');
  txt('weightFormula',arm+' 的训练损失为 RGB L1 + 0.05 × FFTLoss + '+weights[arm]+' × JEPA 特征损失。两组都以完整低清图生成教师特征。误差占比仅用于检查遮挡区域。');
  txt('tBase',current?'同一步　'+refs.map(r=>r+' '+dec(current[r].psnr,6)+' dB').join('　·　'):'等待初始验证结果');
  const labels=['步数',arm+' · PSNR',...comparisons.map(v=>v[1]),...refs.map(k=>k+' · PSNR'),...[arm,...refs].map(k=>k+' · SSIM')];
  const header='<tr><th>'+labels.join('</th><th>')+'</th></tr>';
  if($('#tScores thead').innerHTML!==header)$('#tScores thead').innerHTML=header;
  const cells=[...rows].reverse().map(r=>{
   const values=[fmt(r.step),dec(r[arm].psnr,6),...comparisons.map(([k])=>diff(r[k]?.delta,6)),
    ...refs.map(k=>dec(r[k].psnr,6)),...[arm,...refs].map(k=>dec(r[k].ssim,7))];
   return '<tr><td>'+values.join('</td><td>')+'</td></tr>';
  });
  updateBody('tScores',cells.join('')||'<tr><td colspan="'+labels.length+'">等待首次验证</td></tr>');
  renderTEvidence(current,arm,ref,run,comparisons);
  renderTPlot();
 }
}
function renderSStudy(){
 const run=fineS;
 const rows=run.valid.filter(r=>['G','J','S'].every(a=>Number.isFinite(r[a]?.psnr)));
 const current=latest(rows),base=rows.find(r=>r.step===0)?.G;
 const brief=current?.step>0?'验证 '+fmt(current.step)+' 步 · S − J '+diff(current.S.delta,6)+' · S − 原版 '+diff(current.SEMA?.delta,6)+' dB':'SST-XL+ 教师 · 等待微调后验证';
 renderStudyHeader('s',run,sFailed,current,sComparisons,brief);
 if(page!=='jepa')return;
 el('sStudy').hidden=!!fineT&&el('tToggle').getAttribute('aria-expanded')==='false';
 renderSEvidence(current);
 el('sArchiveHeader').hidden=!fineJ;
 txt('sBase',base?'原版 EMA '+dec(base.psnr,6)+' dB　·　同一步 J '+dec(current.J.psnr,6)+' dB　·　G '+dec(current.G.psnr,6)+' dB':'等待初始验证结果');
 const cells=[...rows].reverse().map(r=>{
  const values=[fmt(r.step),dec(r.S.psnr,6),...sComparisons.map(([key])=>diff(r[key]?.delta,6)),
   dec(r.J.psnr,6),dec(r.G.psnr,6),...['S','J','G'].map(a=>dec(r[a].ssim,7))];
  return '<tr><td>'+values.join('</td><td>')+'</td></tr>';
 });
 updateBody('sScores',cells.join('')||'<tr><td colspan="10">等待首次验证</td></tr>');
 renderSPlot();
}
function renderJStudy(){
 const run=fineJ;
 const rows=run.valid.filter(r=>['G','R','J'].every(a=>Number.isFinite(r[a]?.psnr)));
 const current=latest(rows),base=rows.find(r=>r.step===0)?.G;
 const brief=current?.step>0?'验证 '+fmt(current.step)+' 步 · J − R '+diff(current.JR?.delta,6)+' · J − G '+diff(current.J.delta,6)+' dB':'等待 R、J 微调后验证';
 renderStudyHeader('j',run,jFailed,current,jComparisons,brief);
 if(page!=='jepa')return;
 el('jStudy').hidden=!!fineS&&el('sToggle').getAttribute('aria-expanded')==='false';
 el('jArchiveHeader').hidden=false;
 el('ghDownload').hidden=!fineGH;
 renderJEvidence(current);
 html('jBase',base?'相对原版 EMA（'+dec(base.psnr,6)+' dB）　'+['G','R','J'].map(a=>a+' '+diff(subtract(current[a].psnr,base.psnr),6)+' dB').join('　·　'):'等待第 0 步原版分数');
 const cells=[...rows].reverse().map(r=>{
  const values=[fmt(r.step),dec(r.J.psnr,6),diff(subtract(r.J.psnr,base?.psnr),6),
   ...jComparisons.map(([key])=>diff(r[key]?.delta,6)),dec(r.G.psnr,6),dec(r.R.psnr,6),...['J','R','G'].map(a=>dec(r[a].ssim,7))];
  return '<tr><td>'+values.join('</td><td>')+'</td></tr>';
 });
 updateBody('jScores',cells.join('')||'<tr><td colspan="11">等待首次验证</td></tr>');
 renderJPlot();
}
function renderGHFindings(row){
 const a=ghAnalysis;
 const ready=!!(a&&fineGH?.stage==='complete'&&a.updated===fineGH.updated&&a.step===row?.step&&
   a.regions?.top?.['H-G']&&a.gradient&&a.timing&&a.pairs?.['G-A']&&a.pairs?.['H-G']&&
   Math.abs(row.G.psnr-row.A.psnr-a.pairs['G-A'].mean)<1e-8&&Math.abs(row.H.psnr-row.G.psnr-a.pairs['H-G'].mean)<1e-8);
 for(const id of ['ghFindings','ciGA','ciHG'])el(id).hidden=!ready;
 if(!ready)return;
 const signed=v=>(v>0?'+':'')+dec(v,6);
 const ci=d=>'['+signed(d.low)+', '+signed(d.high)+']';
 for(const key of ['G-A','H-G']){
  const d=a.pairs[key];
  txt('ci'+key.replace('-',''),'PSNR 差的 95% 区间 '+ci(d)+' dB　·　胜 '+d.wins+' / '+a.n+' 张');
 }
 const reg=a.regions, ga=reg.top['G-A'],hg=reg.top['H-G'],g=a.gradient,t=a.timing;
 const interpretation=a.pairs['G-A'].low>0&&a.pairs['H-G'].low<=0&&a.pairs['H-G'].high>=0&&
   a.pairs['G-EMA']?.mean<0&&a.pairs['H-EMA']?.mean<0;
 txt('ghConclusion',interpretation?'频域损失减小了微调后的 PSNR 回落，MEDA 加权未显示额外 PSNR 收益。按平均 PSNR 仍保留原版 EMA。':'以上区间按验证图配对计算，未覆盖不同训练种子的波动。');
 txt('ghFixed','由原版 EMA 固定每张图得分最高的 20% 区域，覆盖其 '+dec(100*reg.error_share,2)+'% 的有效块亮度平方误差。这些区域内 G − A 为 '+signed(ga.mean)+' dB，H − G 为 '+signed(hg.mean)+' dB，后者的 95% 区间为 '+ci(hg)+' dB。');
 txt('ghProbe','固定初始权重，在前 '+a.batches+' 批训练裁剪上，频域项与 RGB 项的梯度范数比中位数为 '+dec(g.fft_over_rgb,2)+'。G、H 总梯度的余弦相似度中位数为 '+dec(g.cos_g_h,5)+'。');
 txt('ghCost','RTX 3090 训练每步中位数　G '+dec(t.G,2)+' ms　·　H '+dec(t.H,2)+' ms　·　推理均为 309,213 个参数。区间按 100 张图配对重复抽样 20,000 次，未计入训练种子差异。');
}
function combineFine(key){
 const rows=new Map();
 for(const run of [fine,fineEF,fineGH]){
  for(const r of run?.[key]||[])rows.set(r.step,{...rows.get(r.step),...r});
 }
 return [...rows.values()].sort((a,b)=>a.step-b.step);
}
const hiddenArms=new Set();
const fineStart=()=>fineRows.valid.find(v=>v.step===0);
const fineLabel=a=>'<span class="key" style="color:'+armColor[a]+'"></span>'+a+' · '+armLabels[a];
const subtract=(x,y)=>Number.isFinite(x)&&Number.isFinite(y)?x-y:null;
function fineValue(row,a,key,basis){
 const current=row[a]?.[key];
 if(basis==='chain')return subtract(current,row[previousArm[a]]?.[key]);
 if(basis==='control'){
  if(key==='psnr'&&Number.isFinite(row[a]?.delta))return row[a].delta;
  return subtract(current,row.A?.[key]);
 }
 return basis==='initial'?subtract(current,fineStart()?.[a]?.[key]):current;
}
function renderFinePlot(){
 if(page!=='jepa')return;
 const key=fineMetric, training=!['psnr','ssim'].includes(key);
 const mode=training?'value':fineBasis, rows=training?fineRows.loss:fineRows.valid;
 const metricLabel={psnr:'Y-PSNR (dB)',ssim:'Y-SSIM',loss:'未加权 RGB L1',aux:'特征损失',fft:'0.05 × FFTLoss',weighted:'H 加权 L1'}[key];
 const basisLabel={value:'原始值',control:'相对同一步 A 组',initial:'相对本组第 0 步',chain:'逐项变化'}[mode];
 el('fineBasis').hidden=training;
 txt('fineTitle',training?'训练损失':'验证曲线');
 const allowed={aux:'BCDEF',fft:'GH',weighted:'H'}[key];
 const displayed=activeArms().filter(a=>mode==='chain'?previousArm[a]:!allowed||allowed.includes(a));
 for(const b of $$('#fineLegend button')){
  b.hidden=!displayed.includes(b.dataset.arm);
  b.setAttribute('aria-pressed',!hiddenArms.has(b.dataset.arm));
 }
 const lines=displayed.filter(a=>!hiddenArms.has(a)).map(a=>({
  name:mode==='chain'?a+' − '+previousArm[a]:a+' 组',color:armColor[a],dashed:a==='A',
  points:rows.map(row=>{
   const y=training?row[a+(key==='weighted'?'_weighted':key==='loss'?'':'_aux')]:fineValue(row,a,key,mode);
   return {x:row.step,y,raw:y};
  }).filter(p=>Number.isFinite(p.y))
 }));
 const caption=key==='aux'?'B–F 的特征损失，各组目标不同，仅比较自身走势。':
  key==='fft'?'G 和 H 的频域损失已乘以 0.05，直接展示训练记录。':
  key==='weighted'?'H 组实际使用的加权像素 L1。每张图的权重均值为 1，权重不参与反向传播。':
  key==='loss'?'各组未加权的 RGB L1 记录值，横轴为各自的微调步数。':
  mode==='chain'?metricLabel+' · '+(fineGH?'G − A 对应频域损失，H − G 对应 MEDA 块加权。':'')+(fineEF?'E − D 对应可见区监督，F − E 对应高清输入。':'')+'只比较同一步的完整记录。':
  metricLabel+' · '+basisLabel+'。'+(mode==='control'?'A 组虚线为零，正值表示优于同一步纯像素训练。':mode==='initial'?'正值表示较微调前有所提升。':'A 组虚线为纯像素对照。');
 txt('fineLegendNote',caption);el('finePlot').setAttribute('aria-label',caption);
 plot('finePlot',training?'loss':key,lines,{relative:mode!=='value',label:metricLabel+(training?'':' · '+basisLabel),
  digits:key==='psnr'?6:7,pad:key==='psnr' ? .00001 : .000001});
}
el('fineLegend').innerHTML=arms.map(a=>'<button data-arm="'+a+'">'+fineLabel(a)+'</button>').join('');
el('fineLegend').onclick=e=>{
 const a=e.target.closest('button')?.dataset.arm;if(!a)return;
 if(hiddenArms.has(a))hiddenArms.delete(a);else hiddenArms.add(a);
 renderFinePlot();
};
segmented('fineBasis',fineBasis,v=>{fineBasis=v;renderFinePlot();});
segmented('fineMetric',fineMetric,v=>{fineMetric=v;renderFinePlot();});
function renderFine(){
 const run=fineGH||fineEF||fine, extra=!!(fineGH||fineEF), interrupted=fineGH?ghFailed:fineEF?efFailed:fineFailed;
 const badgeInfo=interrupted?['paused','读取中断']:fineStages[run?.stage]||['waiting','等待数据'];
 const status=badge(...badgeInfo), pct=run?.steps?Math.max(0,Math.min(100,100*run.step/run.steps)):0;
 const count=run?fmt(run.step)+' / '+fmt(run.steps)+' 步':'等待首份进度';
 const last=latest(fine?.valid), current=latest(run?.valid);
 const pair=fineEF&&fineRows.valid.findLast(row=>[row.D,row.E,row.F].every(v=>Number.isFinite(v?.psnr)));
 const gh=fineGH&&fineRows.valid.findLast(row=>[row.A,row.G,row.H].every(v=>Number.isFinite(v?.psnr)));
 renderGHFindings(gh);
 const brief=fineGH?(gh?.step>0?'验证 '+fmt(gh.step)+' 步 · G − A '+diff(fineValue(gh,'G','psnr','chain'),6)+' · H − G '+diff(fineValue(gh,'H','psnr','chain'),6)+' dB':'等待 G、H 微调后验证'):fineEF?(pair?.step>0?'验证 '+fmt(pair.step)+' 步 · E − D '+diff(fineValue(pair,'E','psnr','chain'),6)+' · F − E '+diff(fineValue(pair,'F','psnr','chain'),6)+' dB':'等待 E、F 微调后验证'):
  (last?.step>0?'验证 '+fmt(last.step)+' 步 · D 相对 A '+diff(fineValue(last,'D','psnr','control'),6)+' dB':'A–D 四组同步对照');
 if(fineT)renderTStudy();
 if(page==='benchmark'&&benchData?.models.some(m=>m.id==='T3'))renderBenchmark();
 if(fineS)renderSStudy();
 if(fineJ)renderJStudy();
 if(!fineT&&!fineS&&!fineJ)for(const link of $$('.fineLink[href="#jepa"]')){
  link.innerHTML='<b>'+icon('activity')+' CUST 微调'+(fineGH?' · G / H':fineEF?' · E / F':'')+'</b>'+status+'<span>'+count+'</span>'+
   '<div class="track"><div style="width:'+pct+'%"></div></div><span class="fineBrief">'+brief+
   '</span><strong>查看详情 '+icon('right')+'</strong>';
 }
 if(page!=='jepa')return;
 setExport();
 if(!fineT&&!fineS&&!fineJ)html('state',status);
 txt('fineRun',fineGH?'G / H 同步进度':fineEF?'E / F 同步进度':'A–D 同步进度');
 txt('fineCount',count+(run?.steps?' · '+dec(pct,1)+'%':''));
 el('fineBar').style.width=pct+'%';
 el('fineBar').parentElement.setAttribute('aria-valuenow',pct.toFixed(1));
 txt('fineTime',run?.updated?'更新于 '+clock(run.updated):'');
 txt('fineMeta',run?'耗时 '+duration(run.elapsed_sec)+'　·　每批 '+fmt(run.batch)+' 块　·　验证集 '+fmt(run.n_valid)+' 张　·　'+
    (current?'最近验证 '+fmt(current.step)+' 步':'等待首次验证'):'等待训练程序发布数据。');
 txt('fineNote',interrupted?'本次读取失败，保留最近一次记录。':run?.note||'');
 for(const id of ['fineChanges','fineChain','fineChangeCol'])el(id).hidden=!extra;
 for(const id of ['fineDesign','efGrid','fineChangeStep'])el(id).hidden=!fineEF;
 for(const id of ['ghChanges','ghDesign','fftMetric','weightedMetric'])el(id).hidden=!fineGH;
 el('efDownload').hidden=!(fineEF&&fineGH);
 txt('fineChain',fineGH?'逐项变化':'E−D / F−E');
 txt('fineChangeTitle',fineGH?'历史对照':'同一步的变化');
 const history=(v,failed)=>v?fmt(v.step)+' / '+fmt(v.steps)+' 步 · '+(failed?'读取中断，沿用历史记录':fineStages[v.stage][1]):'等待原始记录';
 txt('fineHistory','历史 A–D　'+history(fine,fineFailed)+(fineGH&&fineEF?'　 ·　 E / F　'+history(fineEF,efFailed):''));
 function pairedSummary(arms,row,target){
  txt(target,row?'共同验证 '+fmt(row.step)+' 步'+(row.step?'':' · 微调前'):'等待共同验证');
  for(const a of arms){
   const value=k=>row&&fineValue(row,a,k,'chain');
   html('fine'+a+previousArm[a],'<strong>'+diff(value('psnr'),6)+' dB</strong><span>Δ SSIM '+diff(value('ssim'),7)+'</span>');
  }
 }
 if(fineEF)pairedSummary('EF',pair,'fineChangeStep');
 if(fineGH){
  pairedSummary('GH',gh,'ghChangeStep');
  const r=latest(fineGH.loss);
  html('ghInitial','相对初始 EMA　'+['G','H'].map(a=>a+' '+diff(gh&&fineValue(gh,a,'psnr','initial'),6)+' dB').join('　·　'));
  const from=r?(fineGH.loss.at(-2)?.step||0)+1:0;
  txt('ghLoss',r?'第 '+(from===r.step?'':fmt(from)+'–')+fmt(r.step)+' 步均值　0.05 × FFTLoss　G '+dec(r.G_aux,7)+'　H '+dec(r.H_aux,7)+'　·　H 加权 L1 '+dec(r.H_weighted,7):'等待训练损失');
 }
 const probe=latest(fine?.probes||[]);
 const ready=fine?.stage==='complete'&&probe?.step===last?.step&&last?.step>0&&last?.D;
 el('fineVerdict').hidden=!ready;
 if(ready){
  const overlaps=last.D.low<=0&&last.D.high>=0;
  txt('fineVerdict','A–D · '+fmt(last.step)+' 步结论　D 组用匹配上下文预测特征时有 '+probe.wins+' / 100 张图的误差更低。整图超分的 D − A 为 '+
   dec(last.D.delta,6)+' dB，95% 逐图配对区间'+(overlaps?'包含零，尚未观察到明确增益。':'未包含零。')+
   '微调前的 PSNR 为 '+dec(fineStart()?.A?.psnr,5)+' dB。');
 }
 const checkpoint=r=>r?fmt(r.step)+' 步':'等待验证';
 txt('fineLatest','A–D '+checkpoint(last)+(fineEF?' · E / F '+checkpoint(latest(fineEF.valid)):'')+(fineGH?' · G / H '+checkpoint(current):''));
 const groups=activeArms();
 el('fineCards').classList.toggle('extended',!!fineEF&&!fineGH);
 el('fineCards').classList.toggle('gh',!!fineGH);
 html('fineCards',groups.map(a=>{
  const row=fineRows.valid.findLast(v=>Number.isFinite(v[a]?.psnr));
  const recent=fineRows.loss.findLast(v=>Number.isFinite(v[a]));
  return '<article class="panel"><b>'+fineLabel(a)+'</b>'+(extra?'<small>验证 · '+checkpoint(row)+'</small>':'')+
   '<strong>'+dec(row?.[a].psnr,6)+' <small>dB</small></strong>'+
   '<div>'+(a==='A'?'同一步对照':'相对 A '+diff(row&&fineValue(row,a,'psnr','control'),6))+'</div>'+
   '<div>相对初始 '+diff(row&&fineValue(row,a,'psnr','initial'),6)+'</div>'+
   '<div>RGB L1 '+dec(recent?.[a],6)+(extra&&recent?'<small> · '+fmt(recent.step)+' 步</small>':'')+'</div></article>';
 }).join(''));
 const entries=[...fineRows.valid].reverse().flatMap(row=>groups.filter(a=>Number.isFinite(row[a]?.psnr)).map(a=>{
  const v=row[a],direct=row.step>0&&a!=='A', ref=previousArm[a], source='GH'.includes(a)?fineGH:ref?fineEF:fine;
  const ci=direct&&Number.isFinite(v.low)&&Number.isFinite(v.high)?'['+dec(v.low,6)+', '+dec(v.high,6)+']':'—';
  const wins=direct&&Number.isFinite(v.wins)?fmt(v.wins)+' / '+fmt(source?.n_valid):'—';
  const chain=ref&&row[ref]?a+' − '+ref+' '+diff(fineValue(row,a,'psnr','chain'),6):'—';
  return '<tr'+(a==='A'?' class="active"':'')+'><td>'+fmt(row.step)+' · <b style="color:'+armColor[a]+'">'+a+'</b></td><td>'+dec(v.psnr,6)+
   '</td><td>'+(a==='A'?'对照':diff(fineValue(row,a,'psnr','control'),6))+'</td>'+(extra?'<td>'+chain+'</td>':'')+
   '<td>'+diff(fineValue(row,a,'psnr','initial'),6)+'</td><td>'+ci+'</td><td>'+wins+'</td><td>'+dec(v.ssim,7)+
   '</td><td>'+(a==='A'?'对照':diff(fineValue(row,a,'ssim','control'),7))+'</td><td>'+diff(fineValue(row,a,'ssim','initial'),7)+'</td></tr>';
 }));
 updateBody('fineTable',entries.join('')||'<tr><td colspan="'+(extra?10:9)+'">等待第 0 步验证结果</td></tr>');
 if(fine?.probes?.length){
  el('contextPanel').hidden=false;
  updateBody('contextStats',[...fine.probes].reverse().map(r=>'<tr><td>'+fmt(r.step)+' 步</td><td>'+dec(r.matched,5)+'</td><td>'+dec(r.swapped,5)+'</td><td>'+diff(r.swapped-r.matched,5)+'</td><td>'+r.wins+' / 100</td></tr>').join(''));
 }
 renderFinePlot();
}
async function readFineSnapshot(file){
 const r=await fetch('/samples/'+file+'.json',{cache:'no-store',signal:AbortSignal.timeout(5000)});
 if(!r.ok)throw new Error('Missing snapshot');
 const v=await r.json();
 if(!Object.hasOwn(fineStages,v.stage)||!Number.isFinite(v.step)||!Number.isFinite(v.steps))throw new Error('Invalid progress');
 for(const k of ['valid','loss'])v[k]=(Array.isArray(v[k])?v[k]:[]).filter(row=>Number.isFinite(row?.step)).sort((a,b)=>a.step-b.step);
 return v;
}
async function loadFine(){
 if(readingFine)return;
 readingFine=true;
 try{
  const [history,next,gh,j,s,t,t2]=await Promise.allSettled(['jepa','jepa_ef','jepa_gh','jepa_j','jepa_s','jepa_t','jepa_t2'].map(readFineSnapshot));
  const old=latestWeight();
  function accept(arm,result){
   weightErrors[arm]=result.status==='rejected';
   if(!weightErrors[arm])weightRuns[arm]=result.value;
  }
  accept('T',t);accept('T2',t2);
  if(canRunT3()){
   const [t3]=await Promise.allSettled([readFineSnapshot('jepa_t3')]);
   accept('T3',t3);
  }else delete weightRuns.T3;
  fineT=weightRuns[latestWeight()];
  if(old!==latestWeight()){
   weightChoice='';
   lastSampleCheck=0;
   renderSamples();
  }
  await Promise.allSettled(Object.entries(weightRuns).map(async ([arm,run])=>{
   const report=weightReports[arm];
   if(run.stage!=='complete'||(run.updated===report?.updated&&report?.transfer&&report?.test?.audit?.passed))return;
   const res=await fetch('/samples/'+arm.toLowerCase()+'_analysis.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
   if(res.ok)weightReports[arm]=await res.json();
  }));
  sFailed=!!fineS&&s.status==='rejected';
  if(s.status==='fulfilled')fineS=s.value;
  if(fineS?.stage==='complete'&&fineS.updated!==sAnalysis?.updated){
   try{
    const res=await fetch('/samples/s_analysis.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
    if(res.ok)sAnalysis=await res.json();
   }catch{}
  }
  jFailed=!!fineJ&&j.status==='rejected';
  if(j.status==='fulfilled')fineJ=j.value;
  if(fineJ?.stage==='complete'&&fineJ.updated!==jAnalysis?.updated){
   try{
    const res=await fetch('/samples/j_analysis.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
    if(res.ok)jAnalysis=await res.json();
   }catch{}
  }
  fineFailed=!!fine&&history.status==='rejected';
  efFailed=!!fineEF&&next.status==='rejected';
  ghFailed=!!fineGH&&gh.status==='rejected';
  if(gh.status==='fulfilled')fineGH=gh.value;
  if(history.status==='fulfilled')fine=history.value;
  if(next.status==='fulfilled')fineEF=next.value;
  fineRows={valid:combineFine('valid'),loss:combineFine('loss')};
  if(fineGH?.stage==='complete'&&fineGH.updated!==ghAnalysis?.updated){
   try{
    const res=await fetch('/samples/gh_analysis.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
    if(res.ok)ghAnalysis=await res.json();
   }catch{}
  }
 }finally{readingFine=false;}
 renderFine();
}
// Keep test-set measurements separate from the DIV2K validation queue.
const benchSets=[['Set5',5],['Set14',14],['BSD100',100],['Urban100',100],['Manga109',109]];
const benchKinds={local:'本机实测',paper:'论文报告'};
let benchData=null,benchReading=false,benchError=false,benchMetric='psnr',benchBasis='value',benchSelected='';
let benchCSVKey='',benchDetailError=false;
function benchURL(link){
 try{
  const u=new URL(link);
  if(u.protocol==='https:'||u.protocol==='http:')return esc(u.href);
 }catch{}
 return '';
}
function benchModelName(m){
 const source=benchURL(m.url),name=esc(m.name||m.id);
 return source?'<a href="'+source+'" target="_blank" rel="noopener noreferrer">'+name+' ↗</a>':name;
}
function benchScore(m,set){
 const value=m?.scores?.[set]?.[benchMetric];
 return Number.isFinite(value)?value:null;
}
function benchDigits(m){
 return m?.kind==='paper'?(benchMetric==='psnr'?2:4):(benchMetric==='psnr'?5:6);
}
function benchBest(group,set){
 const scored=group.filter(m=>benchScore(m,set)!=null);
 const best=Math.max(...scored.map(m=>benchScore(m,set)));
 return scored.filter(m=>benchScore(m,set)===best);
}
function renderBenchmark(){
 if(page!=='benchmark')return;
 const ready=!!benchData,done=benchData?.stage==='complete';
 const status=benchError?['paused',ready?'读取中断':'等待数据']:done?['complete','已完成']:ready?['running','测试中']:['waiting','等待数据'];
 html('state',badge(...status));
 el('export').hidden=!ready;
 el('benchmarkCSV').hidden=!benchCSVKey;
 const models=(benchData?.models||[]).filter(m=>m.id!=='T3'||canRunT3());
 const local=models.filter(m=>m.kind==='local'),paper=models.filter(m=>m.kind==='paper');
 const j=local.find(m=>m.id==='J'),ref=local.find(m=>m.id===benchBasis);
 const unit=benchMetric==='psnr'?'Y-PSNR (dB)':'Y-SSIM';
 const s=local.find(m=>m.id==='S'),t=local.find(m=>m.id==='T');
 const moreWeights=['T3','T2'].map(arm=>local.find(m=>m.id===arm)).filter(Boolean);
 const compactModel=local.find(m=>m.id==='C296'),originalEma=local.find(m=>m.id==='EMA');
 el('benchC296').hidden=!compactModel;
 const currentWeight=moreWeights[0],previousWeight=currentWeight&&local.find(m=>m.id===weightRefs[currentWeight.id][0]);
 for(const arm of ['T2','T3'])el('bench'+arm).hidden=!moreWeights.some(m=>m.id===arm);
 el('benchS').hidden=!s;
 el('benchT').hidden=!t;
 const suffix=benchMetric==='psnr'?' dB':'';
 const history=el('benchWeightHistory'),extra=el('benchMore');
 const keys=moreWeights.flatMap(({id})=>[...weightRefs[id],'EMA'].map(ref=>id+'-'+ref));
 if(compactModel)keys.unshift('C296-EMA');
 const main=keys.shift();
 if(history.dataset.keys!==keys.join()){
  history.innerHTML=keys.map((_,i)=>'<div id="benchPairedHist'+i+'" hidden></div>').join('');
  history.dataset.keys=keys.join();
 }
 el('benchPairedWeight').hidden=!main;
 const comparisons=[...(main?[['benchPairedWeight',main]]:[]),...keys.map((key,i)=>['benchPairedHist'+i,key]),
  ['benchPairedT','T-S'],['benchPairedTJ','T-J'],['benchPairedTE','T-EMA'],['benchPairedS','S-J'],['benchPaired','J-EMA']];
 for(const [id,key] of comparisons){
  const paired=Array.isArray(benchData?.paired)&&benchData.paired.find(r=>r?.dataset==='all_328'&&r.delta===key&&r.metric===benchMetric);
  el(id).hidden=!paired||![paired.mean,paired.lo,paired.hi].every(Number.isFinite);
  if(el(id).hidden)continue;
  const crosses=paired.lo<=0&&paired.hi>=0;
  const digits=benchMetric==='psnr'?6:8;
  html(id,'<span>328 张逐图等权 · '+key.replace('-',' − ').replace('C296','CUST-296K')+'</span><strong>'+(paired.mean>0?'+':'')+dec(paired.mean,digits)+suffix+'</strong>'+
   '<span>95% 配对区间 ['+dec(paired.lo,digits)+', '+dec(paired.hi,digits)+']'+suffix+'</span>'+
   (crosses?'<span class="small">区间包含零</span>':''));
 }
 const focusWeight=!el('benchPairedWeight').hidden,mainPair=focusWeight||!el('benchPairedT').hidden;
 if(focusWeight&&el('benchPairedT').parentElement!==extra)history.after(el('benchPairedT'));
 if(!focusWeight&&el('benchPairedT').parentElement===extra)extra.before(el('benchPairedT'));
 extra.hidden=!$$('[id^=benchPaired]',extra).some(node=>!node.hidden);
 if(extra.dataset.focus!==String(mainPair)){
  extra.open=!mainPair;
  extra.dataset.focus=String(mainPair);
 }
 const updated=new Date(benchData?.updated);
 txt('benchUpdated',Number.isFinite(updated.valueOf())?'更新于 '+updated.toLocaleString('zh-CN',{hour12:false}):'');
 const processed=Number.isFinite(benchData?.processed)?'已测 '+fmt(benchData.processed)+' / 328 张　':'';
 txt('benchStatus',(benchError?(ready?'读取中断，保留上次结果。':'等待发布测试报告。'):!ready?'正在读取测试报告…':'')+
  processed+(benchData?.note||''));
 const winners={};
 const markup=benchSets.map(([set,n])=>{
  const top=benchBest(local,set),published=benchBest(paper,set);
  winners[set]=[...top,...published];
  const names=list=>list.length?list.map(m=>m.name||m.id).join(' / '):'—';
  const raw=m=>dec(benchScore(m,set),benchDigits(m));
  const topPaper=published[0],topLocal=top[0];
  const gap=(m,base=j,digits=benchDigits(m))=>{
   const d=subtract(benchScore(m,set),benchScore(base,set));
   return (d>0?'+':'')+dec(d,digits)+(d==null?'':suffix);
  };
  return '<button type="button" data-set="'+set+'" aria-pressed="'+(benchSelected===set)+'" title="筛选 '+set+'">'+
   '<span class="benchName">'+set+'<small>'+n+' 张</small></span>'+
   '<span class="benchLead"><span>本机最高</span><b>'+raw(topLocal)+'</b></span><span class="benchWinner">'+esc(names(top))+'</span>'+
   (compactModel?'<span class="benchLine"><span>296K 实测</span><b>'+raw(compactModel)+'</b></span><span class="benchLine ts"><span>296K − EMA</span><b>'+gap(compactModel,originalEma,benchMetric==='psnr'?4:6)+'</b></span>':'')+
   moreWeights.map(m=>'<span class="benchLine"><span>'+m.id+' 实测</span><b>'+raw(m)+'</b></span>').join('')+
   (currentWeight&&previousWeight?'<span class="benchLine ts"><span>'+currentWeight.id+' − '+previousWeight.id+'</span><b>'+gap(currentWeight,previousWeight,benchMetric==='psnr'?6:8)+'</b></span>':'')+
   (t?'<span class="benchLine"><span>T 实测</span><b>'+raw(t)+'</b></span>':'')+
   (s?'<span class="benchLine"><span>S 实测</span><b>'+raw(s)+'</b></span>':'')+
   (s&&t?'<span class="benchLine ts"><span>T − S</span><b>'+gap(t,s,benchMetric==='psnr'?6:8)+'</b></span>':'')+
   '<span class="benchLine"><span>J 实测</span><b>'+raw(j)+'</b></span>'+
   '<span class="benchLine published"><span>论文最高</span><b>'+raw(topPaper)+'</b></span><span class="benchWinner">'+esc(names(published))+'</span>'+
   '<span class="benchGap"><span>本机最高 − J</span><b>'+gap(topLocal)+'</b></span>'+
   '<span class="benchGap"><span>论文 − J</span><b>'+gap(topPaper)+'</b></span></button>';
 }).join('');
 const cards=el('benchCards');
 if(cards.dataset.markup!==markup){
  const focus=cards.contains(document.activeElement)?document.activeElement.dataset.set:null;
  cards.innerHTML=markup;cards.dataset.markup=markup;
  if(focus)$('[data-set="'+focus+'"]',cards)?.focus({preventScroll:true});
 }
 txt('benchScope','卡片显示 '+unit+' 原始值。最高分仅限本页已列出且有分数的模型。选择测试集可筛选下表。');
 const sets=benchSets.filter(([name])=>!benchSelected||name===benchSelected);
 const relative=benchBasis!=='value';
 el('benchAll').hidden=!benchSelected;
 txt('benchTitle',(benchSelected||'五套测试集')+' · '+unit);
 txt('benchHint',(relative?'差值 = 当前模型 − 同一测试集的 '+benchBasis+'。正数表示高于参照。':'分数越高越好。')+
  ' 绿色标出本机最高，紫色标出所列论文最高。');
 const header='<tr><th scope="col">模型</th>'+sets.map(([set,n])=>'<th scope="col">'+set+'<small>'+n+' 张</small></th>').join('')+
  '<th scope="col">推理参数量</th><th scope="col">训练数据</th></tr>';
 const head=$('#benchScores thead');
 if(head.innerHTML!==header)head.innerHTML=header;
 let body='';
 for(const [kind,title] of Object.entries(benchKinds)){
  const group=models.filter(m=>m.kind===kind);
  body+='<tr class="benchGroup '+kind+'"><th colspan="'+(sets.length+3)+'">'+title+' · '+group.length+' 项</th></tr>';
  for(const m of group){
   const cells=sets.map(([set])=>{
    const score=benchScore(m,set),best=winners[set].includes(m);
    const v=relative?subtract(score,benchScore(ref,set)):score;
    const d=benchDigits(m);
    return '<td class="'+(best?'benchTop '+kind:'')+'" title="'+esc(set+' · '+(m.name||m.id)+' · '+unit+' '+dec(score,d))+'">'+
     (relative&&v>0?'+':'')+dec(v,d)+'</td>';
   }).join('');
   const params=Number.isFinite(m.params)?fmt(m.params):esc(m.params||'—');
   body+='<tr'+(m===(ref||currentWeight||t||s||j)?' class="active"':'')+'><td>'+benchModelName(m)+(m.group?'<small>'+esc(m.group)+'</small>':'')+'</td>'+
    cells+'<td>'+params+'</td><td>'+esc(m.train||'—')+'</td></tr>';
  }
  if(!group.length)body+='<tr><td colspan="'+(sets.length+3)+'">等待'+title+'结果</td></tr>';
 }
 updateBody('benchScores',body);
 html('benchSources',models.filter(m=>m.note||m.url).map(m=>'<div><div><span class="'+m.kind+'">'+benchKinds[m.kind]+'</span> '+benchModelName(m)+'</div><div>'+esc(m.note||m.train||'')+'</div></div>').join(''));
 txt('benchCSVInfo',benchCSVKey?'逐图 CSV 保留原始分数和图号。用表格软件导入时，将 id 列设为文本可保留前导零。':
  benchDetailError?'逐图文件暂不可用，下一次刷新时重试。':'完整逐图记录发布后可下载 CSV。');
}
async function prepareBenchmarkCSV(key){
 const response=await fetch('/samples/benchmark_per_image.json',{cache:'no-store',signal:AbortSignal.timeout(5000)});
 if(!response.ok)throw new Error('No per-image data');
 // Avoid rounding CSV fields to the table precision. Preserve numeric tokens
 // verbatim in browsers that expose the JSON reviver's source context.
 const rows=JSON.parse(await response.text(),(_,value,context)=>
  typeof value==='number'?(context?.source??String(value)):value);
 if(!Array.isArray(rows)||rows.length!==328||!benchSets.every(([set,n])=>rows.filter(r=>r.dataset===set).length===n))throw new Error('Incomplete test records');
 const fields=Object.keys(rows[0]);
 if(!fields.includes('id')||new Set(rows.map(r=>r.dataset+'/'+r.id)).size!==328)throw new Error('Invalid test IDs');
 const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
 const csv=[fields.map(quote).join(','),...rows.map(row=>fields.map(k=>quote(row[k])).join(','))].join('\r\n');
 const a=el('benchmarkCSV');
 if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);
 a.href=URL.createObjectURL(new Blob(['\ufeff'+csv+'\r\n'],{type:'text/csv;charset=utf-8'}));
 benchCSVKey=key;benchDetailError=false;
}
async function loadBenchmark(){
 if(page!=='benchmark'||benchReading)return;
 benchReading=true;
 try{
  const r=await fetch('/samples/benchmark_x4.json',{cache:'no-store',signal:AbortSignal.timeout(5000)});
  if(!r.ok)throw new Error('Missing report');
  const b=await r.json();
  if(b.scale!==4||!['running','complete'].includes(b.stage)||!Array.isArray(b.models)||
     !b.models.every(m=>m&&['local','paper'].includes(m.kind))||!Array.isArray(b.datasets)||
     !b.datasets.every(d=>benchSets.some(([k,n])=>k===d.name&&n===d.n)))throw new Error('Invalid test report');
  benchData=b;benchError=false;
  const key=b.updated||'complete';
  if(b.stage!=='complete'||key!==benchCSVKey){
   benchCSVKey='';benchDetailError=false;
   renderBenchmark();
   if(b.stage==='complete')try{await prepareBenchmarkCSV(key);}catch{benchDetailError=true;}
  }
 }catch{benchError=true;}
 finally{benchReading=false;}
 renderBenchmark();
}
segmented('benchMetric',benchMetric,v=>{benchMetric=v;renderBenchmark();});
segmented('benchBasis',benchBasis,v=>{benchBasis=v;renderBenchmark();});
el('benchCards').onclick=e=>{
 const set=e.target.closest('button')?.dataset.set;
 if(!set)return;
 benchSelected=benchSelected===set?'':set;
 renderBenchmark();
};
el('benchAll').onclick=()=>{benchSelected='';renderBenchmark();};
let cpLive,cpBase,cpReport,cpRepeatState,cpHistory=[],cpPending=false;
function initCompactDiagram(){
 const panel=el('cpArchitecture'), img=el('cpDiagramImage');
 const requested=new URLSearchParams(location.search).get('diagram');
 let view=requested==='block'?'block':'overview';
 function show(value){
  view=value==='block'?'block':'overview';
  const file='/samples/compact/CUST-296K-x4-'+view+'.png';
  const block=view==='block';
  img.alt=block?'一个主块含 CUST 聚类注意力、MEDA 窗口注意力和 3×3 卷积，共 28,665 个参数。':'整网含 296,013 个参数。8 个独立主块在原分辨率上处理特征，再经两次像素重排、残差相加与回投校正输出四倍超分图像。';
  img.src=file;
  el('cpDiagramLink').href=file;
  el('cpDiagramDownload').href=file;
  txt('cpDiagramNote',(block?'每个主块有两个独立的卷积前馈网络。全网 16 个前馈网络合计 82,080 个参数，已计入各模块。':'按发布权重实测，输入 180 × 320，输出 720 × 1280。两级上采样各放大 2 倍，校正步骤不增加参数。')+' 点击图片可放大查看。');
 }
 function syncLink(){
  if(location.hash!=='#compact')return;
  const url=new URL(location.href);
  if(panel.open)url.searchParams.set('diagram',view);
  else url.searchParams.delete('diagram');
  window.history.replaceState(window.history.state,'',url);
 }
 segmented('cpDiagramSwitch',view,v=>{show(v);syncLink();});
 panel.ontoggle=()=>{if(panel.open&&!img.hasAttribute('src'))show(view);syncLink();};
 if(requested==='overview'||requested==='block'){show(view);panel.open=true;}
}
initCompactDiagram();
function showRepeat(){
 const r=cpRepeatState;
 const key=r?.config?.name?.split('/')||[];
 const finished=r?.stage==='reported'&&r?.published===cpReport?.sha256;
 el('cpRepeat').hidden=!finished&&key[0]!=='replication';
 if(el('cpRepeat').hidden)return;
 el('cpRepeatTable').hidden=!finished;
 el('cpRepeatTrack').hidden=finished;
 if(finished){
  txt('cpRepeatStage','3 / 3 完成 · 发布权重不变');
  txt('cpRepeatText','同一架构、训练步数与导出规则。三次训练相对等参数 CUST 的平均提升为 '+dec(r.mean,5)+' dB，样本标准差为 '+dec(r.sd,5)+' dB。');
  html('cpRepeatRows',r.runs.map(v=>'<tr><td>'+esc(v.label)+'</td><td>'+v.seeds.join(' / ')+'</td><td>'+diff(v.valid,5)+'</td><td>'+dec(v.psnr,5)+'</td><td>'+diff(v.delta,5)+'</td><td>'+diff(v.equal,5)+'</td><td>'+diff(v.equal_ssim,6)+'</td></tr>').join(''));
  txt('cpRepeatFoot','验证差值以官方 EMA 为参照。种子依次用于分块训练、整图采样和逐层拟合。测试覆盖相同 328 张图，保留全部复训结果。下载包仍是首轮独立权重。');
  return;
 }
 const task=key[2],i=key[1]==='r3'?3:2;
 const part={initial:'配对裁块微调',full:'整图采样微调',spectrum:'通道校准',fit:'逐层拟合',export:'导出核查',valid:'DIV2K 验证',test:'五套测试'}[task]||'准备';
 const state={training:'训练中',complete:'阶段完成',validating:'验证中',testing:'测试中',loading:'准备数据',error:'异常',paused:'已暂停'}[r.stage]||'处理中';
 const unit=['valid','test'].includes(task)?' 张':' 步';
 const progress=r.steps?Math.min(100,100*r.step/r.steps):0;
 const latestValid=latest(r.valid||[]);
 const loss=latest(r.loss||[]);
 txt('cpRepeatStage','第 '+i+' / 3 次 · '+part+' · '+state);
 el('cpRepeatBar').style.width=progress+'%';
 txt('cpRepeatText',fmt(r.step)+' / '+fmt(r.steps)+unit+' · '+dec(progress,1)+'%'+(loss?' · 损失 '+dec(loss.loss,6):'')+(latestValid?' · 最近验证 Δ '+(latestValid.delta>=0?'+':'')+dec(latestValid.delta,5)+' dB':''));
 txt('cpRepeatFoot','固定模型结构和选型规则，仅更换随机种子。发布权重保持不变。'+(r.updated?'进度更新于 '+clock(r.updated)+'。':''));
}
let selectedCompact='',compactCsv='',cpBusyCSV=false;
function showCompactExample(){
 const samples=cpReport?.samples||[];
 el('cpExamples').hidden=!samples.length;
 if(!samples.length)return;
 const kind=el('cpExampleKind').value,map=el('cpMap').value;
 const candidates=samples.filter(x=>x.kind===kind);
 const option=candidates.find(x=>x.dataset===selectedCompact)||candidates.find(x=>x.dataset==='Urban100')||samples[0];
 const choose=el('cpChoose');
 if(choose.options.length!==candidates.length)html('cpChoose',candidates.map(x=>'<option>'+esc(x.dataset)+'</option>').join(''));
 choose.value=option.dataset;
 const sampleKey=[option.dataset,option.kind,map,cpReport.sha256].join('.');
 if(el('cpImages').dataset.rendered===sampleKey)return;
 el('cpImages').dataset.rendered=sampleKey;
 const cards=[['EMA','CUST-Small EMA',option.reference],['model','CUST-296K',option.psnr],['gt','高清原图'],[map,map==='gain'?'亮度误差变化':'输出绝对差 ×16']];
 html('cpImages',cards.map(([key,title,score])=>'<figure><img alt="'+title+' 同区域" loading="lazy" src="'+esc(option.files[key])+'"><figcaption>'+title+(Number.isFinite(score)?'<span>'+dec(score,4)+' dB</span>':'')+'</figcaption></figure>').join(''));
 const note=map==='gain'?'绿色表示新模型更接近原图，橙色表示偏差变大。按亮度绝对误差的变化着色，达到 3 个灰度级时颜色饱和。':'以 16 倍显示两张输出间的 RGB 绝对差，亮点只表示输出有差异。';
 const order={median:'按增益排序取中间位置，偶数张时取较高一张',min:'该测试集增益最低的一张',max:'该测试集增益最高的一张'};
 txt('cpImageNote',option.dataset+' · '+option.id+' · 整图 Δ PSNR '+(option.delta>0?'+':'')+dec(option.delta,5)+' dB。'+order[kind]+'。裁剪位置只依据高清原图选择，显示梯度总和最大的 '+option.size+' × '+option.size+' 区域。'+note);
}
el('cpChoose').onchange=e=>{selectedCompact=e.target.value;showCompactExample();};
el('cpExampleKind').onchange=el('cpMap').onchange=showCompactExample;
async function compactCSV(){
 const key=cpReport?.sha256;
 if(!key||key===compactCsv||cpBusyCSV)return;
 cpBusyCSV=true;
 try{
  const res=await fetch('/samples/compact_per_image.json',{cache:'no-store'});
  if(!res.ok)return;
  const rows=await res.json();
  if(rows.length!==328)return;
  const fields=Object.keys(rows[0]);
  const csv=[fields.join(','),...rows.map(r=>fields.map(k=>'"'+String(r[k]??'').replaceAll('"','""')+'"').join(','))].join('\r\n');
  const a=el('cpImagesCSV');
  if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);
  a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));a.hidden=false;compactCsv=key;
 }catch{el('cpImagesCSV').hidden=true;}
 finally{cpBusyCSV=false;}
}
async function loadCompact(){
 if(cpPending||!['compact','overview'].includes(page))return;
 cpPending=true;
 try{
  const read=async path=>{
   const response=await fetch('/samples/'+path+'.json',{cache:'no-store',signal:AbortSignal.timeout(6000)});
   if(!response.ok)throw new Error('compact');
   return response.json();
  };
  const [live,base,report,history,repeat]=await Promise.all([read('compact'),cpBase||read('compact_base'),read('compact_results'),read('compact_history'),read('compact_repeat').catch(()=>cpRepeatState)]);
  cpRepeatState=repeat;
  cpHistory=history.runs;
  cpLive=live;cpBase=base;cpReport=report;renderCompact();
 }catch{if(page==='compact')txt('cpWhen','暂时无法刷新');}
 finally{cpPending=false;}
}
function plotCompact(){
 if(!cpLive||page!=='compact')return;
 if(cpLive.selected&&cpReport?.histogram){
  const histogram=cpReport.histogram,high=Math.max(1,...histogram);
  const labels=['＜ −0.05','−0.05 至 −0.02','−0.02 至 −0.005','−0.005 至 0','0 至 +0.005','+0.005 至 +0.02','+0.02 至 +0.05','≥ +0.05'];
  const box=el('cpPlot');box.onpointermove=box.onkeydown=box.onpointerleave=null;
  box.setAttribute('aria-label','逐图 PSNR 变化直方图，单位 dB');
  html('cpPlot','<div class="cpHist">'+histogram.map((v,i)=>'<div><span>'+labels[i]+'</span><div><b style="background:var(--'+(i<4?'coral':'mint')+');width:'+(100*v/high)+'%"></b></div><strong>'+v+'</strong></div>').join('')+'</div>');
  return;
 }
 if(!cpLive.loss.length&&cpLive.config.kind){
  html('cpPlot','<div class="empty">'+esc(cpLive.description)+'</div>');return;
 }
 const series=cpLive.loss.map((r,i,a)=>({x:r.step,raw:r.loss,y:a.slice(Math.max(0,i-4),i+1).reduce((v,e)=>v+e.loss,0)/Math.min(5,i+1)}));
 plot('cpPlot','loss',[{name:'训练损失',color:'var(--mint)',points:series}]);
}
new ResizeObserver(plotCompact).observe(el('cpPlot'));
function renderCompact(){
 if(!cpLive)return;
 const s=cpLive,c=s.config,base=cpBase,t=cpReport,tests=t.results?.length>0;
 const stage={complete:'已完成',loading:'载入数据',training:'训练中',validating:'验证中',error:'异常',paused:'已暂停',testing:'测试中'}[s.stage]||'准备中';
 const age=Date.now()-new Date(s.updated).getTime(),stalled=['training','loading','validating','testing'].includes(s.stage)&&age>240000;
 const desc=stalled?'更新停滞':stage;
 const unit=c.kind==='probe'?' 张':c.kind==='cache'?' 块':' 步';
 txt('compactLink',fmt(c.params)+' 参数 · '+desc+' · '+fmt(s.step)+' / '+fmt(s.steps)+unit);
 if(page!=='compact')return;
 showRepeat();
 if(!disconnected)html('state',badge(stalled?'paused':({complete:'complete',paused:'paused',error:'failed'}[s.stage]||'running'),desc));
 txt('cpN',fmt(c.params));txt('cpSave','比 EMA 少 '+fmt(309213-c.params)+' 个参数');
 txt('cpStep',fmt(s.step));txt('cpLimit','/ '+fmt(s.steps)+unit);txt('cpStage',desc+' · '+c.name);
 el('cpBar').style.width=Math.min(100,100*s.step/s.steps)+'%';
 const start={step:null,psnr:base.EMA_psnr,ssim:base.EMA_ssim,delta:0};
 const rows=[start,...s.valid.filter(r=>r.n===100)],v=(s.selected&&t.selectedValidation)||latest(rows);
 txt('cpPSNR',dec(v.psnr,5));html('cpRef',v===start?'CUST-Small EMA · 对照':(s.selected?'选定权重':'最近记录')+' · '+diff(v.delta,5)+' dB');
 txt('cpCol','步骤');
 el('cpTable').classList.toggle('cpComplete',Boolean(s.selected&&tests));
 html('cpTable',rows.map(r=>'<tr><td>'+(r.step===null?'原版 EMA':r.step===0?'本轮初值':fmt(r.step))+'</td><td>'+dec(r.psnr,5)+'</td><td>'+diff(r.delta,5)+'</td><td>'+dec(r.ssim,6)+'</td></tr>').join(''));
 txt('cpNote','DIV2K 0801–0900 共 100 张。每次验证均使用相同的低清与高清图像，差值相对原版 CUST-Small EMA 计算。');
 txt('cpWhen',clock(s.updated)+' 更新');
 txt('cpRun',(c.kind==='probe'?'推理验证':c.kind==='cache'?'准备训练样本':'训练损失')+' · '+c.name);
 const loss=latest(s.loss);
 txt('cpLast',loss?'最近损失 '+dec(loss.loss,6)+'  ·  5 点滑动平均  ·  已用 '+duration(s.elapsed):'已用 '+duration(s.elapsed));
 txt('cpData',s.description||('DIV2K 训练集 800 张，批量 '+c.batch+'，低清裁块 '+c.patch+' × '+c.patch+'。'+(c.mix?'冻结 Graphene-light，仅在训练时计算教师输出，损失权重 '+Math.round(100*c.mix)+'%。':'仅使用高清参考图监督。')));
 txt('cpAudit','直接转换后的验证均值为 '+dec(base.model_psnr,6)+' dB，同批 CUST-Small EMA 为 '+dec(base.EMA_psnr,6)+' dB。单张随机输入的双精度最大误差为 '+base.fp64.toExponential(2)+'，FP32 推理会产生舍入差异。');
 el('cpResults').hidden=!tests;
 el('cpEfficiency').hidden=!(tests&&t.costs?.length);
 showCompactExample();
 el('cpHistory').hidden=!cpHistory.length;
 html('cpHistoryRows',[...cpHistory].reverse().map(r=>'<tr><td>'+esc(r.name)+'</td><td>'+esc(r.teacher)+'</td><td>'+fmt(r.params)+'</td><td>'+fmt(r.step)+'</td><td>'+dec(r.psnr,5)+'</td><td>'+diff(r.delta,5)+'</td><td>'+dec(r.ssim,6)+'</td><td>'+fmt(r.wins)+'</td></tr>').join(''));
 const ranks=(s.selected&&t.config?.ranks)||c.ranks;
 txt('cpMethod','合并聚类注意力的 Q 与 K，利用归一化的零均值约束减少前馈层输入维度。'+(c.params<299853||ranks?'将深度卷积偏置并入输出层，复用重叠窗口中的投影。':'')+(ranks?'局部注意力用训练集校准的低秩投影，保留全部像素位置。':'')+'保留 8 个主块和重建头。');
 if(tests){
  compactCSV();
  const all=latest(t.results);
  html('cpTestDelta',diff(all.delta,4));txt('cpTestDetail',fmt(all.n)+' 张逐图等权 · 相对 EMA');
  html('cpResultsBody',t.results.map(r=>'<tr><td>'+esc(r.dataset)+'</td><td>'+r.n+'</td><td>'+dec(r.psnr,5)+'</td><td>'+dec(r.reference,5)+'</td><td>'+diff(r.delta,5)+'</td><td>'+dec(r.ssim,6)+'</td><td>'+dec(r.ssim_reference,6)+'</td></tr>').join(''));
  txt('cpResultNote',t.note);txt('cpRuntime',t.runtime||'');
  const equal=t.equalBudget;
  el('cpEqual').hidden=!equal?.results?.length;
  if(equal?.results?.length){
   const x=latest(equal.results);
   txt('cpEqualTitle','同参数量对照 · 两边均为 '+fmt(equal.params)+' 参数，逐图平均 Δ PSNR '+(x.delta>0?'+':'')+dec(x.delta,5)+' dB');
   txt('cpEqualNote','上表对照为官方 CUST-Small EMA，含 309,213 个参数。下表对照由官方 EMA 直接合并冗余系数得到，保持 30 个注意力通道和原有窗口，无需训练。浮点运算使其与官方 EMA 相差 '+dec(equal.drift,5)+' dB。新模型使用同一批已锁定的逐图分数。');
   html('cpEqualRows',equal.results.map(r=>'<tr><td>'+esc(r.dataset==='all'?'总体':r.dataset)+'</td><td>'+dec(r.psnr,5)+'</td><td>'+dec(r.reference,5)+'</td><td>'+diff(r.delta,5)+'</td><td>['+dec(r.lo,5)+', '+dec(r.hi,5)+']</td><td>'+diff(r.ds,6)+'</td><td>'+fmt(r.wins)+' / '+fmt(r.n)+'</td></tr>').join(''));
   txt('cpEqualSpeed','两边均启用窗口复用和融合注意力，单独交替测量 '+equal.rounds+' 轮。新模型相对等参数 CUST 的中位耗时变化为 '+equal.costs.map(r=>r.shape.replace('x',' × ')+' 输入 '+(r.timePercent>0?'+':'')+dec(r.timePercent,1)+'%').join('，')+'。');
  }
  el('cpModel').hidden=!t.archiveSHA256;
  if(t.costs?.length){
   html('cpSpeedRows',t.costs.map(r=>'<tr><td>'+esc(r.shape.replace('x',' × '))+'</td><td>'+dec(r.ms,2)+'</td><td>'+dec(r.ema,2)+'</td><td style="color:var(--'+(r.timePercent<0?'mint':'coral')+')">'+(r.timePercent>0?'+':'')+dec(r.timePercent,1)+'%</td><td>'+dec(r.flop,2)+'</td><td>'+dec(r.flopEMA,2)+'</td><td>'+dec(r.memory,1)+'</td><td>'+dec(r.memoryEMA,1)+'</td></tr>').join(''));
   txt('cpCostNote',t.costNote);
  }
  el('cpControlled').hidden=!t.matched?.length;
  el('cpTheory').hidden=!(t.thin?.length&&t.gemmUs);
  el('cpPair').hidden=!t.pairPV;
  if(t.pairPV){
   const rows=t.pairPV.pv;
   html('cpPairRows',rows.map(r=>'<tr><td>'+fmt(r.n)+'</td><td>'+dec(100*(1-r.pair_products/r.dense_products),2)+'%</td><td>'+dec(100*(1-r.padded_products/r.dense_products),2)+'%</td><td>'+dec(r.timings.dense.ms,4)+'</td><td>'+dec(r.timings.pair.ms,4)+'</td><td>'+dec(r.ratio,2)+' ×</td><td>'+dec(r.temporary_bytes/1048576,1)+'</td></tr>').join(''));
   const timing=Object.entries(t.pairPV.network).map(([k,r])=>k.replace('x',' × ')+' 输入 '+['fused','dense','pair'].map(m=>dec(r[m].ms,2)).join(' / ')+' ms').join('，');
   txt('cpPairNote','耗时比为双列除以普通乘法。整网按部署融合注意力、显式注意力加普通 PV、显式注意力加双列 PV 的顺序计时。'+timing+'。发布权重仍使用融合注意力。这里只实现有限的双列例子，未复现通用的渐近电路。');
  }
  if(t.matched?.length){
   txt('cpMatchedNote','两者都启用优化，在 '+t.matchedRounds+' 轮交替计时中比较中位数。负值表示 296K 耗时更短。');
   html('cpMatchedRows',t.matched.map(r=>'<tr><td>'+esc(r.shape.replace('x',' × '))+'</td>'+
    ['EMA','EMA_stream','deploy_regular','deploy'].map(k=>'<td>'+dec(r[k],2)+'</td>').join('')+
    '<td style="color:var(--'+(r.reduction>0?'mint':'coral')+')">'+dec(-r.reduction,1)+'%</td></tr>').join(''));
  }
  if(t.thin?.length&&t.gemmUs){
   html('cpThinRows',t.thin.map(r=>'<tr><td>'+r.side+' × '+r.side+'</td><td>'+r.n+'</td>'+r.ms.map(v=>'<td>'+dec(v,4)+'</td>').join('')+'</tr>').join(''));
   html('cpGemm','64 个窗口，普通 PyTorch 批量矩阵乘法，9 轮中位数。最终模型用 24 维，仅 26 × 26 窗口满足 d ≤ N<sup>0.49</sup>。另测 10,240 个向量的 30 维投影，单次大矩阵乘法耗时 '+dec(t.gemmUs.dense,2)+' 微秒，按 5 列分组后为 '+dec(t.gemmUs.grouped,2)+' 微秒。这些测试没有实现论文的渐近算法。');
  }
 }
 if(s.selected&&tests){
  txt('cpStage','已验证 · 单次推理');txt('cpStep',fmt(t.audit.rows));txt('cpLimit','/ 328 张');
  txt('cpRun','逐图 PSNR 变化');txt('cpWhen','横条为图片数');txt('cpCol','配置');
  el('cpPlot').setAttribute('aria-label','新模型相对 CUST-Small EMA 的逐图 PSNR 差值分布');
  txt('cpLast','区间单位为 dB，左闭右开。绿色为持平或提升，橙色为下降。');
  const names={'base':'仅合并参数','base_bounded':'合并后校正','4,1.05,1.1':'窗口 +4','6,1.06,1.1':'窗口 +6','8,1.08,1.10':'窗口 +8'};
  const entries=[{...t.selectedValidation,variant:'final'},...t.ablation.filter(r=>names[r.variant]||r.label)];
  html('cpTable',entries.map(r=>'<tr><td>'+esc(r.label||names[r.variant]||'最终模型')+'</td><td>'+dec(r.psnr,5)+'</td><td>'+diff(r.delta,5)+'</td><td>'+dec(r.ssim,6)+'</td></tr>').join(''));
  txt('cpNote','DIV2K 共 100 张整图。窗口对照包含对应的注意力缩放，未加低清域校正。最终模型的分数来自导出后独立复测。');
  txt('cpAudit','权重 SHA-256 · '+t.sha256+'。验证和五套测试均使用这份权重。模型训练或校准期间没有读取五套测试集的图像。');
 }
 plotCompact();
}
let fourData=null, fourPending=false, fourStale=false, fourAnalysis=null, fourFetchedAt=0, subData=null;
let subFolder='',subExport='',subURLs=[],torchExport='',torchURL='';
function subTorchDownload(r){
 const url=r.torch_table,button=el('subTorchCSV');
 const valid=['/samples/sub200/primary_torch.json','/samples/sub200/secondary_torch.json'].includes(url);
 const stamp=valid?url+r.updated:'';
 if(stamp===torchExport)return;
 torchExport=stamp;
 button.hidden=true;
 button.removeAttribute('href');
 if(torchURL){URL.revokeObjectURL(torchURL);torchURL=''}
 if(!valid)return;
 fetch(url,{cache:'no-store'}).then(res=>res.json()).then(async t=>{
  if(torchExport!==stamp||t.data.length!==328)return;
  const text=[t.columns,...t.data].map(row=>row.join(',')).join('\r\n')+'\r\n';
  const blob=new Blob(['\uFEFF',text],{type:'text/csv;charset=utf-8'});
  if(crypto.subtle){
   const hash=await crypto.subtle.digest('SHA-256',await blob.arrayBuffer());
   const actual=Array.from(new Uint8Array(hash),n=>n.toString(16).padStart(2,'0')).join('');
   if(actual!==t.sha||torchExport!==stamp)return;
  }
  torchURL=URL.createObjectURL(blob);
  button.href=torchURL;button.download='torch_test.csv';button.hidden=false;
 }).catch(()=>{if(torchExport===stamp)torchExport=''});
}
function subDownloads(r){
 subTorchDownload(r);
 const view=r.local?.directory;
 const local=!!view;
 el('subActions').hidden=!local&&!r.download;
 el('subCopy').hidden=!local;
 el('subFiles').hidden=!local;
 if(local){
  subFolder=view;
  txt('subFiles','本地推理包与明细保存在 '+view+'，模型包为 '+r.local.archive+'。');
  const zip=r.download?.subZip;
  el('subZip').hidden=zip!=='/samples/sub200/CUST-Sub200-x4.zip';
  if(!el('subZip').hidden)el('subZip').href=zip;
  el('subCopy').onclick=async()=>{
   try{await navigator.clipboard.writeText(view);txt('subCopy','已复制目录')}
   catch{const range=document.createRange();range.selectNodeContents(el('subFiles'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);txt('subCopy','已选中路径信息')}
  };
  const latest=r.updated+view;
  if(subExport===latest)return;
  subExport=latest;
  for(const u of subURLs)URL.revokeObjectURL(u);
  subURLs=[];
  for(const id of ['subCSV','subFPS'])el(id).hidden=true;
  const scoresURL=r.local?.scores==='/samples/sub200/native_tables.json'?r.local.scores:'/samples/sub200/tables.json';
  fetch(scoresURL,{cache:'no-store'}).then(resp=>resp.json()).then(d=>{
   if(subExport!==latest)return;
   for(const key of ['subCSV','subFPS']){
    const table=d[key],content=[table.columns,...table.data].map(row=>row.join(',')).join('\r\n')+'\r\n';
    const url=URL.createObjectURL(new Blob(['\uFEFF',content],{type:'text/csv;charset=utf-8'}));
    subURLs.push(url);
    const link=el(key);
    link.href=url;link.download=table.filename;link.hidden=false;
   }
  }).catch(()=>{subExport=''});
 }else{
  subExport='';
  if(r.download)for(const key of ['subZip','subCSV','subFPS']){
   const u=r.download[key];
   el(key).hidden=!u||!/^\/samples\/sub200\/[\w.-]+$/.test(u);
   if(!el(key).hidden)el(key).href=u;
  }
 }
}
function subTrend(values){
 const pts=(values||[]).filter(v=>Number.isFinite(v.step)&&Number.isFinite(v.delta)).sort((a,b)=>a.step-b.step);
 const node=el('subTrend');node.hidden=pts.length<2;
 if(node.hidden)return;
 const hi=Math.ceil(Math.max(.16,...pts.map(v=>-v.delta+.012))*20)/20,lo=Math.min(0,Math.floor(Math.min(...pts.map(v=>-v.delta))*20)/20);
 const last=pts.at(-1),x=v=>48+305*v.step/Math.max(1,last.step),y=v=>13+151*(hi-v)/(hi-lo);
 const path=pts.map(v=>x(v)+','+y(-v.delta)).join(' ');
 let svg='<div class="subFoot small"><span>本轮验证损失 · dB</span><span>虚线为 0.15 dB</span></div>';
 svg+='<svg viewBox="0 0 385 191" role="img" aria-label="训练步数与验证集平均 PSNR 损失。下方表格含各点数值。">';
 for(let j=0;j<5;j++){
  const a=lo+(hi-lo)*j/4;
  svg+='<line x1="48" y1="'+y(a)+'" x2="363" y2="'+y(a)+'" stroke="var(--line)"/><text x="40" y="'+(y(a)+4)+'" text-anchor="end">'+dec(a,2)+'</text>';
 }
 svg+='<line x1="48" y1="'+y(.15)+'" x2="363" y2="'+y(.15)+'" stroke="var(--sun)" stroke-dasharray="4 4"/>';
 svg+='<polygon points="'+x(pts[0])+',164 '+path+' '+x(last)+',164" fill="var(--mint)" opacity=".07"/>';
 svg+='<polyline fill="none" stroke="var(--mint)" stroke-width="2.3" stroke-linejoin="round" points="'+path+'"/>';
 for(const v of pts){
  svg+='<circle cx="'+x(v)+'" cy="'+y(-v.delta)+'" r="4" fill="var(--mint)" stroke="var(--card)" stroke-width="1.5"><title>'+fmt(v.step)+' 步 · '+dec(-v.delta,5)+' dB</title></circle>';
 }
 svg+='<text x="48" y="184">0</text><text x="362" y="184" text-anchor="end">'+fmt(last.step)+' 步</text>';
 svg+='<text x="362" y="'+Math.max(15,y(-last.delta)-11)+'" text-anchor="end" class="subPoint">'+dec(-last.delta,4)+'</text></svg>';
 html('subTrend',svg);
}
let subSpeedMode='subSame',showPortable=false,showVerified=false,verifiedSub=null;
function hasVerifiedSub(){
 const saved=subData?.verified;
 return !!saved&&verifiedSub?.stage==='ready'&&verifiedSub.name===saved.name&&verifiedSub.n===saved.n&&
  verifiedSub.updated===saved.updated&&verifiedSub.test?.pooled===saved.test?.pooled&&!!verifiedSub.matched;
}
function subQualityStats(r,mode){
 const q=r.test;
 if(!q)return null;
 if(mode==='subTorch'&&r.torch_quality)return r.torch_quality;
 if(mode!=='subSame'||!Number.isFinite(q.matched_under))return q;
 return {pooled:q.matched_pooled,macro:q.matched_macro,lo:q.matched_lo,hi:q.matched_hi,under:q.matched_under,
  groups:q.groups.map(g=>({...g,base:g.base_same,loss:g.loss_same,under:g.under_same}))};
}
function subComparison(r,primary,portable){
 const signed=(v,d)=>(v>0?'+':'')+dec(v,d);
 const alt=r.compare;
 el('subCompare').hidden=!alt;
 if(!alt)return;
 const models=portable?[[primary,'主模型 S'],[portable,'备选 N'],[alt,'早期压缩版']]:[[r,'主模型'],[alt,'早期压缩版']];
 const rows=models.map(([x,title])=>{
  const sp=x.speed,stats=x.test;
  const same=Number.isFinite(stats.matched_pooled)&&Number.isFinite(stats.matched_macro)&&stats.groups.every(g=>Number.isFinite(g.loss_same));
  const field=same?'loss_same':'loss';
  const worst=stats.groups.reduce((a,b)=>a[field]>b[field]?a:b);
  const fps=k=>dec(sp[k].fps,2)+' <span class="small">('+signed(x.matched[k].matched_gain,1)+'%)</span>';
  return '<tr><td class="'+(x.name===r.name?'cpMark':'')+'">'+esc(title)+'</td><td>'+fmt(x.n)+'</td><td>'+fps('720p')+'</td><td>'+fps('1080p')+'</td><td>'+dec(same?stats.matched_pooled:stats.pooled,5)+'</td><td>'+dec(same?stats.matched_macro:stats.macro,5)+'</td><td>'+esc(worst.name)+' · '+dec(worst[field],5)+'</td></tr>';
 }).join('');
 html('subCompare','<h2>各版压缩模型 · 同等 CUDA 优化</h2><div class="scroll"><table><thead><tr><th>模型</th><th>参数量</th><th>720p FPS</th><th>1080p FPS</th><th>328 张损失</th><th>五集等权损失</th><th>损失最大的数据集</th></tr></thead><tbody>'+rows+'</tbody></table></div><p class="small">各版采用相同测试图。括号内为相对同轮 CUDA 优化八块的帧率增幅，画质损失单位为 dB。早期压缩版保存在 '+esc(alt.local.directory)+'。</p>');
}
// The seed study runs independently of the two frozen S/N releases.
let studyData=null,studyPending=false,studyOffline=false;
async function loadSeedStudy(){
 if(studyPending||!['overview','compact','benchmark','four'].includes(page))return;
 studyPending=true;
 try{
  const res=await fetch('/samples/sub200/seeds.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
  if(!res.ok)throw new Error('seed status unavailable');
  const s=await res.json();
  if(!['running','complete','failed','paused'].includes(s.stage)||!Array.isArray(s.runs)||s.runs.length!==5||new Set(s.runs.map(r=>r.seed)).size!==5||
     !s.runs.every(r=>Number.isInteger(r.seed))||!Number.isFinite(Date.parse(s.updated))||
     !Number.isFinite(s.completedSteps)||!(s.totalSteps>0))throw new Error('invalid seed status');
  studyData=s;studyOffline=false;
 }catch{studyOffline=true;}
 finally{studyPending=false;renderSeedStudy();}
}
function renderSeedStudy(){
 const s=studyData;
 if(!s)return;
 const stamp=Date.parse(s.updated),stale=s.stage==='running'&&Date.now()-stamp>150000;
 const done=s.runs.filter(r=>r.stage==='complete'&&Array.isArray(r.losses)&&r.losses.length===5&&[r.macro,r.micro,...r.losses].every(Number.isFinite));
 const progress=(x,n)=>n>0?Math.max(0,Math.min(100,100*x/n)):0;
 const percent=p=>p===100||p===0?p+'%':p<.01?'<0.01%':dec(Math.floor(p*100)/100,2)+'%';
 const pct=progress(s.completedSteps,s.totalSteps),count=done.length+' / '+s.runs.length;
 const stages={preparing:'准备中',training:'训练中',validation:'验证中',testing:'测试中',complete:'已完成',queued:'排队中',paused:'已暂停',failed:'已中断'};
 const active=s.runs.find(r=>!['queued','complete'].includes(r.stage));
 const state=studyOffline?'读取中断':stale?'等待更新':s.stage==='running'?(stages[active?.stage]||'准备中'):stages[s.stage];
 for(const b of $$('.fourBrief'))b.textContent='CUST-S · 五个随机种子 · '+state+' · '+percent(pct);
 if(page!=='four')return;
 el('seedStudy').hidden=false;
 if(!disconnected)html('state',badge(stale||studyOffline?'paused':s.stage,esc(state)));
 const date=ms=>new Date(ms).toLocaleString('zh-CN',{month:'numeric',day:'numeric',hour:'2-digit',minute:'2-digit',hour12:false});
 txt('seedTime','更新于 '+date(stamp));
 const issue=studyOffline?'暂时无法读取进度，已保留上次记录。':stale?'已超过 150 秒未更新，以下为最后一次记录。':s.error;
 el('seedWarning').hidden=!issue;txt('seedWarning',issue||'');
 const phase=r=>r.phase?String(r.phase).toUpperCase()+' · ':'';
 const check=active?.stage==='validation'&&active.images?' · '+fmt(active.processed)+' / '+fmt(active.images)+' 张':'';
 const now=active?'种子 '+active.seed+' · '+phase(active)+state+check:state;
 txt('seedNow',s.stage==='complete'?'五次独立训练与测试已完成':now);
 const eta=s.etaSeconds,minutes=Math.ceil(eta/60);
 const left=minutes>=60?Math.floor(minutes/60)+' 小时 '+minutes%60+' 分':Math.max(minutes,1)+' 分钟';
 txt('seedEta',!issue&&s.stage==='running'?(Number.isFinite(eta)&&eta>=0?'约剩 '+left+' · 预计 '+date(stamp+eta*1000)+' 完成':'正在估计剩余时间'):'');
 el('seedTrack').setAttribute('aria-valuenow',String(pct));
 el('seedTrack').firstElementChild.style.width=pct+'%';
 txt('seedProgress','总进度 '+percent(pct)+' · '+fmt(s.completedSteps)+' / '+fmt(s.totalSteps)+' 步 · 已完成五集测试 '+count+' 次');
 html('seedRows',s.runs.map(r=>{
  const p=progress(r.done,r.total);
  const label=r===active&&r.phase?esc(String(r.phase).toUpperCase())+'<span> · '+esc(state)+'</span>':esc(stages[r.stage]);
  const steps=r.phase==='test'&&r.step===0?'共 '+fmt(r.steps)+' 张':r.steps>0?fmt(r.step)+' / '+fmt(r.steps)+(r.phase==='test'?' 张':' 步'):'—';
  const checked=r.validPhase&&Number.isFinite(r.validStep)?'<small>'+esc(String(r.validPhase).toUpperCase())+' · '+fmt(r.validStep)+' 步</small>':'';
  const bar='<div class="progressCell"><div class="track"><div style="width:'+p+'%"></div></div><span>'+esc(percent(p))+'</span></div>';
  return '<tr class="'+(r===active?'active':r.stage==='complete'?'complete':'waiting')+'"><th scope="row">'+r.seed+'</th><td>'+label+'</td><td>'+steps+'</td><td>'+bar+'</td><td>'+dec(r.valid,5)+checked+'</td><td>'+dec(r.macro,5)+'</td><td>'+dec(r.micro,5)+'</td></tr>';
 }).join(''));
 el('seedResults').hidden=!done.length;
 if(!done.length)return;
 const stats=values=>{
  const mean=values.reduce((a,b)=>a+b,0)/values.length;
  const sd=Math.sqrt(values.reduce((v,x)=>v+(x-mean)**2,0)/(values.length-1));
  return dec(mean,5)+(values.length>1?' ± '+dec(sd,5):'');
 };
 const runs=done.length===5?'五次独立测试':'已完成 '+done.length+' 次的阶段统计';
 html('seedStats',runs+' · 五集等权损失 <strong>'+stats(done.map(r=>r.macro))+' dB</strong>。'+(done.length>1?'表中为跨种子的均值 ± 样本标准差。':'至少完成两次测试后计算样本标准差。'));
 html('seedTestHead','<tr><th>PSNR 损失 (dB)</th><th>'+(done.length>1?'均值 ± 标准差':'均值')+'</th>'+done.map(r=>'<th>种子 '+r.seed+'</th>').join('')+'</tr>');
 html('seedTestRows',['五集等权','逐图等权','Set5','Set14','BSD100','Urban100','Manga109'].map((name,i)=>{
  const values=done.map(r=>i===0?r.macro:i===1?r.micro:r.losses[i-2]);
  return '<tr><th scope="row">'+name+'</th><td>'+stats(values)+'</td>'+values.map(v=>'<td>'+dec(v,5)+'</td>').join('')+'</tr>';
 }).join(''));
}
function renderSub(){
 if(!subData){renderSeedStudy();return;}
 const alt=subData.stage==='ready'&&subData.portable;
 if(!alt)showPortable=false;
 const available=subData.stage!=='ready'&&hasVerifiedSub();
 if(!available)showVerified=false;
 const r=showVerified?{...verifiedSub,experiments:subData.experiments}:showPortable?{...alt,experiments:subData.experiments}:subData;
 const names={training:'训练中',loading:'准备数据',validation:'整图验证中',complete:'本轮训练完成',paused:'已暂停',failed:'已中断',timing:'推理测速中',scoring:'独立复核中',ready:'复核完成',calibration:'校准中',development:'推理优化中'};
 const state=names[r.stage]||r.stage;
 const steps=fmt(r.step||0)+' / '+fmt(r.steps||0)+(r.unit||' 步');
 const current=names[subData.stage]||subData.stage;
 const progress=fmt(subData.step||0)+' / '+fmt(subData.steps||0)+(subData.unit||' 步');
 if(studyData)renderSeedStudy();
 else for(const b of $$('.fourBrief'))b.textContent='20 万以内 · '+current+' · '+progress;
 if(page!=='four')return;
 el('sub200').hidden=false;el('subArchive').hidden=false;
 el('subLiveSelect').hidden=!available;
 if(available){
  txt('subActiveModel','当前实验 · '+(subData.name||current));
  txt('subVerifiedView','已复核主模型 · '+fmt(verifiedSub.n)+' 参数');
  const measured=subQualityStats(verifiedSub,'subSame');
  txt('subLiveCaption',showVerified?current+' · '+progress+' · '+clock(subData.updated):
      '主模型已测 328 张 · 平均损失 '+dec(measured.pooled,5)+' dB');
  for(const [id,view] of [['subActiveModel',false],['subVerifiedView',true]]){
   el(id).setAttribute('aria-pressed',String(showVerified===view));
   el(id).onclick=()=>{showVerified=view;subSpeedMode='subSame';renderSub()};
  }
 }
 el('subModelSelect').hidden=!alt;
 if(alt){
  for(const [id,second] of [['subPrimary',false],['subPortable',true]]){
   txt(id,(second?'备选 N · 速度优先':'主模型 S · 画质优先')+' · '+fmt(second?alt.n:subData.n)+' 参数');
   el(id).setAttribute('aria-pressed',String(second===showPortable));
   el(id).onclick=()=>{showPortable=second;subSpeedMode=second?'subTorch':'subSame';renderSub()};
  }
 }
 const tone={ready:'complete',complete:'complete',failed:'failed',paused:'paused'}[subData.stage]||'running';
 if(!disconnected&&!studyData)html('state',badge(tone,current));
 const latest=r.val?.at(-1),sp=r.speed||r.pilot?.speed||{};
 const pairedSpeeds=r.matched||r.pilot?.speed;
 const good=(id,text,ok)=>{txt(id,text);el(id).classList.toggle('mint',!!ok)};
 txt('subWhen',state+' · '+clock(r.updated));
 txt('subTask',(r.title||r.name)+' · '+(r.blocks?fmt(r.blocks)+' 个主块 · ':'')+(r.description||'单次前向，比较对象为完整八块 CUST-296K。'));
 good('subN',r.n?fmt(r.n):'—',r.n&&r.n<200000);
 const mode=(subSpeedMode==='subTorch'&&!r.native)?'subSame':subSpeedMode;
 const same=mode==='subSame'&&!!pairedSpeeds,native=mode==='subTorch'&&!!r.native;
 const test=subQualityStats(r,mode);
 if(test&&Number.isFinite(r.validation?.[mode]))el('subTask').textContent+=' 当前对照下的 DIV2K 验证损失为 '+dec(r.validation[mode],5)+' dB。';
 el('subBase').hidden=!pairedSpeeds;
 el('subTorch').hidden=!r.native;
 for(const id of ['subSame','subTorch','subOrig']){
  el(id).setAttribute('aria-pressed',String(mode===id));
  el(id).onclick=()=>{subSpeedMode=id;renderSub()};
 }
 const bounds=[];
 for(const k of [1,2]){
  const key=k===1?'720p':'1080p';
  const speed=native?r.native[key]:sp[key],paired=pairedSpeeds?.[key];
  const gain=same?paired.matched_gain:speed?.gain;
  const baseline=same?paired.matched_base:speed?.base;
  good('subSpeed'+k,speed?(gain>=0?'+':'')+dec(gain,1)+'%':'待测',speed&&gain>=50);
  txt('subSpeed'+k+'Note',speed?(r.pilot?'试测 ':'')+dec(speed.fps,2)+' FPS · 八块 '+dec(baseline,2):'目标 ≥ 50%');
  if(paired)bounds.push(key+' 为 '+dec(same?paired.matched_lo:speed.lo,1)+'% 至 '+dec(same?paired.matched_hi:speed.hi,1)+'%');
 }
 el('subInterval').hidden=!bounds.length;
 if(bounds.length)txt('subInterval',(same?'两边均用相同的 CUDA 优化。':native?'两边均用 GPU 上的原生 PyTorch。':'只有压缩版使用自定义 CUDA 算子。增幅包含实现差异。')+'帧率增幅的 95% 配对重采样区间在 '+bounds.join('，')+'。');
 subComparison(r,subData,alt);
 const loss=test?.pooled??(latest?-latest.delta:undefined);
 txt('subQualityLabel',test?((native&&r.torch_quality?'PyTorch':'CUDA')+' · 328 张平均损失'):'DIV2K 验证损失');
 good('subQuality',Number.isFinite(loss)?dec(loss,4)+' dB':'待测',Number.isFinite(loss)&&loss<.15);
 el('subFill').style.width=(100*(r.step||0)/Math.max(1,r.steps||1))+'%';
 txt('subProgress',state+' · '+steps+(r.stage==='validation'?' · '+fmt(r.processed)+' / '+fmt(r.total)+' 张':'')+(r.elapsed?' · 已用 '+duration(r.elapsed):'')+(r.cfg?.train?' · '+r.cfg.train:''));
 el('subTrain').hidden=!latest;
 subTrend(r.val);
 if(latest)html('subRows',r.val.slice().reverse().slice(0,10).map(v=>'<tr><td>'+fmt(v.step)+'</td><td>'+fmt(v.n)+'</td><td>'+dec(v.psnr,5)+'</td><td class="'+(v.delta>-.15?'mint':'')+'">'+dec(-v.delta,5)+'</td><td>'+dec(v.ssim,6)+'</td><td>'+(Number.isFinite(v.under)?fmt(v.under)+' / '+fmt(v.n):'—')+'</td><td>'+(Number.isFinite(v.top25)?dec(v.top25,5):'—')+'</td></tr>').join(''));
 if(latest)for(const row of el('subTrain').querySelectorAll('tr'))for(const cell of [...row.cells].slice(5))cell.hidden=!Number.isFinite(latest.top25);
 el('subSummary').hidden=!test;
 if(test){
  const bySet=test.groups.map(g=>'<tr><td>'+esc(g.name)+'</td><td>'+fmt(g.n)+'</td><td>'+dec(g.base,5)+'</td><td>'+dec(g.psnr,5)+'</td><td class="'+(g.loss<.15?'mint':'')+'">'+dec(g.loss,5)+'</td><td>'+dec(g.ssim,6)+'</td><td>'+fmt(g.under)+' / '+fmt(g.n)+'</td></tr>').join('');
  const interval=Number.isFinite(test.lo)&&Number.isFinite(test.hi)?'逐图平均的 95% 重采样区间为 '+dec(test.lo,5)+' 至 '+dec(test.hi,5)+' dB。':'';
  const qualityBase=native&&r.torch_quality?'两边均用原生 PyTorch':same&&Number.isFinite(r.test.matched_under)?'两边用同等 CUDA 优化':'压缩版 CUDA 对原八块 PyTorch';
  const above=test.groups.filter(g=>g.loss>=.15).map(g=>esc(g.name)+' 为 '+dec(g.loss,5)+' dB');
  const allMeans=above.length?' '+above.join('、')+'，超出单集目标。':' 五套测试集各自的平均损失均低于 0.15 dB。';
  html('subSummary','<p><strong>'+qualityBase+'</strong> · 五集等权损失 '+dec(test.macro,5)+' dB，逐图等权损失 '+dec(test.pooled,5)+' dB。'+interval+allMeans+'</p><div class="scroll"><table><thead><tr><th>测试集</th><th>图片</th><th>八块 PSNR</th><th>压缩后 PSNR</th><th>损失 dB</th><th>SSIM</th><th>低于 0.15 dB</th></tr></thead><tbody>'+bySet+'</tbody></table></div>');
  if(test&&r.audit){
   const both=same||native;
   const speedOK=same?r.audit.fps_matched:r.audit.fps_torch;
   const verdict=!both?'跨实现对照，增幅包含实现差异':!speedOK?'两档帧率未同时达标':above.length?'帧率达标，单集画质未全部达标':'参数、两档帧率和五集均值全部达标';
   const mark=document.createElement('strong');
   mark.id='subVerdict';mark.textContent=verdict+'。 ';
   if(both&&r.n<200000&&speedOK&&!above.length)mark.className='mint';
   el('subSummary').querySelector('p').prepend(mark);
  }
 }
 txt('subNotes',r.notes||'验证为 DIV2K 0801–0900 共 100 张整图。测速使用 RTX 3090 单张推理，按同一批次的八块基准计算增幅。五套标准测试集单独报告。');
 if(r.pilot)txt('subNotes','帧率是同结构试测值，使用 '+r.pilot.weights+' 在同一批 '+fmt(r.pilot.rounds)+' 张图上测得。训练完成后会用最终权重重新测速。验证损失来自当前训练的 100 张 DIV2K 整图。');
 if(r.cfg?.transition)el('subNotes').textContent+=' 前 '+fmt(r.cfg.transition)+' 步在训练时逐渐移除原分支，每次验证均只运行压缩模型。';
 if(r.cfg?.structure)el('subNotes').textContent+=' 低分辨率图块为 '+fmt(r.cfg.patch)+' × '+fmt(r.cfg.patch)+'，混合随机采样与细节区域采样。'+(r.cfg.kd===0?'损失按真实高清图计算。':'');
 if(r.cfg?.challenge)el('subNotes').textContent+=' 训练图块有 '+dec(100*r.cfg.bias,0)+'% 的概率从 6 张图的 24 个候选区域中挑选，优先学习参考模型能恢复、当前模型误差较大的细节。其余随机抽取。';
 if(test&&r.native&&r.timing_rounds)txt('subNotes',fmt(test.under)+' / 328 张图的单图损失低于 0.15 dB。采用 BT.601 亮度通道，去除高分辨率边界 4 像素。帧率用 '+fmt(r.timing_rounds)+' 张不同验证图交错测量，RTX 3090 单张 FP32，预热后计时，不含数据传输、读写和编解码。'+(native&&!r.torch_quality?' 此前只复测了 CUDA 版的画质。':''));
 if(latest&&Number.isFinite(latest.top25))el('subNotes').textContent+=' 难图固定为原八块相对双三次插值提升最大的 25 张验证图。单图达标数按全部 100 张统计。';
 if(r.stage==='training'&&r.step>0&&r.elapsed>0){
  const [prev,now]=r.losses||[];
  const overall=r.elapsed/r.step;
  const pace=prev&&now&&now.step>prev.step?(now.seconds-prev.seconds)/(now.step-prev.step):overall;
  const recent=pace>0&&pace<1.25*overall?pace:overall;
  const ratio=Math.min(.55,r.step/20000);
  const later=r.cfg?.checkpoints?.filter(i=>i>r.step).length||0;
  const eta=Math.max(0,r.steps-r.step)*(overall*ratio+recent*(1-ratio))+later*(r.blocks||7)*2;
  if(r.step>=200)el('subProgress').textContent+=' · 本阶段约剩 '+duration(eta);
 }
 const history=r.experiments||[];
 el('subHistory').hidden=!history.length;
 const source={stream:'DF2K 整图采样',mixed:'DF2K 图块',detailed:'DF2K 细节采样',div:'DIV2K 整图采样',tiles:'DIV2K 图块',transfer:'DF2K 整图输出蒸馏'};
 const regimen=v=>v.structure?'DF2K 细节采样 · '+fmt(v.patch)+' 像素':v.data==='transfer'&&v.kd===0?'DF2K 真实高清监督':(source[v.data]||v.data);
 if(history.length)html('subPrior',history.map(v=>'<tr><td>'+esc(v.name)+' · '+(v.middle==='center'?'中心卷积 + CP':v.middle==='dense'?'全卷积':'Tucker')+'</td><td>'+fmt(v.blocks)+'</td><td>'+fmt(v.n)+'</td><td>'+esc(regimen(v))+'</td><td>'+fmt(v.step)+'</td><td>'+dec(v.psnr,5)+'</td><td class="'+(v.loss<.15?'mint':'')+'">'+dec(v.loss,5)+'</td></tr>').join(''));
 el('subBench').hidden=!r.bench?.length;
 if(r.bench?.length){
  const pct=x=>Number.isFinite(x)?(x>=0?'+':'')+dec(x,1)+'%':'—';
  const base=r.bench[same?2:0];
  const label=same?'相对优化八块':'相对原八块';
  html('subBench','<table><thead><tr><th>推理版本</th><th>720p FPS</th><th>'+label+'</th><th>1080p FPS</th><th>'+label+'</th></tr></thead><tbody>'+r.bench.map((m,i)=>'<tr><td class="'+((native?i===1:m.chosen)?'cpMark':'')+'">'+esc(m.name)+'</td><td>'+dec(m.a,2)+'</td><td>'+pct(100*(m.a/base.a-1))+'</td><td>'+dec(m.b,2)+'</td><td>'+pct(100*(m.b/base.b-1))+'</td></tr>').join('')+'</tbody></table>');
 }
 const saved=r.verified;
 el('subSaved').hidden=!saved;
 if(saved){
  const test=subQualityStats(saved,'subSame'),sp=saved.speed;
  const label=Number.isFinite(saved.test.matched_under)?'两边同等 CUDA 优化':'压缩版 CUDA 对原八块 PyTorch';
  html('subSaved','<div class="panelTop"><h2>已复核版本 · '+fmt(saved.n)+' 参数</h2><span class="small push">'+label+'</span></div><p>720p 达到 '+dec(sp['720p'].fps,2)+' FPS，1080p 达到 '+dec(sp['1080p'].fps,2)+' FPS。五集等权损失 '+dec(test.macro,5)+' dB，328 张逐图等权损失 '+dec(test.pooled,5)+' dB。</p><p class="small">'+test.groups.map(g=>esc(g.name)+' '+dec(g.loss,4)+' dB').join(' · ')+'</p><p class="small">'+esc(saved.notes)+'</p>');
 }
 subDownloads(saved||r);
}
async function loadFour(){
 loadSeedStudy();
 if(fourPending||!['overview','compact','benchmark','four','logs'].includes(page))return;
 fourPending=true;
 try{
  const r=await fetch('/samples/four.json',{cache:'no-store',signal:AbortSignal.timeout(6000)});
  if(!r.ok)throw new Error('No four-block log');
  fourData=await r.json();fourStale=false;
  try{
   const sub=await fetch('/samples/sub200.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
   if(sub.ok){
    subData=await sub.json();
    if(subData.verified&&!hasVerifiedSub()){
     const saved=await fetch('/samples/sub200/verified.json',{cache:'no-store',signal:AbortSignal.timeout(3000)});
     if(saved.ok)verifiedSub=await saved.json();
    }
   }
  }catch{/* Original dashboard remains usable before the first new experiment. */}
  if(page==='four'&&Date.now()-fourFetchedAt>15000){
   fourFetchedAt=Date.now();
   try{
    const res=await fetch('/samples/four_analysis.json',{cache:'no-store',signal:AbortSignal.timeout(3500)});
    if(res.ok)fourAnalysis=await res.json();
   }catch{/* The running job can be viewed without its optional audit. */}
  }
 }catch{fourStale=true;}
 finally{fourPending=false;renderFour();if(page==='logs')renderLogs();}
}
let fourPlotMode='delta';
const alignFour=(pairs)=>pairs.map(p=>{
 const large=fourAnalysis?.review?.steps?.find(v=>v.step===p.step);
 const loc=fourAnalysis?.local_steps?.find(v=>v.step===p.step);
 return {...p,local:loc?.psnr,lssim:loc?.ssim,largeEffect:large,localEffect:loc?.plain};
});
for(const b of $$('[data-four-plot]'))b.addEventListener('click',()=>{
 fourPlotMode=b.dataset.fourPlot;
 for(const t of $$('[data-four-plot]'))t.setAttribute('aria-pressed',String(t===b));
 renderFour();
});
function fourChart(v,base,pairs){
 const w=el('fourPlot').clientWidth;
 if(!w)return;
 const delta=fourPlotMode==='delta',local=pairs.some(p=>Number.isFinite(p.local));
 const h=w<540?231:252,left=delta?64:50,right=29,top=15,bottom=32;
 const data=delta?pairs:[{step:0,plain:v.psnr,jepa:v.psnr,local:v.psnr},...pairs];
 const a=delta?-.020:Math.floor(Math.min(v.psnr,...pairs.flatMap(d=>[d.plain,d.jepa]),base)*5)/5;
 const b=delta ? .005 : Math.ceil((Math.max(v.psnr,...pairs.flatMap(d=>[d.plain,d.jepa]),base)+.025)*5)/5;
 const x=i=>left+(w-left-right)*i/Math.max(1,data.length-1),y=t=>top+(h-top-bottom)*(b-t)/(b-a);
 const count=delta?5:4;
 let s='<svg aria-hidden="true" viewBox="0 0 '+w+' '+h+'" font-size="12" fill="var(--mute)">';
 html('fourPlotLegend','<b>DIV2K 验证 · 100 张</b>'+(delta?'<span class="dash">普通组基线</span>':'<span class="dash">八主块</span><span>普通微调</span>')+'<span class="mint">大块 JEPA</span>'+(local?'<span class="amber">局部 JEPA</span>':''));
 for(let i=0;i<=count;i++){
  const val=a+(b-a)*i/count,at=y(val);
  s+='<line x1="'+left+'" x2="'+(w-right)+'" y1="'+at+'" y2="'+at+'" stroke="var(--line)"/><text x="'+(left-9)+'" y="'+(at+4)+'" text-anchor="end">'+dec(val,delta?3:2)+'</text>';
 }
 s+='<path d="M'+left+','+y(delta?0:base)+' H'+(w-right)+'" fill="none" stroke="var(--mute)" stroke-width="1.4" stroke-dasharray="5 5"/>';
 data.forEach((d,i)=>{s+='<text x="'+x(i)+'" y="'+(h-7)+'" text-anchor="middle">'+shortStep(d.step)+'</text>';});
 const items=[['plain','普通微调','var(--sky)'],['jepa','大块 JEPA','var(--mint)'],['local','局部 JEPA','var(--sun)']];
 for(const [k,title,color] of items){
  if((delta&&k==='plain')||(!local&&k==='local'))continue;
  const points=data.map((d,i)=>({t:d.step,px:x(i)+(delta&&local?(k==='jepa'?-3:3):0),value:delta?d[k]-d.plain:d[k],e:k==='local'?d.localEffect:d.largeEffect})).filter(p=>Number.isFinite(p.value));
  s+='<polyline points="'+points.map(p=>p.px+','+y(p.value)).join(' ')+'" stroke="'+color+'" stroke-width="2.2" fill="none"/>';
  for(const p of points){
   const v=y(p.value),cx=p.px,e=p.e;
   if(delta&&e){
    const line='M'+cx+','+y(e.lo)+' V'+y(e.hi)+' M'+(cx-4)+','+y(e.lo)+' h8 M'+(cx-4)+','+y(e.hi)+' h8';
    s+='<path d="'+line+'" fill="none" stroke-width="1.6" stroke="'+color+'"/>';
   }
   const annotation=fmt(p.t)+' 步 · '+title+(delta?' 减普通组 ':' ')+dec(p.value,5)+' dB'+(delta&&e?'，95% 区间 ['+dec(e.lo,5)+', '+dec(e.hi,5)+']':'');
   const radius=delta?3.6:k==='plain'?6:k==='jepa'?4:2;
   s+='<circle cx="'+cx+'" cy="'+v+'" r="'+radius+'" stroke="'+color+'" stroke-width="2" fill="var(--card)"><title>'+annotation+'</title></circle>';
  }
 }
 html('fourPlot',s+'</svg>');
 el('fourPlot').setAttribute('aria-label',delta?'大块和局部 JEPA 相对普通微调的 PSNR 差值，单位 dB。数据见下表。':'各方法的绝对 PSNR 对比，单位 dB。数据见下表。');
 txt('fourPairNote',(delta?'纵轴为 JEPA 减普通微调的 Y-PSNR 差值（dB），误差线为逐图配对重采样的 95% 区间，正值表示改善。':'纵轴为整图 Y-PSNR（dB），两版 JEPA 与普通组的曲线几乎重合。')+'横轴按验证节点等距排列，同一步数共用相同训练样本，JEPA 另做遮挡预测。');
}
const fourKinds={local:'局部 JEPA',jepa:'大块 JEPA',response:'教师输出蒸馏',plain:'普通恢复',anneal:'渐进移除主块',both:'蒸馏与局部 JEPA',ridge:'卷积校准',prune:'直接裁剪'};
let fourMetric='psnr';
function renderFourTest(){
 const f=fourAnalysis?.final_report;
 el('fourFinal').hidden=!f;
 if(!f)return;
 const label=f.name,s=f.pooled,v=f.valid,eff=s.effects[label+'_vs_eight'],speed=f.speed['180x320'];
 const ds=fourMetric==='diff',unit=fourMetric==='ssim'?'SSIM':'PSNR',digits=unit==='SSIM'?6:4;
 const k=unit.toLowerCase(),column=ds?['测试集','张数','大块 Δ dB','大块 95% 区间','局部 Δ dB','局部 95% 区间']:['测试集','张数','八块','直接裁剪','普通 8k','大块 JEPA 8k','局部 JEPA 8k','选定四块','四块 − 八块'];
 const sh=100*speed.saved;
 txt('fourConclusion','选定四块的平均 Y-PSNR 为 '+dec(s.means[label].psnr,4)+' dB，八块为 '+dec(s.means.eight.psnr,4)+' dB。四块'+(eff.delta<0?'低 ':'高 ')+dec(Math.abs(eff.delta),4)+' dB。输出 720p 时，推理中位耗时从 '+dec(speed.ms8,2)+' ms 降至 '+dec(speed.ms4,2)+' ms，缩短 '+dec(sh,1)+'%。');
 html('fourTableHead','<tr>'+column.map(c=>'<th scope="col">'+esc(c)+'</th>').join('')+'</tr>');
 const interval=e=>'['+dec(e.lo,5)+', '+dec(e.hi,5)+']';
 html('fourTableRows',[...Object.entries(f.groups),['逐图平均',s]].map(([name,t])=>{
  const vals=ds?['jepa','local'].flatMap(key=>{const e=t.effects[key+'_vs_plain'];return [diff(e.delta,5),interval(e)];}):
    [...['eight','direct','plain','jepa','local',label].map(j=>dec(t.means[j][k],digits)),diff(t.means[label][k]-t.means.eight[k],digits)];
  return '<tr><th scope="row">'+esc(name)+'</th><td>'+fmt(t.n)+'</td>'+vals.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
 }).join(''));
 const a=s.effects.jepa_vs_plain,b=s.effects.local_vs_plain;
 html('fourTestEffect','同一裁剪起点、相同的 8,000 步输入。大块 JEPA 相对普通组 '+diff(a.delta,5)+' dB，局部 JEPA '+diff(b.delta,5)+' dB。两者训练计算量更大。');
 txt('fourTestProtocol',ds?'各行均为 JEPA 减普通组的 Y-PSNR。以图像为单位配对重采样 20,000 次，合计时保留各集合原有张数。区间未包含训练随机性。':
  '表中为 Y-'+unit+(k==='psnr'?'（dB）':'')+'。五套数据共 328 张，按图像等权。8 位 RGB 转 BT.601 Y，去掉 4 个高分辨率边界像素。选定模型累计训练 '+fmt(f.steps)+' 步，依据 DIV2K 100 张整图验证选出，验证 PSNR 为 '+dec(v.means[label].psnr,5)+' dB。');
 txt('fourOrigin','权重来源为 '+f.chain.map(c=>(fourKinds[c.method]||c.name)+(c.steps?' '+fmt(c.steps)+' 步':'')).join(' → ')+'。导出只含四块推理模型，文件 '+fmt(f.size)+' 字节。模型 SHA256 为 '+f.sha+'。');
 html('fourTimings',Object.entries(f.speed).map(([shape,b])=>'<tr><td>'+esc(shape.replace('x',' × '))+'</td><td>'+dec(b.ms8,3)+'</td><td>'+dec(b.ms4,3)+'</td><td>'+dec(b.speedup,2)+'×</td><td>'+dec(b.memory8,1)+'</td><td>'+dec(b.memory4,1)+'</td></tr>').join(''));
 txt('fourSpeedProtocol',f.device+'，单张 FP32，关闭 TF32，随机交替 13 轮取中位数。计时不含解码和数据传输。显存为前向分配峰值相对空闲起点的增量。');
}
for(const b of $$('[data-four-metric]'))b.addEventListener('click',()=>{
 fourMetric=b.dataset.fourMetric;
 for(const button of $$('[data-four-metric]'))button.setAttribute('aria-pressed',String(b===button));
 renderFourTest();
});
function renderFourProbes(a){
 const prior=a.spatial_prior,m=a.mechanism?.methods;
 el('fourProbe').hidden=!(m&&prior);
 if(!m||!prior)return;
 const v=prior.distances;
 const rows=[['大块 JEPA',m.large.matched,m.large.spatial_shuffle],['局部 · 未训练的四块与邻域均值',v.start_prior,v.start_prior_reversed],['局部 · 训练后的四块与邻域均值',v.trained_prior,v.trained_prior_reversed],['局部 · 加入训练好的预测器',v.trained_full,v.trained_full_reversed]];
 html('fourProbeTable',rows.map(([label,x,y])=>'<tr><td>'+label+'</td><td>'+dec(x,5)+'</td><td>'+dec(y,5)+'</td><td>'+dec(y-x,5)+'</td></tr>').join(''));
 txt('fourProbeText','固定局部编码器，加入训练好的预测器后，原位置的平均余弦距离从 '+dec(v.trained_prior,4)+' 降到 '+dec(v.trained_full,4)+'，其中 '+prior.wins+' / '+prior.n+' 张改善。');
 txt('fourProbeNote','第 '+fmt(prior.step)+' 步在线学生，取验证图中央的 64 × 64 低清裁块。位置倒置指同一张图的目标特征旋转 180°。距离越低表示越接近教师。两种 JEPA 的目标网格不同，请在同一行比较位置变化。此表不衡量超分质量。');
}
function renderFourAnalysis(r,pairs){
 const a=fourAnalysis;
 if(!a)return;
 renderFourTest();
 renderFourProbes(a);
 const v=a.ridge,prior=a.review?.steps?.at(-1),cost=a.flops?.['180x320'];
 el('fourCI').hidden=!prior;
 if(prior){
  const loc=a.local_steps?.at(-1)?.plain;
  const part=(name,p)=>name+'有 '+p.wins+' 张领先、'+p.losses+' 张落后，区间为 ['+dec(p.lo,5)+', '+dec(p.hi,5)+'] dB。';
  txt('fourCI',fmt(prior.step)+' 步相对普通组，'+part('大块 JEPA ',prior)+(loc?part('局部 JEPA ',loc):'')+'区间仅反映图像抽样差异。');
 }
 el('fourCalibration').hidden=!v;
 if(v)txt('fourCalibration','另用训练裁块做岭回归，保留第 '+v.keep.join('、')+' 块，拟合到原第 '+v.target.join('、')+' 块的输出。验证达到 '+dec(v.psnr,5)+' dB，比保留 1、2、7、8 块直接裁剪高 '+dec(v.paired.delta,5)+' dB，改善 '+v.paired.wins+' / 100 张。两组都没有做梯度训练。');
 el('fourCost').hidden=!cost;
 if(v?.matched)txt('fourCalibration','另一组保留第 '+v.keep.join('、')+' 块，拟合到原第 '+v.target.join('、')+' 块的输出。相同保留层下，仅用训练裁块做岭回归校准，验证 '+dec(v.matched.before,5)+' → '+dec(v.psnr,5)+' dB，增加 '+dec(v.matched.delta,5)+' dB，改善 '+v.matched.wins+' / 100 张。相比表中最佳直接裁剪高 '+dec(v.paired.delta,5)+' dB。');
 if(cost)txt('fourCost','180 × 320 → 720 × 1280 · 主要卷积与矩阵运算 '+dec(cost.eight,2)+' → '+dec(cost.four,2)+' GFLOPs，减少 '+dec(100*cost.saved,2)+'%。乘加计两次运算，未计排序等开销。');
 const multi=a.replications,ln=a.long_comparison;
 const repeats=multi&&multi.jepa.entries.length>1;
 el('fourSeedNote').hidden=!repeats;
 el('fourReplications').hidden=!repeats;
 if(repeats){
  html('fourSeedRows',multi.jepa.entries.map(entry=>{
   const local=multi.local.entries.find(e=>e.seed===entry.seed);
   return '<tr><td>'+esc(entry.seed)+'</td><td>'+dec(entry.plain,5)+'</td><td>'+dec(entry.candidate_score,5)+'</td><td>'+diff(entry.delta,5)+'</td><td>'+dec(local?.candidate_score,5)+'</td><td>'+diff(local?.delta,5)+'</td></tr>';
  }).join(''));
  const line=(n,k)=>n+'在 '+k.entries.length+' 个训练种子上平均 '+(k.mean.delta>=0?'+':'')+dec(k.mean.delta,5)+' dB';
  txt('fourSeedNote','相对各自的普通微调，'+line('大块 JEPA ',multi.jepa)+(multi.local.entries.length>1?'，'+line('局部 JEPA ',multi.local):'')+'。每组都是 8,000 步，原始对照的独立结果保留在上方。');
 }
 el('fourLongNote').hidden=!ln?.summary;
 if(ln?.summary)txt('fourLongNote',ln.summary);
 const stages=a.stages||[];
 el('fourArchive').hidden=stages.length===0;
 if(stages.length){
  html('fourHistory',stages.map(s=>'<tr><td>'+esc(fourKinds[s.method]||s.method)+' · '+esc(s.name)+'</td><td>'+fmt(s.steps)+'</td><td>'+dec(s.run.psnr,5)+'</td><td>'+diff(s.run.delta,5)+'</td><td>'+dec(s.run.ssim,6)+'</td><td>'+esc(s.init||'独立训练')+'</td></tr>').join(''));
  const loc=stages.find(s=>s.name==='local01');
  txt('fourHistoryNote',loc?.paired?'局部 JEPA 和普通组重放相同的 8,000 步输入。局部组减普通组为 '+dec(loc.paired.delta,5)+' dB，95% 逐图配对区间 ['+dec(loc.paired.lo,5)+', '+dec(loc.paired.hi,5)+'] dB。其他训练预算单列。':'各行按本轮新增步数记录。训练起点和总预算不同，请分别解读。');
 }
}
function renderFourExtra(r,pairs){
 const wrap=el('fourExtra'),c=r.extra_cfg,point=r.point||{};
 const list=[];
 if(r.paused_result&&r.stage==='replica_paused'){
  const z=r.paused_result;
  const rows=z.rows.map(v=>'<tr><td>'+esc(v.title)+'</td><td>'+fmt(v.params)+'</td><td>'+dec(v.psnr,4)+'</td><td>'+dec(v.ssim,5)+'</td><td>'+diff(v.delta,4)+'</td></tr>').join('');
  wrap.hidden=false;
  html('fourExtra','<article class="panel cpBox" id="fourPauseSummary"><div class="panelTop"><h2>八块减到四块 · 压缩结果</h2><span class="small push">DIV2K · 100 张</span></div><p>四块模型保留 181,353 个参数，减少 38.73%。校准后普通微调 8,000 步，平均 PSNR 比八块低 '+dec(-z.rows.at(-1).delta,4)+' dB。该模型未使用 JEPA。</p><div class="scroll"><table><thead><tr><th>模型</th><th>参数量</th><th>Y-PSNR</th><th>Y-SSIM</th><th>Δ 八块 dB</th></tr></thead><tbody>'+rows+'</tbody></table></div><p class="small">同一批 DIV2K 验证图 100 张。输出 720p 时主要计算量从 84.41 降到 52.33 GFLOPs。五套测试集尚未评测四块版。追加对照已在 '+fmt(r.step)+' 步暂停。<a id="fourCsvDownload" download="div2k_results.csv">下载对照表</a></p><p class="small" style="overflow-wrap:anywhere">本地推理包位于项目目录下的 runs/x4/four/validation_export/CUST-181K-x4.zip</p></article>');
  const csv=['模型,参数量,PSNR,SSIM,相对八块dB,张数',...z.rows.map(v=>[v.title,v.params,v.psnr,v.ssim,v.delta,v.n].join(','))].join('\r\n');
  el('fourCsvDownload').href='data:text/csv;charset=utf-8,'+encodeURIComponent('\uFEFF'+csv);
  return;
 }
 if(c){
  const rows=r.extra_valid||[];
  const repeated=c.method==='repeat';
  const kind=c.architecture?fmt(c.blocks)+' 块 · '+fmt(c.parameters)+' 参数'+(c.architecture==='lite'?' · 单步上采样':''):repeated?'重复配对 · 大块 JEPA':fourKinds[c.method]||c.method;
  const progress=r.stage==='tune_validation'||r.stage==='replica_paired_validation'?'正在验证 '+fmt(point.completed)+' / '+fmt(point.total)+' 张。':'';
  const elapsed=Number(r.elapsed),left=(r.steps-r.step)*elapsed/Math.max(1,r.step);
  const eta=r.step>=500&&left>0&&['replica_training','tuning'].includes(r.stage)?'，按本轮平均速度估计还需约 '+fmt(Math.max(1,Math.round(left/60)))+' 分钟':'';
  const stats=Number.isFinite(elapsed)?'<p class="small">本轮已用 '+duration(elapsed)+eta+'。每批 '+fmt(c.batch)+' 张 '+fmt(c.patch)+' × '+fmt(c.patch)+' 低清图块，随机种子 '+esc(c.seed)+'。'+(c.bank_seed!=null?'训练图来自 DIV2K 800 张和去重的 Flickr2K 2,591 张。':'')+'</p>':'';
  const note=c.method==='local'?'遮挡面积保持 25%，将每个 16 × 16 大区域换成分散的 2 × 2 小区域。学生从可见邻域预测遮挡位置的 30 维目标，保留低清网格的空间分辨率。辅助损失权重为 '+c.aux+'。':c.description||'沿用四主块推理结构。训练用 DIV2K 800 张，验证 100 张。';
  const paired=c.replay==='pair01'||c.same_crops==='pair01';
  const header=repeated?'<th>同种子普通组</th><th>Δ 普通组</th>':paired?'<th>原普通组</th><th>原 JEPA 组</th><th>Δ 普通组</th>':'';
  const body=rows.slice().reverse().map(v=>{
   const p=pairs.find(d=>d.step===v.step);
   const comp=repeated?'<td>'+dec(v.comparison,5)+'</td><td>'+diff(v.psnr-v.comparison,5)+'</td>':paired?'<td>'+dec(p?.plain,5)+'</td><td>'+dec(p?.jepa,5)+'</td><td>'+diff(v.psnr-p?.plain,5)+'</td>':'';
   return '<tr><td>'+fmt(v.step)+'</td><td>'+dec(v.psnr,5)+'</td>'+comp+'<td>'+diff(v.delta,5)+'</td><td>'+dec(v.ssim,6)+'</td></tr>';
  }).join('');
  const table=body?'<div class="scroll"><table><thead><tr><th>步数</th><th>'+esc(kind)+' PSNR</th>'+header+'<th>Δ 八主块</th><th>SSIM</th></tr></thead><tbody>'+body+'</tbody></table></div>':'';
  list.push('<article class="panel cpBox" id="fourFollowup"><div class="panelTop"><h2>'+esc(kind)+' · '+esc(c.name)+'</h2><span class="small push">每组 '+fmt(c.steps)+' 步 · DIV2K 验证</span></div><p>'+esc(progress+note)+'</p>'+stats+table+'</article>');
 }
 wrap.hidden=!list.length;
 html('fourExtra',list.join(''));
}
let speedKey='fps';
for(const b of $$('[data-sr-size]'))b.addEventListener('click',()=>{
 speedKey=b.dataset.srSize;
 for(const c of $$('[data-sr-size]'))c.setAttribute('aria-pressed',String(c===b));
 speedPlot(fourAnalysis?.recovery);
});
el('speedSource').addEventListener('change',()=>speedPlot(fourAnalysis?.recovery));
function speedPlot(rec){
 const select=el('speedSource'),test=rec?.holdout;
 select.options[1].disabled=select.options[2].disabled=!test;
 const pick=test?test[select.value]?.means:null;
 const labels={eight:'八块',four:'原四块',fast:'四块续训',wide:'四块扩窗',lite:'轻量头',views:'四块 ×8',six:'六块',seven:'七块',sevenplus:'七块续训'};
 const data=(rec?.rows||[]).filter(v=>labels[v.label]&&v[speedKey]>0).map(v=>{
  const t={eight:'parent',four:'original'}[v.label]||v.label;
  return {label:v.label,name:labels[v.label],fps:v[speedKey],loss:-(pick?pick[t]?.delta:v.delta),title:v.title};
 }).filter(v=>Number.isFinite(v.loss));
 el('speedPlotWrap').hidden=data.length<3;
 const w=el('speedPlot').clientWidth;
 if(w<150||data.length<3)return;
 const h=w<500?300:265,l=44,r=w-10,t=31,b=h-30;
 const hi=Math.max(.4,Math.ceil(10*Math.max(...data.map(v=>v.loss)))/10);
 const unit=speedKey==='fps'?5:2,limit=unit*Math.ceil(Math.max(...data.map(v=>v.fps))/unit+.12);
 const x=v=>l+(r-l)*v/limit,y=v=>t+(b-t)*v/hi;
 let s='<svg aria-hidden="true" viewBox="0 0 '+w+' '+h+'" font-size="12" fill="var(--mute)">';
 s+='<rect fill="var(--mint)" opacity=".07" x="'+l+'" y="'+t+'" width="'+(r-l)+'" height="'+(y(.15)-t)+'"/>';
 s+='<text x="0" y="14">损失 dB ↓</text><text text-anchor="end" x="'+r+'" y="14">帧率 FPS →</text>';
 for(let i=0;i<=Math.round(hi*10);i++){
  const p=y(i/10);
  s+='<path d="M'+l+' '+p+'H'+r+'" stroke="var(--line)"/><text x="'+(l-8)+'" y="'+(p+4)+'" text-anchor="end">'+dec(i/10,2)+'</text>';
 }
 for(let i=0;i<=limit;i+=unit*(w<420?2:1)){
  s+='<text x="'+x(i)+'" y="'+(b+21)+'" text-anchor="middle">'+i+'</text>';
 }
 s+='<path d="M'+l+' '+y(.15)+'H'+r+'" stroke="var(--mint)" stroke-dasharray="5 4"/><text x="'+(l-8)+'" y="'+(y(.15)+4)+'" text-anchor="end" fill="var(--mint)">0.15</text>';
 const used=data.map(v=>[x(v.fps)-6,y(v.loss)-6,x(v.fps)+6,y(v.loss)+6]);
 for(const a of data){
  const cx=x(a.fps),cy=y(a.loss),col=a.label==='eight'?'var(--sky)':a.loss<.15?'var(--mint)':'var(--sun)';
  const desc=esc(a.title)+' · '+dec(a.fps,2)+' FPS · 损失 '+dec(a.loss,5)+' dB';
  s+='<circle cx="'+cx+'" cy="'+cy+'" r="4.5" fill="'+col+'"><title>'+desc+'</title></circle>';
  const tw=a.name.length*12+3;
  for(const [dx,dy] of [[9,0],[-tw-9,0],[-tw/2,-15],[-tw/2,16],[9,15],[-tw-9,15],[-tw-9,-15],[9,-15],[-tw/2,31],[-tw/2,-31]]){
   const X=cx+dx,Y=cy+dy;
   if(X<l||X+tw>r||Y<t-6||Y>b+3||used.some(q=>X+tw>q[0]&&Y+8>q[1]&&X<q[2]&&Y-8<q[3]))continue;
   if(Math.abs(dy)>12)s+='<path d="M'+cx+' '+cy+'L'+Math.max(X,Math.min(X+tw,cx))+' '+(Y-8*Math.sign(dy))+'" stroke="'+col+'" opacity=".6"/>';
   s+='<text x="'+X+'" y="'+(Y+4)+'" fill="var(--ink)">'+a.name+'</text>';
   used.push([X,Y-8,X+tw,Y+8]);break;
  }
 }
 html('speedPlot',s+'</svg>');
 const ok=data.filter(v=>v.label!=='eight'&&v.loss<.15).sort((a,b)=>b.fps-a.fps)[0];
 txt('speedCaption','图中展示主要结构，存储压缩版见下表。绿色区域内损失小于 0.15 dB。'+(ok?'图中达标的压缩模型里「'+ok.title+'」实测最快，达到 '+dec(ok.fps,2)+' FPS。':'当前口径下，图中压缩模型均未达标。'));
}
function fourHoldout(rec){
 const h=rec?.holdout,rows=rec?.rows||[],store=Object.values(rec?.storage||{});
 const title=label=>rows.find(r=>r.label===({parent:'eight',original:'four'}[label]||label))?.title||label;
 const dicts=store.filter(v=>v.indices);
 el('fourStorageNote').hidden=!store.length;
 if(store.length)txt('fourStorageNote','参数量按实际推理的稠密结构计。INT8 存储与码本共享都在加载时解码为 FP32。'+
  [...new Set(dicts.map(v=>fmt(v.dense)+' 个位置共享 '+fmt(v.active)+' 个浮点系数，另有 '+fmt(v.indices)+' 字节索引。'))].join(''));
 el('fourHoldout').hidden=!h;
 if(!h)return;
 const cols=[['五集等权',h.macro],['逐图等权',h.pooled],...Object.entries(h.groups)];
 const passed=h.labels.filter(tag=>h.macro.means[tag].passes_threshold&&h.pooled.means[tag].passes_threshold);
 txt('fourHoldoutIntro','八块基准的五集等权 PSNR 为 '+dec(h.macro.means.parent.psnr,4)+' dB，逐图等权为 '+dec(h.pooled.means.parent.psnr,4)+' dB。'+(passed.length?'两种平均均达标的方案为'+passed.map(tag=>'「'+title(tag)+'」').join('和')+'。':'两种平均均达标的方案为零。'));
 html('fourHoldoutHead','<tr><th>测试方案</th>'+cols.map(([s,g])=>'<th>'+esc(s)+' · '+g.n+'</th>').join('')+'</tr>');
 const csv=[['方案','统计方式','图像数','Y-PSNR','相对八块 dB','Y-SSIM']];
 html('fourHoldoutRows',h.labels.map(tag=>{
  const body=cols.map(([label,g])=>{
   const v=g.means[tag];
   csv.push([title(tag),label,g.n,v.psnr,v.delta,v.ssim]);
   return '<td title="PSNR '+dec(v.psnr,5)+' dB · SSIM '+dec(v.ssim,6)+'"><span class="'+(v.passes_threshold?'mint':'')+'">'+(tag==='parent'?'基准':dec(v.delta,4))+'</span></td>';
  });
  return tag==='parent'?'':'<tr><td>'+esc(title(tag))+'</td>'+body.join('')+'</tr>';
 }).join(''));
 el('fourTestDownload').href='data:text/csv;charset=utf-8,'+encodeURIComponent('\uFEFF'+csv.map(r=>r.join(',')).join('\r\n'));
}
function fourTarget(r,base){
 const a=fourAnalysis,rec=a?.recovery;
 fourHoldout(rec);
 speedPlot(rec);
 const init=r.paused_result?.rows?.at(-1)?.psnr??30.36742341995239;
 const active=!r.extra_cfg?.architecture&&(r.extra_cfg?.method==='plain'||r.extra_cfg?.method==='response')?(r.extra_valid||[]):[];
 const runs=(a?.stages||[]).filter(s=>['plain','response'].includes(s.method));
 const best=Math.max(init,...active.map(v=>v.psnr),...runs.map(s=>s.run.psnr),rec?.single??init);
 const gap=base-best,threshold=base-.15,pct=Math.max(0,Math.min(100,(best-init)/(threshold-init)*100));
 txt('fourGoalWhen','更新于 '+clock(r.updated)+' · DIV2K 验证 100 张');
 txt('fourPlain',dec(best,5));txt('fourPlainNote','相对八块 '+dec(-gap,5)+' dB');
 txt('fourGoalText','八块基准 '+dec(base,5)+' dB，目标为损失小于 0.15 dB。四块当前最佳 '+dec(best,5)+' dB，'+(gap<.15?'已达标。':'还需提高超过 '+dec(gap-.15,5)+' dB。'));
 el('fourGoalFill').style.width=pct+'%';
 txt('fourGoalInfo','从校准版 '+dec(init,5)+' dB 起算，目标线 '+dec(threshold,5)+' dB。累计追回所需增益的 '+dec(pct,1)+'%。只计单次推理，验证集用于选型。');
 const items=rec?.rows||[];
 el('fourRoutes').hidden=!items.length;
 if(items.length)html('fourRouteData',items.map(v=>'<tr><td>'+esc(v.title)+'</td><td>'+fmt(v.params)+'</td><td>'+dec(v.psnr,5)+'</td><td>'+dec(v.psnr-base,5)+'</td><td>'+dec(v.ssim,6)+'</td><td>'+dec(v.fps,2)+'</td><td>'+dec(v.full,2)+'</td><td>'+(v.label==='eight'?'基准':v.qualified?'<span class="mint">达标</span>':'未达标')+'</td></tr>').join(''));
 const smallest=items.filter(v=>v.qualified&&v.passes===1).sort((a,b)=>a.params-b.params||b.psnr-a.psnr)[0];
 el('fourQuality').hidden=!smallest;
 if(smallest)txt('fourQuality','DIV2K 验证集上，单次推理达标且参数最少的是「'+smallest.title+'」，共 '+fmt(smallest.params)+' 个参数，较八块少 '+dec(100*(1-smallest.params/296013),2)+'%。'+(rec?.holdout?'五套测试集的表现见下表。':'横线表示暂未测速。'));
 const stats=a?.latency?.shapes;
 el('fourPerf').hidden=!stats;
 if(!stats)return;
 const s=stats['180x320'];
 const current=items.find(v=>v.params===181353&&v.passes===1&&v.fps&&Math.abs(v.psnr-best)<.00001);
 txt('fourJepa',dec(current?.fps??(1000/s.four.ms),2));
 txt('fourJepaNote',current?'最佳四块 · '+dec(1000/current.fps,2)+' ms':'初始四块 · '+dec(s.four.ms,2)+' ms');
 const rows=Object.entries(stats).filter(([k])=>['180x320','270x480','360x640'].includes(k));
 html('fourPerfData',rows.map(([shape,o])=>{
  const [h,w]=shape.split('x').map(Number);
  return '<tr><td>'+w*4+' × '+h*4+'</td><td>'+w+' × '+h+'</td><td>'+dec(1000/o.eight.ms,2)+'</td><td class="mint">'+dec(1000/o.four.ms,2)+'</td><td>'+dec(o.four.ms,2)+' ms</td><td>'+dec(o.speedup,2)+'×</td></tr>';
 }).join(''));
 txt('fourPerfNote','此表为首轮独立测速，使用'+(rec?.timedName||'原四块校准版 ridge01')+'。跨模型比较请看上方同轮复测。GPU 上预置输入，关闭 TF32，交替运行 13 轮，以单帧耗时中位数计算 FPS，不含解码和数据传输。');
}
function renderFour(){
 const r=fourData;
 if(!r){if(page==='four'&&fourStale)txt('fourNow','暂时无法读取四主块实验记录');return;}
 const stages={prune:'筛选主块',screened:'筛选完成',validation:'验证初始化',loading:'载入数据',training:'双组训练',paired_validation:'整图验证',paired_complete:'双组完成',paused:'已暂停',failed:'实验中断',tuning:'继续训练',tune_validation:'恢复验证',tuned:'恢复完成',testing:'正式测试',reported:'测试完成'};
 stages.extra_loading='加载训练数据';
 stages.long_complete='本轮完成';
 stages.recovery_complete='整图复核完成';
 stages.fps_running='推理测速中';
 stages.fps_done='推理测速完成';
 stages.holdout='五套测试集复核中';
 stages.holdout_done='五套测试集已完成';
 stages.locked_validation='复核验证';
 Object.assign(stages,{replica_loading:'加载数据',replica_training:'重复配对',replica_paired_validation:'重复验证',replica_paired_complete:'本次重复完成',replica_paused:'已暂停'});
 const finished=['paired_complete','tuned','long_complete','reported','replica_paired_complete','replica_paused','paused','recovery_complete','holdout_done','fps_done'].includes(r.stage);
 const stale=fourStale||(!finished&&Date.now()-new Date(r.updated).getTime()>270000);
 const status=stale?'等待更新':stages[r.stage]||'准备中';
 const isScoring=['testing','locked_validation','reported','recovery_complete','holdout','holdout_done'].includes(r.stage);
 const unit=r.stage.startsWith('fps_')?' 组':isScoring?' 张':' 步';
 const brief=status+' · '+fmt(r.step)+' / '+fmt(r.steps)+unit;
 for(const el of $$('.fourBrief'))el.textContent=brief;
 if(page!=='four')renderSub();
 if(page!=='four')return;
 const cfg=r.training||{},point=r.point||{};
 if(!disconnected)html('state',badge(stale||r.stage.endsWith('paused')?'paused':r.stage==='failed'?'failed':finished?'complete':'running',status));
 txt('fourCount',fmt(r.params));
 txt('fourSaved','比八主块少 '+fmt(r.baseline_params-r.params)+' 个 · '+dec(100*(1-r.params/r.baseline_params),2)+'%');
 txt('fourPhase',r.stage==='tuning'&&r.extra_cfg?.method==='local'?'局部 JEPA 训练':status);
 txt('fourStep',fmt(r.step));
 txt('fourSteps','/ '+fmt(r.steps)+unit);
 el('fourBar').style.width=(100*r.step/Math.max(r.steps,1))+'%';
 txt('fourWhen',(stale?'最后记录 ':'更新于 ')+clock(r.updated)+' · '+(cfg.device||'RTX 3090'));
 const direct=r.valid||[],v=direct.at(-1);
 if(!v)return;
 const ref=v.reference,refssim=v.ssim_ref;
 const results=r.runs||[],pairs=[];
 for(const item of results.filter(d=>d.arm==='plain')){
  const j=results.find(d=>d.step===item.step&&d.arm==='jepa');
  if(j)pairs.push({step:item.step,plain:item.psnr,ssim:item.ssim,jepa:j.psnr,jssim:j.ssim});
 }
 const last=pairs.at(-1);
 renderSub();
 renderFourAnalysis(r,pairs);
 renderFourExtra(r,pairs);
 const stepText=last?fmt(last.step)+' 步':'尚未配对';
 fourTarget(r,ref);
 const progress=r.stage==='paired_validation'?'正在验证'+(point.arm==='plain'?'普通恢复':'JEPA')+'组，'+fmt(point.completed)+' / '+fmt(point.total)+' 张。':'';
 const allPairs=alignFour(pairs);
 const lc=allPairs.at(-1)?.local;
 const change=d=>(d>=0?'高 ':'低 ')+dec(Math.abs(d),5)+' dB';
 const current=last?'首次对照 · '+stepText+'。相对普通微调，大块 JEPA '+change(last.jepa-last.plain)+(Number.isFinite(lc)?'，局部 JEPA '+change(lc-last.plain):'')+'。':'等待两组完成首次整图验证。';
 txt('fourNow',progress+current+'八主块基准为 '+dec(ref,5)+' dB。');
 fourChart(v,ref,allPairs);
 const records=[...allPairs].reverse();
 records.push({step:0,plain:v.psnr,jepa:v.psnr,local:v.psnr,ssim:v.ssim,jssim:v.ssim,lssim:v.ssim});
 html('fourRows',records.map(d=>'<tr><td>'+(d.step?fmt(d.step):'0 · 同一起点')+'</td><td>'+dec(d.plain,5)+'</td><td>'+dec(d.jepa,5)+'</td><td>'+dec(d.local,5)+'</td><td>'+diff(d.jepa-d.plain,5)+'</td><td>'+diff(d.local-d.plain,5)+'</td><td>'+dec(d.ssim,6)+'</td><td>'+dec(d.jssim,6)+'</td><td>'+dec(d.lssim,6)+'</td></tr>').join(''));
 const keep=v.keep.split('');
 html('fourSelection',Array.from({length:8},(_,i)=>'<span class="'+(keep.includes(String(i+1))?'keep':'')+'">'+(i+1)+'</span>').join(''));
 txt('fourScreen','保留原第 '+keep.join('、')+' 块。用 64 个 DIV2K 训练图块筛选了全部 70 种组合。下表报告 100 张验证图的整图结果。');
 const cuts=[{title:'八主块基准',psnr:ref,ssim:refssim,delta:0,n:100},...direct.map(d=>({...d,title:'保留 '+d.keep.split('').join('、')}))];
 html('fourCuts',cuts.map((d,i)=>'<tr><td>'+esc(d.title)+'</td><td>'+fmt(i?r.params:r.baseline_params)+'</td><td>'+dec(d.psnr,5)+'</td><td>'+diff(d.delta,5)+'</td><td>'+dec(d.ssim,6)+'</td><td>'+fmt(d.n)+'</td></tr>').join(''));
 txt('fourProtocol','训练集 800 张，低清裁块 '+cfg.patch+' × '+cfg.patch+'，批量 '+cfg.batch+'，辅助损失权重 '+cfg.aux+'。固定在 '+fmt(cfg.steps)+' 步比较。只使用验证集选模型，五套测试集不参与调参。');
}
new ResizeObserver(()=>{if(page==='four')renderFour();}).observe(el('fourPlot'));
const titles={overview:'超分训练监控',compact:'CUST 轻量化',four:'压缩与帧率',compare:'实验对比',jepa:'CUST 微调',benchmark:'五套测试集',samples:'重建样本',logs:'运行日志',analysis:'分析报告'};
segmented('study','sota',v=>{
 $$('[data-study]').forEach(n=>n.hidden=n.dataset.study!==v);
});
function setExport(){
 const a=el('export');
 if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);
 if(page==='compact'){
  a.href='/samples/compact.json';a.download='compact.json';
 }else if(page==='four'){
  a.href='/samples/four.json';a.download='CUST-four.json';
 }else if(page==='benchmark'){
  a.href='/samples/benchmark_x4.json';a.download='benchmark_x4.json';
 }else if(page==='jepa'){
  a.href=fineT?'/samples/jepa_'+selectedWeight().toLowerCase()+'.json':fineS?'/samples/jepa_s.json':fineJ?'/samples/jepa_j.json':fineGH?'/samples/jepa_gh.json':fineEF?'/samples/jepa_ef.json':'/samples/jepa.json';
  a.download=fineT?'CUST-'+selectedWeight()+'.json':fineS?'CUST-S.json':fineJ?'CUST-RJ.json':fineGH?'CUST-GH.json':fineEF?'CUST-EF.json':'CUST-finetune.json';
 }else if(page==='analysis'){
  const lines=$$('#analysis .study').flatMap(box=>[$('h2',box)?.innerText||$('h2',box).textContent,
   ...$$('tr',box).map(tr=>[...tr.cells].map(c=>'"'+c.textContent.replace(' ↗','').replaceAll('"','""')+'"').join(',')),
   ...($$('.stackRow',box).length?['分区,高梯度,中间,低梯度','像素占比,48.80%,34.30%,16.90%','平方误差占比,76.95%,22.66%,0.39%']:[]),'']);
  a.href=URL.createObjectURL(new Blob(['\ufeff'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  a.download='DIV2K-x4-analysis.csv';
 }else{a.href='/api/summary.csv';a.download='DIV2K-x4.csv';}
}
function render(){
 if(data){
  renderStats();
  const v3=getModel('v3joint12'), v2=getModel('joint12');
  if(v3&&v2){
   el('v3summary').hidden=false;
   const points=v3.validation.filter(p=>getVal(v2,p[0]));
   txt('v3progress',fmt(v3.step)+' / '+fmt(v3.target)+' 步');
   updateBody('v3table',[...points].reverse().map(p=>{
    const q=getVal(v2,p[0]),dense=getVal(getModel('dense6'),p[0]);
    return '<tr><td>'+fmt(p[0])+'</td><td>'+dec(q[1],5)+'</td><td>'+dec(p[1],5)+'</td><td>'+diff(p[1]-q[1],5)+'</td><td>'+diff(p[2]-q[2],6)+'</td><td>'+diff(p[1]-dense?.[1],5)+'</td></tr>';
   }).join('')||'<tr><td colspan="6">等待首次验证</td></tr>');
   const p=latest(points);
   if(p)html('v3latest',fmt(p[0])+' 步　V3 对 V2　'+diff(p[1]-getVal(v2,p[0])[1],5)+' dB');
  }
  if(page==='overview'){renderQueue();renderTrend();}
  if(page==='compare')renderCompare();
  if(page==='logs')renderLogs();
  if(detailModel&&getModel(detailModel)){
   const sc=$('#modalContent .scroll'), y=sc?.scrollTop, x=sc?.scrollLeft;
   html('modalContent',detailContent(getModel(detailModel)));
   $('#modalContent .scroll')?.scrollTo(x||0,y||0);
  }
 }
 renderFine();
 renderBenchmark();
 renderCompact();
 renderFour();
 const warn=disconnected?'本地服务连接中断。'+(data?'已保留 '+clock(data.timestamp)+' 的记录。':'')+(rate?'正在重试。':'请手动刷新。'):['jepa','benchmark'].includes(page)?'':data?.queue.warning;
 txt('notice',warn||'');el('notice').hidden=!warn;
 if(disconnected)html('state',badge('paused','离线'));
 el('synctoggle').classList.toggle('off',disconnected||!rate);
 txt('syncText',disconnected?'已断开':rate?'实时同步':'手动刷新');
 txt('clock',data?clock(data.timestamp):'');
 txt('footnote','本机数据 · '+(rate?'每 '+rate+' 秒刷新':'手动刷新')+' · GPU 每 5 秒采样');
}
function navigate(){
 if(modal.open)modal.close();
 const hash=location.hash.slice(1);page=Object.hasOwn(titles,hash)?hash:'overview';
 const isBench=page==='benchmark';
 txt('pageSet',isBench?'双三次 ×4':'DIV2K ×4');
 txt('exportLabel',isBench?'汇总 JSON':'导出结果');
 el('settings').hidden=isBench||page==='compact'||page==='four';
 if(page==='four')txt('exportLabel','四块实验记录');
 loadFour();
 if(page==='compact'){txt('exportLabel','训练记录');loadCompact();}
 el('benchmarkCSV').hidden=!isBench||!benchCSVKey;
 el('export').hidden=isBench&&!benchData;
 if(isBench)loadBenchmark();
 for(const section of $$('.page'))section.hidden=section.id!==page;
 $$('[data-study]').forEach(n=>n.hidden=n.dataset.study!==$('#study .on').dataset.val);
 setExport();
 document.title=titles[page]+' · SR Lab';txt('pageTitle',titles[page]);
 for(const a of $$('nav a')){
  const on=a.hash==='#'+page||(page==='four'&&a.hash==='#compact');
  a.classList.toggle('on',on);
  if(on)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
 }
 render();
 if(page==='samples'||page==='overview')renderSamples();
 if(page==='compact'&&el('cpArchitecture').open){
  el('cpArchitecture').scrollIntoView({block:'start'});
 }else window.scrollTo(0,0);
}
function schedule(){
 clearTimeout(requestTimer);
 if(rate)requestTimer=setTimeout(sync,rate*1000);
}
async function sync(){
 if(busy)return;
 busy=true;clearTimeout(requestTimer);el('refresh').disabled=true;
 loadFine();
 loadBenchmark();
 loadCompact();
 loadFour();
 if(Date.now()-lastSampleCheck>15000||!rate)loadSamples();
 try{
  const r=await fetch('/api/status',{cache:'no-store',signal:AbortSignal.timeout(6000)});
  if(!r.ok)throw new Error('接口 '+r.status);
  const v=await r.json();
  if(!Array.isArray(v.models)||!v.queue)throw new Error('无效数据');
  data=v;disconnected=false;
  if(data.gpu?.util_pct!=null){
   gpuHistory.push(data.gpu.util_pct);if(gpuHistory.length>36)gpuHistory.shift();
  }else gpuHistory.length=0;
 }catch{disconnected=true;}
 finally{busy=false;el('refresh').disabled=false;schedule();}
 render();
}
function menu(show){
 el('syncMenu').hidden=!show;el('synctoggle').setAttribute('aria-expanded',show);
}
el('synctoggle').onclick=()=>menu(el('syncMenu').hidden);
el('refresh').onclick=()=>{menu(false);lastSampleCheck=0;sync();};
document.addEventListener('click',e=>{
 if(!e.target.closest('.live'))menu(false);
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false);});
const saved=recall('rate');
if(['2','5','10','0'].includes(saved))rate=Number(saved);
segmented('interval',rate,v=>{rate=Number(v);remember('rate',v);menu(false);render();schedule();if(rate)sync();});
window.addEventListener('hashchange',navigate);
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&rate)sync();});
navigate();sync();
