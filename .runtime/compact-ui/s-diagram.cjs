const fs=require('node:fs'), {chromium}=require('playwright-core'),assert=require('node:assert/strict');
(async()=>{
const src="reports/CUST-S-x4-routes",dst="reports/CUST-S-x4";
const s=JSON.parse(fs.readFileSync('runs/x4/sub200/selection/sfreeze.json'));
assert.deepEqual(s.spec.routes,[1,1,1,1,1,1,7,7]);
const changes=[['上采样头','两次放大后的通道从 30、30 减至 18、12',65853-20535],
['块内卷积','前 7 块用中心卷积加 CP 分解',7*(8130-3759)],
['前馈网络','隐藏层通道从 60 减至 48',16*(60-48)*85],
['误差细化','第 4、7、8 块省去细化分支',3*1635]];
assert.equal(changes.reduce((a,b)=>a+b[2],0),296013-s.parameters)
const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
try{
const page=await browser.newPage({viewport:{width:1180,height:702},deviceScaleFactor:2});
await page.setContent('<style>body{margin:0}</style>'+fs.readFileSync(src+'.svg','utf8'));
const chart=await page.evaluate(()=>{
const outer=document.querySelector('svg');
if(outer.querySelectorAll('g.node').length!==16)throw Error('count');
for (const node of outer.querySelectorAll('g.node')){
  const idx=node.id.match(/-([PS])([0-9])-/);
  const i=Number(idx[2]),student=idx[1]==='S';
  const reuse=student && i!==1 && i!==7;
  const color=student?(reuse?'#005c54':'#ffffff'):'#39536d';
  const rect=node.querySelector('rect');
  rect.setAttribute('rx','9');rect.setAttribute('ry','9');
  const label=node.querySelector('g.label');
  label.removeAttribute('transform');
  label.innerHTML='<text text-anchor="middle" font-family="Microsoft YaHei, sans-serif" style="font-size:26px;fill:'+color+';font-weight:600"><tspan x="0" y="-6">第 '+i+' 块</tspan><tspan x="0" y="28">'+(reuse?'复用':'分组')+'</tspan></text>';
}
outer.setAttribute('x','146');outer.setAttribute('y','119');
outer.setAttribute('width','998');outer.setAttribute('height','152');
outer.setAttribute('preserveAspectRatio','xMidYMid meet');
return outer.outerHTML;
});
const ink='#122D43',jade='#006A61',body='#39536d',line='#DBE4EB',bg='#F2F6F9';
const T=(x,y,str,sz=22,w=400,c=ink,end='start')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+sz+'" font-weight="'+w+'" text-anchor="'+end+'">'+str+'</text>';
const R=(x,y,w,h,c,r=0)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'"/>';
let parts=[R(0,0,1180,702,'white'),T(40,53,'CUST-S ×4',35,750,jade),T(270,53,'保留八个主块，每张图只做两次聚类分组',34,700),
T(41,95,'低分辨率输入   →   30 通道特征   →   8 个主块   →   两次 2 倍上采样   →   残差相加与回投影   →   4 倍输出',21,500,body),
T(40,148,'完整版',23,700,body),T(40,175,'8 次分组',19,500,body),T(40,234,'S 版',23,700,jade),T(40,261,'2 次分组',19,500,jade),chart,
T(40,306,'第 2–6 块沿用第 1 块的分组，第 8 块沿用第 7 块的分组。每块仍用当前特征重新计算注意力。',21,500,body),
R(40,331,1100,1.3,line),T(40,378,'省下的 97,140 个参数来自哪里？',30,700),T(1140,378,'296,013  →  198,873    (−32.82%)',25,700,jade,'end')];
changes.forEach(([name,how,num],i)=>{
const y=427+i*50;
parts.push(T(40,y,name,22,650),T(195,y,how,21,400,body),R(674,y-16,330,14,'#E6F0F1',5),R(674,y-16,num*330/changes[0][2],14,'#10877B',5),T(1140,y,num.toLocaleString('en-US'),23,700,ink,'end'));
});
parts.push(R(0,610,1180,92,bg),T(40,650,'1080p  推理',23,700),T(235,650,'20.53 → 31.68 FPS',24,700),T(487,650,'+54.33%',24,750,jade),T(1140,650,'328 张测试图平均 PSNR 下降 0.0585 dB',22,650,ink,'end'),T(40,682,'RTX 3090 · FP32 · 单张输入 · 双方均使用相同的 CUDA 优化，测速不含读写、编解码和数据传输。',18,400,body))
const output='<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="702" viewBox="0 0 1180 702" font-family="Microsoft YaHei, sans-serif"><title>CUST-S ×4 分组复用和参数压缩</title>'+parts.join('\n')+'</svg>';
fs.writeFileSync(dst+'.svg',output);
await page.goto(require('url').pathToFileURL(require('path').resolve(dst+'.svg')).href);
if(await page.locator('parsererror').count())throw Error(await page.locator('parsererror').textContent());
await page.screenshot({path:dst+'.png'});
await page.screenshot({path:'.runtime/compact-ui/s-preview.png',scale:'css'});
console.log(await page.evaluate(()=>[document.querySelectorAll('text').length,Array.from(document.querySelectorAll('svg>text')).map(t=>[t.textContent.slice(0,6), Math.round(t.getBoundingClientRect().right)])]));
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
