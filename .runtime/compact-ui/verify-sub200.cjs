const {chromium}=require('playwright-core'),assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try{
  const page=await browser.newPage({viewport:{width:1250,height:1040}});
  page.setDefaultTimeout(9000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  let preview;
  if(process.argv.includes('--saved')){
   preview=JSON.parse(fs.readFileSync('runs/x4/sub200/release/srelease/public.json','utf8'));
   await page.route('**/samples/sub200.json*',route=>route.fulfill({json:preview}));
  }else if(process.argv.includes('--preview')){
   const base='runs/x4/sub200/release/qrelease/';
   const read=key=>JSON.parse(fs.readFileSync(base+key,'utf8'));
   const fixed=read('public.json'),timing=read('timing.json');
   const matched=Object.fromEntries(Object.entries(timing.shapes).map(([k,v])=>[k,v.fast]));
   preview={...fixed,matched,compare:{...fixed,matched}};
   await page.route('**/samples/sub200.json*',route=>route.fulfill({json:preview}));
  }
  await page.goto('http://127.0.0.1:8765/#four');
  await page.waitForSelector('#sub200:not([hidden])');
  const live=preview||await (await page.request.get('http://127.0.0.1:8765/samples/sub200.json')).json();
  const s=await page.evaluate(()=>({
    n:document.querySelector('#subN').textContent,
    train:document.querySelector('#subProgress').textContent,
    status:document.querySelector('#subWhen').textContent,
    quality:document.querySelector('#subQuality').textContent,
    prior:document.querySelectorAll('#subPrior tr').length,
    results:document.querySelectorAll('#subSummary tbody tr').length,
    speed:document.querySelectorAll('#subBench tbody tr').length,
    values:['subSpeed1','subSpeed2'].map(k=>document.getElementById(k).textContent)
  }));
  console.log(s);
  assert.equal(Number(s.n.replace(/[^\d]/g,'')),live.n);
  if(Number.isFinite(live.verified?.test?.matched_under)){
   const saved=await page.locator('#subSaved').textContent(),q=live.verified.test;
   assert.ok(saved.includes('两边同等 CUDA 优化'));
   for(const v of [q.matched_pooled,q.matched_macro])assert.ok(saved.includes(v.toFixed(5)+' dB'));
   for(const g of q.groups)assert.ok(saved.includes(g.name+' '+g.loss_same.toFixed(4)+' dB'));
   await page.locator('#subVerifiedView').click();
   assert.equal(await page.locator('#subVerifiedView').getAttribute('aria-pressed'),'true');
   assert.equal((await page.locator('#subSummary tbody tr').count()),5);
   assert.equal(await page.locator('#subZip').getAttribute('href'),live.verified.download.subZip);
   assert.equal(parseFloat(await page.locator('#subQuality').textContent()),+q.matched_pooled.toFixed(4));
   assert.equal(Number((await page.locator('#subN').textContent()).replace(/\D/g,'')),live.verified.n);
   assert.ok((await page.locator('#subLiveCaption').textContent()).includes('/'));
   await page.locator('#subTorch').click();
   assert.equal(await page.locator('#subTorch').getAttribute('aria-pressed'),'true');
   assert.ok((await page.locator('#subSummary').textContent()).includes('两边均用原生 PyTorch'));
   await page.locator('#subActiveModel').click();
   assert.equal(Number((await page.locator('#subN').textContent()).replace(/\D/g,'')),live.n);
   assert.equal(await page.locator('#subSame').getAttribute('aria-pressed'),'true');
  }
  assert.ok(live.n<200000);
  if(process.argv.includes('--final')){
   assert.equal(live.stage,'ready');assert.equal(s.results,5);assert.equal(s.speed,4);
   assert.ok(s.prior>=2);
   const selectedLoss=Number.isFinite(live.test.matched_under)?live.test.matched_pooled:live.test.pooled;
   assert.equal(parseFloat(s.quality),+selectedLoss.toFixed(4));
   if(live.matched){
    const readRates=async()=>await page.evaluate(()=>['subSpeed1','subSpeed2'].map(k=>parseFloat(document.getElementById(k).textContent)));
    const rates=['720p','1080p'].map(k=>+live.matched[k].matched_gain.toFixed(1));
    assert.deepEqual(s.values.map(parseFloat),rates);
    assert.ok((await page.locator('#subBench th').nth(2).textContent()).includes('优化八块'));
    if(live.compare){
      assert.equal(await page.locator('#subCompare tbody tr').count(),live.portable?3:2);
      assert.ok((await page.locator('#subCompare').textContent()).includes(live.compare.local.directory));
      const models=live.portable?[live,live.portable,live.compare]:[live,live.compare];
      for(const [i,m] of models.entries()){
       const cells=page.locator('#subCompare tbody tr').nth(i).locator('td');
       const q=m.test;
       assert.equal(await cells.nth(4).textContent(),(q.matched_pooled??q.pooled).toFixed(5));
       assert.equal(await cells.nth(5).textContent(),(q.matched_macro??q.macro).toFixed(5));
       assert.ok((await cells.nth(6).textContent()).includes(Math.max(...q.groups.map(g=>g.loss_same??g.loss)).toFixed(5)));
      }
    }
    if(live.validation){
     assert.ok((await page.locator('#subTask').textContent()).includes(live.validation.subSame.toFixed(5)));
     assert.ok((await page.locator('#subVerdict').textContent()).includes('全部达标'));
    }
    if(live.native){
     await page.locator('#subTorch').click();
     assert.deepEqual(await readRates(),['720p','1080p'].map(k=>+live.native[k].gain.toFixed(1)));
     assert.equal(await page.locator('#subTorch').getAttribute('aria-pressed'),'true');
     assert.ok((await page.locator('#subBench td.cpMark').textContent()).includes('PyTorch'));
     if(live.torch_quality)assert.equal(parseFloat(await page.locator('#subQuality').textContent()),+live.torch_quality.pooled.toFixed(4));
     if(live.validation){
      assert.ok((await page.locator('#subTask').textContent()).includes(live.validation.subTorch.toFixed(5)));
      assert.ok((await page.locator('#subVerdict').textContent()).includes('未同时达标'));
     }
    }
    await page.locator('#subOrig').click();
    assert.deepEqual(await readRates(),['720p','1080p'].map(k=>+live.speed[k].gain.toFixed(1)));
    assert.equal(await page.locator('#subOrig').getAttribute('aria-pressed'),'true');
    assert.equal(parseFloat(await page.locator('#subQuality').textContent()),+live.test.pooled.toFixed(4));
    await page.locator('#subSame').click();
    assert.deepEqual(await readRates(),rates);
   }else for(let i=0;i<2;i++)assert.equal(parseFloat(s.values[i]),+live.speed[['720p','1080p'][i]].gain.toFixed(1));
   const local=live.local?.directory;
   await page.waitForSelector('#subCSV:visible');
   if(live.torch_table){
    await page.waitForSelector('#subTorchCSV:visible');
    const ev=page.waitForEvent('download');
    await page.locator('#subTorchCSV').click();
    const file=await ev;
    assert.deepEqual(fs.readFileSync(await file.path()),fs.readFileSync('runs/x4/sub200/release/srelease/torch_test.csv'));
   }
   assert.equal(await page.locator('#subActions a:visible').count(),(local?2:3)+(live.torch_table?1:0));
   if(local){
    assert.ok(fs.existsSync(local+'/'+live.local.archive));
    assert.equal(await page.locator('#subCopy').isVisible(),true);
    assert.ok((await page.locator('#subFiles').textContent()).includes(local));
   }
   const urls=local?{subCSV:'/samples/sub200/per_image.csv',subFPS:'/samples/sub200/fps.csv'}:live.download;
   for(const [id,url] of Object.entries(urls)){
    const link=page.locator('#'+id);
    if(!local)assert.equal(await link.getAttribute('href'),url);
    const ev=page.waitForEvent('download');
    await link.click();
    const file=await ev;
    const body=fs.readFileSync(await file.path());
    assert.deepEqual(body,fs.readFileSync('dashboard/dist'+url));
    console.log(id,body.length,crypto.createHash('sha256').update(body).digest('hex'));
   }
   await page.locator('#subHistory summary').click();
   await page.waitForSelector('#subPrior tr');
   await page.locator('#subHistory summary').click();
   if(live.portable){
    const alt=live.portable;
    await page.locator('#subPortable').click();
    assert.equal(await page.locator('#subTorch').getAttribute('aria-pressed'),'true');
    assert.equal(parseFloat(await page.locator('#subQuality').textContent()),+alt.torch_quality.pooled.toFixed(4));
    if(alt.validation){
     assert.ok((await page.locator('#subVerdict').textContent()).includes('单集画质未全部达标'));
     const group=alt.torch_quality.groups.find(g=>g.loss>=.15);
     assert.ok((await page.locator('#subSummary').textContent()).includes(group.name+' 为 '+group.loss.toFixed(5)));
    }
    assert.deepEqual(await page.evaluate(()=>['subSpeed1','subSpeed2'].map(k=>parseFloat(document.getElementById(k).textContent))),['720p','1080p'].map(k=>+alt.native[k].gain.toFixed(1)));
    assert.equal(await page.locator('#subZip').isVisible(),false);
    assert.ok(fs.existsSync(alt.local.directory+'/'+alt.local.archive));
    for(const [key,filename] of [['subCSV','per_image.csv'],['subFPS','fps.csv'],['subTorchCSV','torch_test.csv']]){
     await page.waitForSelector('#'+key+':visible');
     const event=page.waitForEvent('download');
     await page.locator('#'+key).click();
     const actual=await event;
     assert.deepEqual(fs.readFileSync(await actual.path()),fs.readFileSync(alt.local.directory+'/'+filename));
    }
    await page.locator('#subSame').click();
    assert.equal(parseFloat(await page.locator('#subQuality').textContent()),+alt.test.matched_pooled.toFixed(4));
    await page.locator('#subPrimary').click();
    assert.equal(await page.locator('#subZip').getAttribute('href'),live.download.subZip);
   }
  }
  for(const width of [1250,800,390,320]){
   await page.setViewportSize({width,height:1040});
   await page.evaluate(()=>window.scrollTo(0,0));
   await page.waitForTimeout(180);
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
   if(width===1250||width===390)await page.screenshot({path:'runs/x4/sub200/'+(preview?'check-':'ui-')+width+'.png'});
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
