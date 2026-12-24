const {chromium}=require('playwright-core');
const fs=require('fs');
const assert=require('node:assert/strict');
const crypto=require('crypto');
const out='runs/x4/compact/';
const audit=JSON.parse(fs.readFileSync(out+'CUST-296K-x4_audit.json','utf8'));
const locked=JSON.parse(fs.readFileSync(out+'locked_test/verified.json','utf8'));
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try{
 const p=await browser.newPage({viewport:{width:1440,height:960}});
 const errors=[];
 p.on('pageerror',e=>errors.push(e.message));
 p.on('response',r=>{if(r.status()>=400&&/compact|benchmark/.test(r.url()))errors.push(r.status()+r.url())});
 await p.goto('http://127.0.0.1:8765/#compact');
 await p.waitForSelector('#cpPlot .cpHist',{timeout:12000});
 const visible=async id=>p.locator(id).innerText();
 const published=JSON.parse(fs.readFileSync('dashboard/dist/samples/compact_results.json','utf8'));
 assert.equal((await visible('#cpN')).replace(/,/g,''),String(locked.config.parameters));
 assert.equal(await p.locator('#cpResultsBody tr').count(),6);
 assert.equal(await p.locator('#cpSpeedRows tr').count(),7);
 assert.equal(await p.locator('#cpMatchedRows tr').count(),3);
 assert.equal(await p.locator('#cpThinRows tr').count(),4);
 assert.equal(await p.locator('#cpEqualRows tr').count(),6);
 assert.ok((await visible('#cpEqualTitle')).includes('+0.01979'));
 await p.locator('#cpEqualTitle').click();
 assert.ok((await visible('#cpEqualRows tr:last-child')).includes('225 / 328'));
 assert.ok((await visible('#cpTable tr:first-child')).includes('最终模型'));
 await p.locator('#cpControlled summary').click();
 await p.locator('#cpTheory summary').click();
 assert.ok((await visible('#cpMatchedRows tr:first-child')).includes((-published.matched[0].reduction).toFixed(1)+'%'));
 assert.ok((await visible('#cpGemm')).includes(published.gemmUs.dense.toFixed(2)));
 const live=JSON.parse(fs.readFileSync('dashboard/dist/samples/compact_repeat.json','utf8'));
 assert.ok(await p.locator('#cpRepeat').isVisible());
 if(live.stage==='reported'){
  assert.equal(await p.locator('#cpRepeatRows tr').count(),3);
  assert.ok((await visible('#cpRepeatStage')).includes('3 / 3 完成'));
 }else{
  assert.ok((await visible('#cpRepeatStage')).includes(' / 3 次'));
 }
 if(published.pairPV){
  assert.equal(await p.locator('#cpPairRows tr').count(),4);
  assert.ok((await visible('#cpPairNote')).includes('180 × 320'));
 }
 await p.locator('#cpRepeat').screenshot({path:out+'architecture/overview/repeat-panel.png'});
 assert.equal(await p.locator('#cpChoose option').count(),5);
 assert.equal((await visible('#cpResultsBody tr:last-child td:nth-child(2)')),'328');
 const bars=(await p.locator('.cpHist strong').allTextContents()).reduce((n,s)=>n+Number(s),0);
 assert.equal(bars,328);
 for(const w of [1440,1150,980,768,390,320]){
  await p.setViewportSize({width:w,height:950});
  await p.waitForTimeout(150);
  const width=await p.evaluate(()=>document.documentElement.scrollWidth);
  assert.equal(width,w);
  console.log(w,await visible('#cpStage'),await visible('#cpN'),await visible('#cpTestDelta'));
  if([390,1440].includes(w))await p.screenshot({path:out+'architecture/overview/dashboard-'+w+'.png',fullPage:true});
 }
 await p.setViewportSize({width:1350,height:930});
 await p.locator('#cpImages').scrollIntoViewIfNeeded();
 for(const s of Object.keys(locked.config.sets)){
  await p.selectOption('#cpChoose',s);
  for(const k of ['min','max','median']){
   await p.selectOption('#cpExampleKind',k);
   for(const m of ['difference','gain']){
    await p.selectOption('#cpMap',m);
    const valid=await p.evaluate(async({s,k,m})=>{
     const imgs=[...document.querySelectorAll('#cpImages img')];
     await Promise.all(imgs.map(i=>i.decode()));
     return imgs.length===4&&imgs.every(i=>i.naturalWidth===i.naturalHeight&&i.naturalWidth>0&&i.src.includes(s+'_'+k+'_'))&&imgs[3].src.includes('_'+m+'.png');
    },{s,k,m});
    assert.equal(valid,true);
   }
  }
 }
 const dl=async id=>{
  const [d]=await Promise.all([p.waitForEvent('download',{timeout:8000}),p.locator(id).click()]);
  const chunks=[];
  for await(const c of await d.createReadStream())chunks.push(c);
  return Buffer.concat(chunks);
 };
 const csv=(await dl('#cpImagesCSV')).toString('utf8').trim();
 assert.equal(csv.split(/\r?\n/).length,329);
 assert.equal(hash(await dl('#cpModel')),audit.zip_sha);
 const report=JSON.parse((await dl('#cpExport')).toString('utf8'));
 assert.equal(report.sha256,locked.config.model_sha);
 assert.equal(report.samples.length,15);
 console.log('Sample images, switch controls, results JSON, 328-row CSV, download hash OK');
 for(const name of ['jepa','overview','benchmark']){
  await p.evaluate(name=>location.hash=name,name);await p.waitForTimeout(280);
  assert.equal(await p.locator('section.page:not([hidden])').getAttribute('id'),name);
 }
 await p.waitForSelector('#benchC296:visible',{timeout:10000});
 await p.locator('#benchC296').click();
 assert.ok((await visible('#benchScores')).includes('CUST-296K'));
 assert.ok((await visible('#benchPairedWeight')).includes('CUST-296K'));
 await p.locator('#benchCards [data-set="Manga109"]').click();
 assert.ok((await visible('#benchTitle')).includes('Manga109'));
 for(const width of [1440,390,320]){
  await p.setViewportSize({width,height:930});await p.waitForTimeout(180);
  const sw=await p.evaluate(()=>document.documentElement.scrollWidth);
  assert.equal(sw,width);
 }
 assert.deepEqual(errors,[]);
 console.log('Benchmark, phone, desktop OK');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
