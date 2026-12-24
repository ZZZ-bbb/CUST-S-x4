const {chromium}=require('playwright-core'), assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto');
const base='http://127.0.0.1:8765/';
const read=x=>JSON.parse(fs.readFileSync(x,'utf8'));
const fixture=process.argv.includes('--fixture');
const folder='runs/x4/four/';
function example(){
 const block={n:5,means:{},effects:{}};
 for(const k of ['eight','direct','plain','jepa','local','sample']){
  block.means[k]={psnr:30,ssim:.8};
  block.effects[k+'_vs_eight']={delta:-.2};
  block.effects[k+'_vs_plain']={delta:-.01,lo:-.02,hi:0};
 }
 const groups={Set5:block,Set14:block,BSD100:block,Urban100:block,Manga109:block};
 const speed={'180x320':{ms8:2,ms4:1,saved:.5,speedup:2,memory8:2,memory4:1}};
 return {name:'sample',size:100,sha:'f'.repeat(64),device:'demo',chain:[{method:'plain',steps:8000}],steps:8000,groups,pooled:block,valid:block,speed};
}
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050}});
  page.setDefaultTimeout(8000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  if(fixture)await page.route('**/samples/four_analysis.json',async r=>{
   const obj=read('dashboard/dist/samples/four_analysis.json');
   obj.final_report=example();
   await r.fulfill({json:obj});
  });
  const f=fixture?example():read(folder+'final_report.json');
  await page.goto(base+'#four');
  await page.waitForSelector('#fourTableRows tr:nth-child(6)');
  assert.equal(await page.locator('#fourTableRows tr').count(),6);
  const row=page.locator('#fourTableRows tr:last-child');
  for(const m of ['psnr','ssim','diff','psnr']){
   const button=page.locator('[data-four-metric='+m+']');
   await button.click();
   assert.equal(await button.getAttribute('aria-pressed'),'true');
   if(m==='diff'){
    assert.equal(await row.locator('td').count(),5);
    assert.equal(+(await row.locator('td').nth(3).textContent()),+f.pooled.effects.local_vs_plain.delta.toFixed(5));
   }else{
    assert.equal(await row.locator('td').count(),8);
    assert.equal(await row.locator('td').nth(6).textContent(),f.pooled.means[f.name][m].toFixed(m==='psnr'?4:6));
   }
  }
  await page.locator('#fourFinal summary').click();
  assert.equal(await page.locator('#fourTimings tr').count(),Object.keys(f.speed).length);
  if(!fixture){
   await page.locator('#fourProbe summary').click();
   assert.equal(await page.locator('#fourProbeTable tr').count(),4);
   assert.equal(await page.locator('#fourStep').textContent(),'328');
   const href=await page.locator('#fourFinal a.btn').getAttribute('href');
   const resp=await page.request.get(base+href.slice(1));
   assert.equal(resp.status(),200);
   assert.equal(crypto.createHash('sha256').update(await resp.body()).digest('hex'),f.zip_sha);
   for(const file of ['summary.csv','per_image.csv']){
    const r=await page.request.get(base+'samples/four/'+file);
    assert.equal(r.status(),200);
    assert.ok(fs.readFileSync(folder+'locked_test/'+file).equals(await r.body()));
   }
  }
  for(const width of [1600,1280,1024,768,414,375,320]){
   await page.setViewportSize({width,height:1040});
   await page.waitForTimeout(140);
   const dims=await page.evaluate(()=>[document.documentElement.scrollWidth,document.querySelector('#four').scrollWidth-document.querySelector('#four').clientWidth]);
   assert.deepEqual(dims,[width,0]);
   if(!fixture&&[1280,375].includes(width)){
    await page.evaluate(()=>window.scrollTo(0,0));
    await page.screenshot({path:folder+'released-'+width+'.png'});
   }
  }
  assert.deepEqual(errors,[]);
  console.log('PASS',fixture?'isolated interface fixture':'live results, artifacts, diagnostics','3 controls and 7 viewports');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
