const assert=require('node:assert/strict');
const {chromium}=require('playwright-core');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 const page=await browser.newPage({viewport:{width:1250,height:960}});
 try{
  const errors=[];
  page.setDefaultTimeout(6500);
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:8765/#four');
  await page.waitForSelector('#speedPlot svg circle');
  const rows=await page.locator('#fourRouteData tr').count();
  const final=await page.locator('#fourHoldout').isVisible();
  console.log('rows',rows,'test visible',final);
  if(process.argv.includes('--final')){
   assert.equal(rows,14);
   assert.equal(final,true);
   assert.equal(await page.locator('#fourHoldoutRows tr').count(),12);
   const csv=await page.locator('#fourTestDownload').getAttribute('href');
   assert.ok(csv.startsWith('data:text/csv;'));
   assert.equal(decodeURIComponent(csv.split(',').slice(1).join(',')).split('\n').length,92);
   assert.ok((await page.locator('#fourPhase').textContent()).includes('已完成'));
  }
  for(const source of final?['valid','pooled','macro']:['valid']){
   await page.selectOption('#speedSource',source);
   for(const key of ['fps','full']){
    await page.click('[data-sr-size='+key+']');
    assert.equal(await page.locator('[data-sr-size='+key+']').getAttribute('aria-pressed'),'true');
    console.log(source,key,await page.locator('#speedPlot circle').count(),await page.locator('#speedCaption').textContent());
    for(const width of [1250,390,320]){
     await page.setViewportSize({width,height:960});await page.waitForTimeout(85);
     assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
     if(width>320&&key==='fps'&&source!=='pooled')await page.locator('#speedPlotWrap').screenshot({path:'runs/x4/four/speed-'+source+'-'+width+'.png'});
    }
   }
  }
  if(final){
   await page.setViewportSize({width:1300,height:960});
   await page.locator('#fourHoldout').screenshot({path:'runs/x4/four/holdout-table.png'});
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
