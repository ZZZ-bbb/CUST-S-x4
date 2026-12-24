const assert=require('node:assert/strict'),{chromium}=require('playwright-core');
const out='runs/x4/four/';
const url='http://127.0.0.1:8765/';
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try {
  const p=await browser.newPage({viewport:{width:1440,height:980}});
  const errors=[];
  p.setDefaultTimeout(6000);
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400&&r.url().includes('four'))errors.push(r.status()+r.url())});
  await p.goto(url+'#four');
  await p.waitForSelector('#fourRows tr:nth-child(2)');
  assert.equal(await p.locator('#fourCount').textContent(),'181,353');
  assert.equal(await p.locator('#fourSelection .keep').count(),4);
  assert.equal(await p.locator('#fourCuts tr').count(),3);
  await p.waitForSelector('#fourPlotLegend span.amber');
  assert.equal(await p.locator('#fourPlot svg polyline').count(),2);
  assert.equal(await p.locator('#fourPlot svg circle').count(),10);
  await p.locator('[data-four-plot=values]').click();
  assert.equal(await p.locator('#fourPlot svg polyline').count(),3);
  await p.locator('[data-four-plot=delta]').click();
  assert.equal(await p.locator('#fourPlot svg polyline').count(),2);
  console.log(await p.locator('#fourNow').textContent());
  for(const width of [1440,1150,980,768,390,320]){
   await p.setViewportSize({width,height:980});
   await p.waitForTimeout(120);
   const dims=await p.evaluate(()=>[document.documentElement.scrollWidth,document.querySelector('#four').scrollWidth-document.querySelector('#four').clientWidth]);
   console.log(width,dims);
   assert.deepEqual(dims,[width,0]);
   if([1440,390].includes(width))await p.screenshot({path:out+'ui-'+width+'.png',fullPage:true});
   if([980,390].includes(width))await p.locator('#fourProgress').screenshot({path:out+'chart-'+width+'.png'});
  }
  await p.setViewportSize({width:1400,height:950});
  await p.locator('#four details:has(#fourArchitecture) summary').click();
  assert.ok((await p.locator('#fourProtocol').textContent()).includes('8,000'));
  assert.equal(await p.locator('#export').getAttribute('href'),'/samples/four.json');
  for (const page of ['overview','compact','benchmark']){
   await p.evaluate(hash=>{location.hash=hash},page);
   await p.locator('#'+page+' a[href="#four"]').first().click();
   await p.waitForSelector('#fourRows tr:nth-child(2)');
  }
  assert.deepEqual(errors,[]);
  console.log('PASS deployment, page links, SVG, metrics, data tables, 6 widths');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
