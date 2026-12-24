const assert = require('node:assert/strict');
const {chromium} = require('playwright-core');
const fs = require('node:fs');
const dir = 'runs/x4/compact/architecture/';
const host = 'http://127.0.0.1:8765/';
const sha = JSON.parse(fs.readFileSync(dir+'trace.json')).sha256;
assert.equal(JSON.parse(fs.readFileSync('dashboard/dist/samples/compact_results.json')).sha256, sha);

(async function check() {
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try {
  const p=await browser.newPage({viewport:{width:1440,height:960}});
  p.setDefaultTimeout(9000);
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400&&/compact/.test(r.url()))errors.push(r.status()+r.url())});
  const ready = async kind=>{
   const img = p.locator('#cpDiagramImage');
   await img.waitFor({state:'visible'});
   await p.waitForFunction(k=>document.getElementById('cpDiagramImage').src.endsWith('-'+k+'.png'),kind);
   const size = await img.evaluate(async el=>{await el.decode();return [el.naturalWidth,el.naturalHeight]});
   assert.deepEqual(size,[2970,1902]);
   assert.equal(await p.locator('#cpDiagramSwitch .on').getAttribute('data-val'),kind);
   const name='CUST-296K-x4-'+kind+'.png';
   assert.ok(p.url().includes('?diagram='+kind+'#compact'));
   const png='/samples/compact/'+name;
   assert.equal(await p.locator('#cpDiagramDownload').getAttribute('href'),png);
   assert.equal(await p.locator('#cpDiagramLink').getAttribute('href'),png);
   const resp=await p.request.get(host+png.slice(1));
   assert.ok(resp.ok());
   assert.ok((await resp.body()).equals(fs.readFileSync(dir+name)));
  };
  for(const kind of ['overview','block']){
   await p.goto(host+'?diagram='+kind+'#compact');
   await ready(kind);
   await p.waitForSelector('#cpResultsBody tr:nth-child(6)');
   assert.equal(await p.locator('#cpN').textContent(),'296,013');
   for(const width of [1440,1150,980,768,390,320]){
    await p.setViewportSize({width,height:960});
    await p.waitForTimeout(80);
    const dims=await p.evaluate(()=>[document.documentElement.scrollWidth,document.querySelector('#cpArchitecture').scrollWidth-document.querySelector('#cpArchitecture').clientWidth]);
    assert.deepEqual(dims,[width,0]);
    if([1440,390].includes(width))await p.locator('#cpArchitecture').screenshot({path:dir+kind+'/web-'+width+'.png'});
   }
   await p.setViewportSize({width:1440,height:960});
   await p.locator('#cpDiagramSwitch button:not(.on)').click();
   await ready(kind==='block'?'overview':'block');
  }
  await p.goto(host+'#compact');
  assert.equal(await p.locator('#cpArchitecture').getAttribute('open'),null);
  await p.locator('#cpArchitecture summary').click();
  await ready('overview');
  const [download]=await Promise.all([p.waitForEvent('download'),p.locator('#cpDiagramDownload').click()]);
  assert.equal(download.suggestedFilename(),'CUST-296K-x4-overview.png');
  assert.ok(fs.readFileSync(await download.path()).equals(fs.readFileSync(dir+download.suggestedFilename())));
  await p.locator('#cpArchitecture summary').click();
  await p.waitForFunction(()=>!location.search.includes('diagram='));
  assert.deepEqual(errors,[]);
  console.log('PASS: published SHA, 2 deep links, desktop and mobile widths, toggle, zoom, download, six results rows.');
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
