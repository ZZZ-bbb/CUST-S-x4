const {chromium}=require('playwright-core'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try{
  const page=await browser.newPage({viewport:{width:1250,height:830}});
  page.setDefaultTimeout(9000);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  const seeds=[42,123,2024,3407,8888];
  let status=null,calls=0;
  const sample=(n=0,stage='running',time=new Date())=>({updated:time.toISOString(),stage,etaSeconds:99123,totalSteps:1247500,completedSteps:249500*n+(n===5?0:12340),runs:seeds.map((seed,i)=>{
   const delta=i/1000;
   return {seed,stage:i<n?'complete':i===n?stage==='running'?'training':stage:'queued',phase:i<n?'test':i===n?'b2':'',step:i===n?1840:0,steps:i===n?41000:0,total:249500,done:i<n?249500:i===n?12340:0,valid:i<=n?.08837+delta:null,macro:i<n?.046+delta:null,micro:i<n?.05853+delta:null,losses:i<n?[.04,.01,.02,.12,.04].map(x=>x+delta):null}
  }),error:stage==='failed'?'<img src=noSuch onerror="console.error(42)">':null});
  const snap=name=>page.screenshot({path:'.runtime/compact-ui/study-'+name+'.png'});
  const reload=()=>page.evaluate(()=>loadSeedStudy());
  const text=id=>page.locator('#'+id).textContent();
  const doTest=async(size)=>{
   await page.setViewportSize({width:size,height:850});await page.waitForTimeout(150);
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   assert.equal(await page.locator('#seedRows tr').count(),5);
   assert.equal(await page.locator('#subSummary tbody tr').count(),5);
   assert.ok(await page.evaluate(()=>Array.from(document.querySelectorAll('#seedStudy .scroll')).every(x=>x.clientWidth<=innerWidth)));
  };
  if(!process.argv.includes('--live'))await page.route('**/samples/sub200/seeds.json',route=>{calls++;return status?route.fulfill({json:status}):route.fulfill({status:404,body:'unavailable'})});
  await page.goto('http://127.0.0.1:8765/#four');
  await page.waitForSelector('#subSummary tbody tr');
  if(process.argv.includes('--live')){
   await page.waitForSelector('#seedStudy:visible');
   console.log(await page.locator('#seedStudy').innerText());
   for(const size of [1250,800,390,320]){await doTest(size);await snap('live-'+size)}
   assert.deepEqual(errors,[]);return;
  }
  assert.ok(await page.isHidden('#seedStudy'));
  status=sample(0);
  await page.waitForSelector('#seedRows tr');
  assert.equal(calls>=2,true);
  assert.ok((await text('seedNow')).includes('42'));
  assert.ok((await text('seedEta')).includes('预计'));
  assert.equal(await text('state'),'训练中');
  assert.ok(await page.isHidden('#seedResults'));
  for(const size of [1250,800,390,320]){await doTest(size);await snap('progress-'+size)}
  status=sample(1);status.runs[1].stage='validation';await reload();
  assert.equal(await text('state'),'验证中');
  assert.equal(await page.locator('#seedTestRows tr').count(),7);
  assert.ok((await text('seedStats')).includes('0.04600 dB'));
  assert.ok(!(await text('seedStats')).includes('NaN'));
  status=sample(2);status.runs[2].stage='testing';status.runs[2].phase='test';await reload();
  assert.equal(await text('state'),'测试中');
  assert.ok((await text('seedStats')).includes('0.04650 ± 0.00071'));
  status=sample(2,'paused');await reload();
  assert.equal(await text('state'),'已暂停');assert.equal(await text('seedEta'),'');
  status=sample(2,'failed');await reload();
  assert.equal(await text('state'),'已中断');assert.equal(await page.locator('#seedWarning img').count(),0);
  status=sample(2,'running',new Date(Date.now()-151000));await reload();
  assert.ok((await text('seedWarning')).includes('150 秒'));
  assert.equal(await text('state'),'等待更新');assert.equal(await text('seedEta'),'');
  status=null;await reload();
  assert.equal(await text('state'),'读取中断');assert.equal(await text('seedEta'),'');
  status=sample(5,'complete');await reload();
  assert.equal(await text('state'),'已完成');
  assert.ok((await text('seedStats')).includes('0.04800 ± 0.00158'));
  assert.ok((await text('seedProgress')).includes('100%'));
  assert.ok((await text('seedProgress')).includes('1,247,500'));
  await page.locator('#theme').click();
  for(const size of [1250,800,390,320]){await doTest(size);await snap('complete-'+size)}
  await page.locator('#subPortable').click();
  assert.ok((await text('seedStats')).includes('0.04800 ± 0.00158'));
  assert.equal(await text('subN'),'199,485');
  await page.locator('#subPrimary').click();assert.equal(await text('subN'),'198,873');
  assert.deepEqual(errors,[]);
  console.log('progress, automatic refresh, validation, partial and final stats, paused, failed, stale, interrupted, recovery, S/N toggles, responsive and two themes OK');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
