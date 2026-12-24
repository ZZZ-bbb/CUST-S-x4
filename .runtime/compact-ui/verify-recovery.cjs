const {chromium}=require('playwright-core'),assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
 try{
  const page=await b.newPage({viewport:{width:1250,height:960}});
  page.setDefaultTimeout(6500);
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:8765/#four');
  await page.waitForSelector('#fourPerfData tr');
  const val=await page.evaluate(()=>({value:document.querySelector('#fourJepa').textContent,n:document.querySelectorAll('#fourPerfData tr').length,goal:document.querySelector('#fourGoalText').textContent}));
  assert.ok(+val.value>0&&val.n===3&&val.goal.includes('0.15'));
  console.log(val);
  for(const width of [1250,800,390,320]){
   await page.setViewportSize({width,height:960});
   await page.waitForTimeout(140);
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
   if([1250,390].includes(width))await page.screenshot({path:'runs/x4/four/recovery-ui-'+width+'.png'});
  }
  assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
