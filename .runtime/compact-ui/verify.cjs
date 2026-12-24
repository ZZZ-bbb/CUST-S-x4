const { chromium }=require('playwright-core');
(async()=>{
const browser=await chromium.launch({headless:true,executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--disable-gpu']});
const p=await browser.newPage({viewport:{width:1440,height:955}});
let errors=[];p.on('pageerror',e=>errors.push(e.message));
p.on('response',r=>{if(r.status()>=400&&r.url().includes('compact'))errors.push(r.status()+r.url())});
await p.goto('http://127.0.0.1:8765/#compact',{waitUntil:'load'});
await p.waitForSelector('#cpPlot svg',{timeout:9000});
for(let w of [1440,1150,980,768,390,320]){
 await p.setViewportSize({width:w,height:950});await p.waitForTimeout(150);
 console.log(w,await p.evaluate(()=>[document.documentElement.scrollWidth,document.querySelector('nav').scrollWidth,document.querySelector('nav').clientWidth,document.querySelector('#cpStage').innerText,document.querySelector('#cpTable tr:last-child').innerText,document.querySelector('#cpStep').innerText]));
 if([390,1440].includes(w))await p.screenshot({path:'runs/x4/compact/web-'+w+'.png',fullPage:true});
}
await p.setViewportSize({width:1300,height:900});
for(const name of ['jepa','benchmark','overview','compact']){
 await p.evaluate(name=>location.hash=name,name);await p.waitForTimeout(220);
 console.log(name,await p.evaluate(()=>[document.title,document.querySelector('section.page:not([hidden])').id,document.getElementById('compactLink')?.innerText]));
}
await browser.close();console.log('errors',errors.slice(0,5));if(errors.length)process.exitCode=1;
})().catch(e=>{console.error(e);process.exit(1)});
