const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
(async()=>{
 const root=path.resolve(__dirname,'..','Пилот_Лист_9');
 const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const page=await browser.newPage({viewport:{width:1200,height:900}});
 const checks=[];
 const chosen=process.argv.slice(2);
 for(const [name,count] of [['Проверка_дверей',65],['Проверка_окон',41]].filter(([name])=>!chosen.length||chosen.includes(name))){
  const errors=[];
  const handler=e=>errors.push(e.message);
  page.on('pageerror',handler);
  await page.goto(pathToFileURL(path.join(root,name+'.html')).href);
  await page.waitForFunction(()=>Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0));
  const actual=await page.locator('article').count();
  if(actual!==count)throw Error(name+': unexpected card count '+actual);
  const first=page.locator('article img').first();
  const overlay=await first.getAttribute('src');
  await page.locator('#overlay').uncheck();
  const source=await first.getAttribute('src');
  if(source===overlay)throw Error('Source/overlay switch failed');
  await page.locator('#overlay').check();
  if(await first.getAttribute('src')!==overlay)throw Error('Overlay restore failed');
  const allEmbedded=await page.locator('article img').evaluateAll(images=>images.every(i=>i.src.startsWith('data:image/png;base64,')));
  if(!allEmbedded)throw Error('Review report still depends on external image paths');
  if(name==='Проверка_дверей'){
   const pair=await page.locator('#DOOR_LEAF_045').textContent();
   if(!pair.includes('Двупольная')||!pair.includes('DOOR_LEAF_044'))throw Error('Double door 044/045 is not shown as a pair');
   const last=page.locator('#DOOR_LEAF_065');
   await last.scrollIntoViewIfNeeded();
   if(!(await last.locator('img').evaluate(i=>i.complete&&i.naturalWidth>100&&i.getBoundingClientRect().height>100)))throw Error('Door 065 image is not visible');
   await last.screenshot({path:path.join(root,'DOOR_LEAF_065_в_браузере.png')});
   await page.locator('#DOOR_LEAF_045').screenshot({path:path.join(root,'DOOR_LEAF_045_в_браузере.png')});
   await page.evaluate(()=>window.scrollTo(0,0));
  }else{
   for(const id of ['GLAZING_BAY_006','GLAZING_BAY_011']){
    if(!(await page.locator('#'+id).textContent()).includes('Это не окно'))throw Error(id+' must be marked as a screen, not a window');
   }
   if(await page.locator('img.context').count()!==41)throw Error('Plan context is missing');
   const context=page.locator('#GLAZING_BAY_005 img.context');
   const contextSrc=await context.getAttribute('src');
   await page.locator('#overlay').uncheck();
   if(await context.getAttribute('src')!==contextSrc)throw Error('Overlay toggle changed plan context');
   await page.locator('#overlay').check();
   for(const id of ['GLAZING_BAY_002','GLAZING_BAY_005','GLAZING_BAY_006','GLAZING_BAY_008']){
    await page.locator('#'+id).screenshot({path:path.join(root,id+'_в_браузере.png')});
   }
   await page.evaluate(()=>window.scrollTo(0,0));
  }
  await page.screenshot({path:path.join(root,name+'_интерфейс.png')});
  if(errors.length)throw Error(errors.join('; '));
  checks.push({report:name,cards:actual,images_loaded:true,all_images_embedded:allEmbedded,source_overlay_switch:true,page_errors:errors});
  page.off('pageerror',handler);
 }
 const output=path.join(root,'Проверка_интерфейсов.json');
 const old=fs.existsSync(output)?JSON.parse(fs.readFileSync(output,'utf8')).checks:[];
 const merged=old.filter(item=>!checks.some(check=>check.report===item.report)).concat(checks);
 fs.writeFileSync(output,JSON.stringify({checks:merged},null,2),'utf8');
 await browser.close();
 process.stdout.write(JSON.stringify(checks));
})().catch(e=>{process.stderr.write(e.stack);process.exit(1);});
