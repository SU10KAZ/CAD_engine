const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..','11_Контроль_архитектуры');
 const scale=JSON.parse(fs.readFileSync(path.join(root,'06_Данные','Контроль_масштаба.json'),'utf8'));
 const gates=JSON.parse(fs.readFileSync(path.join(root,'06_Данные','Условия_готовности.json'),'utf8'));
 if(scale.status!=='dimension_checks_passed'||!scale.existing_cad_scale_validated||scale.anchored_conflicts.length)throw Error('Scale certificate invalid');
 const fit=new Set(scale.controls.filter(q=>q.role==='fit').map(q=>q.chain_id));
 if(scale.controls.filter(q=>q.role==='held_out').some(q=>fit.has(q.chain_id)))throw Error('Holdout chain leaked into fit');
 if(gates.architecture_accepted||gates.finish_processing_enabled||gates.quantity_release_allowed||gates.batch_enabled)throw Error('Unverified stages released');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1540,height:1000}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 const main=pathToFileURL(path.join(root,'Проверка_архитектуры.html')).href;
 await page.goto(main);
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(async im=>{
  if(im.loading==='lazy')throw Error('Lazy report image');await im.decode();
 }));});
 if((await page.locator('#scale details table tr').count())!==scale.controls.length+1)throw Error('Missing dimension rows');
 for(const href of await page.locator('a[href]').evaluateAll(items=>items.map(q=>q.getAttribute('href')))){
  if(href.startsWith('#'))continue;
  if(!fs.existsSync(path.resolve(root,href)))throw Error('Broken evidence link '+href);
 }
 let opened=0;
 for(const selector of ['#scale article a','#coverage article a','#open article a']){
  await page.locator(selector).first().click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  if(page.url()!==main)throw Error('Image left report');
  await page.keyboard.press('Escape');opened++;
 }
 await page.setViewportSize({width:600,height:900});
 if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2))throw Error('Mobile report overflow');
 await page.locator('#scale article a').first().click();
 await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
 if(await page.locator('#ar-image-viewer').evaluate(el=>el.getBoundingClientRect().width>innerWidth))throw Error('Mobile viewer overflow');
 await page.keyboard.press('Escape');
 const wrapper=path.resolve(__dirname,'..','..','_work','qa_architecture_audit_embed.html');
 fs.writeFileSync(wrapper,'<!doctype html><iframe style="width:1480px;height:120000px;border:0" src="'+main+'"></iframe>','utf8');
 const cold=await browser.newContext({viewport:{width:1540,height:900}}),coldPage=await cold.newPage();
 await coldPage.goto(pathToFileURL(wrapper).href);const frame=coldPage.frames().find(q=>q.url()===main);
 if(!frame)throw Error('Cold embedded report missing');
 await frame.waitForFunction(()=>[...document.images].filter(q=>q.getAttribute('src')).every(q=>q.loading!=='lazy'&&q.complete&&q.naturalWidth>0),{},{timeout:20000});
 const images=await frame.locator('img[src]').count();await cold.close();
 if(errors.length)throw Error(errors.join('; '));
 const result={scale_controls:scale.controls.length,fit_controls:scale.fit_controls,heldout_controls:scale.heldout_controls,
  whole_chain_holdout_verified:true,all_evidence_links_exist:true,all_images_decode:true,
  cold_embedded_images_loaded_before_scroll:images,image_loading_not_modified_by_test:true,
  image_links_opened:opened,mobile_report_and_viewer:true,unfinished_stages_remain_blocked:true,page_errors:errors};
 fs.writeFileSync(path.join(root,'07_Проверки','Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async e=>{if(browser)await browser.close();process.stderr.write(e.stack);process.exit(1);});
