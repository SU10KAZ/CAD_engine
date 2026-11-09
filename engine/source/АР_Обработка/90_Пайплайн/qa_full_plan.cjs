const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..','08_PDF_проход_v2');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1480,height:1100}});
 const page=await context.newPage(),errors=[];
 page.on('pageerror',error=>errors.push(error.message));
 await page.goto(pathToFileURL(path.join(root,'Проверка_плана.html')).href);
 const data=await page.evaluate(()=>window.PLAN_REVIEW);
 if(data.layers.length!==12||data.nodes.length!==17)throw Error('Incomplete review dataset');
 for(const relative of [
  ...data.layers.flatMap(l=>[l.image,l.isolated,l.context]),
  ...data.nodes.flatMap(n=>[n.image,`03_Сложные_узлы/${n.id}_источник.png`,`03_Сложные_узлы/${n.id}_выделение.png`])
 ])if(!fs.existsSync(path.join(root,relative)))throw Error('Missing '+relative);
 // Decode lazy images too, so an existing but unreadable file fails verification.
 await page.evaluate(async()=>{
  await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(im=>{if(im.loading==='lazy')throw Error('Offscreen image still lazy');return im.decode();}));
  const source=document.getElementById('source');
  for(const im of document.querySelectorAll('#scene img'))
   if(im.naturalWidth!==source.naturalWidth||im.naturalHeight!==source.naturalHeight)throw Error('Overlay canvas differs');
 });
 await page.locator('#facade').click();
 if(!await page.locator('#layer-masonry').isHidden()||await page.locator('#layer-cladding').isHidden())throw Error('Facade preset failed');
 await page.locator('[data-layer=cladding]').uncheck();
 if(!await page.locator('#layer-cladding').isHidden())throw Error('Individual layer toggle failed');
 await page.locator('#structure').click();
 if(await page.locator('#layer-doors').isHidden()||!await page.locator('#layer-profiles').isHidden())throw Error('Structure preset failed');
 await page.locator('#background').uncheck();
 if(!await page.locator('#source').isHidden())throw Error('Source switch failed');
 await page.locator('#background').check();
 await page.locator('#finishes').click();
 if(await page.locator('#layer-plaster').isHidden()||await page.locator('#layer-boards').isHidden()||!await page.locator('#layer-masonry').isHidden())throw Error('Finish preset failed');
 await page.locator('#all').click();await page.locator('#fit').click();
 const node=page.locator('[data-node="К08"]');
 await node.locator('[data-action=mixed]').click();
 if(await node.getAttribute('data-decision')!=='pending')throw Error('Anonymous acceptance allowed');
 await page.locator('#reviewer').fill('Automated interface QA — synthetic');
 await node.locator('textarea').fill('Synthetic export and persistence check');
 await node.locator('[data-action=mixed]').click();
 await page.reload();
 if(await page.locator('[data-node="К08"]').getAttribute('data-decision')!=='mixed')throw Error('Review did not persist');
 await page.locator('#export').click();
 const bundle=JSON.parse(await page.locator('#export-json').inputValue());
 if(bundle.schema!=='ar-plan-node-review-v1'||bundle.decisions.length!==1||bundle.decisions[0].node_digest!==data.nodes.find(n=>n.id==='К08').digest)throw Error('Export lost review identity');
 await page.locator('#close').click();
 await page.evaluate(()=>{
  const key='ar-plan-review:'+window.PLAN_REVIEW.dataset_id,state=JSON.parse(localStorage.getItem(key));
  state.decisions['К08'].node_digest='stale';localStorage.setItem(key,JSON.stringify(state));
 });
 await page.reload();
 if(await page.locator('[data-node="К08"]').getAttribute('data-decision')!=='pending')throw Error('Stale review was applied');
 await page.evaluate(()=>localStorage.clear());await page.reload();
 if(await page.locator('[data-decision=pending]').count()!==17)throw Error('Synthetic decisions remain');
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(im=>{if(im.loading==='lazy')throw Error('Offscreen image still lazy');return im.decode();}));});
 await page.evaluate(()=>window.scrollTo(0,0));
 await page.screenshot({path:path.join(root,'07_Проверки','Скриншоты','Проверка_интерфейса_общий.png')});
 await page.locator('[data-node="К08"]').scrollIntoViewIfNeeded();
 await page.screenshot({path:path.join(root,'07_Проверки','Скриншоты','Проверка_интерфейса_узел.png')});
 if(errors.length)throw Error(errors.join('; '));
 const result={layers:12,complex_nodes:17,comparison_cards:data.comparison.length,finish_preset:true,all_images_present_and_decoded:true,image_loading_not_modified_by_test:true,overlay_canvas_sizes_match:true,
  individual_layer_toggle:true,facade_and_structure_presets:true,source_toggle:true,reviewer_required:true,
  review_local_persistence:true,review_json_export:true,stale_node_review_rejected:true,
  synthetic_decisions_applied_to_project:false,page_errors:errors};
 if(fs.readdirSync(root,{withFileTypes:true}).filter(q=>q.isFile()).some(q=>q.name!=='Проверка_плана.html'))throw Error('Auxiliary file left in report root');
 fs.writeFileSync(path.join(root,'07_Проверки','Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async error=>{if(browser)await browser.close();process.stderr.write(error.stack);process.exit(1);});
