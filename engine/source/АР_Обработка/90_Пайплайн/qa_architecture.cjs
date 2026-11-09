const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..','10_Архитектура_пилот');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1540,height:1100}});
 const page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 const main=pathToFileURL(path.join(root,'Проверка_плана.html')).href;
 await page.goto(main);
 const data=await page.evaluate(()=>window.PLAN_REVIEW);
 if(data.summary.processing_mode!=='architecture'||data.summary.finish_processing_enabled!==false)throw Error('Wrong active mode');
 if(data.layers.some(q=>['plaster','finish_returns','finish_surfaces','door_frames'].includes(q.id)))throw Error('Finish/frame standalone layer leaked');
 for(const id of ['doors','screens','subsystem','facade_candidates'])if(!data.layers.some(q=>q.id===id))throw Error('Missing architecture layer '+id);
 if(data.summary.door_blocks!==65||data.summary.door_frames_are_separate_elements!==false)throw Error('Door block semantics failed');
 if(data.current_review)for(const row of data.current_review.decisions){
  if(await page.locator(`[data-node="${row.node_id}"]`).getAttribute('data-decision')!==row.decision)throw Error('Explicit user acceptance missing: '+row.node_id);
 }
 const sourceReview=JSON.parse(fs.readFileSync(path.resolve(root,'..','09_Очередность_и_примыкания','07_Проверки','Отзывы','Пользователь_2026-11-05_редакция09.json'),'utf8'));
 for(const row of sourceReview.decisions){
  if(!(data.review_history[row.node_id]||[]).some(q=>q.source_dataset_id===sourceReview.dataset_id&&
      q.node_digest===row.node_digest&&q.decision===row.decision&&q.note===row.note&&q.new_geometry_approved===false))
   throw Error('Review content or provenance changed: '+row.node_id);
 }
 for(const id of ['К01','К04','К10','К13','К14','П01','П02','П03','П04']){
  if(!(data.review_history[id]||[]).some(q=>q.source_dataset_id==='0102451c53310ee9fc43fe4c'&&q.new_geometry_approved===false))throw Error('Latest user history lost: '+id);
  const explicitlyRecorded=(data.current_review?.dataset_id===data.dataset_id&&data.current_review?.source_sha256===data.summary.source_sha256)?data.current_review.decisions.find(q=>q.node_id===id&&q.node_digest===data.nodes.find(n=>n.id===id).digest):null;
  if(await page.locator(`[data-node="${id}"]`).getAttribute('data-decision')!==(explicitlyRecorded?.decision||'pending'))throw Error('History or current acceptance binding failed: '+id);
 }
 if(!(await page.locator('[data-node="К04"] .review-history').textContent()).includes('глухое заполнение'))throw Error('K04 note lost');
 if(!(await page.locator('[data-node="К10"] .check').textContent()).includes('Фиолетовые штрихи'))throw Error('Lamella color explanation missing');
 for(const id of ['А01','А02','А03'])if(!data.nodes.some(q=>q.id===id))throw Error('Missing unresolved architecture card '+id);
 for(const relative of [...data.layers.flatMap(q=>[q.image,q.context,q.isolated]),...data.nodes.map(q=>q.image)])
  if(!fs.existsSync(path.join(root,relative)))throw Error('Missing '+relative);
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(async im=>{
  if(im.loading==='lazy')throw Error('Offscreen image still lazy: '+im.src);await im.decode();
 }));});
 await page.locator('#lamellae').click();
 const selected=await page.locator('[data-layer]:checked').evaluateAll(items=>items.map(q=>q.dataset.layer).sort());
 if(JSON.stringify(selected)!==JSON.stringify(['screens','subsystem']))throw Error('Lamella preset mixes insulation/doors');
 await page.locator('#partitions').click();
 if(await page.locator('#layer-boards').isHidden())throw Error('Structural C112 missing');
 await page.locator('#structure').click();
 if(await page.locator('#layer-doors').isHidden())throw Error('Door blocks missing');
 let opened=0;
 for(const id of ['К04','К10','П01','А01']){
  const url=page.url();await page.locator(`[data-node="${id}"] .links a`).last().click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  if(page.url()!==url)throw Error('Image escaped inline viewer');
  await page.keyboard.press('Escape');opened++;
 }
 await page.locator('#reviewer').fill('Synthetic QA');
 await page.locator('[data-node="А01"] textarea').fill('Synthetic review; isolated context only');
 await page.locator('[data-node="А01"] [data-action=unclear]').click();
 await page.reload();
 if(await page.locator('[data-node="А01"]').getAttribute('data-decision')!=='unclear')throw Error('Review persistence failed');
 await page.locator('#export').click();
 const bundle=JSON.parse(await page.locator('#export-json').inputValue());
 if(bundle.decisions.length!==(data.current_review?.decisions.length||1)||!bundle.decisions.some(q=>q.node_id==='А01'&&q.decision==='unclear'&&q.reviewer==='Synthetic QA')||bundle.dataset_id!==data.dataset_id)throw Error('Review export binding failed');
 await page.locator('#close').click();await page.evaluate(()=>localStorage.clear());
 await page.setViewportSize({width:600,height:900});
 await page.locator('[data-node="К10"] .links a').first().click();
 await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
 if(!(await page.locator('#ar-image-viewer').evaluate(el=>el.getBoundingClientRect().width<=innerWidth)))throw Error('Mobile viewer overflow');
 await page.keyboard.press('Escape');
 const wrapper=path.resolve(__dirname,'..','..','_work','qa_architecture_embedded.html');
 fs.writeFileSync(wrapper,'<!doctype html><meta charset="utf-8"><style>body{margin:0}iframe{width:1480px;height:120000px;border:0}</style><iframe src="'+main+'"></iframe>','utf8');
 const embedded=await browser.newContext({viewport:{width:1540,height:900}}),embedPage=await embedded.newPage();
 await embedPage.goto(pathToFileURL(wrapper).href);
 const frame=embedPage.frames().find(q=>q.url()===main);
 if(!frame)throw Error('Embedded plan missing');
 await frame.waitForFunction(()=>window.PLAN_REVIEW&&document.querySelectorAll('#node-cards article').length===24);
 await frame.waitForFunction(()=>[...document.images].filter(im=>im.getAttribute('src')).every(im=>im.loading!=='lazy'&&im.complete&&im.naturalWidth>0&&im.naturalHeight>0),{},{timeout:20000});
 const coldImages=await frame.locator('img[src]').count();await embedded.close();
 const doors=JSON.parse(fs.readFileSync(path.join(root,'06_Данные','Дверные_блоки.json'),'utf8'));
 if(doors.door_blocks.length!==65||doors.door_blocks.filter(q=>q.leaf_count===2).length!==2)throw Error('Door assembly count changed');
 if(doors.door_blocks.some(q=>q.quantity!==1||q.frame_is_separate_quantity||q.opening_is_separate_quantity||q.finish_interfaces.length||q.sizes.height_mm!==null))throw Error('Door composition/quantity failed');
 if(fs.readdirSync(root,{withFileTypes:true}).filter(q=>q.isFile()).some(q=>q.name!=='Проверка_плана.html'))throw Error('Auxiliary files leaked into report root');
 if(errors.length)throw Error(errors.join('; '));
 const result={mode:'architecture',dataset_id:data.dataset_id,source_sha256:data.summary.source_sha256,
  layers:data.layers.length,manual_review_nodes:data.nodes.length,
  explicitly_recorded_current_decisions:data.current_review?.decisions.length||0,
  latest_review_decisions_preserved:sourceReview.decisions.length,old_review_does_not_accept_new_geometry:true,
  active_finish_layers:0,door_blocks:65,double_leaf_blocks:2,lamella_and_subsystem_preset:true,
  all_images_decode:true,image_loading_not_modified_by_test:true,
  cold_embedded_preview_images_loaded_before_scroll:coldImages,image_links_opened:opened,
  review_persistence_and_export:true,synthetic_review_cleared:true,mobile_viewer:true,
  report_root_only_entry_html:true,page_errors:errors};
 fs.writeFileSync(path.join(root,'07_Проверки','Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async e=>{if(browser)await browser.close();process.stderr.write(e.stack);process.exit(1);});
