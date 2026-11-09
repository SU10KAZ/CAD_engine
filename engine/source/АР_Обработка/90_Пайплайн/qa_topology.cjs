const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..','12_Проемы_и_границы_МОП');
 const checks=JSON.parse(fs.readFileSync(path.join(root,'07_Проверки','Итоговые_проверки.json'),'utf8'));
 if(checks.checks.source_supported_opening_voids!==65||checks.checks.unchanged_previously_closed_opening_voids!==64)throw Error('Opening regression');
 if(checks.checks.new_room_candidates!==2||checks.checks.source_supported_lift_portals!==4)throw Error('Room topology missing');
 if(checks.quantity_release_allowed||checks.finish_processing_enabled||checks.architecture_accepted)throw Error('Unapproved stage released');
 if(checks.cad.door_block_inserts!==65||checks.cad.cad_roundtrip_checks.some(q=>q.audit_errors||!q.geometry_and_layers_preserved))throw Error('CAD integrity failed');
 const doors=JSON.parse(fs.readFileSync(path.join(root,'06_Данные','Дверные_блоки.json'),'utf8'));
 if(doors.door_blocks.some(q=>q.opening.geometry===null||q.sizes.height_mm!==null||q.quantity!==1||q.frame_is_separate_quantity||q.opening_is_separate_quantity))throw Error('Door block semantics failed');
 const rooms=JSON.parse(fs.readFileSync(path.join(root,'06_Данные','Границы_МОП.json'),'utf8'));
 if(rooms.candidates.some(q=>q.engineer_approved||q.quantity_release_allowed||q.area_was_used_to_generate_or_choose_boundary||q.lift_labels_in_cell.length||q.other_room_labels_in_cell.length))throw Error('Room inference/acceptance failed');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1540,height:1050}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 const main=pathToFileURL(path.join(root,'Проверка_плана.html')).href;
 await page.goto(main);const data=await page.evaluate(()=>window.PLAN_REVIEW);
 if(data.dataset_id===data.parent_dataset_id||data.nodes.length!==3||data.parent_reviewed_nodes!==24)throw Error('Review revision binding failed');
 for(const node of data.nodes)if(await page.locator(`[data-node="${node.id}"]`).getAttribute('data-decision')!=='pending')throw Error('Prior acceptance leaked to changed geometry');
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(async im=>{
  if(im.loading==='lazy')throw Error('Lazy image');await im.decode();
 }));});
 for(const href of await page.locator('a[href]').evaluateAll(items=>items.map(q=>q.getAttribute('href'))))
  if(!href.startsWith('#')&&!fs.existsSync(path.resolve(root,href)))throw Error('Broken link '+href);
 let opened=0;
 for(const id of ['Т01','Т02','Т03']){
  await page.locator(`[data-node="${id}"] a`).last().click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  if(page.url()!==main)throw Error('Image left review');await page.keyboard.press('Escape');opened++;
 }
 await page.locator('[data-node="Т02"] [data-action=correct]').click();
 if(await page.locator('[data-node="Т02"]').getAttribute('data-decision')!=='pending')throw Error('Anonymous approval allowed');
 await page.locator('#reviewer').fill('Synthetic QA');await page.locator('[data-node="Т02"] textarea').fill('Synthetic review only');
 await page.locator('[data-node="Т02"] [data-action=unclear]').click();await page.reload();
 if(await page.locator('[data-node="Т02"]').getAttribute('data-decision')!=='unclear')throw Error('Review did not persist');
 await page.locator('#export').click();const bundle=JSON.parse(await page.locator('#export-json').inputValue());
 if(bundle.decisions.length!==1||bundle.decisions[0].node_id!=='Т02'||bundle.dataset_id!==data.dataset_id||bundle.decisions[0].node_digest!==data.nodes.find(q=>q.id==='Т02').digest)throw Error('Review export provenance failed');
 await page.locator('#close').click();
 await page.evaluate(id=>{const key='ar-plan-review:'+id;const state=JSON.parse(localStorage.getItem(key));state.decisions['Т02'].node_digest='stale';localStorage.setItem(key,JSON.stringify(state));},data.dataset_id);
 await page.reload();if(await page.locator('[data-node="Т02"]').getAttribute('data-decision')!=='pending')throw Error('Stale digest approved geometry');
 await page.evaluate(()=>localStorage.clear());
 await page.setViewportSize({width:600,height:900});
 if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth+2))throw Error('Mobile page overflow');
 await page.locator('[data-node="Т01"] a').last().click();await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
 if(await page.locator('#ar-image-viewer').evaluate(el=>el.getBoundingClientRect().width>innerWidth))throw Error('Mobile viewer overflow');
 await page.keyboard.press('Escape');
 const wrapper=path.resolve(__dirname,'..','..','_work','qa_topology_embed.html');
 fs.writeFileSync(wrapper,'<!doctype html><iframe style="width:1480px;height:120000px;border:0" src="'+main+'"></iframe>','utf8');
 const cold=await browser.newContext({viewport:{width:1540,height:900}}),coldPage=await cold.newPage();await coldPage.goto(pathToFileURL(wrapper).href);
 const frame=coldPage.frames().find(q=>q.url()===main);if(!frame)throw Error('Cold embed missing');
 await frame.waitForFunction(()=>[...document.images].filter(q=>q.getAttribute('src')).every(q=>q.loading!=='lazy'&&q.complete&&q.naturalWidth>0),{},{timeout:20000});
 const count=await frame.locator('img[src]').count();await cold.close();
 if(errors.length)throw Error(errors.join('; '));
 const result={dataset_id:data.dataset_id,changed_nodes:3,parent_accepted_nodes:24,
  opening_voids:65,unchanged_previous_voids:64,room_candidates:2,lift_topology_closures:4,
  old_approval_not_applied_to_new_geometry:true,anonymous_approval_blocked:true,stale_node_digest_ignored:true,
  review_persistence_and_export:true,synthetic_reviews_cleared:true,all_images_decode:true,
  cold_embedded_images_loaded_before_scroll:count,image_loading_not_modified_by_test:true,
  all_links_exist:true,image_links_opened:opened,mobile_layout_and_viewer:true,page_errors:errors};
 fs.writeFileSync(path.join(root,'07_Проверки','Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async e=>{if(browser)await browser.close();process.stderr.write(e.stack);process.exit(1);});
