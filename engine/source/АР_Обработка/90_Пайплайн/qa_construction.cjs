if(process.argv.includes('--architecture')) {
 require('./qa_architecture.cjs');
} else {
const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..','09_Очередность_и_примыкания');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1540,height:1100}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 const main=pathToFileURL(path.join(root,'Проверка_плана.html')).href;
 await page.goto(main);
 const data=await page.evaluate(()=>window.PLAN_REVIEW);
 if(data.layers.length!==15||data.nodes.length!==21)throw Error('Incomplete construction review');
 if(data.layers.some(q=>q.id==='door_frames')||!data.layers.find(q=>q.id==='doors').name.includes('блок'))throw Error('Frame is still a separate user element');
 if(data.summary.door_blocks!==65||data.summary.door_frames_are_separate_elements!==false)throw Error('Door quantity semantics failed');
 if(!(await page.locator('[data-node="К07"] .review-history').textContent()).includes('Штукатурка отмечена не полноценно'))throw Error('User comments lost');
 if((await page.locator('[data-node="К04"]').getAttribute('data-decision'))!=='pending')throw Error('Old review silently accepted new geometry');
 for(const relative of [...data.layers.flatMap(q=>[q.image,q.context,q.isolated]),...data.nodes.map(q=>q.image)])
  if(!fs.existsSync(path.join(root,relative)))throw Error('Missing '+relative);
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(async im=>{if(im.loading==='lazy')throw Error('Offscreen image still lazy: '+im.src);try{await im.decode();}catch(e){throw Error('Cannot decode '+im.src);}}));});
 await page.locator('#finishes').click();
 for(const key of ['doors','finish_surfaces','finish_returns'])if(await page.locator('#layer-'+key).isHidden())throw Error('Missing finish/door interface overlay');
 let opened=0;
 async function openImage(locator){
  const before=page.url();await locator.click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  if(page.url()!==before||!await page.locator('#ar-image-viewer .ariv-image').evaluate(im=>im.naturalWidth>0&&im.naturalHeight>0))throw Error('Image viewer failed');
  await page.keyboard.press('Escape');opened++;
 }
 for(const id of ['П01','П02','П03','П04'])await openImage(page.locator(`[data-node="${id}"] .links a`).last());
 const node=page.locator('[data-node="П01"]');
 await node.locator('[data-action=mixed]').click();
 if(await node.getAttribute('data-decision')!=='pending')throw Error('Anonymous acceptance allowed');
 await page.locator('#reviewer').fill('Synthetic QA');await node.locator('textarea').fill('Synthetic only');
 await node.locator('[data-action=unclear]').click();await page.reload();
 if(await page.locator('[data-node="П01"]').getAttribute('data-decision')!=='unclear')throw Error('New interface review did not persist');
 await page.locator('#export').click();const bundle=JSON.parse(await page.locator('#export-json').inputValue());
 if(bundle.decisions.length!==1||bundle.decisions[0].node_id!=='П01')throw Error('New node review export failed');
 await page.locator('#close').click();await page.evaluate(()=>localStorage.clear());
 await page.goto(pathToFileURL(path.join(root,'Очередность_и_примыкания.html')).href);
 await page.evaluate(async()=>{await Promise.all([...document.images].filter(im=>im.getAttribute('src')).map(im=>{if(im.loading==='lazy')throw Error('Offscreen image still lazy: '+im.src);return im.decode();}));});
 const reportImages=page.locator('article a[href$=".png"]');
 for(let n=0;n<await reportImages.count();n++)await openImage(reportImages.nth(n));
 await page.screenshot({path:path.join(root,'Проверка_интерфейса.png'),fullPage:false});
 await page.setViewportSize({width:600,height:900});await openImage(reportImages.first());
 const doors=JSON.parse(fs.readFileSync(path.join(root,'Дверные_блоки.json'),'utf8'));
 if(doors.door_blocks.length!==65||doors.door_blocks.filter(q=>q.leaf_count===2).length!==2)throw Error('Door assembly schedule failed');
 if(doors.door_blocks.some(q=>q.quantity!==1||q.frame_is_separate_quantity||q.opening_is_separate_quantity||!q.assembly_components.includes('opening_void')||q.sizes.height_mm!==null))throw Error('Double counting, missing opening, or invented height');
 if(errors.length)throw Error(errors.join('; '));
 // Cold context with a tall iframe reproduces an auto-sized embedded preview.
 // Inspect native loading before any scroll; do not change image attributes.
 const wrapper=path.resolve(__dirname,'..','..','_work','qa_embedded_plan_images.html');
 fs.writeFileSync(wrapper,'<!doctype html><meta charset="utf-8"><style>body{margin:0}iframe{width:1480px;height:120000px;border:0}</style><iframe src="'+main+'"></iframe>','utf8');
 const embedded=await browser.newContext({viewport:{width:1540,height:900}}),embedPage=await embedded.newPage();
 await embedPage.goto(pathToFileURL(wrapper).href);
 const frame=embedPage.frames().find(q=>q.url()===main);
 if(!frame)throw Error('Embedded plan frame missing');
 await frame.waitForFunction(()=>window.PLAN_REVIEW&&document.querySelectorAll('#node-cards article').length===21);
 await frame.waitForFunction(()=>[...document.images].filter(im=>im.getAttribute('src')).every(im=>im.loading!=='lazy'&&im.complete&&im.naturalWidth>0&&im.naturalHeight>0),{},{timeout:20000});
 const nativeCount=await frame.locator('img[src]').count();
 await embedded.close();
 const result={layers:15,manual_review_nodes:21,door_blocks:65,double_leaf_blocks:2,
  image_loading_not_modified_by_test:true,cold_embedded_preview_images_loaded_before_scroll:nativeCount,
  user_review_history_preserved:true,old_review_does_not_accept_new_geometry:true,
  opening_frame_and_leaves_one_element:true,finish_and_door_preset:true,image_links_opened:opened,
  all_images_decode:true,new_node_review_and_export:true,synthetic_review_cleared:true,mobile_viewer:true,page_errors:errors};
 fs.writeFileSync(path.join(root,'Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async e=>{if(browser)await browser.close();process.stderr.write(e.stack);process.exit(1);});
}
