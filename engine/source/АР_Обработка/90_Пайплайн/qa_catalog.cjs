const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let activeBrowser;
(async()=>{
 const root=path.resolve(__dirname,'..','06_Справочник_элементов');
 const data=JSON.parse(fs.readFileSync(path.join(root,'02_Данные','Каталог.json'),'utf8'));
 const downloads=path.resolve(__dirname,'..','..','_work','catalog_qa_downloads');fs.mkdirSync(downloads,{recursive:true});
 const browser=await chromium.launch({headless:true,downloadsPath:downloads,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});activeBrowser=browser;
 const context=await browser.newContext({viewport:{width:1420,height:1000},acceptDownloads:true});
 const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(path.join(root,'Справочник.html')).href);
 await page.waitForFunction(()=>!!window.elementCatalogDiagnostics);
 // Check every image on disk, not only the current pagination view.
 for(const c of data.cases)for(const relative of Object.values(c.images)){
  const file=path.join(root,relative);if(!fs.existsSync(file)||fs.statSync(file).size<80)throw Error('Missing image '+relative);
 }
 await page.locator('#class').selectOption('bath');
 await page.waitForFunction(()=>Array.from(document.querySelectorAll('img.reference-image')).every(i=>i.complete&&i.naturalWidth>0));
 const first=page.locator('article[data-case]').first(),id=await first.getAttribute('data-case');
 const image=first.locator('img.reference-image'),overlay=await image.getAttribute('src');
 await page.locator('#overlay').uncheck();if(await image.getAttribute('src')===overlay)throw Error('Overlay switch failed');
 await page.locator('#overlay').check();
 await page.locator('#reviewer').fill('Automated QA fixture — not an engineer decision');
 for(const check of ['type','boundary','composition'])await first.locator(`[data-check=${check}]`).check();
 await first.locator('[data-action=accept]').click();
 if(await first.getAttribute('data-decision')!=='accept')throw Error('Decision not reflected');
 await page.reload();await page.locator('#class').selectOption('bath');
 if(await page.locator(`article[data-case=${id}]`).getAttribute('data-decision')!=='accept')throw Error('Decision did not persist');
 await page.locator('#export').click();
 const exported=await page.locator('#export-json').inputValue();
 const bundle=JSON.parse(exported);
 if(bundle.decisions.length!==1||bundle.decisions[0].case_id!==id||bundle.decisions[0].checks.composition!==true)throw Error('Export lost review checks');
 await page.locator('#close-export').click();
 const article=page.locator(`article[data-case=${id}]`);await article.locator('[data-action=clear]').click();
 await page.locator('#import').setInputFiles({name:'review.json',mimeType:'application/json',buffer:Buffer.from(exported)});
 await page.locator(`article[data-case=${id}][data-decision=accept]`).waitFor();
 const stale=structuredClone(bundle);stale.decisions[0].case_digest='0'.repeat(64);
 await page.locator('#import').setInputFiles({name:'stale.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(stale))});
 await page.waitForFunction(()=>document.getElementById('save-state').textContent.includes('Не загружено'));
 await page.locator('#class').selectOption('shaft');
 if(await page.locator('article[data-case] [data-check=boundary]:enabled').count())throw Error('Context allowed whole-object boundary confirmation');
 await page.evaluate(()=>localStorage.removeItem('ar-elements-v1:'+window.ELEMENT_CATALOG.dataset.id));
 await page.reload();
 await page.locator('#class').selectOption('wall_80');
 await page.waitForFunction(()=>Array.from(document.querySelectorAll('img.reference-image')).every(i=>i.complete&&i.naturalWidth>0));
 await page.screenshot({path:path.join(root,'Проверка_интерфейса_стены.png'),fullPage:true});
 await page.locator('#class').selectOption('');await page.locator('#group').selectOption('Оборудование');
 await page.evaluate(()=>window.scrollTo(0,document.getElementById('cards').offsetTop-40));
 await page.screenshot({path:path.join(root,'Проверка_интерфейса_оборудование.png')});
 if(errors.length)throw Error(errors.join('; '));
 await browser.close();
 // Synthetic browser state was in an ephemeral profile; project decisions remain untouched.
 const stored=JSON.parse(fs.readFileSync(path.join(root,'03_Подтверждения','Принятые_решения.json'),'utf8'));
 if(stored.decisions.length!==data.decisions.length)throw Error('QA changed actual project decisions');
 const result={cards:data.cases.length,all_image_files_present:true,source_overlay_switch:true,
  local_persistence:true,review_json_export_import:true,stale_review_rejected:true,
  context_boundary_confirmation_disabled:true,page_errors:errors,synthetic_test_decisions_applied_to_project:false};
 fs.writeFileSync(path.join(root,'Проверка_интерфейса.json'),JSON.stringify(result,null,2),'utf8');
 process.stdout.write(JSON.stringify(result));
})().catch(async e=>{if(activeBrowser)await activeBrowser.close();process.stderr.write(e.stack);process.exit(1);});
