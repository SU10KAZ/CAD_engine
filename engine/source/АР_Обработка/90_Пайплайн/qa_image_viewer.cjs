const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
let browser;
(async()=>{
 const root=path.resolve(__dirname,'..'),out=path.join(root,'08_PDF_проход_v2');
 browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe'});
 const context=await browser.newContext({viewport:{width:1480,height:1050}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 await page.goto(pathToFileURL(path.join(out,'Проверка_плана.html')).href);
 const originalURL=page.url();let opened=0;
 async function openLink(locator){
  const expected=await locator.evaluate(a=>a.href);
  await locator.click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  const image=page.locator('#ar-image-viewer .ariv-image');
  if(!await image.evaluate(im=>im.naturalWidth>0&&im.naturalHeight>0&&im.currentSrc===im.src))throw Error('Image did not decode');
  if(await image.getAttribute('src')!==expected)throw Error('Clicked link opened a different image');
  if(page.url()!==originalURL)throw Error('Image click navigated away from the review');
  opened++;
 }
 // Exercise actual clicks, including the links directly below the drawings.
 const images=page.locator('#overview a[href$=".png"],#comparison-cards a[href$=".png"],#layer-cards a[href$=".png"],#node-cards a[href$=".png"]');
 const count=await images.count();
 for(let i=0;i<count;i++){
  await openLink(images.nth(i));
  if(i%2)await page.keyboard.press('Escape');
  else await page.locator('#ar-image-viewer [data-ariv=close]').click();
  if(await page.locator('#ar-image-viewer').isVisible())throw Error('Viewer did not close');
 }
 await openLink(page.locator('#layer-cards a').filter({hasText:'На исходнике'}).first());
 await page.locator('#ar-image-viewer [data-ariv=actual]').click();
 if(await page.locator('#ar-image-viewer .ariv-percent').textContent()!=='100%')throw Error('Actual size failed');
 await page.locator('#ar-image-viewer [data-ariv=in]').click();
 if(await page.locator('#ar-image-viewer .ariv-percent').textContent()!=='150%')throw Error('Zoom failed');
 const stage=page.locator('#ar-image-viewer .ariv-stage');
 const box=await stage.boundingBox();await page.mouse.move(box.x+350,box.y+350);await page.mouse.down();await page.mouse.move(box.x+200,box.y+150);await page.mouse.up();
 if(!await stage.evaluate(el=>el.scrollTop>0||el.scrollLeft>0))throw Error('Drag panning failed');
 await page.locator('#ar-image-viewer [data-ariv=fit]').click();
 if(!await stage.evaluate(el=>el.querySelector('.ariv-canvas').clientHeight<=el.clientHeight&&el.querySelector('.ariv-canvas').clientWidth<=el.clientWidth))throw Error('Fit failed');
 await page.keyboard.press('Escape');
 await openLink(page.locator('[data-node="К08"] .links a').last());
 await page.screenshot({path:path.join(out,'07_Проверки','Скриншоты','Просмотр_изображения_проверка.png')});
 await page.keyboard.press('Escape');
 // The same embedded component must work in the earlier reports too.
 const legacy=[];
 for(const relative of [
  '07_Полный_проход_пилота/Проверка_плана.html',
  '07_Полный_проход_пилота/05_Разбор_тонких_слоев/Полоса_50мм_и_тонкие_контуры.html',
  '06_Справочник_элементов/Справочник.html',
  'Пилот_Лист_9/Проверка_дверей.html','Пилот_Лист_9/Проверка_окон.html'
 ]){
  await page.goto(pathToFileURL(path.join(root,relative)).href);const before=page.url();
  const target=page.locator('a[href$=".png"]').first();
  if(await target.count())await target.click();
  else await page.locator('img').first().click();
  await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
  if(page.url()!==before)throw Error('Legacy viewer navigated away: '+relative);
  await page.keyboard.press('Escape');legacy.push(relative);
 }
 await page.goto(originalURL);await page.setViewportSize({width:600,height:900});
 await page.locator('[data-node="К08"] .links a').last().click();
 await page.waitForFunction(()=>document.getElementById('ar-image-viewer')?.dataset.loaded==='true');
 if(!await page.locator('#ar-image-viewer [data-ariv=close]').isVisible())throw Error('Mobile close unavailable');
 await page.locator('#ar-image-viewer [data-ariv=close]').click();
 if(errors.length)throw Error(errors.join('; '));
 const result={image_links_clicked:count,all_opened_inside_page:true,source_and_overlay_links:true,
  no_navigation_or_new_tab:true,zoom_actual_size_and_fit:true,drag_panning:true,escape_and_close_button:true,
  legacy_reports_verified:legacy,mobile_viewer:true,page_errors:errors};
 fs.writeFileSync(path.join(out,'07_Проверки','Проверка_открытия_изображений.json'),JSON.stringify(result,null,2),'utf8');
 await browser.close();process.stdout.write(JSON.stringify(result));
})().catch(async error=>{if(browser)await browser.close();process.stderr.write(error.stack);process.exit(1);});
