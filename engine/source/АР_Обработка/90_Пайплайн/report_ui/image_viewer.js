'use strict';
(()=>{
 if(document.getElementById('ar-image-viewer'))return;
 const dialog=document.createElement('dialog');dialog.id='ar-image-viewer';
 dialog.setAttribute('aria-label','Просмотр изображения');
 dialog.innerHTML='<div class="ariv-toolbar"><strong class="ariv-title"></strong><div class="ariv-buttons"><button type="button" data-ariv="out" aria-label="Уменьшить">−</button><span class="ariv-percent" aria-live="polite"></span><button type="button" data-ariv="in" aria-label="Увеличить">+</button><button type="button" data-ariv="width">По ширине</button><button type="button" data-ariv="fit">Вписать</button><button type="button" data-ariv="actual">100%</button><button type="button" data-ariv="close">Закрыть</button></div></div><p class="ariv-status" role="status"></p><div class="ariv-stage" tabindex="0" aria-label="Изображение, прокрутка и масштаб"><div class="ariv-canvas"><img class="ariv-image" draggable="false" alt=""></div></div><p class="ariv-hint">Перетаскивайте изображение мышью или прокручивайте. Ctrl + колесо — масштаб. Esc — закрыть.</p>';
 document.body.append(dialog);
 const stage=dialog.querySelector('.ariv-stage'),canvas=dialog.querySelector('.ariv-canvas'),picture=dialog.querySelector('.ariv-image');
 const status=dialog.querySelector('.ariv-status'),percent=dialog.querySelector('.ariv-percent');
 let scale=1,opener=null,drag=null,loaded=false,sequence=0;
 const imageURL=value=>/\.(png|jpe?g|webp|gif|svg)(?:$|[?#])/i.test(value)||/^data:image\//i.test(value);
 function resize(value,point){
  if(!loaded)return;
  const before=canvas.getBoundingClientRect(),area=stage.getBoundingClientRect();
  const anchor=point||{x:area.left+stage.clientWidth/2,y:area.top+stage.clientHeight/2};
  const imagePoint={x:(anchor.x-before.left)/scale,y:(anchor.y-before.top)/scale};
  scale=Math.max(.02,Math.min(8,value));
  canvas.style.width=Math.round(picture.naturalWidth*scale)+'px';canvas.style.height=Math.round(picture.naturalHeight*scale)+'px';
  percent.textContent=Math.round(scale*100)+'%';
  if(point){const after=canvas.getBoundingClientRect();stage.scrollLeft+=after.left+imagePoint.x*scale-anchor.x;stage.scrollTop+=after.top+imagePoint.y*scale-anchor.y;}
 }
 function fit(mode){
  if(!loaded)return;
  const width=(stage.clientWidth-24)/picture.naturalWidth,height=(stage.clientHeight-24)/picture.naturalHeight;
  resize(mode==='width'?Math.min(1,width):Math.min(1,width,height));stage.scrollLeft=0;stage.scrollTop=0;
 }
 function close(){if(dialog.open)dialog.close();}
 async function open(source,title,trigger){
  const ticket=++sequence;opener=trigger;loaded=false;status.textContent='Загрузка изображения…';
  dialog.querySelector('.ariv-title').textContent=title||'Изображение';picture.alt=title||'Изображение';
  canvas.hidden=true;percent.textContent='';
  if(!dialog.open)dialog.showModal();
  picture.src=new URL(source,document.baseURI).href;
  try{
   await picture.decode();if(ticket!==sequence||!dialog.open)return;
   loaded=true;canvas.hidden=false;status.textContent='';fit('width');
   dialog.dataset.loaded='true';stage.focus({preventScroll:true});
  }catch(error){if(ticket!==sequence)return;status.textContent='Не удалось загрузить изображение. Обновите страницу и повторите нажатие.';dialog.dataset.loaded='error';}
 }
 document.addEventListener('click',event=>{
  if(event.button!==0||event.ctrlKey||event.metaKey||event.shiftKey||event.altKey||dialog.contains(event.target))return;
  const link=event.target.closest('a[href]'),thumbnail=event.target.closest('img');
  let source,title,trigger;
  if(link&&imageURL(link.getAttribute('href'))){source=link.href;trigger=link;title=thumbnail?.alt||link.closest('article')?.querySelector('h2,h3')?.textContent||link.textContent.trim();}
  else if(thumbnail&&!link&&!thumbnail.closest('#scene')){source=thumbnail.currentSrc||thumbnail.src;trigger=thumbnail;title=thumbnail.alt||thumbnail.closest('article')?.querySelector('h2,h3')?.textContent;}
  if(!source)return;
  event.preventDefault();open(source,title,trigger);
 });
 dialog.addEventListener('click',event=>{
  const action=event.target.closest('[data-ariv]')?.dataset.ariv;
  if(action==='close')close();
  else if(action==='fit'||action==='width')fit(action);
  else if(action==='actual')resize(1);
  else if(action==='in'||action==='out'){
   const box=stage.getBoundingClientRect();resize(scale*(action==='in'?1.5:1/1.5),{x:box.left+stage.clientWidth/2,y:box.top+stage.clientHeight/2});
  }
  else if(event.target===dialog)close();
 });
 dialog.addEventListener('close',()=>{++sequence;loaded=false;dialog.dataset.loaded='false';picture.removeAttribute('src');opener?.focus?.({preventScroll:true});});
 stage.addEventListener('wheel',event=>{if(event.ctrlKey&&loaded){event.preventDefault();resize(scale*Math.exp(-event.deltaY*.002),{x:event.clientX,y:event.clientY});}},{passive:false});
 stage.addEventListener('pointerdown',event=>{if(event.pointerType!=='mouse'||event.button!==0||!loaded)return;drag={x:event.clientX,y:event.clientY,left:stage.scrollLeft,top:stage.scrollTop};stage.setPointerCapture(event.pointerId);stage.classList.add('ariv-dragging');});
 stage.addEventListener('pointermove',event=>{if(drag){stage.scrollLeft=drag.left+drag.x-event.clientX;stage.scrollTop=drag.top+drag.y-event.clientY;}});
 function release(){drag=null;stage.classList.remove('ariv-dragging');}
 stage.addEventListener('pointerup',release);stage.addEventListener('pointercancel',release);stage.addEventListener('lostpointercapture',release);
 window.addEventListener('resize',()=>{if(dialog.open&&loaded)fit('width');});
})();
