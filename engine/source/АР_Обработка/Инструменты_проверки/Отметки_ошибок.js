(() => {
 'use strict';
 const cfg=window.AR_ERROR_REVIEW;
 if(!cfg||document.getElementById('ar-errors'))return;
 const types=[['missing_wall','Не выделена стена / перегородка'],['false_wall','Показана лишняя стена'],['missing_door','Не выделена дверь'],['door_geometry','Ошибка двери / коробки / проёма'],['missing_gate','Не выделены ворота'],['missing_glazing','Не выделен витраж / остекление'],['monolith','Ошибка монолита'],['room_boundary','Ошибка границ помещения'],['wrong_class','Неверный слой / тип'],['other','Другая ошибка']];
 const label=k=>types.find(q=>q[0]===k)?.[1]||k,NS='http://www.w3.org/2000/svg';
 const make=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};
 const button=(title,fn)=>{const b=make('button',title);b.type='button';b.onclick=fn;return b;};
 const storageKey=`ar-architecture-errors-v1:${cfg.source_sha256}:${cfg.pdf_page}:${cfg.view}`;
 let marks=[],storageOK=true,marking=false,drag=null,pending=null,editing=null,deleted=null;
 const tombstoneKey=storageKey+':deleted-ids';let tombstones={};
 try{const value=JSON.parse(localStorage.getItem(tombstoneKey)||'{}');if(value&&typeof value==='object'&&!Array.isArray(value))tombstones=value;}catch(e){storageOK=false;}
 const numberKey=storageKey+':issue-numbers';
 const issueNumbers=Object.create(null),usedNumbers=new Set();
 let lastNumber=0,numbersChanged=false;
 function mergeNumbers(values){
   if(!values||typeof values!=='object'||Array.isArray(values))return;
   for(const [id,number] of Object.entries(values)){
     if(!id||id.length>=150||!Number.isSafeInteger(number)||number<=0||
        number>1e9||issueNumbers[id]||usedNumbers.has(number))continue;
     issueNumbers[id]=number;
     usedNumbers.add(number);
     lastNumber=Math.max(lastNumber,number);
     numbersChanged=true;
   }
 }
 function numberMarks(){
   for(const {id} of marks){
     if(issueNumbers[id])continue;
     issueNumbers[id]=++lastNumber;
     usedNumbers.add(lastNumber);
     numbersChanged=true;
   }
 }
 try{mergeNumbers(JSON.parse(localStorage.getItem(numberKey)||'{}'));numbersChanged=false;}catch(e){storageOK=false;}
 const statusDecisionKey=storageKey+':status-decisions',statusDecisions=Object.create(null);let statusClockChanged=false;
 function validDecision(q){return q&&typeof q==='object'&&!Array.isArray(q)&&['open','resolved'].includes(q.status)&&Number.isFinite(Date.parse(q.at));}
 try{const value=JSON.parse(localStorage.getItem(statusDecisionKey)||'{}');if(value&&typeof value==='object'&&!Array.isArray(value))for(const [id,q]of Object.entries(value))if(validDecision(q))statusDecisions[id]=q;}catch(e){storageOK=false;}
 function rememberStatus(q,at,authority){const next={status:q.status,at,authority};if(JSON.stringify(statusDecisions[q.id])!==JSON.stringify(next)){statusDecisions[q.id]=next;statusClockChanged=true;}}
 try{const stored=JSON.parse(localStorage.getItem(storageKey)||'[]');if(Array.isArray(stored))marks=stored;}catch(e){storageOK=false;}
 const panel=make('section');panel.id='ar-errors';panel.className='ar-errors';
 panel.append(make('h2','Замечания'),make('p',`PDF ${cfg.pdf_page} · вид ${cfg.view}`));
 const toolbar=make('div');toolbar.className='ar-error-toolbar';
 const quickAdd=make('div');quickAdd.id='ar-quick-add';
 const addIssue=button('Добавить замечание',()=>{
   if(marking){cancelMarking();return;}
   pending=null;editing=null;setMarking(true);
   svg.scrollIntoView({block:'nearest',inline:'nearest'});
 });
 addIssue.id='ar-add-issue';
 addIssue.setAttribute('aria-pressed','false');
 quickAdd.append(addIssue);
 const show=make('input');show.type='checkbox';show.checked=true;show.id='ar-show-errors';
 show.setAttribute('aria-label','Показывать отметки на плане');
 const showLabel=make('label');showLabel.append(show,document.createTextNode(' Показывать отметки на плане'));
 const exportButton=button('Сохранить замечания JSON',exportJSON);exportButton.id='ar-export-errors';
 const importButton=button('Загрузить замечания JSON',()=>importFile.click());importButton.id='ar-import-errors';
 const importFile=make('input');importFile.type='file';importFile.accept='.json,application/json';importFile.hidden=true;importFile.id='ar-import-file';importFile.onchange=importJSON;
 const undo=button('Вернуть удалённую отметку',()=>{if(deleted){delete tombstones[deleted.id];marks.push(deleted);deleted=null;persist();}});undo.hidden=true;
 toolbar.append(quickAdd,showLabel,exportButton,importButton,importFile,undo);panel.append(toolbar);
 const state=make('p');state.id='ar-error-save-state';state.className='ar-error-state';state.setAttribute('aria-live','polite');panel.append(state);
 const editor=make('div');editor.className='ar-error-editor ar-selection-popover';editor.hidden=true;editor.id='ar-error-editor';
 const editorTitle=make('h2','Новое замечание');editorTitle.id='ar-error-editor-title';
 editor.setAttribute('role','dialog');editor.setAttribute('aria-labelledby',editorTitle.id);
 const kind=make('select');kind.id='ar-error-type';
 const emptyType=make('option','Выберите тип');emptyType.value='';emptyType.disabled=true;kind.append(emptyType);
 for(const [key,title]of types){const o=make('option',title);o.value=key;kind.append(o);}
 kind.value='';
 const kindLabel=make('label','Тип замечания');kindLabel.htmlFor=kind.id;
 const note=make('textarea');note.id='ar-error-note';note.placeholder='Что нужно проверить';note.maxLength=10000;
 const noteLabel=make('label','Комментарий');noteLabel.htmlFor=note.id;
 const reviewer=make('input');reviewer.id='ar-error-reviewer';reviewer.placeholder='Имя проверяющего';reviewer.setAttribute('aria-label','Проверяющий');try{reviewer.value=localStorage.getItem('ar-error-reviewer')||'';}catch(e){}
 const reviewerDetails=make('details');reviewerDetails.append(make('summary','Проверяющий'),reviewer);
 const save=button('Сохранить',saveMark);save.id='ar-save-error';save.disabled=true;
 kind.onchange=()=>{save.disabled=!kind.value;};
 const cancel=button('Отмена',closeEditor);
 const editActions=make('div');editActions.className='ar-popover-actions';editActions.append(cancel,save);
 editor.append(editorTitle,kindLabel,kind,noteLabel,note,reviewerDetails,editActions);
 document.body.append(editor);
 const exportPanel=make('div');exportPanel.hidden=true;exportPanel.id='ar-error-export-panel';
 const exportText=make('textarea');exportText.id='ar-error-export-json';exportText.readOnly=true;exportText.setAttribute('aria-label','JSON замечаний');
 const copyJSON=button('Скопировать JSON',async()=>{exportText.select();try{await navigator.clipboard.writeText(exportText.value);state.textContent='JSON скопирован. Его можно вставить в чат для перепроверки.';}catch(e){if(document.execCommand('copy'))state.textContent='JSON скопирован.';else state.textContent='Выделенный JSON можно скопировать сочетанием Ctrl+C.';}});
 const fileJSON=button('Сохранить файл JSON',saveJSONFile);fileJSON.id='ar-save-json-file';
 exportPanel.append(make('p','Сохраните файл или скопируйте JSON и передайте его для перепроверки.'),fileJSON,copyJSON,exportText);panel.append(exportPanel);
 const list=make('ol');list.className='ar-error-list';list.id='ar-error-list';panel.append(list);
 const archive=make('details');archive.id='ar-error-archive';
 const archiveTitle=make('summary','Архив принятых');
 const archivedList=make('ol');archivedList.className='ar-error-list';archivedList.id='ar-error-archive-list';
 archive.append(archiveTitle,archivedList);panel.append(archive);
 archive.addEventListener('toggle',()=>draw());
 let svg=document.getElementById('drawing'),setView;
 if(svg){setView=v=>{if(typeof window.set==='function')window.set(v);else svg.setAttribute('viewBox',v.join(' '));};}
 else{
   const image=document.getElementById('plan');if(!image)return;
   svg=document.createElementNS(NS,'svg');svg.id='ar-review-drawing';svg.classList.add('ar-review-svg');
   const [x0,y0,x1,y1]=cfg.crop_pdf_display_pt,initial=[x0,y0,x1-x0,y1-y0];let view=[...initial],pan=null;
   setView=v=>{view=[...v];svg.setAttribute('viewBox',view.join(' '));};setView(initial);
   const raster=document.createElementNS(NS,'image');for(const [k,v]of Object.entries({x:x0,y:y0,width:x1-x0,height:y1-y0,href:image.getAttribute('src')}))raster.setAttribute(k,v);svg.append(raster);
   new MutationObserver(()=>raster.setAttribute('href',image.getAttribute('src'))).observe(image,{attributes:true,attributeFilter:['src']});
   const anchor=document.getElementById('image-link')||image;anchor.hidden=true;anchor.after(svg);
   const reset=button('Весь план',()=>setView(initial));toolbar.prepend(reset);
   svg.addEventListener('wheel',e=>{if(marking)return;e.preventDefault();const p=point(e),factor=e.deltaY>0?1.2:1/1.2;const width=view[2]*factor;if(width<initial[2]/100||width>initial[2]*2)return;setView([p.x-(p.x-view[0])*factor,p.y-(p.y-view[1])*factor,width,view[3]*factor]);},{passive:false});
   svg.addEventListener('pointerdown',e=>{if(marking)return;pan=point(e);svg.setPointerCapture(e.pointerId);});
   svg.addEventListener('pointermove',e=>{if(!pan||marking)return;const p=point(e);setView([view[0]+pan.x-p.x,view[1]+pan.y-p.y,view[2],view[3]]);});
   svg.addEventListener('pointerup',()=>pan=null);svg.addEventListener('pointercancel',()=>pan=null);
 }
 const layout=make('div');layout.className='ar-review-layout';
 svg.parentNode.insertBefore(layout,svg);
 layout.append(svg,panel);
 const overlay=document.createElementNS(NS,'g');overlay.id='ar-error-overlay';overlay.style.pointerEvents='none';svg.append(overlay);
 const savedOverlay=document.createElementNS(NS,'g');savedOverlay.id='ar-error-saved';savedOverlay.style.pointerEvents='none';
 const draftOverlay=document.createElementNS(NS,'g');draftOverlay.id='ar-error-draft';draftOverlay.style.pointerEvents='none';overlay.append(savedOverlay,draftOverlay);
 function point(e){return new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());}
 function bounded(p){const [x0,y0,x1,y1]=cfg.crop_pdf_display_pt;return{x:Math.max(x0,Math.min(x1,p.x)),y:Math.max(y0,Math.min(y1,p.y))};}
 function placeNearSelection(rect, panel, viewport, margin = 12) {
   const clamp = (value, min, max) => Math.min(Math.max(value, min), Math.max(min, max));

   const minX = margin;
   const minY = margin;
   const maxX = Math.max(minX, viewport.width - margin);
   const maxY = Math.max(minY, viewport.height - margin);

   // Clamp selection to the visible (padded) viewport.
   const sel = {
     left: clamp(Math.min(rect.left, rect.right), minX, maxX),
     right: clamp(Math.max(rect.left, rect.right), minX, maxX),
     top: clamp(Math.min(rect.top, rect.bottom), minY, maxY),
     bottom: clamp(Math.max(rect.top, rect.bottom), minY, maxY),
   };

   const panelWidth = Math.max(0, panel.width);
   const panelHeight = Math.max(0, panel.height);

   const maxLeft = Math.max(minX, maxX - panelWidth);
   const maxTop = Math.max(minY, maxY - panelHeight);

   // Cross-axis alignment: start-aligned to the selection, then clamped.
   const alignedTop = clamp(sel.top, minY, maxTop);
   const alignedLeft = clamp(sel.left, minX, maxLeft);

   const room = {
     right: maxX - sel.right - margin,
     left: sel.left - minX - margin,
     below: maxY - sel.bottom - margin,
     above: sel.top - minY - margin,
   };

   const candidates = {
     right: () => ({ left: sel.right + margin, top: alignedTop }),
     left: () => ({ left: sel.left - margin - panelWidth, top: alignedTop }),
     below: () => ({ left: alignedLeft, top: sel.bottom + margin }),
     above: () => ({ left: alignedLeft, top: sel.top - margin - panelHeight }),
   };

   const required = {
     right: panelWidth,
     left: panelWidth,
     below: panelHeight,
     above: panelHeight,
   };

   const preferredOrder = ['right', 'left', 'below', 'above'];

   for (const side of preferredOrder) {
     if (room[side] >= required[side]) {
       const position = candidates[side]();
       return {
         left: clamp(position.left, minX, maxLeft),
         top: clamp(position.top, minY, maxTop),
         side,
       };
     }
   }

   // Nothing fits: choose the side with the most room relative to need,
   // push the panel as far toward that side as possible, staying in the viewport.
   let bestSide = preferredOrder[0];
   let bestRatio = -Infinity;
   for (const side of preferredOrder) {
     const need = required[side] || 1;
     const ratio = Math.max(0, room[side]) / need;
     if (ratio > bestRatio) {
       bestRatio = ratio;
       bestSide = side;
     }
   }

   const fallback = {
     right: { left: maxLeft, top: alignedTop },
     left: { left: minX, top: alignedTop },
     below: { left: alignedLeft, top: maxTop },
     above: { left: alignedLeft, top: minY },
   }[bestSide];

   return {
     left: clamp(fallback.left, minX, maxLeft),
     top: clamp(fallback.top, minY, maxTop),
     side: bestSide,
   };
 }
 function setMarking(on){
   marking=on;drag=null;
   addIssue.textContent=on?'Отменить выделение':'Добавить замечание';
   addIssue.setAttribute('aria-pressed',String(on));
   svg.style.cursor=on?'crosshair':'grab';
   state.textContent=on?'Обведите участок на плане. Esc — отмена.':statusText();
 }
 function cancelMarking(){setMarking(false);pending=null;draw();addIssue.focus({preventScroll:true});}
 function closeEditor(){
   pending=null;editing=null;editor.hidden=true;quickAdd.hidden=false;draw();
   addIssue.focus({preventScroll:true});
 }
 function positionEditor(){
   if(editor.hidden||!pending)return;
   const matrix=svg.getScreenCTM();
   if(!matrix)return;
   const [x0,y0,x1,y1]=pending;
   const points=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]].map(([x,y])=>new DOMPoint(x,y).matrixTransform(matrix));
   const xs=points.map(p=>p.x),ys=points.map(p=>p.y);
   const rect={left:Math.min(...xs),top:Math.min(...ys),right:Math.max(...xs),bottom:Math.max(...ys)};
   const panel=editor.getBoundingClientRect();
   const pos=placeNearSelection(rect,panel,{width:document.documentElement.clientWidth,height:window.innerHeight});
   editor.style.left=pos.left+'px';editor.style.top=pos.top+'px';
   editor.dataset.side=pos.side;
 }
 let positionFrame=0;
 function scheduleEditor(){
   if(editor.hidden||positionFrame)return;
   positionFrame=requestAnimationFrame(()=>{positionFrame=0;positionEditor();});
 }
 window.addEventListener('scroll',scheduleEditor,{passive:true,capture:true});
 window.addEventListener('resize',scheduleEditor,{passive:true});
 new ResizeObserver(scheduleEditor).observe(editor);
 function openEditor(isNew){
   editorTitle.textContent=isNew?'Новое замечание':'Изменить замечание';
   editor.hidden=false;quickAdd.hidden=true;save.disabled=!kind.value;
   draw();positionEditor();(isNew?kind:note).focus({preventScroll:true});
 }
 function capture(e){if(!marking)return false;e.preventDefault();e.stopImmediatePropagation();return true;}
 function dragBounds(e){
   const p=bounded(point(e));
   return [Math.min(drag.x,p.x),Math.min(drag.y,p.y),Math.max(drag.x,p.x),Math.max(drag.y,p.y)];
 }
 svg.addEventListener('pointerdown',e=>{
   if(!marking||e.button!==0||drag)return;
   capture(e);editing=null;const start=bounded(point(e));
   drag={...start,id:e.pointerId};pending=[start.x,start.y,start.x,start.y];svg.setPointerCapture(e.pointerId);draw();
 },true);
 svg.addEventListener('pointermove',e=>{if(!marking||drag?.id!==e.pointerId)return;capture(e);pending=dragBounds(e);draw();},true);
 svg.addEventListener('pointerup',e=>{
   if(!marking||drag?.id!==e.pointerId)return;
   capture(e);pending=dragBounds(e);drag=null;
   const [x0,y0,x1,y1]=pending;
   if(x1-x0<.2||y1-y0<.2){pending=null;draw();state.textContent='Участок слишком мал: обведите прямоугольник.';return;}
   setMarking(false);editing=null;kind.value='';note.value='';openEditor(true);
 },true);
 svg.addEventListener('pointercancel',e=>{if(!marking||drag?.id!==e.pointerId)return;capture(e);drag=null;pending=null;draw();},true);
 document.addEventListener('keydown',e=>{
   if(e.key!=='Escape'||(!marking&&editor.hidden))return;
   e.preventDefault();e.stopImmediatePropagation();
   if(marking)cancelMarking();else closeEditor();
 },true);
 show.onchange=()=>draw();
 function validMark(q){return q&&typeof q.id==='string'&&q.id.length<150&&types.some(t=>t[0]===q.error_type)&&Array.isArray(q.bbox_pdf_display_pt)&&q.bbox_pdf_display_pt.length===4&&q.bbox_pdf_display_pt.every(v=>Number.isFinite(v)&&Math.abs(v)<100000)&&q.bbox_pdf_display_pt[2]>q.bbox_pdf_display_pt[0]&&q.bbox_pdf_display_pt[3]>q.bbox_pdf_display_pt[1]&&typeof q.comment==='string'&&q.comment.length<=10000&&['open','resolved'].includes(q.status);}
 marks=marks.filter(validMark);
 mergeNumbers(cfg.initial_issue_numbers);
 numberMarks();
 // Explicit user-export revisions may update older local copies by timestamp.
 // Detection QA never updates user status. Newer local edits and deletions win.
 const seedKey=storageKey+':seeded-ids';let seen=new Set();
 try{seen=new Set(JSON.parse(localStorage.getItem(seedKey)||'[]'));}catch(e){storageOK=false;}
 function bindingMatches(q){return q.source_sha256===cfg.source_sha256&&q.pdf_page===cfg.pdf_page&&q.view===cfg.view;}
 function incomingRecord(q,authoritative,transported){const next={...q},decision=statusDecisions[q.id];
   // A comment edit updates the record, not the separate status decision.
   const incoming=validDecision(transported)&&transported.status===q.status?transported:null;
   const stamp=Date.parse(incoming?incoming.at:q.updated_at);
   if(validDecision(decision)&&Date.parse(decision.at)>=stamp)next.status=decision.status;
   else if(authoritative&&incoming){statusDecisions[q.id]={...incoming};statusClockChanged=true;}
   else if(authoritative&&Number.isFinite(stamp))rememberStatus(next,q.updated_at,'user_export');
   return next;
 }
 function mergeMarks(incoming,updateExisting,transported){let changed=false;const by=new Map(marks.map(q=>[q.id,q]));
   for(const q of incoming){if(!validMark(q)||!bindingMatches(q))continue;const previous=by.get(q.id),decision=transported&&Object.prototype.hasOwnProperty.call(transported,q.id)?transported[q.id]:null;
     if(!previous){if(seen.has(q.id)||Object.prototype.hasOwnProperty.call(tombstones,q.id))continue;by.set(q.id,incomingRecord(q,updateExisting,decision));changed=true;}
     else if(updateExisting&&Number.isFinite(Date.parse(q.updated_at))&&Number.isFinite(Date.parse(previous.updated_at))&&Date.parse(q.updated_at)>Date.parse(previous.updated_at)){by.set(q.id,incomingRecord(q,updateExisting,decision));changed=true;}
     if(!seen.has(q.id)){seen.add(q.id);changed=true;}
   }marks=[...by.values()];return changed;
 }
 const review=cfg.initial_user_review;
 const userRevision=review&&review.authority==='user_export'&&bindingMatches(review)&&typeof review.export_sha256==='string'&&/^[a-f0-9]{64}$/.test(review.export_sha256)&&typeof review.reviewed_dataset_id==='string'&&typeof review.reviewed_engine_manifest_sha256==='string';
 const seededChanged=mergeMarks(cfg.initial_errors||[],!!userRevision);
 numberMarks();
 function applyStatusDecision(id,decision,authority){if(!validDecision(decision))return false;const q=marks.find(r=>r.id===id);if(!q)return false;
   const prior=statusDecisions[id],stamp=validDecision(prior)?Date.parse(prior.at):Date.parse(q.updated_at);
   if(Number.isFinite(stamp)&&Date.parse(decision.at)<=stamp)return false;
   q.status=decision.status;rememberStatus(q,decision.at,authority);return true;
 }
 let statusPatched=false;
 for(const patch of cfg.initial_user_status_updates||[]){const fields=patch?.fields;
   if(!patch||patch.schema!=='ar-user-review-status-override-v1'||patch.status_only!==true||patch.source_pdf_sha256!==cfg.source_sha256||patch.pdf_page!==cfg.pdf_page||patch.view!==cfg.view||patch.original_review_sha256!==review?.export_sha256||patch.engineer_acceptance!==false||patch.quantity_release_allowed!==false||typeof patch.record_sha256!=='string'||!/^[a-f0-9]{64}$/.test(patch.record_sha256)||!fields||typeof fields!=='object'||Array.isArray(fields)||Object.keys(fields).length!==1||!Object.prototype.hasOwnProperty.call(fields,'status'))continue;
   statusPatched=applyStatusDecision(patch.issue_id,{status:fields.status,at:patch.recorded_at},'direct_user_status_only')||statusPatched;
 }
 if(seededChanged||statusPatched||statusClockChanged||numbersChanged){try{localStorage.setItem(storageKey,JSON.stringify(marks));localStorage.setItem(seedKey,JSON.stringify([...seen]));localStorage.setItem(statusDecisionKey,JSON.stringify(statusDecisions));localStorage.setItem(numberKey,JSON.stringify(issueNumbers));}catch(e){storageOK=false;}}
 function statusText(){const open=marks.filter(q=>q.status==='open').length;return storageOK?`Сохранено в этом браузере: ${marks.length}. Открыто: ${open}. Для передачи на перепроверку нажмите «Сохранить замечания JSON».`:'Браузер не разрешил локальное сохранение. Сохраните замечания в JSON, чтобы не потерять их.';}
 function persist(){numberMarks();try{localStorage.setItem(numberKey,JSON.stringify(issueNumbers));localStorage.setItem(storageKey,JSON.stringify(marks));localStorage.setItem(seedKey,JSON.stringify([...seen]));localStorage.setItem(tombstoneKey,JSON.stringify(tombstones));localStorage.setItem(statusDecisionKey,JSON.stringify(statusDecisions));localStorage.setItem('ar-error-reviewer',reviewer.value.trim());storageOK=true;}catch(e){storageOK=false;}state.textContent=statusText();renderList();draw();}
 function saveMark(){if(!pending||!types.some(([key])=>key===kind.value))return;const now=new Date().toISOString();if(editing){const q=marks.find(q=>q.id===editing);if(q)Object.assign(q,{error_type:kind.value,comment:note.value.trim(),reviewer:reviewer.value.trim(),updated_at:now});}
   else marks.push({id:crypto.randomUUID?.()||`issue-${Date.now()}-${Math.random().toString(16).slice(2)}`,error_type:kind.value,comment:note.value.trim(),reviewer:reviewer.value.trim(),bbox_pdf_display_pt:[...pending],coordinate_system:'pdf_display_pt',status:'open',created_at:now,updated_at:now,origin_dataset_id:cfg.dataset_id,origin_engine_manifest_sha256:cfg.engine_manifest_sha256||null,origin_report:cfg.report_path,source_sha256:cfg.source_sha256,pdf_page:cfg.pdf_page,view:cfg.view});
   pending=null;editing=null;editor.hidden=true;quickAdd.hidden=false;persist();addIssue.focus({preventScroll:true});}
 function technicalReview(q){const review=cfg.technical_issue_review;if(!q||typeof q.id!=='string'||!review||typeof review!=='object'||Array.isArray(review)||review.status!=='source_transfer_checked_partial_unknown'||review.user_issue_status_modified!==false||review.quantity_release_allowed!==false)return null;const b=review.source_binding;if(!b||typeof b!=='object'||Array.isArray(b))return null;for(const key of ['source_sha256','pdf_page','view','dataset_id','engine_manifest_sha256'])if(cfg[key]===undefined||cfg[key]===null||b[key]!==cfg[key])return null;const records=review.issues;if(!records||typeof records!=='object'||Array.isArray(records)||!Object.prototype.hasOwnProperty.call(records,q.id))return null;const record=records[q.id];return record&&typeof record==='object'&&!Array.isArray(record)&&record.technical_status==='source_parts_transferred_requires_review'&&record.scope==='native_door_components_only'&&record.text==='Дверные исходные детали перенесены; тип/полный проём требуют проверки'&&typeof record.scope_note==='string'&&record.wall_part_status==='not_checked'&&record.user_issue_status_modified===false?record:null;}
 function renderList(){
   list.replaceChildren();
   archivedList.replaceChildren();
   undo.hidden=!deleted;
   const archivedCount=marks.filter(q=>q.status==='resolved').length;
   archive.hidden=archivedCount===0;
   archiveTitle.textContent=`Архив принятых (${archivedCount})`;
   if(archivedCount===marks.length)list.append(make('li','Нет открытых замечаний.'));
   for(const q of [...marks].sort((a,b)=>issueNumbers[a.id]-issueNumbers[b.id])){
     const archived=q.status==='resolved';
     const row=make('li');row.className='ar-error-row';row.dataset.issue=q.id;
     row.append(make('strong',`${issueNumbers[q.id]}. ${label(q.error_type)} · ${archived?'Проверено: исправлено':'Нужно перепроверить'}`),make('p',q.comment||'Без комментария'));
     const stale=q.origin_dataset_id!==cfg.dataset_id;row.append(make('small',`${q.reviewer||'Проверяющий не указан'} · ${new Date(q.created_at).toLocaleString('ru-RU')}${stale?' · Отметка другой редакции, нужна сверка с текущей геометрией':''}`));
     const checked=technicalReview(q),technical=make('p',checked?checked.text:'Техническая проверка: не проверено');technical.className='ar-technical-source-review';technical.dataset.technicalStatus=checked?'source_parts_transferred_requires_review':'not_checked';technical.style.cssText=checked?'padding:8px 10px;background:#edf4fa;border-left:3px solid #5b7b94;font-size:14px':'font-size:13px;color:#64748b';row.append(technical);if(checked?.scope_note)row.append(make('small',checked.scope_note));
     const actions=make('div');actions.className='ar-error-toolbar';
     actions.append(button('К участку',()=>{
       const b=q.bbox_pdf_display_pt,m=Math.max(b[2]-b[0],b[3]-b[1])*.3;
       setView([b[0]-m,b[1]-m,b[2]-b[0]+m*2,b[3]-b[1]+m*2]);
       svg.scrollIntoView({block:'center'});
     }),button('Изменить',()=>{
       setMarking(false);pending=[...q.bbox_pdf_display_pt];editing=q.id;
       kind.value=q.error_type;note.value=q.comment;reviewer.value=q.reviewer||'';
       const b=pending,m=Math.max(b[2]-b[0],b[3]-b[1])*.35;
       setView([b[0]-m,b[1]-m,b[2]-b[0]+m*2,b[3]-b[1]+m*2]);
       svg.scrollIntoView({block:'nearest'});
       openEditor(false);
     }),button(archived?'Вернуть на перепроверку':'Проверено: исправлено',()=>{
       q.status=archived?'open':'resolved';q.updated_at=new Date().toISOString();
       q.checked_dataset_id=cfg.dataset_id;rememberStatus(q,q.updated_at,'local_user_status_action');persist();
     }),button('Удалить',()=>{
       if(editing===q.id)cancel.onclick();
       deleted=q;seen.add(q.id);tombstones[q.id]=new Date().toISOString();
       marks=marks.filter(r=>r.id!==q.id);persist();
     }));
     row.append(actions);
     (archived?archivedList:list).append(row);
   }
 }
 function draw(){
   savedOverlay.replaceChildren();draftOverlay.replaceChildren();
   savedOverlay.style.display=show.checked?'inline':'none';
   savedOverlay.setAttribute('aria-hidden',String(!show.checked));
   const size=Number(svg.viewBox.baseVal.width)||100;
   for(const q of marks){
     if(q.status==='open'||archive.open)rect(q.bbox_pdf_display_pt,q.status,issueNumbers[q.id],size,savedOverlay);
   }
   if(pending&&(show.checked||!editing))rect(pending,'pending',null,size,draftOverlay);
   scheduleEditor();
 }
 function rect(b,status,index,size,target){const r=document.createElementNS(NS,'rect');for(const [k,v]of Object.entries({x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1]}))r.setAttribute(k,v);r.setAttribute('class','ar-error-mark'+(status==='resolved'?' ar-resolved':''));target.append(r);if(index!==null){const t=document.createElementNS(NS,'text');t.setAttribute('x',b[0]);t.setAttribute('y',b[1]);t.style.fontSize=String(size/75)+'px';t.setAttribute('class','ar-error-number');t.textContent=index;target.append(t);}}
 new MutationObserver(draw).observe(svg,{attributes:true,attributeFilter:['viewBox']});
 function bundle(){return{schema:'ar-architecture-error-review-v1',source_sha256:cfg.source_sha256,pdf_page:cfg.pdf_page,view:cfg.view,dataset_id:cfg.dataset_id,engine_manifest_sha256:cfg.engine_manifest_sha256||null,coordinate_system:'pdf_display_pt',crop_pdf_display_pt:cfg.crop_pdf_display_pt,report_path:cfg.report_path,exported_at:new Date().toISOString(),reviewer:reviewer.value.trim(),errors:marks,issue_numbers:{...issueNumbers},status_decisions:statusDecisions,user_status_updates:cfg.initial_user_status_updates||[],engineer_acceptance:false,quantity_release_allowed:false};}
 function exportJSON(){exportText.value=JSON.stringify(bundle(),null,2);exportPanel.hidden=false;state.textContent='JSON подготовлен: сохраните файл или скопируйте содержимое.';}
 async function saveJSONFile(){const filename=`Ошибки_PDF_${String(cfg.pdf_page).padStart(3,'0')}_Вид_${String(cfg.view).padStart(2,'0')}_${new Date().toISOString().replace(/[:.]/g,'-')}.json`;
   if(typeof window.showSaveFilePicker==='function'){try{const handle=await window.showSaveFilePicker({suggestedName:filename,types:[{description:'Замечания JSON',accept:{'application/json':['.json']}}]});const writable=await handle.createWritable();await writable.write(exportText.value);await writable.close();state.textContent='Файл замечаний сохранён.';return;}catch(e){state.textContent=e.name==='AbortError'?'Сохранение отменено. JSON остаётся доступным для копирования.':'Сохранение недоступно. Скопируйте JSON или воспользуйтесь загрузкой файла.';return;}}
   const blob=new Blob([exportText.value],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob),a=make('a');a.href=url;a.download=filename;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);state.textContent='Файл отправлен на скачивание. Если браузер не сохранил его, воспользуйтесь кнопкой «Скопировать JSON».';
 }
 async function importJSON(){const file=importFile.files?.[0];if(!file)return;try{if(file.size>10000000)throw Error('Файл больше 10 МБ.');const value=JSON.parse((await file.text()).replace(/^\uFEFF/,''));if(value.schema!=='ar-architecture-error-review-v1'||value.source_sha256!==cfg.source_sha256||value.pdf_page!==cfg.pdf_page||value.view!==cfg.view)throw Error('Замечания относятся к другому PDF, листу или виду.');if(!Array.isArray(value.errors)||!value.errors.every(validMark))throw Error('Некорректный формат отметок.');if(!value.errors.every(bindingMatches))throw Error('Привязка отдельной отметки не совпадает с планом.');const rawDecisions=value.status_decisions,decisions=rawDecisions&&typeof rawDecisions==='object'&&!Array.isArray(rawDecisions)?rawDecisions:null;mergeMarks(value.errors,true,decisions);if(decisions)for(const q of value.errors){const decision=Object.prototype.hasOwnProperty.call(decisions,q.id)?decisions[q.id]:null;if(validDecision(decision)&&decision.status===q.status&&applyStatusDecision(q.id,decision,'imported_user_status_decision'))statusDecisions[q.id]={...decision};}mergeNumbers(value.issue_numbers);persist();state.textContent=`Загружено отметок: ${value.errors.length}. `+statusText();}catch(e){state.textContent='Не удалось загрузить: '+e.message;}finally{importFile.value='';}}
 window.AR_ERROR_REVIEW_API={exportBundle:bundle,storageKey};
 state.textContent=statusText();renderList();draw();
})();
