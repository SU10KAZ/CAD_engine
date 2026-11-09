'use strict';
(() => {
 const data=window.ELEMENT_CATALOG;
 const $=id=>document.getElementById(id);
 const classes=new Map(data.classes.map(c=>[c.id,c]));
 const cases=new Map(data.cases.map(c=>[c.id,c]));
 const storageKey='ar-elements-v1:'+data.dataset.id;
 const escape=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 let state={reviewer:'',decisions:{}};
 for(const row of data.decisions)state.decisions[row.case_id]=row;
 try{const saved=JSON.parse(localStorage.getItem(storageKey)||'null');if(saved){state.reviewer=saved.reviewer||'';for(const row of Object.values(saved.decisions||{})){if(cases.get(row.case_id)?.digest===row.case_digest)state.decisions[row.case_id]=row;}}}catch(e){$('save-state').textContent='Локальное хранение недоступно; используйте JSON.';}
 $('reviewer').value=state.reviewer;
 let currentPage=0;const pageSize=18;
 const decisionNames={accept:'Тип подтвержден',wrong_type:'Ошибочный тип',wrong_boundary:'Уточнить границы',not_object:'Лишняя геометрия',unsure:'Нужен разбор'};
 const scopeNames={component:'Выделенные компоненты',selected_geometry:'Выделенная геометрия',context_only:'Только контекст — границы не выделены',text_only:'Выделена только надпись'};
 const groups=[...new Set(data.classes.map(c=>c.group))];
 for(const group of groups)$('group').insertAdjacentHTML('beforeend',`<option>${escape(group)}</option>`);
 for(const c of data.classes)$('class').insertAdjacentHTML('beforeend',`<option value="${c.id}">${escape(c.name)} (${c.reference_cards})</option>`);
 $('scope').textContent=`Пилот: PDF ${data.dataset.pdf_page}, лист ${data.dataset.printed_sheet}. Справочник содержит типы и варианты, найденные на одном плане. Число кандидатов не является числом строительных изделий.`;
 function persist(message='Отметки сохранены в этом браузере'){
  state.reviewer=$('reviewer').value.trim();
  try{localStorage.setItem(storageKey,JSON.stringify(state));$('save-state').textContent=message;}
  catch(e){$('save-state').textContent='Не удалось сохранить в браузере. Выгрузите JSON.';}
  summary();
 }
 function summary(){
  const decisions=Object.values(state.decisions),accepted=decisions.filter(r=>r.decision==='accept');
  const metrics=[[data.classes.length,'типов в справочнике'],[data.cases.length,'карточек примеров'],[data.coverage.candidate_occurrences,'кандидатов в реестре'],[accepted.length,'примеров с подтвержденным типом']];
  $('summary').innerHTML=metrics.map(([n,s])=>`<div class="metric"><b>${n}</b><span>${s}</span></div>`).join('');
  $('readiness').innerHTML='<table><thead><tr><th>Тип</th><th>Примеры / проверены</th><th>Что еще нужно для пакетного запуска</th></tr></thead><tbody>'+data.readiness.map(r=>{
   const reviewed=data.cases.filter(c=>c.class_id===r.class_id&&state.decisions[c.id]?.decision==='accept').length;
   return `<tr><td>${escape(classes.get(r.class_id).name)}</td><td>${r.examples} / ${reviewed}</td><td>${escape(r.reasons.join('; '))}</td></tr>`;
  }).join('')+'</tbody></table><p class="muted">Таблица готовности рассчитывается процессором при импорте JSON. Рабочие отметки браузера показываются в счетчике; проверка другого объекта и отрицательных примеров выполняется отдельно.</p>';
 }
 function selected(){
  const q=$('search').value.toLocaleLowerCase('ru'),group=$('group').value,cid=$('class').value,status=$('status').value;
  let list=data.cases.filter(c=>{
   const cl=classes.get(c.class_id),decision=state.decisions[c.id]?.decision||'pending';
   return (!group||cl.group===group)&&(!cid||cid===c.class_id)&&(!status||status===decision)&&
      (!q||[c.id,cl.name,cl.required_evidence,c.note,c.variant,c.existing_review?.anchor||'',...c.texts.map(t=>t.text)].join(' ').toLocaleLowerCase('ru').includes(q));
  });
  const empty=data.classes.filter(c=>!c.reference_cards&&(!group||c.group===group)&&(!cid||cid===c.id)&&
      (!q||(c.name+' '+c.required_evidence).toLocaleLowerCase('ru').includes(q)));
  if(status==='empty')return empty.map(c=>({empty:true,class_id:c.id}));
  if(!status)list=list.concat(empty.map(c=>({empty:true,class_id:c.id})));
  return list;
 }
 function render(){
  const list=selected();const pages=Math.max(1,Math.ceil(list.length/pageSize));currentPage=Math.min(currentPage,pages-1);
  $('found').textContent=`Показано ${list.length} карточек / типов. Голубым — выбранная геометрия; охристая рамка обозначает только область контекста.`;
  $('page').textContent=`${currentPage+1} / ${pages}`;$('prev').disabled=currentPage===0;$('next').disabled=currentPage===pages-1;
  $('cards').innerHTML=list.slice(currentPage*pageSize,(currentPage+1)*pageSize).map(c=>{
   const cl=classes.get(c.class_id);
   if(c.empty)return `<article class="empty-card"><div class="body"><span class="tag warn">Нужен проверенный пример</span><h2>${escape(cl.name)}</h2><p>${escape(cl.required_evidence)}</p><p>${escape(cl.exclusions)}</p><p class="muted">Отдельный надежный пример на пилоте пока не выделен. Тип зарегистрирован для пополнения на следующих чертежах.</p></div></article>`;
   const row=state.decisions[c.id],restricted=['context_only','text_only'].includes(c.scope),checks=row?.checks||{};
   const correction=`<option value="">Уточненный тип…</option>`+data.classes.map(k=>`<option value="${k.id}" ${row?.target_class===k.id?'selected':''}>${escape(k.name)}</option>`).join('');
   return `<article id="${c.id}" data-case="${c.id}" data-decision="${row?.decision||'pending'}"><div class="body"><span class="tag ${restricted?'warn':''}">${escape(scopeNames[c.scope])}</span><h2>Э${String(c.sequence).padStart(3,'0')} · ${escape(cl.name)}</h2><div class="muted">${c.id}${c.existing_review?' · '+escape(c.existing_review.anchor):''} · вариант ${escape(c.variant)} · похожих кандидатов ${c.variant_occurrences}</div></div>
   <a href="${escape(c.images.source)}" target="_blank" title="Открыть исходный фрагмент"><img class="reference-image" src="${escape($('overlay').checked?c.images.overlay:c.images.source)}" data-source="${escape(c.images.source)}" data-overlay="${escape(c.images.overlay)}" loading="lazy" alt="Пример ${c.id}"></a>
   <div class="body"><p class="muted"><a href="${escape(c.images.overlay)}" target="_blank">Выделение крупно</a> · <a href="${escape(c.images.source)}" target="_blank">Источник крупно</a>${c.preview_rotation_deg?' · Картинка повернута для чтения':''}</p><p class="note">${escape(c.note)}</p><p class="criteria"><b>Признаки:</b> ${escape(cl.required_evidence)}</p><p class="criteria"><b>Проверить:</b> ${escape(cl.exclusions)}</p>
   <details><summary>Положение на листе и источник</summary><img class="context-image" src="${escape(c.images.context)}" loading="lazy" alt="Положение на плане"><p class="muted">PDF ${c.pdf_page} · исходных путей ${c.source_paths.length} · версия ${cl.version} · ${c.digest.slice(0,12)}</p>${c.existing_review?`<p><a href="${escape(c.existing_review.file)}#${escape(c.existing_review.anchor)}">Открыть полный предыдущий отчет</a></p>`:''}</details>
   <div class="checks">${[['type','Тип верный'],['boundary','Границы верные'],['composition','Состав полный']].map(([key,label])=>`<label><input type="checkbox" data-check="${key}" ${checks[key]?'checked':''} ${restricted&&key!=='type'?'disabled':''}>${label}</label>`).join('')}</div>
   ${restricted?'<p class="muted">Эта карточка позволяет подтвердить тип по контексту. Границы целого объекта по ней не подтверждаются.</p>':''}
   <div class="decision-row">${Object.entries(decisionNames).map(([key,label])=>`<button data-action="${key}" ${key==='accept'?'class="primary"':''}>${label}</button>`).join('')}<button data-action="clear">Сбросить</button></div>
   <select class="correction" aria-label="Правильный тип">${correction}</select><textarea aria-label="Замечание" placeholder="Что нужно исправить или добавить">${escape(row?.note||'')}</textarea><p class="muted result">${row?escape(decisionNames[row.decision]+' · '+row.reviewer):'Решение пока не сохранено'}</p></div></article>`;
  }).join('');
  summary();
 }
 $('cards').addEventListener('click',event=>{
  const button=event.target.closest('button[data-action]');if(!button)return;
  const card=button.closest('article'),c=cases.get(card.dataset.case),action=button.dataset.action;
  if(action==='clear'){delete state.decisions[c.id];persist();render();return;}
  const reviewer=$('reviewer').value.trim();if(!reviewer){$('reviewer').focus();$('save-state').textContent='Укажите, кто проверил пример.';return;}
  const checks=Object.fromEntries([...card.querySelectorAll('[data-check]')].map(i=>[i.dataset.check,i.checked]));
  if(action==='accept'&&!checks.type){card.querySelector('[data-check=type]').focus();card.querySelector('.result').textContent='Для подтверждения отметьте «Тип верный».';return;}
  const target=card.querySelector('.correction').value,note=card.querySelector('textarea').value.trim();
  if(action==='wrong_type'&&!target&&!note){card.querySelector('.result').textContent='Укажите правильный тип или пояснение.';return;}
  state.decisions[c.id]={case_id:c.id,case_digest:c.digest,decision:action,checks,reviewer,note,target_class:target,timestamp:new Date().toISOString()};
  persist();card.dataset.decision=action;card.querySelector('.result').textContent=decisionNames[action]+' · '+reviewer;
 });
 for(const id of ['search','group','class','status'])$(id).addEventListener(id==='search'?'input':'change',()=>{currentPage=0;render();});
 $('overlay').addEventListener('change',()=>{for(const img of document.querySelectorAll('img.reference-image'))img.src=$('overlay').checked?img.dataset.overlay:img.dataset.source;});
 $('reviewer').addEventListener('change',()=>persist());
 for(const [id,delta]of[['prev',-1],['next',1]])$(id).addEventListener('click',()=>{currentPage+=delta;render();$('found').scrollIntoView();});
 function reviewBundle(){return {schema:'ar-element-review-v1',dataset_id:data.dataset.id,source_sha256:data.dataset.source_sha256,exported_at:new Date().toISOString(),decisions:Object.values(state.decisions)};}
 $('export').addEventListener('click',()=>{
  $('export-json').value=JSON.stringify(reviewBundle(),null,2);$('export-hint').textContent='';$('export-dialog').showModal();
 });
 $('close-export').addEventListener('click',()=>$('export-dialog').close());
 $('copy-json').addEventListener('click',async()=>{
  try{await navigator.clipboard.writeText($('export-json').value);$('export-hint').textContent='JSON скопирован.';}
  catch(error){$('export-json').focus();$('export-json').select();$('export-hint').textContent='Текст выделен. Нажмите Ctrl+C и сохраните его в файл JSON.';}
 });
 $('save-json').addEventListener('click',async()=>{
  const content=$('export-json').value,name='Подтверждения_элементов_'+data.dataset.id+'.json';
  if(window.showSaveFilePicker){
   try{
    const handle=await window.showSaveFilePicker({suggestedName:name,types:[{description:'JSON подтверждений',accept:{'application/json':['.json']}}]});
    const writer=await handle.createWritable();await writer.write(content);await writer.close();
    $('export-hint').textContent='Файл сохранен. Его можно передать в чат для применения.';return;
   }catch(error){if(error.name==='AbortError')return;}
  }
  const blob=new Blob([content],{type:'application/json;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');
  a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
  $('export-hint').textContent='Запрошено скачивание. Если браузер его ограничил, используйте «Копировать JSON».';
 });
 $('import').addEventListener('change',async event=>{
  try{
   const file=event.target.files[0];if(!file)return;const bundle=JSON.parse(await file.text());
   if(bundle.schema!=='ar-element-review-v1'||bundle.dataset_id!==data.dataset.id||bundle.source_sha256!==data.dataset.source_sha256||!Array.isArray(bundle.decisions))throw Error('Это другой набор карточек или измененный исходник.');
   const seen=new Set();
   for(const row of bundle.decisions){
    const c=cases.get(row.case_id),checks=row.checks;
    if(!c||c.digest!==row.case_digest||seen.has(row.case_id)||!Object.hasOwn(decisionNames,row.decision)||typeof row.reviewer!=='string'||!row.reviewer.trim())throw Error('Есть устаревшая, повторная или некорректная карточка.');
    seen.add(row.case_id);
    if(!checks||['type','boundary','composition'].some(k=>typeof checks[k]!=='boolean')||row.decision==='accept'&&!checks.type)throw Error('Не заполнены признаки проверки.');
    if(['context_only','text_only'].includes(c.scope)&&(checks.boundary||checks.composition))throw Error('Для контекстной карточки нельзя подтвердить границы целого объекта.');
    if(row.target_class&&!classes.has(row.target_class))throw Error('Неизвестный правильный тип.');
    if(row.decision==='wrong_type'&&!row.target_class&&!String(row.note||'').trim())throw Error('Для ошибки типа нужно пояснение.');
   }
   for(const row of bundle.decisions)state.decisions[row.case_id]=row;
   persist('JSON загружен; решения привязаны к текущим карточкам.');render();
  }catch(error){$('save-state').textContent='Не загружено: '+error.message;}
  event.target.value='';
 });
 const route=new URLSearchParams(location.search),requestedClass=route.get('class');
 if(classes.has(requestedClass))$('class').value=requestedClass;
 const requestedCase=cases.get(decodeURIComponent(location.hash.slice(1)));
 if(requestedCase){
  $('class').value=requestedCase.class_id;
  const index=selected().findIndex(c=>c.id===requestedCase.id);
  if(index>=0)currentPage=Math.floor(index/pageSize);
 }
 render();
 if(requestedCase)requestAnimationFrame(()=>document.getElementById(requestedCase.id)?.scrollIntoView());
 // Read-only diagnostics used by local browser QA; no remote services or requests.
 window.elementCatalogDiagnostics=()=>({dataset_id:data.dataset.id,cards:data.cases.length,decisions:Object.keys(state.decisions).length});
})();
