'use strict';
(()=>{
 const data=window.PLAN_REVIEW,$=id=>document.getElementById(id),s=data.summary;
 const escape=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const architecture=s.processing_mode==='architecture';
 const key='ar-plan-review:'+data.dataset_id;let state={reviewer:'',decisions:{}};
 try{const old=JSON.parse(localStorage.getItem(key)||'null');if(old){state.reviewer=old.reviewer||'';
  for(const [id,row]of Object.entries(old.decisions||{}))if(data.nodes.some(n=>n.id===id&&n.digest===row.node_digest))state.decisions[id]=row;
 }}catch(error){}
 const recorded=data.current_review;
 if(recorded?.schema==='ar-plan-node-review-v1'&&recorded.dataset_id===data.dataset_id&&recorded.source_sha256===s.source_sha256){
  const seen=new Set();
  const valid=recorded.decisions.every(row=>!seen.has(row.node_id)&&seen.add(row.node_id)&&
   data.nodes.some(n=>n.id===row.node_id&&n.digest===row.node_digest)&&
   ['correct','missing','mixed','unclear'].includes(row.decision)&&row.reviewer?.trim());
  if(valid)for(const row of recorded.decisions){
   const local=state.decisions[row.node_id];
   if(!local||Date.parse(row.timestamp)>=Date.parse(local.timestamp))state.decisions[row.node_id]=row;
   if(!state.reviewer)state.reviewer=row.reviewer;
  }
 }
 $('reviewer').value=state.reviewer||'';
 const metrics=[[s.cladding_matches+'/'+s.cladding_symbol_references,'полос этого обозначения облицовки'],[s.insulation_underlays,'участков утеплительной штриховки'],[s.masonry_source_fills,'фрагментов кладки / перегородок'],[s.monolith_source_fills,'монолитных фрагментов'],[s.strict_door_leaves,'дверных створок'],[s.door_opening_groups,'геометрических групп проемов']];
 if(architecture)metrics[0]=[s.cladding_matches,'совпадений обозначения фасада; тип проверить'];
 if(s.analysis_version==='pdf-finish-engine-v2'&&!architecture)metrics.push([s.existing_plaster_20_contours,'контуров штукатурки 20 мм'],[s.compound_stacks,'конструкция C112-100']);
 if(s.door_blocks!==undefined){metrics[4]=[s.door_blocks,'дверных блоков с проёмом и коробкой'];metrics[5]=[s.double_door_groups,'из них двупольных, по одному блоку'];}
 if(s.common_finish?.source_supported_plaster_returns)metrics.push([s.common_finish.source_supported_plaster_returns,'коротких участков штукатурки: проверить']);
 if(s.review_revision)document.querySelector('header h1').textContent='Проверка плана: исправления по замечаниям пользователя';
 if(architecture)document.querySelector('header h1').textContent='Архитектура пилота: проверка по PDF';
 $('summary').innerHTML=metrics.map(([n,label])=>`<div class="metric"><b>${n}</b><span>${label}</span></div>`).join('');
 $('issues').textContent=`Для проверки: ${s.white_hatched_underlays_requiring_review} подложка со спорным материалом; ${s.thin_parallel_contours_requiring_review} дополнительных тонких контуров; остаток штриховки около ${Math.round(s.unassigned_wall_hatch_length_mm)} мм суммарной длины штрихов. Это показатели разбора PDF, не строительные объемы.`;
 if(s.analysis_version==='pdf-finish-engine-v2')$('issues').textContent=`Из ${s.thin_parallel_contours_candidates} спорных контуров: штукатурка — ${s.existing_plaster_20_contours}, границы C112 — ${s.thin_contour_classes.c112_board_interfaces||0}, исключены оси, марки и профили лифтов — ${(s.thin_contour_classes.grid_annotation_not_finish||0)+(s.thin_contour_classes.room_tag_not_finish||0)+(s.thin_contour_classes.lift_profile_not_finish||0)}. Осталось неразобранных контуров: ${s.thin_parallel_contours_requiring_review}. Заполнение ${s.frame_zones_with_unspecified_infill} каркасной зоны требует уточнения. Остаток штриховки — около ${Math.round(s.unassigned_wall_hatch_length_mm)} мм длины PDF-штрихов. Это не строительные объемы.`;
 if(architecture)$('issues').textContent=`Отделка приостановлена. Масштаб: ${s.calibration_status}. Проёмов с неопределённым контуром: ${s.architecture?.opening_voids_requiring_review??'—'}. Зон МОП с границами для проверки: ${s.architecture?.rooms_requiring_review??'—'}. Типы фасадных профилей требуют подтверждения. Объёмы не выпускаются.`;
 for(const row of data.comparison||[])$('comparison-cards').insertAdjacentHTML('beforeend',`<article class="node"><h3>${escape(row.title)}</h3><a href="${row.image}"><img loading="eager" decoding="async" src="${row.image}" alt="${escape(row.title)}"></a></article>`);
 for(const layer of data.layers){
  $('layer-cards').insertAdjacentHTML('beforeend',`<article class="layer-card"><h3 style="color:${layer.color}">${escape(layer.name)}</h3><a href="${layer.isolated}"><img loading="eager" decoding="async" src="${layer.image}" alt="${escape(layer.name)}"></a><p><a href="${layer.isolated}">Слой крупно</a> · <a href="${layer.context}">На исходнике</a></p></article>`);
  $('switches').insertAdjacentHTML('beforeend',`<label style="color:${layer.color}"><input type="checkbox" data-layer="${layer.id}" checked>${escape(layer.name)}</label>`);
  $('scene').insertAdjacentHTML('beforeend',`<img id="layer-${layer.id}" src="${layer.image}" alt="${escape(layer.name)}">`);
 }
 function zoom(value){$('scene').style.width=(data.preview_size[0]*value)+'px';$('scene').style.height=(data.preview_size[1]*value)+'px';}
 zoom(.7);$('zoom').addEventListener('input',()=>zoom(Number($('zoom').value)));
 $('fit').addEventListener('click',()=>zoom(Math.min(($('viewport').clientWidth-20)/data.preview_size[0],($('viewport').clientHeight-20)/data.preview_size[1])));
 $('switches').addEventListener('change',e=>{if(e.target.dataset.layer)$('layer-'+e.target.dataset.layer).hidden=!e.target.checked;});
 $('background').addEventListener('change',()=>$('source').hidden=!$('background').checked);
 function choose(ids){for(const input of document.querySelectorAll('[data-layer]')){input.checked=ids===null||ids.includes(input.dataset.layer);$('layer-'+input.dataset.layer).hidden=!input.checked;}}
 $('all').addEventListener('click',()=>choose(null));$('none').addEventListener('click',()=>choose([]));
 $('facade').addEventListener('click',()=>choose(['cladding','insulation','profiles','subsystem','screens','facade_candidates','qa']));
 if($('lamellae'))$('lamellae').addEventListener('click',()=>choose(['screens','subsystem']));
 $('structure').addEventListener('click',()=>choose(['masonry','monolith','walls','doors','plaster','boards','frame_zone','qa']));
 if($('finishes'))$('finishes').addEventListener('click',()=>choose(['plaster','boards','frame_zone','finish_surfaces','finish_returns','doors','qa']));
 if($('partitions'))$('partitions').addEventListener('click',()=>choose(['boards','frame_zone','walls','doors','qa']));
 const names={correct:'Узел верный',missing:'Есть пропуск',mixed:'Слои смешаны',unclear:'Нужен разбор'};
 for(const node of data.nodes){const row=state.decisions[node.id];
  const history=(data.review_history?.[node.id]||[]).map(q=>`<p><b>${escape(q.reviewer)} · ${escape(names[q.decision]||({preliminary_ok:'Предварительно ОК',system_hypothesis_requires_confirmation:'Тип профиля требует подтверждения',correction_requested:'Уточнение'}[q.status])||'Комментарий')}</b>: ${escape(q.note||'Без замечаний к исходной проверенной версии.')}<small>${escape(q.source_report||q.source_dataset_id||'')}</small></p>`).join('');
  $('node-cards').insertAdjacentHTML('beforeend',`<article id="${node.id}" class="node" data-node="${node.id}" data-decision="${row?.decision||'pending'}"><h3>${node.id}. ${escape(node.title)}</h3><p class="check">Проверить: ${escape(node.check)}</p><a href="${node.image}"><img loading="eager" decoding="async" src="${node.image}" alt="${escape(node.title)}"></a><p class="links"><a href="03_Сложные_узлы/${node.id}_источник.png">Исходник крупно</a><a href="03_Сложные_узлы/${node.id}_выделение.png">Выделение крупно</a></p><textarea aria-label="Замечание ${node.id}" placeholder="Что пропущено, смешано или требует уточнения">${escape(row?.note||'')}</textarea><div class="controls">${Object.entries(names).map(([id,label])=>`<button data-action="${id}">${label}</button>`).join('')}<button data-action="clear">Сбросить</button></div><p class="result">${row?escape(names[row.decision]+' · '+row.reviewer):'Узел еще не принят'}</p></article>`);
  if(history)document.getElementById(node.id).querySelector('.check').insertAdjacentHTML('afterend',`<details class="review-history" open><summary>Ваши отметки к предыдущей версии</summary>${history}<small>Сохранены как история. Исправленная геометрия требует новой проверки.</small></details>`);
 }
 function save(){state.reviewer=$('reviewer').value.trim();try{localStorage.setItem(key,JSON.stringify(state));$('status').textContent='Отметки сохранены в этом браузере';}catch(error){$('status').textContent='Выгрузите JSON: локальное сохранение недоступно';}}
 $('reviewer').addEventListener('change',save);
 $('node-cards').addEventListener('click',event=>{const button=event.target.closest('[data-action]');if(!button)return;const article=button.closest('[data-node]'),id=article.dataset.node,action=button.dataset.action,node=data.nodes.find(n=>n.id===id);
  if(action==='clear'){delete state.decisions[id];article.dataset.decision='pending';article.querySelector('.result').textContent='Узел еще не принят';save();return;}
  const reviewer=$('reviewer').value.trim();if(!reviewer){$('reviewer').focus();$('status').textContent='Укажите, кто проверил узел';return;}
  state.decisions[id]={node_id:id,node_digest:node.digest,decision:action,note:article.querySelector('textarea').value.trim(),reviewer,timestamp:new Date().toISOString()};
  article.dataset.decision=action;article.querySelector('.result').textContent=names[action]+' · '+reviewer;save();
 });
 $('export').addEventListener('click',()=>{$('export-json').value=JSON.stringify({schema:'ar-plan-node-review-v1',dataset_id:data.dataset_id,source_sha256:s.source_sha256,decisions:Object.values(state.decisions)},null,2);$('export-dialog').showModal();});
 $('close').addEventListener('click',()=>$('export-dialog').close());
 $('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('export-json').value);$('export-status').textContent='JSON скопирован';}catch(error){$('export-json').focus();$('export-json').select();$('export-status').textContent='Нажмите Ctrl+C и сохраните текст в JSON';}});
 $('save-file').addEventListener('click',async()=>{const content=$('export-json').value,name='Замечания_полный_план.json';if(window.showSaveFilePicker){try{const handle=await window.showSaveFilePicker({suggestedName:name,types:[{description:'JSON',accept:{'application/json':['.json']}}]});const writer=await handle.createWritable();await writer.write(content);await writer.close();$('export-status').textContent='Файл сохранен';return;}catch(error){if(error.name==='AbortError')return;}}
  const url=URL.createObjectURL(new Blob([content],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);$('export-status').textContent='Если скачивание ограничено браузером, скопируйте JSON';});
})();
