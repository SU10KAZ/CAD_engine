'use strict';
(()=>{
 const data=window.PLAN_REVIEW,$=id=>document.getElementById(id);
 const names={correct:'Узел верный',missing:'Есть пропуск',mixed:'Слои смешаны',unclear:'Нужен разбор'};
 const key='ar-plan-review:'+data.dataset_id;let state={reviewer:'',decisions:{}};
 try{const old=JSON.parse(localStorage.getItem(key)||'null');
  if(old){state.reviewer=old.reviewer||'';for(const [id,row]of Object.entries(old.decisions||{}))
   if(data.nodes.some(q=>q.id===id&&q.digest===row.node_digest))state.decisions[id]=row;}
 }catch(error){}
 $('reviewer').value=state.reviewer;
 function display(id){const node=document.querySelector(`[data-node="${id}"]`),row=state.decisions[id];
  node.dataset.decision=row?.decision||'pending';node.querySelector('textarea').value=row?.note||'';
  node.querySelector('.result').textContent=row?names[row.decision]+' · '+row.reviewer:'Новый контур ещё не принят';
 }
 for(const node of data.nodes)display(node.id);
 function save(){state.reviewer=$('reviewer').value.trim();try{localStorage.setItem(key,JSON.stringify(state));$('status').textContent='Отметки сохранены в этом браузере';}
  catch(error){$('status').textContent='Локальное сохранение недоступно: сохраните замечания JSON';}}
 $('reviewer').addEventListener('change',save);
 document.addEventListener('click',event=>{const button=event.target.closest('[data-action]');if(!button)return;
  const article=button.closest('[data-node]'),id=article.dataset.node,node=data.nodes.find(q=>q.id===id);
  const reviewer=$('reviewer').value.trim();if(!reviewer){$('reviewer').focus();$('status').textContent='Укажите имя проверяющего';return;}
  state.decisions[id]={node_id:id,node_digest:node.digest,decision:button.dataset.action,note:article.querySelector('textarea').value.trim(),reviewer,timestamp:new Date().toISOString()};
  save();display(id);
 });
 $('export').addEventListener('click',()=>{$('export-json').value=JSON.stringify({schema:'ar-plan-node-review-v1',dataset_id:data.dataset_id,source_sha256:data.summary.source_sha256,decisions:Object.values(state.decisions)},null,2);$('export-dialog').showModal();});
 $('close').addEventListener('click',()=>$('export-dialog').close());
 $('download').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([$('export-json').value],{type:'application/json'}));
  const anchor=document.createElement('a');anchor.href=url;anchor.download='Замечания_версия12.json';anchor.click();setTimeout(()=>URL.revokeObjectURL(url),30000);});
})();
