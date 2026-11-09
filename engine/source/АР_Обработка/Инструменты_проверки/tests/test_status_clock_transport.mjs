// Public-IIFE regression adapted from the independent actual31 QA reproduction.
import fs from 'node:fs';
import vm from 'node:vm';
import crypto from 'node:crypto';
const clone=v=>JSON.parse(JSON.stringify(v));
export async function verify(runRoot,sourcePath,reportPath){
const folder=runRoot+'/PDF_049_Вид_01';const source=fs.readFileSync(sourcePath,'utf8');const html=fs.readFileSync(folder+'/Проверка_ошибок.html','utf8');const start=html.indexOf('window.AR_ERROR_REVIEW=')+'window.AR_ERROR_REVIEW='.length;const config=JSON.parse(html.slice(start,html.indexOf(';</script>',start)));
function boot(config,stored=[],clock={},deletions={}){
 class Node{
  constructor(tag,text=''){this.tag=tag;this.textContent=text;this.children=[];this.parentNode=null;this.attrs={};this.style={};this.dataset={};this.events={};this.observers=[];this.className='';this.classList={add:n=>this.className+=' '+n,toggle:()=>{}};}
  append(...items){for(const n of items){if(n&&typeof n==='object')n.parentNode=this;this.children.push(n);}}
  prepend(...items){for(const n of items){if(n&&typeof n==='object')n.parentNode=this;}this.children.unshift(...items);}
  insertBefore(n,ref){n.parentNode=this;this.children.splice(this.children.indexOf(ref),0,n);}
  replaceChildren(...items){this.children=[];this.append(...items);}
  setAttribute(k,v){this.attrs[k]=String(v);if(k==='class')this.className=String(v);if(k==='viewBox'){this.viewBox={baseVal:{width:Number(String(v).split(' ')[2])}};for(const cb of this.observers)cb();}}
  getAttribute(k){return this.attrs[k];}addEventListener(k,fn,opts){(this.events[k]??=[]).push({fn,opts});}
  focus(){}select(){}scrollIntoView(){}setPointerCapture(){}click(){this.onclick?.();}getScreenCTM(){return{inverse:()=>({})};}
 }
 const body=new Node('body'),svg=new Node('svg');svg.id='drawing';svg.viewBox={baseVal:{width:600}};
 const masonry=new Node('g');masonry.id='walls';masonry.style.display='inline';svg.append(masonry);body.append(svg);
 const all=n=>typeof n==='string'?[]:[n,...n.children.flatMap(all)];
 const document={body,createElement:t=>new Node(t),createElementNS:(_,t)=>new Node(t),createTextNode:t=>new Node('#text',t),getElementById:id=>all(body).find(n=>n.id===id)||null,addEventListener:()=>{},execCommand:()=>true};
 const key='ar-architecture-errors-v1:'+config.source_sha256+':'+config.pdf_page+':'+config.view;
 const store=new Map([[key,JSON.stringify(stored)],[key+':seeded-ids',JSON.stringify(stored.map(q=>q.id))],[key+':deleted-ids',JSON.stringify(deletions)],[key+':status-decisions',JSON.stringify(clock)]]);
 const context={window:{AR_ERROR_REVIEW:clone(config),set:v=>svg.setAttribute('viewBox',v.join(' '))},document,
  localStorage:{getItem:k=>store.get(k)||null,setItem:(k,v)=>store.set(k,v)},
  MutationObserver:class{constructor(cb){this.cb=cb;}observe(n){n.observers.push(this.cb);}},DOMPoint:class{constructor(x,y){this.x=x;this.y=y;}matrixTransform(){return{x:this.x,y:this.y};}},
  navigator:{clipboard:{writeText:async()=>{}}},crypto:{randomUUID:()=> 'synthetic-new'},Date,console,setTimeout:()=>{}};
 vm.runInNewContext(source,context);
 return {exportBundle:()=>clone(context.window.AR_ERROR_REVIEW_API.exportBundle()),store,document};
}
const checks=[];const check=(name,passed)=>checks.push({name,passed:!!passed});
const id9='70aef68a-ff8f-4374-8c7e-c336ab535689',id30='73043f2a-63c5-421b-a54d-164098c464b3';
const clean=boot(config);const original=clean.exportBundle();
check('complete production IIFE exports exact53 records with42resolved11open',original.errors.length===53&&original.errors.filter(q=>q.status==='resolved').length===42&&original.errors.filter(q=>q.status==='open').length===11);
check('current run binding in public export',original.dataset_id===config.dataset_id&&original.engine_manifest_sha256===config.engine_manifest_sha256&&original.source_sha256===config.source_sha256&&original.pdf_page===49&&original.view===1);
check('public export keeps issue30 open and release false',original.errors.find(q=>q.id===id30).status==='open'&&original.engineer_acceptance===false&&original.quantity_release_allowed===false);
const edited=clone(original.errors);const edit9=edited.find(q=>q.id===id9);edit9.comment='Independent memory-only later local comment';edit9.bbox_pdf_display_pt=[1499,1040,1502,1046];edit9.reviewer='QA in memory';edit9.updated_at='2026-11-07T18:00:00Z';
const local=boot(config,edited,original.status_decisions);const exported=local.exportBundle();
check('later local comment bbox reviewer origin preserved in full IIFE',JSON.stringify(exported.errors.find(q=>q.id===id9))===JSON.stringify(edit9));
const imported=boot(config);const input=imported.document.getElementById('ar-import-file');const serialized=JSON.stringify(exported);input.files=[{size:serialized.length,text:async()=>serialized}];await input.onchange();const round=imported.exportBundle();
check('public import/export preserves all53 records fields and UUIDs',JSON.stringify(round.errors)===JSON.stringify(exported.errors));
check('public import/export preserves status clocks',JSON.stringify(round.status_decisions)===JSON.stringify(exported.status_decisions));
const clockProbe=clone(config);clockProbe.initial_user_status_updates[0].recorded_at='2026-11-07T12:00:00Z';clockProbe.initial_user_status_updates[0].fields.status='open';
const directChoice=boot(clockProbe,edited,exported.status_decisions).exportBundle().errors.find(q=>q.id===id9).status;
const roundChoice=boot(clockProbe,round.errors,round.status_decisions).exportBundle().errors.find(q=>q.id===id9).status;
check('status decision between original status clock and newer comment survives roundtrip',directChoice===roundChoice&&directChoice==='open');
const beforeWrong=JSON.stringify(round.errors);const wrong={...exported,pdf_page:50};input.files=[{size:100,text:async()=>JSON.stringify(wrong)}];await input.onchange();
check('foreign page import rejected atomically',JSON.stringify(imported.exportBundle().errors)===beforeWrong);
const reopened=clone(edited);reopened.find(q=>q.id===id9).status='open';const decisions={...exported.status_decisions,[id9]:{status:'open',at:'2026-11-08T12:00:00Z',authority:'later_user_choice'}};const later=boot(config,reopened,decisions);
check('later explicit local reopen wins over status9 patch',later.exportBundle().errors.find(q=>q.id===id9).status==='open');
const removed=boot(config,edited.filter(q=>q.id!==id30),exported.status_decisions,{[id30]:'2026-11-08T12:00:00Z'});
check('local deletion tombstone prevents seed resurrection',!removed.exportBundle().errors.some(q=>q.id===id30));

async function importBundle(app,value){const input=app.document.getElementById('ar-import-file'),serialized=JSON.stringify(value);input.files=[{size:serialized.length,text:async()=>serialized}];await input.onchange();return app.exportBundle();}
let repeated=clone(exported);
for(let n=0;n<3;n++)repeated=await importBundle(boot(config),repeated);
check('three public roundtrips preserve every separate status clock',JSON.stringify(repeated.status_decisions)===JSON.stringify(exported.status_decisions));
check('three public roundtrips preserve all user record fields',JSON.stringify(repeated.errors)===JSON.stringify(exported.errors));
const futureClock={status:'open',at:'2026-11-07T12:00:00Z',authority:'local_user_status_action'};
const beforeFuture=clone(original.errors);beforeFuture.find(q=>q.id===id9).status='open';
const futureApp=boot(config,beforeFuture,{...original.status_decisions,[id9]:futureClock});
const futureResult=await importBundle(futureApp,exported),future9=futureResult.errors.find(q=>q.id===id9);
check('newer local status wins over imported later comment timestamp',future9.status==='open'&&futureResult.status_decisions[id9].at===futureClock.at);
check('newer imported comment fields still merge independently',future9.comment===edit9.comment&&JSON.stringify(future9.bbox_pdf_display_pt)===JSON.stringify(edit9.bbox_pdf_display_pt)&&future9.reviewer===edit9.reviewer);
const equalClock={...original.status_decisions[id9],status:'open',authority:'equal_local_decision'};
const equalApp=boot(config,beforeFuture,{...original.status_decisions,[id9]:equalClock});
const equalResult=await importBundle(equalApp,exported);
check('equal explicit clock preserves current local status',equalResult.errors.find(q=>q.id===id9).status==='open'&&JSON.stringify(equalResult.status_decisions[id9])===JSON.stringify(equalClock));
const staleBundle=clone(original),stale9=staleBundle.errors.find(q=>q.id===id9);stale9.status='open';
staleBundle.status_decisions[id9]={status:'open',at:'2026-11-08T12:00:00Z',authority:'remote_explicit_reopen'};
const staleResult=await importBundle(boot(config,edited,exported.status_decisions),staleBundle),staleResult9=staleResult.errors.find(q=>q.id===id9);
check('newer status on an older record applies without replacing comment',staleResult9.status==='open'&&staleResult9.comment===edit9.comment&&staleResult9.updated_at===edit9.updated_at);
check('explicit status metadata survives when only status is newer',JSON.stringify(staleResult.status_decisions[id9])===JSON.stringify(staleBundle.status_decisions[id9]));
const legacy=clone(exported);delete legacy.status_decisions;
const legacyResult=await importBundle(boot(config),legacy);
check('legacy exports without status clocks remain importable',JSON.stringify(legacyResult.errors)===JSON.stringify(exported.errors)&&legacyResult.status_decisions[id9].at===edit9.updated_at);
const invalid=clone(exported);invalid.status_decisions[id9]={status:'resolved',at:'invalid-date'};
const invalidResult=await importBundle(boot(config),invalid);
check('invalid transported clock uses legacy record fallback',invalidResult.status_decisions[id9].at===edit9.updated_at);
const mismatch=clone(exported);mismatch.status_decisions[id9]={status:'open',at:'2027-01-01T00:00:00Z'};
const mismatchResult=await importBundle(boot(config),mismatch);
check('clock inconsistent with incoming record is not applied',mismatchResult.errors.find(q=>q.id===id9).status==='resolved'&&mismatchResult.status_decisions[id9].at===edit9.updated_at);
const deletedApp=boot(config,edited.filter(q=>q.id!==id30),exported.status_decisions,{[id30]:'2026-11-08T12:00:00Z'});
const deletedResult=await importBundle(deletedApp,exported);
check('public import never resurrects a locally deleted record',!deletedResult.errors.some(q=>q.id===id30));
const wrongSourceApp=boot(config),beforeWrongSource=wrongSourceApp.exportBundle(),wrongSource=clone(exported);wrongSource.source_sha256='f'.repeat(64);
const wrongSourceResult=await importBundle(wrongSourceApp,wrongSource);
check('wrong source import changes neither records nor clocks',JSON.stringify(wrongSourceResult.errors)===JSON.stringify(beforeWrongSource.errors)&&JSON.stringify(wrongSourceResult.status_decisions)===JSON.stringify(beforeWrongSource.status_decisions));

const report={exported_status_decisions:exported.status_decisions,roundtrip_status_decisions:round.status_decisions,clock_probe:{direct_choice:directChoice,roundtrip_choice:roundChoice,original_status_at:exported.status_decisions[id9].at,roundtrip_status_at:round.status_decisions[id9].at},schema:'actual31-production-IIFE-public-API-QA-v1',status:checks.every(q=>q.passed)?'PASS':'FAIL',check_count:checks.length,checks,actual_JS_sha256:crypto.createHash('sha256').update(source).digest('hex'),actual_HTML_sha256:crypto.createHash('sha256').update(html).digest('hex'),actual_dataset_id:config.dataset_id,actual_root:runRoot,execution:'Exact complete production IIFE, isolated synthetic DOM and in-memory Map; public exportBundle and actual import file handler; no browser data modified',existing_browser_storage_inspected:false,engineering_acceptance:false,quantity_release_allowed:false};
if(reportPath)fs.writeFileSync(reportPath,JSON.stringify(report,null,2)+'\n');return report;
}

if(process.argv[2]){const result=await verify(process.argv[2],process.argv[3],process.argv[4]);console.log(JSON.stringify({status:result.status,check_count:result.check_count,failures:result.checks.filter(q=>!q.passed),JS_SHA256:result.actual_JS_sha256}));if(result.status!=='PASS')process.exitCode=1;}
