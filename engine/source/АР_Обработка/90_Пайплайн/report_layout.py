"""Keep the v2 report entry URL stable and put auxiliary files in folders."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

COMPACT_REPORT='08_PDF_проход_v2'
COMPACT_REPORTS={COMPACT_REPORT,'10_Архитектура_пилот','12_Проемы_и_границы_МОП'}
ENTRY='Проверка_плана.html'
DATA_FILES={'Геометрия_и_происхождение.json.gz','До_после.json','Сложные_узлы.json'}


def relative_artifact(name):
    path=Path(name)
    if len(path.parts)>1:return path
    if name==ENTRY:return path
    if name in DATA_FILES:return Path('06_Данные')/name
    if path.suffix in('.js','.css'):return Path('08_Ресурсы_страницы')/name
    if name=='Легенда.png':return Path('01_Общий_вид')/name
    if path.suffix.lower()in('.png','.jpg','.jpeg','.webp'):return Path('07_Проверки/Скриншоты')/name
    if path.suffix.lower()in('.txt','.md'):return Path('00_Описание')/name
    if path.suffix.lower()=='.json':return Path('07_Проверки')/name
    return Path('06_Данные')/name


def artifact_path(root,name):
    root=Path(root)
    return root/(relative_artifact(name)if root.name in COMPACT_REPORTS else name)


def organize_report(root):
    root=Path(root).resolve()
    if root.name not in COMPACT_REPORTS:raise ValueError('Unknown compact report layout')
    if not(root/ENTRY).is_file():raise ValueError('Report HTML is missing')
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    moves=[]
    for source in sorted(root.iterdir()):
        if not source.is_file()or source.name==ENTRY:continue
        target=artifact_path(root,source.name).resolve()
        if not source.resolve().is_relative_to(root)or not target.is_relative_to(root)or target==source:
            raise ValueError('Unsafe/unsupported report relocation: '+str(source))
        if target.exists():raise FileExistsError('Destination already exists; refusing overwrite: '+str(target))
        moves.append((source,target,sha(source)))
    entry=root/ENTRY;document=entry.read_text(encoding='utf-8')
    # Also handles future generator runs writing the HTML with original names.
    references={p.name:relative_artifact(p.name).as_posix()for p in root.iterdir()if p.is_file()}
    for name in [*DATA_FILES,'Легенда.png','Данные_плана.js','Проверка_плана.js','Проверка_плана.css',
                 'Проверка_классификации.json','Итог_прохода.json']:
        references[name]=relative_artifact(name).as_posix()
    document=re.sub(r'\b(href|src)=(\"|\')([^\"\']+)(\2)',
                    lambda m:m[1]+'='+m[2]+references.get(m[3],m[3])+m[4],document)
    if root.name==COMPACT_REPORT and(root.parent/'09_Очередность_и_примыкания/Проверка_плана.html').exists()and'id="updated-report-link"'not in document:
        banner='<aside id="updated-report-link" style="padding:18px 4vw;background:#fff0cc;color:#173449;font:18px/1.5 Arial"><b>Вы смотрите проверенную версию v2.</b> <a style="color:#005da0;font-weight:bold" href="../09_Очередность_и_примыкания/Проверка_плана.html">Открыть исправленный план: коробки, штукатурка и фасадная подсистема →</a><br>Ваши отметки к этой версии сохранены; история видна в карточках исправленного плана.</aside>'
        document=document.replace('<body>','<body>'+banner,1)
    for source,target,digest in moves:
        target.parent.mkdir(parents=True,exist_ok=True)
        source.rename(target)
        if sha(target)!=digest:raise RuntimeError('Relocation changed file contents: '+str(target))
    if entry.read_text(encoding='utf-8')!=document:entry.write_text(document,encoding='utf-8')
    files=[q.name for q in root.iterdir()if q.is_file()]
    if files!=[ENTRY]:raise RuntimeError('Unexpected file left beside the report HTML')
    report={'entry_url_unchanged':True,'root_files':files,'auxiliary_file_contents_preserved':True,
            'moves':[{'from':str(a.relative_to(root)),'to':str(b.relative_to(root)),'sha256':d}for a,b,d in moves]}
    output=artifact_path(root,'Раскладка_файлов.json');output.parent.mkdir(parents=True,exist_ok=True)
    if moves or not output.exists():output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path)
    report=organize_report(parser.parse_args().folder)
    print(json.dumps({'root_files':report['root_files'],'moved_files':len(report['moves']),'contents_preserved':True},ensure_ascii=False))
