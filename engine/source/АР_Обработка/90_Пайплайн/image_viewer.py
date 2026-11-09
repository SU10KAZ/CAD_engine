"""Bundle the image viewer into local report HTML, without changing drawing data."""
from pathlib import Path
import re
import json
import hashlib
from report_layout import artifact_path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
START='<!-- AR_IMAGE_VIEWER_BEGIN -->'
END='<!-- AR_IMAGE_VIEWER_END -->'


def decorate_html(document):
    # Embedded file previews may scroll their outer container rather than this
    # document. Native lazy images can remain blank below the visible plan.
    document=re.sub(r'(<img\b[^>]*\bloading\s*=\s*)([\"\'])lazy\2',
                    lambda m:m[1]+m[2]+'eager'+m[2],document,flags=re.I)
    # Inline assets keep the viewer usable in file previews and self-contained exports.
    css=(HERE/'report_ui/image_viewer.css').read_text(encoding='utf-8')
    script=(HERE/'report_ui/image_viewer.js').read_text(encoding='utf-8')
    block=f'{START}\n<style>{css}</style>\n<script>{script}</script>\n{END}'
    if START in document:
        return re.sub(re.escape(START)+r'[\s\S]*?'+re.escape(END),lambda match:block,document,count=1)
    position=document.lower().rfind('</body>')
    if position<0:position=document.lower().rfind('</html>')
    return document[:position]+block+'\n'+document[position:]if position>=0 else document+'\n'+block


def write_report(path,document):
    Path(path).write_text(decorate_html(document),encoding='utf-8')


def install():
    targets=[
      'Каталог.html','06_Справочник_элементов/Справочник.html',
      '06_Справочник_элементов/Ревью_стен/Крупные_примеры.html',
      '06_Справочник_элементов/Ревью_фасада/Проверка_других_узлов.html',
      '07_Полный_проход_пилота/Проверка_плана.html',
      '07_Полный_проход_пилота/05_Разбор_тонких_слоев/Полоса_50мм_и_тонкие_контуры.html',
      '08_PDF_проход_v2/Проверка_плана.html',
      '09_Очередность_и_примыкания/Проверка_плана.html',
      '09_Очередность_и_примыкания/Очередность_и_примыкания.html',
      'Пилот_Лист_9/Проверка_дверей.html','Пилот_Лист_9/Проверка_окон.html',
      '90_Пайплайн/plan_ui/Проверка_плана.html','90_Пайплайн/catalog_ui/Справочник.html']
    base=ROOT/'08_PDF_проход_v2'
    protected=[artifact_path(base,'Геометрия_и_происхождение.json.gz'),
               artifact_path(base,'Сложные_узлы.json'),artifact_path(base,'Данные_плана.js'),
               ROOT/'06_Справочник_элементов/03_Подтверждения/Принятые_решения.json']
    protected+=list((ROOT/'08_PDF_проход_v2/04_CAD').glob('*.dwg'))
    current=ROOT/'09_Очередность_и_примыкания'
    protected+=[current/name for name in('Данные_плана.js','Геометрия_и_происхождение.json.gz','Дверные_блоки.json','История_замечаний.json')]
    protected+=list((current/'04_CAD').glob('*.dwg'))
    protected+=list((base/'07_Проверки/Отзывы').glob('*.json'))
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    before={str(path):digest(path)for path in protected if path.exists()}
    changed=[]
    for relative in targets:
        path=ROOT/relative
        if not path.exists():continue
        original=path.read_text(encoding='utf-8');updated=decorate_html(original)
        if original!=updated:path.write_text(updated,encoding='utf-8');changed.append(relative)
    changed_scripts=[]
    scripts=[HERE/'plan_ui/Проверка_плана.js',artifact_path(base,'Проверка_плана.js'),current/'Проверка_плана.js']
    for path in scripts:
        if not path.exists():continue
        original=path.read_text(encoding='utf-8')
        updated=original.replace('loading="lazy"','loading="eager" decoding="async"')
        if original!=updated:path.write_text(updated,encoding='utf-8');changed_scripts.append(str(path.relative_to(ROOT)))
    if any(digest(Path(path))!=value for path,value in before.items()):raise RuntimeError('Drawing or review data changed')
    report={'updated_html':changed,'updated_ui_scripts':changed_scripts,'offscreen_images_load_immediately':True,
            'viewer_assets_inlined':True,'drawing_and_review_data_unchanged':True,'protected_sha256':before}
    artifact_path(base,'Исправление_просмотра_изображений.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'updated_html':len(changed),'updated_ui_scripts':len(changed_scripts),'drawing_and_review_data_unchanged':True},ensure_ascii=False))


if __name__=='__main__':install()
