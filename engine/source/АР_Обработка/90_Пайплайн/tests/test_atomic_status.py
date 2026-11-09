import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline as p


class AtomicStatusTests(unittest.TestCase):
    def test_transient_reader_lock_does_not_lose_the_new_status(self):
        with tempfile.TemporaryDirectory(dir=p.PROJECT/'_work')as folder:
            target=Path(folder)/'status.js';target.write_text('old',encoding='utf-8');replace=Path.replace;calls=[]
            def locked(source,destination):
                calls.append(1)
                if len(calls)<3:raise PermissionError('reader lock')
                return replace(source,destination)
            with patch.object(Path,'replace',locked),patch.object(p.time,'sleep'):
                p.atomic_text(target,'new')
            self.assertEqual(target.read_text(encoding='utf-8'),'new')
            self.assertFalse(target.with_suffix('.js.tmp').exists())


if __name__=='__main__':unittest.main()
