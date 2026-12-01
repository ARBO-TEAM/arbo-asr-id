import importlib.util
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location('prepare_fleurs_tar', Path(__file__).with_name('prepare_fleurs_tar.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'sample.tsv'
    path.write_text('1\ta.wav\t"Raw said "hello"\t"teks benar\tt e k s\t2\t1\n', encoding='utf-8')
    rows = list(module.load_tsv(path, Path(tmp)))
    assert rows[0]['text'] == '"teks benar', repr(rows)
    path.write_text('1\ta.wav\traw\tclean\twords\t2\n', encoding='utf-8')
    try:
        list(module.load_tsv(path, Path(tmp)))
    except ValueError:
        pass
    else:
        raise AssertionError('malformed TSV row was accepted')
print('FLEURS TSV checks passed')
