from pathlib import Path
import hashlib,json,tarfile,sys
name='fit_0_1691_fixed_1.pt'
base=Path('/mnt/extdrive/QuartzResearch')
expected='4baa001f2fd34368b2dd0679221b67762382f0feb244431edb97d746e5a65413'
for k in [169,171]:
    assert expected in (base/f'quartz_origin{k}_backups/RAW{k}.json').read_text()
assert expected in Path('docs/research/quartz_origin174/arena.json').read_text()
with tarfile.open(base/'quartz_origin169_backups/RAW169.tar.gz','r|gz') as tar:
 for item in tar:
    if Path(item.name).name==name and item.isfile():
        data=tar.extractfile(item).read()
        assert hashlib.sha256(data).hexdigest()==expected
        path=Path(sys.argv[1])/name
        if not path.exists():path.write_bytes(data)
        assert path.read_bytes()==data
        print(name,expected,len(data))
        break
 else:raise FileNotFoundError(name)
