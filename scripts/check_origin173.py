"""Replay the historical failure from authenticated-by-manifest backup bytes."""
import json,hashlib,tarfile,tempfile,sys,importlib.util
from pathlib import Path
root=Path(sys.argv[1])
info=json.load((root/'RAW173.json').open())
archive=root/'RAW173.tar.gz'
with archive.open('rb') as f:
 assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
key='target/release/mcts_demo'
with tarfile.open(archive) as tf:
 data=tf.extractfile(key).read()
assert hashlib.sha256(data).hexdigest()==info['files'][key]
with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
 p=Path(td)/'mcts_demo'
 p.write_bytes(data)
 p.chmod(0o700)
 spec=importlib.util.spec_from_file_location('historical','tests/test_origin174_evidence.py')
 mod=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 mod.Q173_BIN=p
 mod.test_c01_preserves_origin173_p0_01_red_reproduction()
 print('origin173 historical failure reproduced',info['files'][key])
