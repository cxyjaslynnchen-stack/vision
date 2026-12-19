import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

RELEASE = 'https://github.com/cxyjaslynnchen-stack/vision/releases/download/aquavision-v1/'
ROOT = Path(__file__).resolve().parent.parent


def open_asset(name):
    return urlopen(Request(RELEASE+name,headers={'User-Agent':'AquaVision-data'}),timeout=60)


with open_asset('dataset-parts.json') as response:
    manifest = json.load(response)
target = ROOT/'AquaVision_Dataset.zip'
temp = target.with_suffix('.partial')
parts = ROOT/'.cache'/'dataset-parts'
parts.mkdir(parents=True,exist_ok=True)
with temp.open('wb') as output:
    for item in manifest['parts']:
        name = item['name']
        assert Path(name).name==name and name.startswith('AquaVision_Dataset.zip.part')
        path = parts/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            with open_asset(name) as response:
                chunk = response.read()
            assert len(chunk)==item['size'] and hashlib.sha256(chunk).hexdigest()==item['sha256'],name
            path.write_bytes(chunk)
        with path.open('rb') as part:
            shutil.copyfileobj(part,output)
        print(name,flush=True)
with temp.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==manifest['sha256']
with ZipFile(temp) as archive:
    assert archive.testzip() is None
    for name in archive.namelist():
        path = Path(name)
        assert path.parts[:2] in (('data','images'),('data','labels')) and '..' not in path.parts
    archive.extractall(ROOT)
temp.replace(target)
for item in manifest['videos']:
    name = item['name']
    assert name in ('input.mp4','demo.mp4')
    video = ROOT/'videos'/name
    video.parent.mkdir(exist_ok=True)
    if not video.is_file() or hashlib.sha256(video.read_bytes()).hexdigest()!=item['sha256']:
        with open_asset(name) as response:
            content = response.read()
        assert len(content)==item['size'] and hashlib.sha256(content).hexdigest()==item['sha256'],name
        video.write_bytes(content)
print(target)
