"""Run the existing course SFT trainer on the verified native No-KL export."""
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path


TRAINER = '2ce66101f4c4ee252732f5f0c3394c59725582f8729c19eedc05493168168fc9'
PARENT = '50ca340f1cf3721250969f2f31a539035a699bfdaab6b51b0b753f781a2a7ce5'
PARENT_MANIFEST = 'b54a9853daf07918741177977ca8c76ce1a823c128045cfd8db471eaa8320739'
RELOAD = '44574f28bf77973441e5e664c1eb7f117598c226eae88c34e0492edb84f9fae1'
RELEASE = 'c97cd9ebc95096ccb07c0df969a7495be450172289f0a69dd98b1a5a6e228f76'
TRAIN_POOL = 'ce8a4383327235e53b0fe90d01b7b5761abb39d790191c7c7207b4aae0da6407'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def bind_parent(run, expected, base, data):
    manifest = run/'manifest.json'
    receipt = Path(os.environ['NO_KL_PARENT_RELOAD'])
    if digest(manifest) != PARENT_MANIFEST or expected != PARENT_MANIFEST or digest(receipt) != RELOAD:
        raise ValueError('Unverified RL checkpoint or reload receipt')
    stamp = json.loads(manifest.read_bytes())
    replay = json.loads(receipt.read_bytes())
    if not (stamp['signature']['base'] == base['files']['model.safetensors'] == replay['base_sha256']
            and stamp['signature']['template'] == base['template_sha256']
            and stamp['signature']['pool'] == TRAIN_POOL
            and data['prepared_manifest_sha256'] == RELEASE and replay['status'] == 'PASS'
            and stamp['model_sha256'] == replay['model_sha256'] == PARENT
            and replay['checkpoint_manifest_sha256'] == PARENT_MANIFEST):
        raise ValueError('Checkpoint does not match the pinned course lineage')
    assets = {**replay['expected_assets'], 'model.safetensors': PARENT}
    model_dir = run/'model'
    observed = {x.name:digest(x) for x in model_dir.iterdir() if x.is_file() and not x.is_symlink()}
    if observed != assets or set(x.name for x in model_dir.iterdir()) != set(assets):
        raise ValueError('Native exported files differ from the independent reload')
    return model_dir, {'experiment_id':'Raschka-No-KL-attempt-000010', 'manifest_sha256':expected,
                       'weights_sha256':PARENT, 'training_pool_sha256':TRAIN_POOL,
                       'independent_reload_sha256':RELOAD, 'optimizer':'fresh full-parameter SFT AdamW'}


def main():
    src = Path(os.environ['COURSE_SFT_TRAINER']).resolve()
    if digest(src) != TRAINER:
        raise ValueError('Expected the pinned course SFT trainer')
    sys.path.insert(0, str(src.parent))
    spec = importlib.util.spec_from_file_location('sc_train', src)
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    original = inspect.getsource(trainer.run_candidate)
    guard = 'if toy or data_kind != "prepared" or config["candidates"][candidate]["method"] != "lora":'
    new = ('if toy or data_kind != "prepared" or candidate != "SC-F-a" or '
           'config["candidates"][candidate]["method"] != "full" or '
           'manifest_experiment != "SC-Raschka-AnswerSFT" or '
           f'parent_sha != "{PARENT_MANIFEST}" or data["prepared_manifest_sha256"] != "{RELEASE}":')
    if original.count(guard) != 1:
        raise ValueError('Unexpected trainer parent-selection guard')
    trainer.verify_initial_checkpoint = bind_parent
    exec(compile(original.replace(guard,new), str(src), 'exec'), trainer.__dict__)
    trainer.main()


if __name__=='__main__':
    main()
