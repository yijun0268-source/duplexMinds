"""Keep an unused Megatron checkpoint-conversion dependency out of inference.

The official STT file imports NLPSaveRestoreConnector only for unpacking legacy
.nemo files. This job loads local safetensors directly. Use the actual NeMo core
SaveRestoreConnector for that import without changing model math or source files.
"""
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

TARGETS = {'nemo.collections.speechlm2.models.' + name for name in ('duplex_stt_model', 'nemotron_voicechat')}
SOURCE_DIR = Path(__file__).resolve().parents[1] / 'Speech/nemo/collections/speechlm2/models'
OLD = 'from nemo.collections.nlp.parts.nlp_overrides import NLPSaveRestoreConnector'
NEW = 'from nemo.core.connectors.save_restore_connector import SaveRestoreConnector as NLPSaveRestoreConnector'


class _STTLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        source = Path(self.path).read_text()
        if source.count(OLD) != 1:
            raise RuntimeError('Upstream STT import changed; recheck the compatibility shim.')
        return compile(source.replace(OLD, NEW), self.path, 'exec')


class _STTFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in TARGETS:
            source_path = SOURCE_DIR / (fullname.rsplit('.', 1)[1] + '.py')
            return importlib.util.spec_from_file_location(fullname, source_path, loader=_STTLoader(fullname, str(source_path)))
        return None


def install():
    if not any(isinstance(finder, _STTFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _STTFinder())
