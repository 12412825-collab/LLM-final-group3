import importlib.util
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

MODULE_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'audit_assets.py'
spec = importlib.util.spec_from_file_location('asset_audit', MODULE_PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AssetAuditTests(unittest.TestCase):
    def test_toy_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'toy.zip'
            with ZipFile(archive, 'w') as z:
                z.writestr('restricted_member_name.txt', 'testing only')
            valid = root / 'toy.jsonl'
            row = {'question': 'synthetic prompt', 'answer': 'synthetic response',
                   'perturbation_type': 'toy', 'arbitrary_private_field': 'placeholder'}
            valid.write_text(json.dumps(row) + '\n', encoding='utf-8-sig')
            model = root / 'toy_model'
            model.mkdir()
            (model / 'config.json').write_text('{}', encoding='utf-8')
            (model / 'chat_template.jinja').write_text('{{ messages }}', encoding='utf-8')
            (model / 'private_weight_name.safetensors').write_bytes(b'test fixture')
            result = audit.run(archive, valid, model, full_crc=True, toy=True)
            self.assertTrue(result['ok'])
            self.assertEqual(result['scope'], 'TOY / NOT OFFICIAL')
            self.assertTrue(result['train_zip']['zip_format'])
            self.assertTrue(result['train_zip']['crc_ok'])
            self.assertEqual(result['validation']['rows'], 1)
            self.assertEqual(result['validation']['perturbation_type_counts'], {'toy': 1})
            self.assertEqual(result['model']['weight_file_count'], 1)
            self.assertTrue(result['model']['has_template'])
            report = json.dumps(result)
            for private in ('toy_model', 'restricted_member_name', 'private_weight_name',
                            'synthetic prompt', 'synthetic response', 'arbitrary_private_field'):
                with self.subTest(private=private):
                    self.assertNotIn(private, report)

    def test_missing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = audit.run(root/'missing.zip', root/'missing.jsonl', root/'missing_model')
            self.assertFalse(result['train_zip']['exists'])
            self.assertFalse(result['validation']['exists'])
            self.assertFalse(result['model']['exists'])
            self.assertFalse(result['ok'])

    def test_invalid_zip_and_crc_mismatch_are_reported_without_member_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'toy.zip'
            archive.write_bytes(b'not a zip')
            bad_zip = audit.audit_zip(archive)
            self.assertFalse(bad_zip['ok'])
            self.assertFalse(bad_zip['zip_format'])
            self.assertEqual(bad_zip['error'], 'invalid_zip')

            with ZipFile(archive, 'w') as zip_file:
                zip_file.writestr('private_filename', b'synthetic payload one')
            archive.write_bytes(archive.read_bytes().replace(b'synthetic payload one', b'synthetic payload two'))
            metadata_only = audit.audit_zip(archive)
            self.assertIsNone(metadata_only['crc_ok'])
            corrupted = audit.audit_zip(archive, full_crc=True)
            self.assertTrue(corrupted['zip_format'])
            self.assertFalse(corrupted['crc_ok'])
            self.assertFalse(corrupted['ok'])
            self.assertNotIn('private_filename', json.dumps(corrupted))

    def test_full_crc_checks_each_entry_even_when_names_are_duplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'toy.zip'
            with ZipFile(archive, 'w') as zip_file, warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                zip_file.writestr('duplicate', b'original first record')
                zip_file.writestr('duplicate', b'second record')
            archive.write_bytes(archive.read_bytes().replace(b'original first record', b'corruptedfirst record'))
            report = audit.audit_zip(archive, full_crc=True)
            self.assertEqual(report['entries'], 2)
            self.assertFalse(report['crc_ok'])
            self.assertFalse(report['ok'])

    def test_validation_reports_invalid_records_and_redacts_unknown_category_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'toy.jsonl'
            path.write_bytes(
                b'\xef\xbb\xbf{"question":"toy question","answer":"None","perturbation_type":"toy"}\r\n'
                b'\xff\n'
                b'["not an object"]\n'
                b'{"answer":"0","answer":"1"}\n'
                b'\n'
                b'{"question":"q","answer":"1","perturbation_type":"sensitive category","split":"train"}\n'
                b'{"question":"q","answer":"1","perturbation_type":{"nested":"sensitive field"}}\n'
                b'{"question":"q","answer":"1"}'
            )
            report = audit.audit_validation(path)
            self.assertFalse(report['ok'])
            self.assertEqual(report['rows'], 4)
            self.assertEqual(report['invalid_lines'], 4)
            self.assertEqual(report['schema_invalid_rows'], 3)
            self.assertEqual(report['perturbation_type_counts'],
                             {'toy': 1, '(other)': 1, '(invalid)': 1, '(missing)': 1})
            self.assertNotIn('sensitive', json.dumps(report))

    def test_io_errors_do_not_disclose_exception_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'toy.jsonl'
            path.write_text('{}', encoding='utf-8')
            with patch.object(Path, 'open', side_effect=PermissionError('private source path')):
                report = audit.audit_validation(path)
            self.assertTrue(report['exists'])
            self.assertFalse(report['ok'])
            self.assertEqual(report['error'], 'io_error')
            self.assertNotIn('private source path', json.dumps(report))

    def test_directory_and_empty_file_do_not_count_as_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / 'directory.safetensors').mkdir()
            (model / 'empty.safetensors').touch()
            (model / 'config.json').write_text('{}', encoding='utf-8')
            report = audit.audit_model(model)
            self.assertEqual(report['weight_file_count'], 0)
            self.assertFalse(report['has_template'])
            self.assertFalse(report['ok'])


if __name__ == '__main__':
    unittest.main()
