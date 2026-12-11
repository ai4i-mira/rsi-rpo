"""Offline regression: memory is readable through the exact improver MCP boundary."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from improver_files import Files


class PreparedInputsTests(unittest.TestCase):
    def test_memory_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / 'prepared'
            (root / 'skill').mkdir(parents=True)
            for name in ('IMPROVER.md', 'report.md', 'rules.md', 'skill/SKILL.md'):
                (root / name).write_text(name + '\n', encoding='utf-8')
            (base / 'judge.txt').write_text('hidden')
            (root / 'judge.txt').write_text('also hidden')
            (root / 'nested').mkdir()
            (root / 'nested/rules.md').write_text('not a prepared input')
            files = Files(root)
            self.assertEqual(set(files.call('list_files', {})),
                             {'IMPROVER.md', 'report.md', 'rules.md', 'skill/SKILL.md'})
            self.assertEqual(files.call('read_file', {'path': 'rules.md'})['text'], 'rules.md\n')
            for path in ('../judge.txt', 'judge.txt', 'nested/rules.md', str(base / 'judge.txt'),
                         'skill/../../judge.txt', 'C:/judge.txt', 'skill\\SKILL.md'):
                with self.subTest(path=path), self.assertRaises(PermissionError):
                    files.call('read_file', {'path': path})
            files.call('write_candidates', {'candidates': [{'op': 'ADD', 'rule': 'x'}]})
            self.assertEqual(json.loads((root / 'candidates.json').read_text())[0]['op'], 'ADD')

    def test_real_stdio_mcp_reads_rules_and_survives_denied_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'rules.md').write_text('Learned rules: history\nr1: retained\n', encoding='utf-8')
            requests = [
                {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                 'params': {'name': 'read_file', 'arguments': {'path': '../secret'}}},
                {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                 'params': {'name': 'read_file', 'arguments': {'path': 'rules.md'}}},
            ]
            done = subprocess.run([sys.executable, str(Path(__file__).with_name('improver_files.py')), tmp],
                                  input='\n'.join(map(json.dumps, requests)) + '\n',
                                  capture_output=True, text=True, check=True)
            denied, read = map(json.loads, done.stdout.splitlines())
            self.assertTrue(denied['result']['isError'])
            self.assertEqual(json.loads(read['result']['content'][0]['text'])['text'],
                             (root / 'rules.md').read_text())


if __name__ == '__main__':
    unittest.main()
