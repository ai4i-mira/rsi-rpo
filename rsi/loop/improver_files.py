"""Minimal stdio MCP: read prepared inputs; write candidates.json only. No shell/network."""
import json, pathlib, sys

PREPARED_INPUTS = frozenset(('report.md', 'IMPROVER.md', 'rules.md'))


class Files:
    def __init__(self, folder):
        self.root = pathlib.Path(folder).resolve(strict=True)

    def path(self, name):
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root) or ':' in name or '\\' in name:
            raise PermissionError('Only relative paths inside the prepared folder are allowed')
        return p

    def call(self, name, args):
        if name == 'list_files':
            return [p.relative_to(self.root).as_posix() for p in self.root.rglob('*')
                    if p.is_file() and p.resolve().is_relative_to(self.root)
                    and (p.relative_to(self.root).parts[0] == 'skill'
                         or p.relative_to(self.root).as_posix() in PREPARED_INPUTS)]
        if name == 'read_file':
            rel = args['path']
            p = self.path(rel)
            relative = p.relative_to(self.root)
            if relative.parts[0] != 'skill' and relative.as_posix() not in PREPARED_INPUTS | {'candidates.json'}:
                raise PermissionError('Not a prepared input')
            lines = p.read_text(encoding='utf-8-sig').splitlines(keepends=True)
            start, count = args.get('start_line', 1), args.get('line_count', 200)
            if not isinstance(start, int) or not isinstance(count, int) or start < 1 or not 1 <= count <= 500:
                raise ValueError('start_line >= 1; line_count between 1 and 500')
            return {'total_lines': len(lines), 'start_line': start, 'text': ''.join(lines[start-1:start-1+count])}
        if name == 'write_candidates':
            edits = args['candidates']
            if not isinstance(edits, list):
                raise ValueError('candidates must be a list')
            self.path('candidates.json').write_text(json.dumps(edits, indent=2) + '\n', encoding='utf-8')
            return {'written': 'candidates.json', 'count': len(edits)}
        raise ValueError('Unknown tool')


def tool(name, description, properties, required=(), read=True):
    return {'name': name, 'description': description,
            'inputSchema': {'type':'object','properties':properties,'required':list(required),'additionalProperties':False},
            'annotations': {'readOnlyHint':read,'destructiveHint':False,'openWorldHint':False}}


TOOLS = [tool('list_files', 'List prepared report, procedure, optional rule history and skill files.', {}),
         tool('read_file', 'Read a prepared text file, using relative paths and one-based lines.',
              {'path':{'type':'string'},'start_line':{'type':'integer'},'line_count':{'type':'integer'}}, ['path']),
         tool('write_candidates', 'Write the proposed candidate edits to candidates.json.',
              {'candidates':{'type':'array','items':{'type':'object'}}}, ['candidates'], False)]


def main():
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    files = Files(sys.argv[1])
    for line in sys.stdin:
        request = json.loads(line)
        if 'id' not in request:
            continue
        method, params = request['method'], request.get('params', {})
        if method == 'initialize':
            result = {'protocolVersion':params['protocolVersion'],'capabilities':{'tools':{}},
                      'serverInfo':{'name':'rpod-improver-files','version':'1.0'},
                      'instructions':'Use list_files and read_file to inspect IMPROVER.md, report.md, skill/ and rules.md when present. Use write_candidates to save candidates.json. No command execution is available.'}
        elif method == 'tools/list':
            result = {'tools':TOOLS}
        elif method == 'tools/call':
            try:
                value = files.call(params['name'], params.get('arguments', {}))
                result = {'content':[{'type':'text','text':json.dumps(value, ensure_ascii=False)}]}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result = {'isError':True,'content':[{'type':'text','text':str(exc)}]}
        elif method == 'ping':
            result = {}
        else:
            print(json.dumps({'jsonrpc':'2.0','id':request['id'],'error':{'code':-32601,'message':'Unknown method'}}), flush=True)
            continue
        print(json.dumps({'jsonrpc':'2.0','id':request['id'],'result':result}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
