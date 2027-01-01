#!/usr/bin/env python3
"""Allocation-site census for the Carl C tree baseline, v2.

Classifies every acquiring allocation call (malloc, calloc, realloc,
strdup, getline, getdelim) in the scope files by site:
  function-declaration : call sits in a declaration statement inside the
                         leading declaration block of its function
  loop-body            : call is lexically inside a for/while/do body
  loop-condition       : call sits in a loop's controlling expression
                         (the getline-in-while-condition pattern)
  other                : everything else
Method: newline-preserving comment/string stripping, brace matching for
function spans (same heuristic family as funclen.py), recursive-descent
loop body extents, statement splitting at brace depth 1 inside function
bodies. Heuristic, not a parser; the baseline process hand verifies
every loop-classified and declaration-classified site against source.
"""
import re, sys, os, csv

ALLOC = re.compile(r'\b(malloc|calloc|realloc|strdup|getline|getdelim)\s*\(')

def _blank(m):
    return ''.join('\n' if ch == '\n' else ' ' for ch in m.group(0))

def strip_code(text):
    text = re.sub(r'//[^\n]*', lambda m: ' ' * len(m.group(0)), text)
    text = re.sub(r'/\*.*?\*/', _blank, text, flags=re.S)
    text = re.sub(r'"(?:\\.|[^"\\])*"', lambda m: ' ' * len(m.group(0)), text)
    text = re.sub(r"'(?:\\.|[^'\\])'", lambda m: ' ' * len(m.group(0)), text)
    return text

SIG = re.compile(r'([A-Za-z_~][\w:<>,\\*&~\s]*?)\s*\(([^;{}()]*(?:\([^()]*\))?[^;{}()]*)\)\s*(?:const|noexcept|override|final|mutable|->[\w:<>,\\*& ]+)?\s*\{')

def line_of(text, pos):
    return text.count('\n', 0, pos) + 1

def match_brace(text, open_pos):
    depth = 0
    j = open_pos
    while j < len(text):
        c = text[j]
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return len(text) - 1

def match_paren(text, open_pos):
    depth = 0
    j = open_pos
    while j < len(text):
        c = text[j]
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return len(text) - 1

def skip_ws(text, j):
    while j < len(text) and text[j] in ' \t\r\n':
        j += 1
    return j

def word_at(text, j):
    m = re.match(r'[A-Za-z_]\w*', text[j:])
    return m.group(0) if m else ''

def parse_body(text, j):
    """Extent of one statement or block starting at or after j.
    Returns end position (exclusive-ish)."""
    j = skip_ws(text, j)
    if j >= len(text):
        return j
    if text[j] == '{':
        return match_brace(text, j) + 1
    w = word_at(text, j)
    if w in ('if', 'for', 'while', 'switch'):
        p = text.index('(', j)
        k = match_paren(text, p) + 1
        k = parse_body(text, k)
        if w == 'if':
            k2 = skip_ws(text, k)
            if word_at(text, k2) == 'else':
                return parse_body(text, k2 + 4)
        return k
    if w == 'do':
        k = parse_body(text, j + 2)
        k = skip_ws(text, k)
        if word_at(text, k) == 'while':
            p = text.index('(', k)
            k = match_paren(text, p) + 1
            k = skip_ws(text, k)
            if k < len(text) and text[k] == ';':
                k += 1
        return k
    # simple statement: to ';' at paren depth 0, jumping brace blocks
    depth = 0
    k = j
    while k < len(text):
        c = text[k]
        if c == '(':
            depth += 1
        elif c == ')':
            depth -= 1
        elif c == '{' and depth == 0:
            k = match_brace(text, k) + 1
            continue
        elif c == ';' and depth == 0:
            return k + 1
        k += 1
    return k

def is_do_while_tail(text, wpos):
    """True if the 'while' at wpos terminates a do block."""
    j = wpos - 1
    while j >= 0 and text[j] in ' \t\r\n':
        j -= 1
    if j < 0 or text[j] != '}':
        return False
    # find matching open brace by scanning backward
    depth = 0
    k = j
    while k >= 0:
        c = text[k]
        if c == '}':
            depth += 1
        elif c == '{':
            depth -= 1
            if depth == 0:
                break
        k -= 1
    if k < 0:
        return False
    k = skip_ws(text, 0) if False else k
    # token before the open brace
    b = k - 1
    while b >= 0 and text[b] in ' \t\r\n':
        b -= 1
    end = b + 1
    start = end
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == '_'):
        start -= 1
    return text[start:end] == 'do'

def loop_spans(text):
    conds, bodies = [], []
    for m in re.finditer(r'\b(for|while)\s*\(', text):
        if m.group(1) == 'while' and is_do_while_tail(text, m.start()):
            continue
        paren_open = text.index('(', m.start())
        paren_close = match_paren(text, paren_open)
        conds.append((m.start(), paren_close))
        bodies.append((paren_close + 1, parse_body(text, paren_close + 1)))
    for m in re.finditer(r'\bdo\b', text):
        j = skip_ws(text, m.end())
        if j < len(text) and (text[j] == '{' or word_at(text, j)):
            bodies.append((j, parse_body(text, j)))
    return conds, bodies

def func_spans(text):
    out = []
    for m in SIG.finditer(text):
        first = m.group(1).strip().split()
        if first and first[0] in ('if', 'for', 'while', 'switch', 'catch', 'else', 'do', 'return'):
            continue
        sig = ' '.join(m.group(1).split())[-60:]
        if not sig.strip():
            continue
        open_pos = m.end() - 1
        close_pos = match_brace(text, open_pos)
        out.append((m.start(), open_pos, close_pos, sig))
    return out

CONTROL = ('if', 'for', 'while', 'switch', 'return', 'else', 'do', 'goto', 'case', 'break', 'continue', 'typedef')

def depth1_statements(text, open_pos, close_pos):
    """Statements at brace depth 1 of a function body. Returns list of
    (start, end, kind) where kind is 'stmt' (ends with ;) or 'block'
    (a header followed by a brace block, or a bare block)."""
    out = []
    j = open_pos + 1
    while True:
        j = skip_ws(text, j)
        if j >= close_pos:
            break
        if text[j] == '{':
            e = match_brace(text, j)
            out.append((j, e, 'block'))
            j = e + 1
            continue
        # scan one statement/header at depth 1
        depth = 0
        k = j
        kind = None
        while k < close_pos:
            c = text[k]
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
            elif c == '{' and depth == 0:
                kind = 'block'
                k = match_brace(text, k)
                break
            elif c == ';' and depth == 0:
                kind = 'stmt'
                break
            k += 1
        if kind is None:
            break
        out.append((j, k, kind))
        j = k + 1
    return out

def is_declaration(stmt):
    s = stmt.strip()
    if not s:
        return False
    first = s.split(None, 1)[0].rstrip('*') if s.split() else ''
    if first in CONTROL:
        return False
    if s.startswith('}'):
        return False
    eq = s.find('=')
    if eq == -1:
        # plain declaration: type tokens then names, no call parens except
        # array sizes or function-pointer decls; reject if it looks like an
        # expression statement (contains '(' early or an operator)
        if '(' in s:
            return False
        return bool(re.match(r'^(static\s+|const\s+|unsigned\s+|signed\s+|long\s+|short\s+|struct\s+\w+\s+|enum\s+\w+\s+|gen_\w+\s+|size_t\s+|uint\d+_t\s+|int\s+|char\s+|float\s+|double\s+|void\s+|bool\s+|FILE\s+)', s))
    lhs = s[:eq]
    if re.search(r'[.\[]', lhs) or '->' in lhs:
        return False
    # declarator: [qualifiers] type [*] name
    return bool(re.search(r'([A-Za-z_]\w*\s+(\*\s*)?[A-Za-z_]\w*|\*\s*[A-Za-z_]\w*)\s*$', lhs))

def main():
    root = sys.argv[1]
    files = sys.argv[2:]
    rows = []
    for rel in files:
        path = os.path.join(root, rel)
        raw = open(path, encoding='utf-8', errors='replace').read()
        orig_lines = raw.split('\n')
        text = strip_code(raw)
        fspans = func_spans(text)
        conds, bodies = loop_spans(text)
        for m in ALLOC.finditer(text):
            pos = m.start()
            line = line_of(text, pos)
            fn = None
            for sp in fspans:
                if sp[0] <= pos <= sp[2]:
                    fn = sp
                    break
            in_body = any(a <= pos < b for (a, b) in bodies)
            in_cond = any(a <= pos <= b for (a, b) in conds)
            cls = 'other'
            if in_body:
                cls = 'loop-body'
            elif in_cond:
                cls = 'loop-condition'
            elif fn is not None:
                stmts = depth1_statements(text, fn[1], fn[2])
                for (ss, se, kind) in stmts:
                    if ss <= pos <= se:
                        if kind == 'stmt' and is_declaration(text[ss:se + 1]):
                            ok = True
                            for (ps, pe, pk) in stmts:
                                if pe < ss:
                                    if pk != 'stmt' or not is_declaration(text[ps:pe + 1]):
                                        ok = False
                                        break
                            cls = 'function-declaration' if ok else 'other'
                        break
            rows.append({
                'file': rel, 'line': line, 'call': m.group(1),
                'function': fn[3] if fn else '(file scope)',
                'class': cls,
                'source': orig_lines[line - 1].strip()[:110] if 0 < line <= len(orig_lines) else '',
            })
    w = csv.writer(sys.stdout)
    w.writerow(['file', 'line', 'call', 'class', 'function', 'source'])
    for r in rows:
        w.writerow([r['file'], r['line'], r['call'], r['class'], r['function'], r['source']])

if __name__ == '__main__':
    main()
