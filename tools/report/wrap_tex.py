"""Reflow LaTeX sources to <= 80 columns without changing what LaTeX sees.

Only whitespace inside a line (or right after a comma in TikZ/key lists) becomes a newline, which
LaTeX reads as a space (spaces are ignored around commas in key lists). Blank lines are never added
or removed. Prose paragraphs in sections/ get one sentence per line.
"""
import re, sys
from pathlib import Path

W = 80
SENT = re.compile(r'(?<=[.?!])\s+(?=[A-Z\\(])')
CODE_STARTS = ('\\begin', '\\end', '\\section', '\\subsection', '\\subsubsection', '\\caption',
               '\\label', '\\input', '\\diagram', '\\fig', '\\toprule', '\\midrule', '\\bottomrule',
               '\\centering', '\\renewcommand', '\\newcommand', '\\item', '\\node', '\\draw',
               '\\foreach', '\\includegraphics', '\\setlength', '\\paragraph')

def ind(line):
    return line[:len(line) - len(line.lstrip())]

def wrap_words(text, first, cont):
    out, cur, fresh = [], first, True
    for w in text.split():
        cand = cur + w if fresh else cur + ' ' + w
        if len(cand) > W and not fresh:
            out.append(cur.rstrip()); cur = cont + w
        else:
            cur = cand
        fresh = False
    out.append(cur.rstrip())
    return out

def break_points(s):
    """Indices where s may be split (split happens *before* index; whitespace there is dropped).
    Preferred: after a comma, or at a space next to a bracket / command / coordinate."""
    pref, plain, depth_sq = [], [], 0
    for i, ch in enumerate(s):
        if ch == ' ' and i > 0:
            prev, nxt = s[i - 1], s[i + 1] if i + 1 < len(s) else ''
            if prev in ',;})]' or nxt in '\\({[' or prev == '$' or nxt == '$':
                pref.append(i)
            else:
                plain.append(i)
        elif ch == ',' and i + 1 < len(s) and s[i + 1].isalpha():
            pref.append(i + 1)
    return pref, plain

def smart_wrap(s, first, cont):
    out, cur_first, rest = [], first, s
    while len(cur_first) + len(rest) > W:
        room = W - len(cur_first)
        pref, plain = break_points(rest)
        cands = [i for i in pref if 0 < i <= room] or [i for i in plain if 0 < i <= room]
        if not cands:
            later = [i for i in pref + plain if i > 0]
            if not later:
                break
            cut = min(later)
        else:
            cut = max(cands)
        out.append((cur_first + rest[:cut]).rstrip())
        rest = rest[cut:].lstrip(); cur_first = cont
    out.append(cur_first + rest)
    return out

def split_comment(line):
    m = re.search(r'(?<!\\)%', line)
    return (line, None) if not m else (line[:m.start()], line[m.start():])

def fmt_code(line):
    if len(line) <= W:
        return [line]
    i, s = ind(line), line.strip()
    code, com = split_comment(line)
    if com is not None and com.strip() != '%':
        return wrap_words(com[1:], i + '% ', i + '% ') + fmt_code(code.rstrip())
    trail = ''
    if com is not None:
        s, trail = code.strip(), '%'
    if '&' in s and '\\\\' in s:
        cells = re.split(r'\s*(?<!\\)&\s*', s)
        trailing_amp = cells[-1] == ''
        if trailing_amp:
            cells = cells[:-1]
        out = []
        for k, c in enumerate(cells):
            out += smart_wrap(c + (' &' if k < len(cells) - 1 or trailing_amp else ''), i + ('' if k == 0 else '  '), i + '    ')
    else:
        out = smart_wrap(s, i, i + ('      ' if s.startswith('\\item') else '  '))
    out[-1] += trail
    return out

def is_prose(line):
    s = line.strip()
    return bool(s) and not s.startswith('%') and '&' not in s and not s.endswith('\\\\') \
        and not s.startswith(CODE_STARTS) and not re.match(r'^[{}]', s)

def is_comment(line):
    return line.strip().startswith('%')

def is_ruler(line):
    return re.fullmatch(r'\s*%\s*-{5,}.*', line) is not None

def reflow(text, prose):
    lines, out, n = text.split('\n'), [], 0
    while n < len(lines):
        line = lines[n]
        if is_comment(line) and not is_ruler(line):
            block = [line]
            while n + 1 < len(lines) and is_comment(lines[n + 1]) and not is_ruler(lines[n + 1]) \
                    and ind(lines[n + 1]) == ind(line):
                n += 1; block.append(lines[n])
            if any(len(b) > W for b in block):
                body = ' '.join(b.strip()[1:].strip() for b in block)
                out += wrap_words(body, ind(line) + '% ', ind(line) + '% ')
            else:
                out += block
        elif is_ruler(line):
            m = re.fullmatch(r'(\s*%\s*)(-+)(.*)', line)
            out.append(m[1] + m[2][:max(5, W - len(m[1]) - len(m[3]))] + m[3] if len(line) > W else line)
        elif prose and is_prose(line):
            block = [line.strip()]
            while n + 1 < len(lines) and is_prose(lines[n + 1]):
                n += 1; block.append(lines[n].strip())
            for sent in SENT.split(' '.join(block)):
                out += wrap_words(sent, '', '')
        elif prose and line.strip().startswith('\\item'):
            i = ind(line); block = [line.strip()]
            while n + 1 < len(lines) and lines[n + 1].strip() and lines[n + 1].startswith(i + '  ') \
                    and not lines[n + 1].strip().startswith(('\\item', '\\end', '\\begin', '%')):
                n += 1; block.append(lines[n].strip())
            if len(block) > 1 or len(line) > W:
                for k, sent in enumerate(SENT.split(' '.join(block))):
                    out += wrap_words(sent, i + ('' if k == 0 else '      '), i + '      ')
            else:
                out.append(line)
        else:
            out += fmt_code(line)
        n += 1
    return '\n'.join(out)

for f in sys.argv[1:]:
    p = Path(f)
    p.write_text(reflow(p.read_text(), p.parent.name == 'sections'))
