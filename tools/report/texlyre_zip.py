"""Pack report/ as a TeXlyre project export (layout from TeXlyre's BackupLayoutService)."""
import json, mimetypes, time, uuid, zipfile
from pathlib import Path
SRC, OUT = Path('report'), Path('report_texlyre.zip')
TEXT = {'tex', 'bib', 'md', 'txt', 'sty', 'cls', 'bst', 'json'}
now = int(time.time() * 1000); pid = str(uuid.uuid4())
meta = {"id": pid, "name": "SMAI Report", "description": "Probing-Based Shortcut Identification Across Model Classes",
        "type": "latex", "mainFile": "/main.tex", "docUrl": f"yjs:{pid}", "createdAt": now, "updatedAt": now,
        "ownerId": "imported", "tags": ["report"], "isFavorite": False, "exportedAt": now}
paths = sorted(p for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('.DS_Store', 'main.pdf') and p.suffix not in ('.aux', '.log', '.bbl', '.blg', '.out', '.toc', '.lof', '.lot', '.fls', '.fdb_latexmk', '.synctex.gz'))
dirs = sorted({'/' + '/'.join(p.relative_to(SRC).parts[:i]) for p in paths for i in range(1, len(p.relative_to(SRC).parts))})
files = [{"id": str(uuid.uuid4()), "name": d.rsplit('/', 1)[1], "path": d, "type": "directory",
          "createdAt": now, "lastModified": now} for d in dirs]
for p in paths:
    rel, ext = p.relative_to(SRC).as_posix(), p.suffix[1:].lower()
    files.append({"id": str(uuid.uuid4()), "name": p.name, "path": '/' + rel, "type": "file", "createdAt": now,
                  "lastModified": int(p.stat().st_mtime * 1000), "size": p.stat().st_size,
                  "mimeType": mimetypes.guess_type(p.name)[0] or ('text/x-tex' if ext in TEXT else 'application/octet-stream'),
                  "isBinary": ext not in TEXT})
base = f'projects/{pid}'
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('manifest.json', json.dumps({"version": "1.0.0", "lastSync": now, "mode": "export"}, indent=2))
    z.writestr('projects.json', json.dumps([meta], indent=2))
    z.writestr(f'{base}/metadata.json', json.dumps(meta, indent=2))
    z.writestr(f'{base}/files/.texlyre_metadata.json', json.dumps(files, indent=2))
    for p in paths:
        z.write(p, f'{base}/files/{p.relative_to(SRC).as_posix()}')
print(len(paths), 'files,', len(dirs), 'folders ->', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')
