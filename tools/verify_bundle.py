"""Verify the package SHA-256 list using only Python's standard library."""
from pathlib import Path
import hashlib
root = Path(__file__).resolve().parents[1]
failures = []
count = 0
for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
    expected, rel = line.split('  ', 1)
    path = root / rel
    count += 1
    if not path.is_file():
        failures.append(rel + ': missing')
        continue
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        failures.append(rel + ': checksum mismatch')
if failures:
    print('\n'.join(failures))
    raise SystemExit(1)
print(f'All {count} files match SHA-256.')
