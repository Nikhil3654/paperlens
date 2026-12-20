"""Locate complete Kaggle input bundles in extracted folders or ZIP archives."""
from pathlib import Path, PurePosixPath
import hashlib
import zipfile


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive, target):
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            p = PurePosixPath(name.replace('\\','/'))
            if p.is_absolute() or '..' in p.parts or (p.parts and ':' in p.parts[0]):
                raise ValueError(f'Unsafe archive path: {name}')
            dest = (target/name).resolve()
            if target not in (dest,*dest.parents):
                raise ValueError(f'Unsafe archive path: {name}')
        z.extractall(target)


def candidates(base, required):
    if not base.is_dir():
        return []
    return sorted({p.parent for p in base.rglob(required[0]) if p.is_file()})


def complete(candidates_, required):
    return [p for p in candidates_ if all((p/name).is_file() for name in required)]


def unpack_if_matches(path, required, cache):
    try:
        with zipfile.ZipFile(path) as z:
            names = {PurePosixPath(n).as_posix() for n in z.namelist()}
            prefixes = [n[:-len(required[0])] for n in names if
                        n == required[0] or n.endswith('/'+required[0])]
            if not any(all(prefix+name in names for name in required) for prefix in prefixes):
                return []
    except zipfile.BadZipFile:
        return []
    target = cache/fingerprint(path)[:20]
    safe_extract(path,target)
    return complete(candidates(target,required), required)


def locate_bundle(required, search_roots, cache, label, override=None):
    """Prefer existing complete directories, then compatible archives, with a clear missing-file report."""
    required = tuple(required)
    if not required or '/' in required[0]:
        raise ValueError('First required item must be a root-level filename')
    cache = Path(cache)
    found, partial = [], []
    if override is not None:
        path = Path(override)
        if path.is_file():
            found = unpack_if_matches(path,required,cache)
        else:
            partial = candidates(path,required)
            found = complete(partial,required)
    else:
        for root in map(Path,search_roots):
            if not root.is_dir():
                continue
            partial.extend(candidates(root,required))
            found = complete(candidates(root,required),required)
            if not found:
                for archive in sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower()=='.zip'):
                    found.extend(unpack_if_matches(archive,required,cache))
            if found:
                break
    # Prefer one copy of identical inputs, but refuse multiple distinct complete bundles.
    distinct = {}
    for directory in sorted(set(found)):
        signature = tuple(fingerprint(directory/name) for name in required)
        distinct.setdefault(signature,directory)
    if len(distinct) == 1:
        result = next(iter(distinct.values()))
        print(f'{label}: {result}')
        return result
    if distinct:
        raise ValueError(f'{label}: multiple distinct bundles: {list(distinct.values())}. Set an explicit override.')
    missing = {str(p):[name for name in required if not (p/name).is_file()] for p in partial[:10]}
    raise FileNotFoundError(f'{label}: no complete bundle found. Partial matches and missing files: {missing}. '
                            'Attach the complete private ZIP or set an explicit archive/directory override.')
