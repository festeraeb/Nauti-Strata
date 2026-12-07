"""List the DLL imports of each .exe/.dll given and say whether each resolves in: the file's own folder, extra dirs, System32 (stdlib only)."""
import os, struct, sys
def imports(path):
    d = open(path, 'rb').read()
    pe = struct.unpack_from('<I', d, 0x3C)[0]
    nsec = struct.unpack_from('<H', d, pe + 6)[0]; optsz = struct.unpack_from('<H', d, pe + 20)[0]
    opt = pe + 24; magic = struct.unpack_from('<H', d, opt)[0]
    dd = opt + (112 if magic == 0x20b else 96)
    names = []
    for idx in (1, 13):   # import table, delay-import table
        rva, size = struct.unpack_from('<II', d, dd + 8 * idx)
        if not rva: continue
        secs = [struct.unpack_from('<8sIIII', d, opt + optsz + 40 * i) for i in range(nsec)]
        def off(r):
            for _, vs, va, rs, rp in secs:
                if va <= r < va + max(vs, rs): return r - va + rp
            return None
        o = off(rva); step = 20 if idx == 1 else 32; nameoff = 12 if idx == 1 else 4
        while o is not None:
            n = struct.unpack_from('<I', d, o + nameoff)[0]
            if not n: break
            p = off(n); e = d.index(b'\0', p); names.append(d[p:e].decode() + (' (delay)' if idx == 13 else '')); o += step
    return names
extra = [x for x in os.environ.get('EXTRA_DIRS', '').split(';') if x]
sysdirs = [os.path.join(os.environ['SystemRoot'], 'System32')]
missing_total = 0
for f in sys.argv[1:]:
    print(f"== {f}")
    for n in imports(f):
        base = n.replace(' (delay)', '')
        if base.lower().startswith(('api-ms-win-', 'ext-ms-')): print(f"  ok   {n} (API set)"); continue
        where = next((dd for dd in [os.path.dirname(f)] + extra + sysdirs if os.path.exists(os.path.join(dd, base))), None)
        print(f"  {'ok  ' if where else 'MISSING'} {n}" + (f"  <- {where}" if where else ''))
        missing_total += 0 if where else 1
print(f"missing={missing_total}")
