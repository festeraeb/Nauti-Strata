import sys, os, json, hashlib, importlib.util
S="<run-dir>"; T=S+"/upstream/terminal"; sys.path.insert(0,T); sys.argv=["setup.py"]; os.chdir(T)
spec=importlib.util.spec_from_file_location("s","setup.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
pins={}
def collect(d):
    if isinstance(d,dict):
        for k,v in d.items():
            if k=="sha256" and isinstance(v,dict):
                for fn,t in v.items():
                    if isinstance(t,(list,tuple)) and len(t)==2: pins.setdefault(fn,set()).add((t[0],t[1]))
            else: collect(v)
for name in dir(m):
    o=getattr(m,name)
    if isinstance(o,dict) and name.isupper(): collect(o)
out=[]
for root,_,fs in os.walk(S+"/data/models"):
    for f in sorted(fs):
        if not f.endswith(".gguf"): continue
        p=os.path.join(root,f); real=os.path.realpath(p); size=os.path.getsize(real)
        h=hashlib.sha256()
        with open(real,"rb") as fh:
            for b in iter(lambda: fh.read(1<<24), b""): h.update(b)
        sha=h.hexdigest(); pin=pins.get(f)
        match = "no-pin" if not pin else ("MATCH" if (size,sha) in pin else "MISMATCH")
        out.append({"folder":os.path.basename(root),"file":f,"symlink":os.path.islink(p),"bytes":size,"sha256":sha,"pin":[list(x) for x in pin] if pin else None,"result":match})
        print(match, os.path.basename(root), f, size, sha[:16], flush=True)
json.dump(out,open(S+"/pincheck.json","w"),indent=1)
print("== pincheck done")
