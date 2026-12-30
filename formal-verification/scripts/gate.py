from pathlib import Path
import hashlib,json,subprocess,sys,shutil,re,tempfile
if not __debug__: raise RuntimeError("Do not disable assertions")
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,s):
    Path(path).write_text(s,encoding='utf8')
ids=['C001','C002','C003','C004','C005','C006','C007','C008','C010']
files=['Spec/Claims.lean','mapping.txt','Challenge.lean','Audit.lean','lakefile.toml',
       'lean-toolchain','lake-manifest.json','scripts/gate.py','evidence/inputs.json']
def check():
    lock=json.loads(Path('SPEC_LOCK.json').read_text())
    assert lock['theorems']==ids and lock['allowed']==['propext','Classical.choice','Quot.sound']
    assert list(lock['files'])==files
    for f in files:
        if digest(f)!=lock['files'][f]: raise ValueError(f+' changed')
def run(name,*args,expect=0):
    r=subprocess.run(args,capture_output=True,encoding='utf8',errors='replace')
    write('evidence/'+name+'.log',f'{args} exit={r.returncode}\n'+r.stdout+'\nSTDERR\n'+r.stderr)
    print(name,r.returncode,flush=True)
    if (r.returncode==0)!=(expect==0): raise RuntimeError(r.stdout+r.stderr)
    return r.stdout+r.stderr
def accepted(s):
    allowed=set(json.loads(Path('SPEC_LOCK.json').read_text())['allowed'])
    for x in ids:
        if f"'{x}' does not depend on any axioms" in s: continue
        m=re.search(rf"'{x}' depends on axioms: \[([^\]]*)\]",s)
        if not m or not set(m[1].split(', ')) <= allowed: return False
    return True
def controls():
    with tempfile.TemporaryDirectory(dir='.work') as td:
        p=Path(td)
        shutil.copytree('Spec',p/'Spec')
        src=p/'Spec/Claims.lean'
        write(src,src.read_text(encoding='utf8').replace('20000','20001'))
        for f in files+['SPEC_LOCK.json']:
            if f!='Spec/Claims.lean':
                (p/f).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(f,p/f)
        import os
        cwd=Path.cwd()
        try:
            os.chdir(p)
            check()
            raise AssertionError('mutation accepted')
        except ValueError as err:
            assert str(err)=='Spec/Claims.lean changed'
        finally:
            os.chdir(cwd)
        write('evidence/dependency.log','REJECT modified displayPP coefficient by SHA-256\n')
        s=Path('Solution/Claims.lean').read_text(encoding='utf8')
        audit=Path('Audit.lean').read_text(encoding='utf8').replace('import Solution.Claims','')
        for key,proof in [('type','theorem C001 : True := by trivial'),('axiom','theorem C001 : Frozen.C001 := by sorry')]:
            test=p/(key+'.lean')
            write(test,re.sub('theorem C001 .*',proof,s)+ '\n'+audit)
            output=run(key,'lake','env','lean',str(test),expect=int(key=='type'))
            if key=='type': assert 'type mismatch' in output.lower() and 'Frozen.C001' in output
            else: assert 'sorryAx' in output and not accepted(output)
if sys.argv[1:]==['freeze']:
    assert not Path('SPEC_LOCK.json').exists()
    write('Challenge.lean','import Spec.Claims\n'+''.join(f'abbrev Challenge.{x} : Prop := Frozen.{x}\n' for x in ids))
    write('Audit.lean','import Solution.Claims\n'+''.join(f'example : Frozen.{x} := {x}\n#print axioms {x}\n' for x in ids))
    write('SPEC_LOCK.json',json.dumps(dict(version=1,theorems=ids,allowed=['propext','Classical.choice','Quot.sound'],files={p:digest(p) for p in files}),indent=2))
else:
    check()
    s=Path('Solution/Claims.lean').read_text(encoding='utf8')
    assert s.startswith('import Spec.Claims\n') and not re.search(r'sorry|admit|native|axiom|unsafe|#|macro|elab|set_option|\nimport',s)
    print('solution',digest('Solution/Claims.lean'))
    for name in ['lean','lake']: run(name,name,'--version')
    run('clean','lake','clean')
    run('build','lake','build')
    assert accepted(run('audit','lake','env','lean','Audit.lean'))
    controls()
    check()
    print('Verified frozen types and permitted axiom subset. Three controls rejected.')
