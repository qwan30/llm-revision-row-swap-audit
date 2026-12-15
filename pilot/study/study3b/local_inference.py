"""Single-slot, sequential, resumable llama.cpp inference."""
import contextlib
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEVICE = "Vulkan2"
SETTINGS = {"temperature":0.0, "top_k":1, "top_p":1.0, "repeat_penalty":1.0,
            "seed":42,"max_tokens":160,"cache_prompt":False}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


def read_url(url, token, payload=None, timeout=180):
    request = urllib.request.Request(url, headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"},
                                     data=None if payload is None else canonical(payload))
    with urllib.request.urlopen(request,timeout=timeout) as response:
        return json.load(response)


@contextlib.contextmanager
def server(exe,model,family):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    token = uuid.uuid4().hex
    alias = family + "-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root/"home").mkdir()
        env = {k:v for k,v in os.environ.items() if k.upper() in {"SYSTEMROOT","WINDIR","PATH","TEMP","TMP","SYSTEMDRIVE","COMSPEC","PATHEXT"}}
        env.update(HOME=str(root/"home"),USERPROFILE=str(root/"home"))
        args = [str(exe),"-m",str(model),"--alias",alias,"--api-key",token,"--device",DEVICE,
                "-ngl","99","-c","2048","-np","1","-fa","on","--port",str(port),"--host","127.0.0.1","--seed","42","--no-webui"]
        logpath=root/"server.log"
        with logpath.open("wb") as log:
            proc=subprocess.Popen(args,cwd=temp,env=env,stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                limit=time.monotonic()+180
                while time.monotonic()<limit:
                    if proc.poll() is not None:
                        raise RuntimeError(logpath.read_text(errors="replace")[-1000:])
                    try:
                        models=read_url(base+"/v1/models",token,timeout=2)
                        ready=read_url(base+"/health",token,timeout=2)
                        if ready.get("status")=="ok" and alias in [r["id"] for r in models["data"]]:
                            break
                    except (OSError,ValueError,KeyError):
                        pass
                    time.sleep(.5)
                else:
                    raise TimeoutError("Pinned llama-server did not become ready")
                yield base,token,alias
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def payload(alias,job):
    return {"model":alias,"messages":[{"role":"user","content":job["prompt"]}],**SETTINGS}


def capture(connection,family,spec,job,binding):
    base,token,alias=connection
    req=payload(alias,job)
    for attempt in range(1,4):
        try:
            reply=read_url(base+"/v1/chat/completions",token,req)
            break
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            if attempt==3:
                raise
            time.sleep(attempt)
    content=reply["choices"][0]["message"]["content"]
    rec={"run_binding":binding,"job_key":job["job_key"],"model_family":family,"model_id":spec["model_id"],
         "model_sha256":spec["gguf_sha256"],"server_alias":alias,"encoding":"UTF-8","decoding":SETTINGS,
         "attempts":attempt,"prompt_sha256":sha(job["prompt"].encode()),"request_sha256":sha(canonical(req)),
         "revision":content,"revision_sha256":sha(content.encode()),"response":reply,"response_sha256":sha(canonical(reply))}
    verify(family,spec,job,rec,binding)
    return rec


def verify(family,spec,job,r,binding):
    alias=r["server_alias"]
    reply=r["response"]
    if not isinstance(alias,str) or not alias.startswith(family+"-") or len(alias)!=len(family)+33:
        raise ValueError("Invalid session alias")
    choice=reply["choices"][0]
    u=reply["usage"]
    if (r["run_binding"]!=binding or r["job_key"]!=job["job_key"] or r["model_family"]!=family
        or r["model_id"]!=spec["model_id"] or r["model_sha256"]!=spec["gguf_sha256"]
        or r["decoding"]!=SETTINGS or r["encoding"]!="UTF-8" or type(r["attempts"]) is not int or not 1<=r["attempts"]<=3
        or r["request_sha256"]!=sha(canonical(payload(alias,job))) or r["prompt_sha256"]!=sha(job["prompt"].encode())
        or r["response_sha256"]!=sha(canonical(reply)) or reply["model"]!=alias
        or len(reply["choices"])!=1 or choice["message"]["role"]!="assistant" or choice["finish_reason"] not in ("stop","length")
        or r["revision"]!=choice["message"]["content"] or r["revision_sha256"]!=sha(r["revision"].encode())
        or not 0<u["prompt_tokens"]<=2048 or not 0<=u["completion_tokens"]<=SETTINGS["max_tokens"]):
        raise ValueError("Response does not match the frozen request and model")
