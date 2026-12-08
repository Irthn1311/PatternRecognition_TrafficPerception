"""Matched CPU/CUDA HTTP measurements for both versioned profiles."""
import json
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import psutil
from PIL import Image

from project3_ml.m1.data import read_json, write_json
from project3_ml.m2.integration import encoded, latency
from project3_ml.m2r.data import RESULTS, RUNS, rows
from project3_ml.m2r.evaluate import FREEZE, M2_FREEZE

WARMUP,SAMPLES=12,100


def serve(port):
    import torch
    import uvicorn

    from project1_api.app import app

    @app.get("/benchmark/resources")
    def stats():
        process_memory = psutil.Process().memory_info()
        return {"server_rss_bytes": process_memory.rss,
                "server_peak_rss_bytes": getattr(process_memory, "peak_wset", process_memory.rss),
                **({"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                   if os.environ.get("TRAFFIC_M2_DEVICE") == "cuda" else {})}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


def sample_images():
    payloads=[]
    for source in ("coco_confirmation","gtsdb_confirmation","bosch_confirmation"):
        candidates=rows(source)
        for i in range(5):
            index=i*(len(candidates)-1)//4
            row=candidates[index]
            with Image.open(row["file"]) as image:
                payloads.append((source,row["id"],encoded(image.convert("RGB"))))
    return payloads


def run_server(profile,device,payloads):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    env=os.environ|{"TRAFFIC_PERCEPTION_PROFILE":profile,"TRAFFIC_M2_DEVICE":device,"OMP_NUM_THREADS":"2",
                    "MKL_NUM_THREADS":"2","TRAFFIC_M2R_FREEZE":FREEZE.as_posix(),
                    "TRAFFIC_M2_FREEZE":M2_FREEZE.as_posix(),
                    "TRAFFIC_SIGN_CHECKPOINT":read_json(M2_FREEZE)["models"]["sign"]["path"]}
    RUNS.mkdir(parents=True, exist_ok=True)
    url=f"http://127.0.0.1:{port}"
    with (RUNS/f"api_{profile}_{device}.log").open("w", encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,"-m","project3_ml.m2r.runtime","--serve",str(port)],
                                 env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        with httpx.Client(base_url=url,timeout=60,trust_env=False) as client:
            for _ in range(200):
                if process.poll() is not None:
                    raise RuntimeError("Runtime server quit before readiness")
                try:
                    status=client.get("/models").json()
                    break
                except httpx.TransportError:
                    time.sleep(.2)
            else:
                raise RuntimeError("Timed out waiting for API")
            assert status["full_frame"]["status"]=="ready" and status["full_frame"]["profile"]==profile
            bodies=[{"file":("frame.jpg",data,"image/jpeg")} for _,_,data in payloads]
            samples=[]; engines=[]; components=defaultdict(list); upper=0
            for i in range(WARMUP+SAMPLES):
                body=bodies[i%len(bodies)]
                start=time.perf_counter()
                result=client.post("/analyze/image",files=body).raise_for_status().json()
                complete=(time.perf_counter()-start)*1000
                assert result["status"]=="ok"
                if i>=WARMUP:
                    samples.append(complete)
                    engines.append(result["latency_ms"])
                    for key,value in result.get("runtime",{}).get("component_latency_ms",{}).items():
                        components[key].append(value)
                upper=max(upper,len(result["detections"]))
            # Endpoints, timing provenance, ordering and reset exercised on real input.
            body=bodies[0]
            base={"episode_id":"runtime","source":"source-A","clock_domain":"media","source_fps":15.}
            def frame(i,extra=None):
                meta=base|{"frame_id":i}|(extra or {})
                return client.post("/analyze/frame",files=body,data={"metadata":json.dumps(meta)})
            first=frame(0).raise_for_status().json()
            second=frame(2).raise_for_status().json()
            assert first["timing"]["source_timestamp_s"]==0 and first["timing"]["capture_age_s"] is None
            assert second["timing"]["source_timestamp_s"]==2/15
            assert frame(2).status_code==409
            assert frame(0,{"source":"source-B"}).status_code==200
            assert frame(0,{"reset":True}).status_code==200
            assert frame(4,{"gt":[]}).status_code==422
            aged=frame(8,{"source":"host", "clock_domain":"host_monotonic", "source_fps":None,
                          "source_timestamp_s":time.monotonic()-1}).raise_for_status().json()
            assert aged["timing"]["stale_for_fusion"] and aged["timing"]["capture_age_s"]>=1
            assert aged["temporal"]==[]
            assert frame(9,{"source":"host", "clock_domain":"host_monotonic", "source_fps":None,
                            "source_timestamp_s":time.monotonic()+10}).status_code==422
            assert client.post("/analyze/image",files={"file":("bad.jpg",b"x")}).status_code==422
            roi=client.post("/predict/sign",files=body).raise_for_status().json()
            assert roi["sha256"]==status["sign"]["sha256"]
            assert client.post("/predict/light",files=body).status_code==200
            resource=client.get("/benchmark/resources").raise_for_status().json()
            if device=="cuda":
                smi=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,temperature.gpu",
                                             "--format=csv,noheader,nounits"],text=True).strip()
                resource.update(device_snapshot_mib=int(smi.split(",")[0]),temperature_c=int(smi.split(",")[1]))
            # Admission uses the real full-frame model. Measure after single-request timings.
            gate=Barrier(8,timeout=30)
            def simultaneous_request(_):
                with httpx.Client(base_url=url,timeout=60,trust_env=False) as load_client:
                    gate.wait()
                    return load_client.post("/analyze/image",files=body).status_code
            with ThreadPoolExecutor(max_workers=8) as workers:
                concurrent=list(workers.map(simultaneous_request, range(8)))
            assert set(concurrent)=={200,503}
            return {"api":latency(samples),"engine":latency(engines),
                    "component_ms":{key:latency(values) for key,values in components.items()},
                    "resources":resource,"max_boxes":upper,"registry":status,
                    "checks":{"real_full_frame":200,"sign":200,"light":200,"malformed":422,"GT_field":422,
                              "duplicate":409,"session_isolation":"PASS","reset":"PASS","source_gap_timestamps":"PASS",
                              "stale_host_capture":"PASS","future_host_capture":422,
                              "real_admission_200":concurrent.count(200),"real_admission_503":concurrent.count(503)}}
    finally:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        process.terminate()
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.wait(timeout=15)
        psutil.wait_procs(children, timeout=10)


def runtime():
    if not (RESULTS/"confirmation.json").exists():
        raise ValueError("Complete frozen confirmation first")
    results={}
    payloads=sample_images()
    for device in ("cuda","cpu"):
        results[device]={}
        for profile in ("m2","m2r"):
            results[device][profile]=run_server(profile,device,payloads)
            print(device,profile,results[device][profile]["api"],flush=True)
            write_json(RUNS/"api_progress.json",results)
    write_json(RESULTS/"runtime.json",{"selected_images":[[source,id] for source,id,_ in payloads],
                                      "protocol":"15 deterministic confirmation frames in fixed loop; warmup12/samples100 each; FP32.",
                                      "receipt":results})


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--serve":
        serve(int(sys.argv[2]))
    else:
        runtime()
