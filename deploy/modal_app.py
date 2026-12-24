"""The public demo on Modal. Deploy: python tools/get_models.py, then modal deploy deploy/modal_app.py

It is the same app that runs offline, on a CPU, with the models built into the image. It sleeps when nobody is using it."""
from pathlib import Path
import modal
R = Path(__file__).parents[1] if modal.is_local() else Path("/app")
SKIP = ("adaption", "pytest", "httpx", "#", "hdbscan")          # only needed for building and testing
pins = [l.strip() for l in (R / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith(SKIP)] if modal.is_local() else []
image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg").pip_install(*pins)
         .add_local_file(R / "models/birdnet_v3.onnx", "/app/models/birdnet_v3.onnx", copy=True)            # Zenodo refuses downloads from Modal,
         .add_local_file(R / "models/megadetector_v6.onnx", "/app/models/megadetector_v6.onnx", copy=True)  # so these two are sent from here and their checksums tested there
         .add_local_file(R / "tools/get_models.py", "/app/tools/get_models.py", copy=True).run_commands("mkdir -p /app/models && python /app/tools/get_models.py")
         .workdir("/app").env({"PYTHONPATH": "/app"}).add_local_file(R / "requirements.txt", "/app/requirements.txt")
         .add_local_dir(R / "models", "/app/models", ignore=["*.onnx", "all_names.npz", "hf/**"])
         .add_local_dir(R / "rollcall", "/app/rollcall", ignore=["**/__pycache__/**"]).add_local_dir(R / "web", "/app/web").add_local_dir(R / "outputs", "/app/outputs")
         .add_local_file(R / "tools/species_list.py", "/app/tools/species_list.py")
         .add_local_file(R / "data/ghost/sites.csv", "/app/data/ghost/sites.csv"))
app = modal.App("rollcall", image=image)
MAX_BODY = 130_000_000                                             # one recording and one photo, 60 MB each


@app.cls(cpu=4, memory=6144, max_containers=1, scaledown_window=1200, timeout=300, enable_memory_snapshot=True)
@modal.concurrent(max_inputs=40)
class Site:
    @modal.enter(snap=True)
    def warm(self):
        """Load every model and answer once, so the first visitor does not wait for it."""
        from rollcall.predict import predict; from rollcall import anylist
        S = Path("/app/web/samples"); anylist.answer(predict(sound=S / "koel.ogg", image=S / "koel.jpg"), "koel, tiger")

    @modal.asgi_app(label="rollcall")
    def web(self):
        import re, uuid
        from fastapi.responses import JSONResponse
        from rollcall import teach
        from rollcall.server import app as site

        @site.middleware("http")
        async def visitor(request, call_next):
            """Each visitor gets a random id, so the names they teach stay theirs. They are forgotten when the site sleeps."""
            if int(request.headers.get("content-length") or 0) > MAX_BODY: return JSONResponse({"detail": "Files must be smaller than 60 MB"}, 413)
            old = request.cookies.get("visitor", ""); me = old if re.fullmatch(r"[0-9a-f]{32}", old) else uuid.uuid4().hex; teach.VISITOR.set(me); r = await call_next(request)
            if me != old: r.set_cookie("visitor", me, max_age=86400, httponly=True, secure=True, samesite="lax")
            return r
        return site
