"""Gradio UI and self-contained replay export. GPU modules load only on explicit live requests."""
import argparse
import csv
import json
import os
from pathlib import Path

from replay_api import Replay
from services import EXAMPLES, VERSION

ROOT = Path(__file__).resolve().parent
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def ui(name):
    return (ROOT / "ui" / name).read_text(encoding="utf-8")


def bundle():
    db = Replay()
    import hashlib
    for name, expected in db._index["files"].items():
        if hashlib.sha256((db.root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"数据校验失败 {name}")
    cases = [db.case(q["qid"]) for q in db.search()]
    with (ROOT / "data/p0_decisions.csv").open(encoding="utf-8-sig") as f:
        decisions = list(csv.DictReader(f))
    # Expose only the reviewed cases and aggregated statistics, never model files or logs.
    return dict(cases=cases, summary=db.summary(), charts=db.charts(), decisions=decisions,
                css=ui("main.css"), examples=EXAMPLES, version=VERSION)


def html(data, live=False):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>CL-RAG Lite · 斯瓦希里语事实问答</title>'
                    '<body style="margin:0;background:#f4f7fb"><main id="cl-host"></main>'
                    '<script>' + ui("main.js") + '\nstartCL(' + payload + ',' + json.dumps(live) +
                    ');</script></body></html>')


def export(path):
    path.write_text(html(bundle()), encoding="utf-8")


def create_app(live=False):
    import gradio as gr
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, HTMLResponse
    from starlette.concurrency import run_in_threadpool
    from services import LiveService, preflight
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    dataset = bundle()
    service = LiveService() if live else None

    @api.get("/view")
    def proxy_view():
        """Relative URLs only for Jupyter installations mounted below a URL prefix."""
        return HTMLResponse(html(dataset,live))

    @api.get("/lite/data")
    def data():
        return dict(dataset, live=live)

    @api.post("/lite/run")
    async def run(request: Request):
        if not live:
            return JSONResponse({"error": "当前仅开启历史回放。请在云端启用实时模式。"}, 403)
        if request.headers.get("x-clrag") != "v5" or int(request.headers.get("content-length", "0")) > 16000:
            return JSONResponse({"error": "无效的请求。"}, 400)
        try:
            body = await request.json()
            # Correlate successful UI operations with the access log, including reuse.
            if body["op"] == "check":
                result = await run_in_threadpool(preflight)
            else:
                result = await run_in_threadpool(service.request, body)
            print("lite/run", body["op"], "id", str(result.get("id") or body.get("id") or "-")[:10], flush=True)
            return result
        except Exception as exc:
            msg = str(exc)
            if "out of memory" in msg.lower():
                msg = "显存不足，请释放其他进程所占显存并重试。"
            return JSONResponse({"error": msg[:400] or "请求失败，请检查云端日志。"}, 400)

    script = """async () => {
    """ + ui("main.js") + """
        try {
            const data=await fetch('./lite/data').then(r=>r.json());
            startCL(data,data.live);
        } catch(e) {
            document.getElementById('cl-host').textContent='读取数据失败，请刷新页面。'+e;
        }
    }"""
    css = "footer{display:none!important}.gradio-container{max-width:none!important;padding:0!important}body{margin:0!important;background:#f4f7fb!important}"
    with gr.Blocks(title="CL-RAG Lite · 斯瓦希里语事实问答", analytics_enabled=False,
                   css=css, js=script, fill_width=True) as demo:
        gr.HTML('<div id="cl-host">正在加载实验记录…</div>', container=False)
    return gr.mount_gradio_app(api, demo, path="/", show_api=False, ssr_mode=False, enable_monitoring=False,
                               blocked_paths=[str(ROOT / p) for p in ("runs", "weights", "data")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        import uvicorn
        uvicorn.run(create_app(args.live), host="127.0.0.1", port=args.port)
