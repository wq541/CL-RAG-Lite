"""Local FastAPI tests. No GPU, network, or user models."""
import asyncio
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import app


def build(live):
    # Gradio creates orphan event loops when its UI is built without a running loop.
    async def create():
        return app.create_app(live)
    return asyncio.run(create())


class Web(unittest.TestCase):
    def test_history(self):
        client=self.enterContext(TestClient(build(False)))
        self.assertEqual(client.get("/").status_code,200)
        data=client.get("/lite/data").json()
        self.assertEqual(len(data["cases"]),60)
        self.assertFalse(data["live"])
        self.assertIn('startCL(',client.get("/view").text)
        self.assertEqual(client.post("/lite/run",json={"op":"ask"}).status_code,403)

    def test_missing_model(self):
        with patch.dict(os.environ,{"CLRAG_GENERATOR":"__missing__"}):
            client=self.enterContext(TestClient(build(True)))
            self.assertTrue(client.get("/lite/data").json()["live"])
            self.assertEqual(client.post("/lite/run",json={"op":"check"}).status_code,400)
            headers={"x-clrag":"v5"}
            status=client.post("/lite/run",headers=headers,json={"op":"check"}).json()
            self.assertFalse(status["ready"])
            resp=client.post("/lite/run",headers=headers,json={"op":"ask","text":"Test"})
            self.assertEqual(resp.status_code,400)
            self.assertIn("generator",resp.json()["error"])
            self.assertNotIn("answer",resp.json())

    def test_example_api(self):
        from services import LiveService
        from tests.test_release import Fake
        fake=Fake(answers=["new synthetic output"])
        with patch("services.LiveService",return_value=LiveService(fake,lambda *a:None)):
            client=self.enterContext(TestClient(build(True)))
        text=client.get("/lite/data").json()["examples"]["education"]["sw"]
        self.assertFalse(fake.generation)
        resp=client.post("/lite/run",headers={"x-clrag":"v5"},
                         json=dict(op="ask",example_id="education",text=text,sw=text,lang="sw"))
        self.assertEqual(resp.status_code,200)
        self.assertEqual(resp.json()["source"],"example")
        self.assertEqual(resp.json()["groups"]["C"]["answer"],"new synthetic output")
        self.assertEqual(len(fake.generation),1)

    def test_live_flow_with_fake(self):
        from services import LiveService
        from clrag.core import ABSTAIN
        from tests.test_release import Fake
        fake=Fake(["Bad English", "Musa ana watoto wangapi?"],["Ana watoto wawili.",ABSTAIN,ABSTAIN])
        svc=LiveService(fake,lambda *args:None)
        with patch("services.LiveService",return_value=svc):
            client=self.enterContext(TestClient(build(True)))
        def post(op,**params):
            result=client.post("/lite/run",headers={"x-clrag":"v5"},json=dict(op=op,**params))
            self.assertEqual(result.status_code,200,result.text)
            return result.json()
        text="Musa 有几个孩子？"
        tr=post("translate",text=text)
        self.assertEqual(tr["translation_calls"],2)
        q=post("ask",text=text,lang="zh",sw=tr["text"],id=tr["id"])
        data=dict(id=q["id"],group="B+")
        self.assertEqual(post("compare",**data)["calls"],2)
        t=post("chinese",**data)
        self.assertEqual((t["method"],t["translation_calls"]),("fixed",0))
        self.assertEqual(client.get("/lite/data").json()["summary"]["groups"]["B+"]["correct"],33)
