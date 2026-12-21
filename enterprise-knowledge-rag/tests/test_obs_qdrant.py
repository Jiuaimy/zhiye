"""Integration smoke test for real local Qdrant, with deterministic tiny embeddings."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import obs_qdrant as q
from rag import Chunk


def tiny_embedding(texts):
    values=np.zeros((len(texts),1024),dtype=np.float32)
    for i,text in enumerate(texts):
        values[i,0 if "分享" in text else 1]=1
    return values


class Rerank:
    def run(self,pairs):
        return np.array([[float("分享" in text)] for _,text in pairs])


class QdrantTest(unittest.TestCase):
    def test_persistence_resume_and_provenance(self):
        docs=[Chunk(title="OBS FAQ",section="第 34 页",url="/api/knowledge/obs/faq.pdf",
                    download_url="/api/knowledge/obs/faq.pdf",text="分享链接设置有效期",scope="obs"),
              Chunk(title="OBS FAQ",section="第 35 页",url="/api/knowledge/obs/faq.pdf",
                    download_url="/api/knowledge/obs/faq.pdf",text="上传对象支持分段",scope="obs")]
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"model.onnx").write_bytes(b"fixture")
            destination=root/"index"
            with patch.dict(os.environ,OBS_QDRANT_ENCODER="bge-m3"), \
                 patch.object(q,"EMBEDDER_DIR",root), patch.object(q,"embed",tiny_embedding), \
                 patch.object(q,"get_model",return_value=Rerank()):
                q.build(docs,destination)
                q.build(docs,destination)
                with self.assertRaisesRegex(ValueError,"Index content changed"):
                    q.build(docs[:1],destination)
                index=q.PassageIndex(destination)
                with closing(index.db):
                    hits=index.search("分享链接",2)
                    self.assertEqual(index.indexed,2)
                    self.assertEqual(hits[0].chunk,docs[0])

if __name__=="__main__":
    unittest.main()
