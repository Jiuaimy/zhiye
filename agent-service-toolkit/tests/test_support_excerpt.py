import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from support_excerpt import excerpt


class Evidence(unittest.TestCase):
    def test_generic_window(self):
        body = "目录。"*90 + "如何修改通知地址？请到订阅页面编辑邮箱。" + "后记。"*90
        text = excerpt("通知地址可以修改吗", body)
        self.assertIn("编辑邮箱",text)
        self.assertIn(text.strip("…"),body)
        self.assertLessEqual(len(text.strip("…")),175)

    def test_literal_code(self):
        body = "列表"*130 + "Error42 需要检查连接状态。" + "附录"*120
        self.assertIn("检查连接",excerpt("出现 Error42",body))

    def test_short(self):
        self.assertEqual(excerpt("未知", "前提\n 不允许。"),"前提 不允许。")

    def test_empty(self):
        self.assertEqual(excerpt("", ""), "")

if __name__=="__main__":
    unittest.main()
