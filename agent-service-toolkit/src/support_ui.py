"""Streamlit entry point for the local OBS support workflow."""


import os
import httpx
import streamlit as st

st.set_page_config(page_title="知页 · OBS 支持", page_icon="📘")
session = st.session_state
base = os.getenv("SUPPORT_API_URL", "http://127.0.0.1:8086").rstrip("/") + "/sessions"
try:
    with httpx.Client(trust_env=False, timeout=10) as client:
        if "thread" not in session:
            result = client.post(base)
            result.raise_for_status()
            session.update(result.json())
        url = base + "/" + session.thread
        headers = {"Authorization": "Bearer " + session.token}
        snapshot = client.get(url, headers=headers)
        if snapshot.status_code == 403:
            st.warning("会话已过期。")
            if st.button("重新连接"):
                session.clear()
                st.rerun()
            st.stop()
        snapshot.raise_for_status()
        state = snapshot.json()
        session.history = [("user" if role == "human" else "assistant", text)
                           for role, text in state["messages"]]
except httpx.HTTPError:
    st.error("无法连接本机客服接口，请检查 8086 服务。")
    st.stop()

with st.sidebar:
    st.header("知页 · 技术支持")
    st.caption("华为云 OBS 产品手册")
    st.write("Qwen 本地分流 · 手册检索 · MCP 工单")
    st.caption("输入「记住环境 Windows」保存当前会话的环境，输入「忘记偏好」停止引用。")
    if state.get("environment"):
        st.text("当前环境 · " + state["environment"])
    if state.get("resolved"):
        with st.expander("近期解决的问题"):
            for issue in state["resolved"]:
                st.text(issue)
            st.caption("输入「上次的问题又出现了」继续排查最近一次故障。")
    if state["events"]:
        with st.expander("执行记录", expanded=True):
            for event in state["events"][::-1]:
                st.write(event["tool"])
                st.caption(f"{event['source']} · {event['total_ms']} ms · {event['outcome']}")
                if event.get("tokens"):
                    st.caption(f"模型 {event['ms']} ms · {event['tokens']} tokens")
                for search in event.get("retrieval", []):
                    st.caption(f"{search['method']} · {search['ms']} ms · {search.get('hits', '失败')}")
    st.info("仅供本机演示。工单存入本地 SQLite，不会发送给厂商。")
    if st.button("新建会话", use_container_width=True):
        session.clear()
        st.rerun()
    st.caption("新建会话会清空页面记录。已提交的工单仍保存在本机。")

st.title("OBS 问题排查")
st.caption("请勿输入访问密钥、签名链接或个人信息。")
for role, message in session.history:
    with st.chat_message(role):
        if role == "user":
            st.text(message)
        else:
            st.markdown(message)

last = session.history[-1][1] if session.history else ""
choices = []
if not last:
    st.write("选择一个常见问题，或直接输入遇到的情况。")
    choices = ["同事打不开 OBS 分享链接", "归档对象如何恢复？", "如何设置桶权限？"]
elif last.startswith("**工单草稿**"):
    choices = ["确认提交", "取消"]
elif "页面显示什么错误码" in last:
    choices = ["403 AccessDenied", "无错误码", "已解决"]
elif "仍未解决" in last:
    choices = ["创建工单", "已解决"]
elif "已回查" in last or "无法核实" in last:
    choices = ["查询工单"]
    if "重试提交" in last:
        choices.append("重试提交")

clicked = None
for i, label in enumerate(choices):
    if st.button(label, type="primary" if i == 0 else "secondary"):
        clicked = label

prompt = st.chat_input("描述问题，或补充错误码", max_chars=380) or clicked
if prompt:
    try:
        with st.spinner("正在处理…"), httpx.Client(trust_env=False, timeout=260) as client:
            response = client.post(url + "/chat", headers=headers, json={
                "message": prompt, "draft": state["draft"],
            })
            if response.status_code == 409:
                st.warning("请核对最新草稿，选择确认提交或取消。")
                st.stop()
            response.raise_for_status()
        st.rerun()
    except httpx.HTTPError:
        st.error("暂未收到回执，请刷新状态后核实工单。")
        if st.button("刷新状态"):
            st.rerun()
