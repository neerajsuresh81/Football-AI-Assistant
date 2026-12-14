import streamlit as st

st.set_page_config(
    page_title="AI Football Assistant",
    page_icon="⚽",
    layout="centered"
)

st.title("⚽ AI Football Assistant")
st.caption("Powered by Groq, Pydantic AI, API-Football and Tavily")

st.sidebar.title("⚽ Football Assistant")
st.sidebar.write("Ask questions about:")
st.sidebar.write("• Football rules")
st.sidebar.write("• Teams and players")
st.sidebar.write("• Recent matches")
st.sidebar.write("• League standings")
st.sidebar.write("• Football competitions")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_input = st.chat_input("Ask a football question...")

if user_input:
    from main import agent

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = agent.run_sync(user_input)
                response = result.output
            except Exception as e:
                response = f"⚠️ Unable to get a response right now.\n\nError: {e}"

        st.write(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

