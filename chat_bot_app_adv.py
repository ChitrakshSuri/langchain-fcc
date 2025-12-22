import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# Page configuration
st.set_page_config(
    page_title="LangChain Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 LangChain Chatbot")
st.caption("Powered by OpenAI and LangChain")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key input
    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Enter your OpenAI API key"
    )
    
    # Model selection
    model_name = st.selectbox(
        "Select Model",
        ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
        index=1
    )
    
    # Temperature slider
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
        help="Controls randomness in responses"
    )
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# Chat input
if prompt := st.chat_input("Type your message here..."):
    if not openai_api_key:
        st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        st.stop()
    
    # Add user message to chat history
    st.session_state.messages.append(HumanMessage(content=prompt))
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate AI response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        try:
            # Initialize ChatOpenAI
            llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=openai_api_key,
                streaming=True
            )
            
            # Create prompt template with chat history
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful AI assistant. Provide clear, accurate, and friendly responses."),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}")
            ])
            
            # Create chain
            chain = prompt_template | llm | StrOutputParser()
            
            # Stream the response
            full_response = ""
            for chunk in chain.stream({
                "chat_history": st.session_state.messages[:-1],
                "input": prompt
            }):
                full_response += chunk
                message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
            # Add AI response to chat history
            st.session_state.messages.append(AIMessage(content=full_response))
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.session_state.messages.pop()  # Remove the user message if error occurs

# Display info in sidebar
with st.sidebar:
    st.divider()
    st.subheader("📊 Chat Statistics")
    st.metric("Total Messages", len(st.session_state.messages))
    st.metric("User Messages", len([m for m in st.session_state.messages if isinstance(m, HumanMessage)]))
    st.metric("AI Messages", len([m for m in st.session_state.messages if isinstance(m, AIMessage)]))
    
    st.divider()
    st.markdown("""
    ### 📚 How to Use
    1. Enter your OpenAI API key
    2. Select a model and adjust temperature
    3. Start chatting!
    
    ### 🔑 Get API Key
    Get your API key from [OpenAI Platform](https://platform.openai.com/api-keys)
    """)