import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def build_vectorstore(embeddings, index_dir, chunk_size, chunk_overlap):
    # ================= 2. 加载文档 =================
    print("正在加载 sample.pdf...")
    loader = PyPDFLoader("sample.pdf")
    docs = loader.load()

    # ================= 3. 文本切片 =================
    print("正在切分文档...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    splits = splitter.split_documents(docs)

    # ================= 4. 词向量化与 FAISS 向量库构建 =================
    print("正在构建向量库 (首次运行会自动下载模型权重)...")
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    vectorstore.save_local(index_dir)
    return vectorstore


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # ================= 1. 配置 LLM (使用 DeepSeek 兼容 OpenAI 接口) =================
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").strip()
    model_name = os.getenv("OPENAI_MODEL", "deepseek-chat").strip()
    if not api_key:
        print("错误：未设置 OPENAI_API_KEY，请先配置环境变量。")
        return

    llm = ChatOpenAI(
        model=model_name,
        base_url=base_url,
        max_tokens=1024,
        temperature=0.3,
    )

    # ================= 2-4. Embeddings 与向量库（支持持久化）=================
    try:
        if not Path("sample.pdf").exists():
            print("错误：未找到 sample.pdf 文件，请确保它在此脚本的同级目录下！")
            return
        embeddings = HuggingFaceEmbeddings(
            model_name=os.getenv(
                "EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            )
        )
        index_dir = Path(os.getenv("FAISS_INDEX_DIR", "faiss_index"))
        if (index_dir / "index.faiss").exists():
            vectorstore = FAISS.load_local(
                index_dir,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            vectorstore = build_vectorstore(
                embeddings,
                index_dir,
                int(os.getenv("CHUNK_SIZE", "500")),
                int(os.getenv("CHUNK_OVERLAP", "50")),
            )
    except Exception as exc:
        print(f"错误：构建向量库失败：{exc}")
        return

    # 将向量库转为检索器，每次回答检索最相关的 k 个文本块
    k = int(os.getenv("RETRIEVER_K", "3"))
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(k * 2, 8)},
    )

    # ================= 5. 构建检索问答链 (Chain) =================
    print("正在构建 RAG 智能问答链...")
    # 定义带有上下文占位符的 System Prompt
    system_prompt = (
        "你是一个有用的文档助手。请根据下方的上下文信息来回答用户的问题。"
        "如果你不知道答案，或者上下文中没有提供相关信息，请直接回答“我不知道”，不要胡编乱造。\n\n"
        "上下文：\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 按照最新 LangChain 语法，先连接 LLM 和提示词，再将其与检索器绑定
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # ================= 6. 交互界面 (终端问答循环) =================
    print("\n============== 系统启动完成！==============")
    print("可以开始提问了。(输入 'exit' 或 'quit' 退出)")
    
    last_docs = []
    while True:
        user_input = input("\n🙋 问题: ")

        # 退出条件检测
        if user_input.lower() in ["exit", "quit"]:
            print("👋 退出系统，再见！")
            break

        # 支持简单命令
        if user_input.strip() == ":reload":
            try:
                vectorstore = build_vectorstore(
                    embeddings,
                    index_dir,
                    int(os.getenv("CHUNK_SIZE", "500")),
                    int(os.getenv("CHUNK_OVERLAP", "50")),
                )
                retriever = vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": k, "fetch_k": max(k * 2, 8)},
                )
                rag_chain = create_retrieval_chain(retriever, question_answer_chain)
                print("✅ 已重新加载文档并更新索引。")
            except Exception as exc:
                print(f"❌ 重新加载失败：{exc}")
            continue

        if user_input.strip() == ":sources":
            if not last_docs:
                print("暂无可展示的来源。")
            else:
                print("来源片段：")
                for i, doc in enumerate(last_docs, 1):
                    meta = doc.metadata or {}
                    page = meta.get("page", "?")
                    print(f"[{i}] page={page} | {doc.page_content[:120].strip()}")
            continue

        # 避免空输入报错
        if not user_input.strip():
            continue

        print("🤖 回答: ", end="", flush=True)
        response = rag_chain.invoke({"input": user_input})
        last_docs = response.get("context", [])
        print(response.get("answer", ""))

if __name__ == "__main__":
    main()