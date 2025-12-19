from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
import config
load_dotenv()

def get_youtube_video_id(url):
    """
    Extracts the YouTube video ID from a given YouTube URL.

    Args:
        url (str): The YouTube video URL.

    Returns:
        str or None: The video ID if found, otherwise None.
    """
    parsed_url = urlparse(url)
    if parsed_url.hostname in ('www.youtube.com', 'youtube.com'):
        # For standard watch URLs like https://www.youtube.com/watch?v=VgC4b9K-gYU
        query_params = parse_qs(parsed_url.query)
        return query_params.get('v', [None])[0]
    elif parsed_url.hostname == 'youtu.be':
        # For shortened URLs like https://youtu.be/VgC4b9K-gYU
        return parsed_url.path[1:] # Remove the leading '/'
    return None

def get_transcipts(video_id):
    """Fetch transcript for the video in English and return text."""
    try:
        transcript_items = YouTubeTranscriptApi().fetch(video_id, languages=['en'])
        transcript_doc = " ".join(getattr(item, "text", "") for item in transcript_items)
        return transcript_doc
    except TranscriptsDisabled:
        print("Transcripts are disabled for this video.")
        return None
    
def split_text(text, chunk_size=1000, chunk_overlap=200):
    """Split text into chunks using RecursiveCharacterTextSplitter."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.create_documents([text])

def generate_embeddings(chunks):
    """Generate embeddings for the text chunks using OpenAIEmbeddings."""
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)

def save_vector_store(vector_store, persist_dir: str):
    """Persist the FAISS vector store to disk."""
    vector_store.save_local(persist_dir)

def load_vector_store(persist_dir: str):
    """Load a persisted FAISS vector store from disk."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)

def format_context(retrieved_docs):
    """Format retrieved documents into a single context string"""
    return "\n".join([doc.page_content for doc in retrieved_docs])

def  genrate_prompt(context, query):
    """Generate a prompt template."""
    template_str = """
    Consider yourself as an Generative AI Expert Assistant. 
    Your task is to provide an accurate and concise answer to the user question from the following context. 
    If you cannot generate the answer from the provided context, simply reply , 
    "My present knowledge is not adequate enough to answer this question."
    context: {context}
    question: {query}
    """
    # Create the template with variable names and return a formatted string
    prompt_template = PromptTemplate(template=template_str, input_variables=["context", "query"])
    return prompt_template.format(context=context, query=query)

def generate_answer(prompt):
    """Generate answer using ChatOpenAI model."""
    chat_model = ChatOpenAI(model="gpt-4o", temperature=0.5)
    model_output = chat_model.invoke(prompt)
    # Return only the string content from the AIMessage
    return model_output.content
if __name__ == "__main__":
    ####### Indexing Phase #########
    ######### This part is very important and will be used for data extraction, chunking and embedding #############
    # video_id = get_youtube_video_id(config.youtube_url)
    # transcript_doc = get_transcipts(video_id)
    # transcript_chunks = split_text(transcript_doc)
    # vector_store = generate_embeddings(transcript_chunks)
    # save_vector_store(vector_store, config.faiss_dir)
    # print(f"Transcripts: {transcript_doc}")
    
    ####### Retrieval Phase #########
    vector_store = load_vector_store(config.faiss_dir)
    query = input("Enter your question: ")
    """Retrieve context from vector store based on query."""
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    # Ensure the retriever and prompt receive the raw question string
    parallel_context_chain = RunnableParallel({
        "question": RunnableLambda(lambda x: x["question"]),
        "context": RunnableLambda(lambda x: x["question"]) | retriever | RunnableLambda(format_context)
    })
    
    ######### Augmentation Phase #########
    template_str = """
    Consider yourself as an Generative AI Expert Assistant. 
    Your task is to provide an accurate and concise answer to the user question from the following context. 
    You should be accurate, to the point and should behave like an expert in the field, while answering.
    If you cannot generate the answer from the provided context, simply reply , 
    "My present knowledge is not adequate enough to answer this question."
    context: {context}
    question: {question}
    """
    # Create the template with variable names that match the LCEL dict
    prompt = PromptTemplate(template=template_str, input_variables=["context", "question"])
    
    ######## Generation Phase #########
    llm = ChatOpenAI(model="gpt-4o", temperature=0.5)
    parser = StrOutputParser()
    generation_chain = parallel_context_chain | prompt | llm | parser
    
    ######## Execute the chain to get the answer #########
    answer = generation_chain.invoke({"question": query})
    print(f"Answer: {answer}")

##### generated output sample #####
"""
Question 1:
Enter your question: what is mongo db vector search
Answer: MongoDB vector search is a feature that allows for the retrieval of data based on vector similarity, typically used in applications involving semantic search. It involves storing vector embeddings of data in a MongoDB cluster and then performing searches to find data points that are semantically similar to a given query vector. This is particularly useful in applicationerstanding the context and meaning of data is crucial.

Question 2:
Enter your question: how mongo db can be used as vector db
Answer: MongoDB can be used as a vector database by storing vector embeddings generated from data using embedding models. These embeddings are stored in a MongoDB cluster, and vector search capabilities are utilized to perform semantic searches. This involves creating a search index in MongoDB to efficiently query and retrieve relevant vectors based on the input query. The retrieved vectors and associated documents can then be used in conjunction with a large language model to generate responses or insights.

Question 3:
Enter your question: can you brief about the basic implementation of mongo db vector search as vector db point wise
Answer: The basic implementation of MongoDB vector search involves the following steps:

1. **Embedding Creation**: Use an embedding model (like OpenAI or Google's models) to convert text data into vector embeddings. These embeddings represent the semantic meaning of the text.  

2. **Storing in MongoDB**: Store these vector embeddings in a MongoDB cluster. MongoDB can handle these vectors as part of its document storage, allowing for efficient retrieval.

3. **Search Index Creation**: Create a search index in MongoDB using the `SearchIndexModel`. This involves specifying the index type as 'vector' and ensuring the number of dimensions matches your embedding model.

4. **Vector Search**: Perform vector searches by querying the MongoDB cluster with a vector representing the query. This search retrieves documents with similar vectors, leveraging MongoDB's capabilities for semantic search.

5. **Integration with LLM**: Once relevant documents are retrieved, they can be combined with a query prompt and fed into a large language model (LLM) like OpenAI to generate responses.     

This architecture is particularly useful in applications like retrieval-augmented generation (RAG) systems, where efficient data retrieval and integration with LLMs are crucial.
"""