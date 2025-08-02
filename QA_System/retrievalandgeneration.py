from haystack.utils import Secret # for using api_keys (inside function)
from haystack.components.embedders import SentenceTransformersTextEmbedder
from haystack.components.builders import ChatPromptBuilder # for building prompt
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack.components.generators.chat import HuggingFaceAPIChatGenerator # to enable  text generation  using HuggingFace Hub hosted non-chat LLMs
# from haystack.components.generators import HuggingFaceTGIGenerator 
from haystack import Pipeline
from haystack.dataclasses import ChatMessage
import os
from dotenv import load_dotenv
from QA_System.utils import pinecone_config

prompt_template = [
    ChatMessage.from_user(
        """Answer the following query based on the provided context.If you couldn't
          retrieve the context, reply with 'I don't know'\n
          Query:{{query}} 
          Documents:
          {% for doc in documents %}
                {{doc.content}}
          {% endfor %}
        Answer:   
         """
    )
]
# prompt_template ="""Answer the following query based on the provided context.If you couldn't
#            retrieve the context, reply with 'I don't know'\n
#            Query:{{query}} 
#            Documents:
#            {% for doc in documents %}
#                  {{doc.content}}
#            {% endfor %}
#          Answer:   
#           """

def get_result(query):
    query_pipeline = Pipeline()

    query_pipeline.add_component('text_embedder',SentenceTransformersTextEmbedder(model='sentence-transformers/all-mpnet-base-v2'))
    query_pipeline.add_component('retriever',PineconeEmbeddingRetriever(document_store=pinecone_config()))
    query_pipeline.add_component('prompt_builder',ChatPromptBuilder(template=prompt_template))
    #query_pipeline.add_component('prompt_builder',PromptBuilder(template=template))
    query_pipeline.add_component('llm',HuggingFaceAPIChatGenerator(
                                api_type="serverless_inference_api",
                                api_params={"model": "HuggingFaceH4/zephyr-7b-beta"},
                                token=Secret.from_env_var(['HUGGINGFACEHUB_API_TOKEN'])
                                ))
    
    query_pipeline.connect('text_embedder','retriever.query_embedding')
    query_pipeline.connect('retriever','prompt_builder.documents')
    query_pipeline.connect('prompt_builder','llm.messages')

    query=query
    result =query_pipeline.run({
        'text_embedder': {'text':query},
        'prompt_builder':{'query':query}
    })

    return result['llm']['replies'][0]._content[0].text

if __name__ == '__main__':
    query='What is RAG ?'
    response = get_result(query)
    print(response)

