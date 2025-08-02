from haystack import Pipeline # for collection of components
from haystack.components.writers import DocumentWriter # for writing data into database
from haystack.components.preprocessors import DocumentSplitter # for splitting documents into chunks
from haystack.components.embedders import SentenceTransformersDocumentEmbedder # for embedding the data chunks
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore # VDB for storing data
from haystack.components.converters import PyPDFToDocument # for PDF to Document conversion
from pathlib import Path # for getting the relative path irrespective of the OS(Windows/Mac/Linux)
import os
from dotenv import load_dotenv

from QA_System.utils import pinecone_config

def ingest(document_store):
    
    pipeline = Pipeline()

    pipeline.add_component('document',PyPDFToDocument())
    pipeline.add_component('splitter',DocumentSplitter(split_by='word',split_length=300,split_overlap=30))
    pipeline.add_component('embedder',SentenceTransformersDocumentEmbedder(model='sentence-transformers/all-mpnet-base-v2'))
    pipeline.add_component('writer',DocumentWriter(document_store=document_store))

    pipeline.connect('document','splitter')
    pipeline.connect('splitter','embedder')
    pipeline.connect('embedder','writer')

    pipeline.run({'document':{'sources': [Path('D:\\PROJECTS & Internships\\End to End RAG App using Haystack Mistral Pinecone & FastAPI\\data\\RAG for knowledge Intensive NLP tasks.pdf')]}})

if __name__=='__main__':
    document_store =pinecone_config()
    ingest(document_store)
