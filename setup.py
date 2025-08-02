from setuptools import find_packages, setup

setup(
    name='QA System App',
    version='0.0.1',
    author='Ajith Narayanan',
    author_email='ajithnarayananka@gmail.com',
    packages=find_packages(),
    install_requires =['pinecone-haystack','haystack-ai','fastapi','uvicorn','python-dotenv','pathlib']
)