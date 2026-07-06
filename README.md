# whisperx-app
manage whisperx model locally with ease

## Installation
- Prerequisites: python 3.10  
- Create venv with python 3.10, then activate:
```
py -3.10 -m venv venv
./venv/Scripts/activate
python --version #should return 3.10.xx
```
- Optionally, select venv as python interpreter on vs code with ctrl+shift+p
- Install requirements
```
pip install -r requirements.txt
```
- Now create a free account on huggingface.co
- Go to `Settings → Access Tokens → New token` to create a token, read permission is enough, then copy the token.
- Create a .env file in the root directory using the template and copy the token inside it.
- Then accept repository terms on huggingface.co/pyannote/speaker-diarization-3.1 by clicking "Agree and access repository"


